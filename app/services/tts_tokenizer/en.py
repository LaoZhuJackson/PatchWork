"""英文 → IPA 音素 token。

两条路，优先级 espeak → lexicon 回退：
    1. ``espeak-ng`` 子进程（训练侧 `convert_text_to_tokens_22k.py` 用的就是它，结果最一致）
    2. lexicon 查表（`hello h ə l ˈ o ʊ`），板端没有 espeak 时的兜底

无论哪条路，最终只保留 `tokens_en22_allow.txt` 里的**单码点**——
这是当初为了避免被 baker 的多字符拼音吞掉而定的白名单。
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

_ZW = re.compile(r"[​-‏⁠﻿]")
_EN = re.compile(r"[A-Za-z]")


def has_letter(seg: str) -> bool:
    return bool(_EN.search(seg))


def load_allow_list(path: str | Path) -> set[str]:
    p = Path(path)
    if not p.is_file():
        logger.warning("en allow list not found: %s（英文将全部丢弃）", p)
        return set()
    return {line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}


def infer_allow_from_tokens(tokens_path: str | Path) -> set[str]:
    """没有 en_allow 文件时，从 tokens.txt 推断英文 IPA 白名单。

    依据：词表里中文是"拼音+声调"（多字符，如 `ai1`），英文 IPA 都是**单码点**。
    所以「长度 1 且不是 pad/空格」的 token 就是 IPA 集合（含少量 ASCII 字母，无妨）。
    """
    out: set[str] = set()
    p = Path(tokens_path)
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if not f:
            continue
        tok = " " if len(f) == 1 else f[0]
        if len(tok) == 1 and tok not in ("_", " "):
            out.add(tok)
    return out


_LEX_CACHE: dict[str, dict[str, list[str]]] = {}


def load_lexicon_ipa(path: str | Path) -> dict[str, list[str]]:
    """lexicon.txt 里的英文条目：`word ɪ n s p ˈ ɛ k ʃ ə n`（按路径缓存）。"""
    cache_key = str(path)
    if cache_key in _LEX_CACHE:
        return _LEX_CACHE[cache_key]
    p = Path(path)
    table: dict[str, list[str]] = {}
    if not p.is_file():
        return table
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        f = line.split()
        if len(f) >= 2 and _EN.search(f[0]) and f[0].isascii():
            table[f[0]] = f[1:]
    _LEX_CACHE[cache_key] = table
    return table


class EnglishPhonemizer:
    """英文词 → IPA 单码点 token 列表。

    ``prefer`` 决定先试哪条路：
        - ``espeak``  ：espeak-ng 子进程（训练侧就是这么做的），失败再查 lexicon
        - ``lexicon`` ：只查 lexicon（最快），未命中再试 espeak
        - ``auto``    ：**lexicon 优先、未命中再 espeak**（默认）

    实测（RK3588 板端）同一句英文：espeak 1.54 s / lexicon 0.000 s，且两者 token
    序列**完全一致**（lexicon 就是当年用 espeak 批量生成的）。所以板端用 auto 能把
    英文 RTF 从 0.48 降到 ~0.12，同时保住 OOV 词的兜底。
    """

    def __init__(
        self,
        allow: set[str],
        lexicon_ipa: dict[str, list[str]] | None = None,
        voice: str = "en-us",
        prefer: str = "auto",
    ) -> None:
        self.allow = allow
        self.lexicon = lexicon_ipa or {}
        self.voice = voice
        self.prefer = prefer if prefer in ("espeak", "lexicon", "auto") else "auto"
        self.espeak = shutil.which("espeak-ng")
        if not self.lexicon and not self.espeak:
            logger.warning("既没有 espeak-ng 也没有英文 lexicon，英文将被丢弃")
        self._cache: dict[str, list[str]] = {}

    def _ipa_via_espeak(self, word: str) -> str:
        r = subprocess.run(
            [self.espeak, "-q", "--ipa=3", "-v", self.voice, word],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
            timeout=10,
        )
        return _ZW.sub("", r.stdout.strip())

    def _via_espeak(self, key: str) -> list[str] | None:
        if not self.espeak:
            return None
        try:
            return [c for c in self._ipa_via_espeak(key) if not c.isspace()]
        except Exception:  # noqa: BLE001 - espeak 挂了就走词典
            return None

    def tokens(self, word: str) -> list[str]:
        key = word.lower()
        if key in self._cache:
            return self._cache[key]

        ipa: list[str] | None = None
        if self.prefer == "espeak":
            ipa = self._via_espeak(key)
            if ipa is None and key in self.lexicon:
                ipa = list(self.lexicon[key])
        else:  # lexicon / auto
            if key in self.lexicon:
                ipa = list(self.lexicon[key])
            if ipa is None:
                ipa = self._via_espeak(key)
        if ipa is None:
            ipa = []

        out = [t for t in ipa if t in self.allow]
        self._cache[key] = out
        return out
