"""语种路由：`lang` 字段 → 对应分词器。

这是"统一分词器"的入口：调用方只要给 `lang`，不需要知道用拼音还是粤拼。

    tok = get_tokenizer("yue", tokens=..., en_allow=..., lexicon=...)
    ids = tok.map.to_ids(tok.to_tokens("正在打开算法"))

`lang` 取值：
    zh / en  → TokenizerZh（拼音 + 英文 IPA，英文句子也走它）
    yue      → TokenizerYue（y_ 前缀粤拼 + 英文 IPA）
    auto     → detect_lang() 猜一次
"""

from __future__ import annotations

import logging
import threading

from .base import TokenMap
from .zh import TokenizerZh
from .yue import TokenizerYue

logger = logging.getLogger(__name__)

# 粤语特征字/词：只做"明显的"判定，避免把普通话误判成粤语
YUE_MARKERS = set("嘅咗喺唔啲哋睇咁嘢冇嚟嗰乜")
YUE_WORDS = ("唔该", "唔好", "而家", "我哋", "渠哋", "佢哋", "啲人", "咁样")

_cache: dict[tuple, object] = {}
_lock = threading.Lock()


def detect_lang(text: str, default: str = "zh") -> str:
    """粗粒度语种判定，只区分 yue / 其他。"""
    hits = sum(1 for ch in text if ch in YUE_MARKERS)
    if hits >= 2 or any(w in text for w in YUE_WORDS):
        return "yue"
    return default


def get_tokenizer(
    lang: str,
    tokens: str,
    en_allow: str,
    lexicon: str = "",
    en_prefer: str = "auto",
):
    """按语种取分词器（带缓存，常驻进程里只构造一次）。"""
    lang = (lang or "zh").lower()
    # 中英走同一个分词器（TokenizerZh 内部就分中/英两条路），
    # 用 'zh' 做缓存键，避免 lang='en' 再解析一遍 8.3 MB lexicon（板端实测 ~1 s）
    key_lang = "zh" if lang in ("zh", "en", "cmn") else lang
    key = (key_lang, tokens, en_allow, lexicon, en_prefer)
    with _lock:
        tok = _cache.get(key)
        if tok is not None:
            return tok
        if key_lang == "zh":
            tok = TokenizerZh(tokens, en_allow, lexicon, en_prefer=en_prefer)
        elif lang in ("yue", "cantonese", "zh-hk"):
            tok = TokenizerYue(tokens, en_allow, lexicon, en_prefer=en_prefer)
        else:
            raise ValueError(f"不支持的语言: {lang}（可选 zh / en / yue）")
        _cache[key] = tok
        logger.info("tokenizer ready: lang=%s tokens=%s", lang, tokens)
        return tok


def clear_cache() -> None:
    with _lock:
        _cache.clear()


__all__ = ["detect_lang", "get_tokenizer", "clear_cache", "TokenMap", "TokenizerZh", "TokenizerYue"]
