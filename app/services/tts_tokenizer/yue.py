"""粤语 → token（`y_` 前缀粤拼）。

与训练脚本 `local/convert_text_to_tokens_yue.py` 对齐：
jieba 片段 → ToJyutping（词级 trie，处理多音字）→ `y_<jyutping>`；英文仍走 IPA。

⚠️ 粤语 token 一律带 `y_` 前缀：粤拼与普通话拼音有 336 个同形不同音的音节
（`de1` 拼音 /tɤ/ vs 粤拼 /tɛː/），不加前缀会让同一个 id 学两种读音。
"""

from __future__ import annotations

import logging

from .base import TokenMap
from .en import (EnglishPhonemizer, has_letter, infer_allow_from_tokens,
                 load_allow_list, load_lexicon_ipa)
from .zh import _PUNCT_SET, split_text

logger = logging.getLogger(__name__)


class TokenizerYue:
    lang = "yue"

    def __init__(
        self,
        tokens: str,
        en_allow: str,
        lexicon: str = "",
        voice: str = "en-us",
        en_prefer: str = "auto",
    ):
        try:
            import ToJyutping  # noqa: F401
        except ImportError as exc:  # pragma: no cover - 板端需装
            raise RuntimeError(
                "粤语分词需要 ToJyutping：pip install ToJyutping"
            ) from exc
        self.map = TokenMap(tokens)
        allow = load_allow_list(en_allow) if en_allow else set()
        if not allow:
            allow = infer_allow_from_tokens(tokens)
            logger.info("en_allow 未提供，从 tokens 推断 %d 个 IPA 码点", len(allow))
        self.en = EnglishPhonemizer(
            allow,
            lexicon_ipa=load_lexicon_ipa(lexicon) if lexicon else None,
            voice=voice,
            prefer=en_prefer,
        )
        self.dropped: dict[str, int] = {}

    def _yue_tokens(self, seg: str) -> list[str]:
        import ToJyutping

        out = []
        for ch, jy in ToJyutping.get_jyutping_list(seg):
            if not jy:
                # 查不到读音的汉字单独记账，方便补词典（训练侧同样统计）
                if "一" <= ch <= "鿿":
                    self.dropped[ch] = self.dropped.get(ch, 0) + 1
                continue
            out.append("y_" + jy)
        return out

    def to_tokens(self, text: str) -> list[str]:
        toks: list[str] = []
        for seg in split_text(text):
            if seg in _PUNCT_SET:
                toks.append(seg)
            elif has_letter(seg):
                toks.extend(self.en.tokens(seg))
            else:
                toks.extend(self._yue_tokens(seg))
        out = []
        for t in toks:
            if t in self.map:
                out.append(t)
            else:
                self.dropped[t] = self.dropped.get(t, 0) + 1
        return out
