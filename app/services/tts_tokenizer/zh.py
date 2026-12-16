"""中文/中英混排 → token（baker 拼音约定）。

与训练脚本 `local/convert_text_to_tokens_22k.py` **逐行对齐**：
jieba 分词 → 标点直出 / 英文走 espeak IPA / 中文走 pypinyin TONE3。
"""

from __future__ import annotations

import logging
import re

from .base import TokenMap
from .en import (EnglishPhonemizer, has_letter, infer_allow_from_tokens,
                 load_allow_list, load_lexicon_ipa)

logger = logging.getLogger(__name__)

_WS = re.compile(r"\s+")
_PUNCT = [(re.compile(a), b) for a, b in [
    ("，", ","), ("。", "."), ("！", "!"), ("？", "?"), ("“", '"'), ("”", '"'),
    ("‘", "'"), ("’", "'"), ("：", ":"), ("、", ","),
]]
_PUNCT_SET = ",.!?:'\""


def split_text(text: str) -> list[str]:
    """与训练侧同一套切分：小写 → 空白归一 → 中文标点转半角 → jieba。"""
    import jieba

    text = text.lower()
    text = _WS.sub(" ", text)
    for r, s in _PUNCT:
        text = r.sub(s, text)
    return [s.strip() for s in jieba.cut(text) if s.strip()]


class TokenizerZh:
    lang = "zh"

    def __init__(
        self,
        tokens: str,
        en_allow: str,
        lexicon: str = "",
        voice: str = "en-us",
        en_prefer: str = "auto",
    ):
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

    def to_tokens(self, text: str) -> list[str]:
        from pypinyin import Style, lazy_pinyin

        toks: list[str] = []
        for seg in split_text(text):
            if seg in _PUNCT_SET:
                toks.append(seg)
            elif has_letter(seg):
                toks.extend(self.en.tokens(seg))
            else:
                toks.extend(
                    lazy_pinyin([seg], style=Style.TONE3, tone_sandhi=True,
                                neutral_tone_with_five=False)
                )
        out = []
        for t in toks:
            if t in self.map:
                out.append(t)
            else:
                self.dropped[t] = self.dropped.get(t, 0) + 1
        return out
