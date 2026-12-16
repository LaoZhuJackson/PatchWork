"""统一文本前端：`lang` → 分词器 → token id。

与训练侧脚本（`local/convert_text_to_tokens_22k.py` / `_yue.py`）同源，
保证"训练怎么切、推理就怎么切"。

    from app.services.tts.tokenizer import get_tokenizer, detect_lang, normalize

    lang = detect_lang(text)                    # 粗判 yue / zh
    text = normalize(text, lang)                # 数字 → 汉字（不走普通话 fst）
    tok = get_tokenizer(lang, tokens="/path/tokens.txt", en_allow="/path/en_allow.txt")
    ids = tok.map.to_ids(tok.to_tokens(text))   # [pad, id, pad, ...]
"""

from .base import TokenMap
from .normalize import normalize
from .router import TokenizerYue, TokenizerZh, clear_cache, detect_lang, get_tokenizer

__all__ = [
    "TokenMap",
    "normalize",
    "detect_lang",
    "get_tokenizer",
    "clear_cache",
    "TokenizerZh",
    "TokenizerYue",
]
