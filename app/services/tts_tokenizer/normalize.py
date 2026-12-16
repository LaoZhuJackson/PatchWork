"""文本归一化：阿拉伯数字 → 汉字。

为什么不用 sherpa 的 `date/number/phone.fst`：
    那三套 fst 是 icefall baker（普通话）的规则，会把电话号里的 1 读成「幺」，
    对粤语是错的（粤语读 jat1）。所以自建前端里改用「数字先转汉字」，
    再交给对应语种的词典去读——普通话读 yi1、粤语读 jat1，天然正确。

支持的形态（保守，宁缺毋滥）：
    123        → 一百二十三
    6.5        → 六点五
    67%        → 百分之六十七
    2026-11-26 → 二零二六年十一月二十六日（按年月日读）
"""

from __future__ import annotations

import re

_D = "零一二三四五六七八九"
_UNITS = ["", "十", "百", "千", "万", "十", "百", "千", "亿"]

_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_DATE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")
_DECIMAL = re.compile(r"\d+\.\d+")


def _int_to_cn(n: int) -> str:
    """0..99999999 的整数读法（简体汉字，粤语/普通话共用同一批字）。"""
    if n == 0:
        return "零"
    if n < 0:
        return "负" + _int_to_cn(-n)
    if 10 <= n < 20:            # 10->十, 11->十一（不说"一十"）
        return "十" if n == 10 else "十" + _D[n - 10]
    digits = list(map(int, str(n)))
    out, zero = "", False
    length = len(digits)
    for i, d in enumerate(digits):
        pos = length - i - 1          # 位权
        if d == 0:
            zero = True
            # 万/亿处即使为 0 也要落单位
            if pos in (4, 8) and out and not out.endswith(("万", "亿")):
                out += _UNITS[pos]
                zero = False
            continue
        if zero and out:
            out += "零"
            zero = False
        out += _D[d] + _UNITS[pos]
    return out


def _decimal_to_cn(s: str) -> str:
    a, b = s.split(".")
    return _int_to_cn(int(a)) + "点" + "".join(_D[int(c)] for c in b)


def _digits_one_by_one(s: str) -> str:
    return "".join(_D[int(c)] for c in s)


def normalize(text: str, lang: str = "zh") -> str:
    """数字/日期/百分号 → 汉字。英文原样保留。"""
    text = _DATE.sub(
        lambda m: _digits_one_by_one(m.group(1)) + "年"
        + _int_to_cn(int(m.group(2))) + "月"
        + _int_to_cn(int(m.group(3))) + "日",
        text,
    )
    text = _PERCENT.sub(lambda m: "百分之" + _number_to_cn(m.group(1)), text)
    text = _DECIMAL.sub(lambda m: _decimal_to_cn(m.group(0)), text)

    def _rep(m: re.Match) -> str:
        s = m.group(0)
        # 长数字串（编号/电话）逐位读更稳：目标点 12 这类短数字按数值读
        return _number_to_cn(s)

    text = re.sub(r"\d+", _rep, text)
    return text


def _number_to_cn(s: str) -> str:
    if "." in s:             # 67.5% 这类：先按小数读，别直接 int()
        return _decimal_to_cn(s)
    if len(s) >= 7:          # 号段/电话
        return _digits_one_by_one(s)
    return _int_to_cn(int(s))
