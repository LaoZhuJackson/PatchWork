"""Commons 采集配置的 AI 辅助生成：提示词模板 + 约定格式解析。

用户在提示词模板里只替换「目标图片类别」一处文字，发给任意大模型，
再把 AI 回复整段粘贴回 PatchWork，点击「识别并填入」即可得到
关键词 / 分类 / 必须包含 / 排除 / A 类线索 / B 类线索。

约定格式：AI 必须且只能输出一个 ```json 代码块，内容为包含以下 6 个键的
JSON 对象（regex 均为单行 Python 正则，忽略大小写匹配）::

    {
      "queries":    ["检索关键词", ...],
      "categories": ["Category:...", ...],
      "required":   "必须命中的正则（空字符串=不限）",
      "exclude":    "命中即排除的正则（空字符串=不排除）",
      "tier_a":     "A 类优先线索正则（空字符串=不适用）",
      "tier_b":     "B 类次选线索正则（空字符串=不适用）"
    }

本模块只做纯文本解析，不依赖 Qt，可单独测试。
"""
from __future__ import annotations

import json
import re
from typing import Any

AI_CATEGORY_MARKER = "{{CATEGORY}}"

AI_PROMPT_TEMPLATE = r"""你是一名熟悉 Wikimedia Commons 搜索语法、分类体系和图片元数据的检索专家。请根据下面指定的「目标图片类别」，生成一套可以直接用于 Commons API 的图片检索配置。

目标图片类别：{{CATEGORY}}

请严格遵守以下输出约定：
1. 最终回答必须且只能输出一个 JSON 代码块（Markdown 的 json 代码围栏：以三个反引号加 json 开始、三个反引号结束），代码块之前或之后不要有任何解释、标题或多余文字。
2. JSON 必须是一个对象，必须包含且只包含以下 6 个键：
   - "queries": 字符串数组，8~25 条检索关键词
   - "categories": 字符串数组，0~8 个 Wikimedia Commons 分类
   - "required": 字符串，所有候选必须命中的正则表达式
   - "exclude": 字符串，命中即排除的正则表达式（没有要排除的填 ""）
   - "tier_a": 字符串，A 类优先线索正则表达式（不适用填 ""）
   - "tier_b": 字符串，B 类次选线索正则表达式（不适用填 ""）
3. queries 规则：
   - 每条都是 Wikimedia Commons 的 CirrusSearch 搜索表达式，用于最大化召回；覆盖目标类别的主名称、常见同义词、别名、不同拼写，以及 Commons 上常见的其他语言写法（以英语为主，适当补充德语、法语、西班牙语、中文、日文等）；
   - 需要锁定短语时使用英文双引号（在 JSON 字符串里写成 \"），例如 "\"wind turbine\" drone"；
   - 可适当混合使用以下 CirrusSearch 语法提升精确度与召回：
     * deepcategory:"分类名"（递归搜索该分类及其子分类，分类名不要带 "Category:" 前缀，最多约 5 层）；
     * incategory:"分类名"（仅搜索该分类直接包含的文件，分类名不要带 "Category:" 前缀）；
     * intitle:关键词（限定标题）；insource:"词"（搜索文件页源码，谨慎使用以免太慢）；
     * haswbstatement:P180=Q123（Commons 结构化数据「描绘对象」；只有你确定对应 Wikidata QID 时才可使用，不确定就不要写，禁止编造 QID）；
   - 不要自行添加 filetype:、filew:、fileh: 条件，程序会自动追加位图与最小分辨率过滤；
   - 不要编号，不要重复，不要写完整句子；优先选择 Commons 文件标题、描述、分类中常见的名词短语；
   - 数组应同时包含：若干普通多语言关键词查询、若干带双引号短语查询、若干带 deepcategory 或 incategory 的查询（如果存在相关真实分类）。
4. categories 规则：
   - 必须是 Wikimedia Commons 上真实存在的分类名，使用英文并以 "Category:" 开头，例如 "Category:Wind farms"；
   - 程序会自动递归遍历这些分类的子分类（深度可配置），因此优先给出目标类别最核心的顶层分类以及最相关的细分类；
   - 只输出你有把握真实存在的分类；不确定就减少数量或留空数组，禁止编造分类名。
5. required / exclude / tier_a / tier_b 规则：
   - 都必须是单行、合法、可被 Python 的 re 模块编译的正则表达式；匹配对象是「文件标题 + 描述 + 分类」拼接后的文本，匹配时忽略大小写；
   - required：用 | 连接目标类别的多语言同义词，要足够宽以覆盖目标类别的各种描述，也不要宽到匹配所有图片（避免单独使用 image、photo、picture 等泛词）；若不需要限制可填 ""；
   - exclude：用于排除与目标明显冲突的无关内容（按目标类别取舍，常见干扰如 satellite、map、diagram、logo、icon、drawing、chart、portrait 等），绝不能把目标类别本身排除掉；没有就填 ""；
   - tier_a：最想要的高价值线索（例如目标类别的典型拍摄方式、视角或关键属性），用于优先排序；
   - tier_b：可接受的次选线索；若该类别不区分优先级，tier_a 和 tier_b 都可以填 ""；
   - JSON 字符串里的反斜杠必须正确转义（例如正则 \b 在 JSON 中写成 \\b）。
6. 所有正则要简洁明了，避免复杂或易出错的前后查找语法。
7. 不要输出注释、Markdown 说明、额外字段或第二个代码块。

格式示例（仅演示 JSON 结构和写法，内容必须针对上面的目标图片类别重新生成，不要照抄示例内容）：
```json
{
  "queries": [
    "\"solar panel\" drone",
    "\"solar farm\" aerial",
    "\"photovoltaic\" UAV",
    "\"solar park\" aerial photograph",
    "deepcategory:\"Solar power plants\" aerial",
    "incategory:\"Aerial photographs of solar panels\" drone",
    "Solarpark Luftaufnahme",
    "光伏电站 无人机"
  ],
  "categories": [
    "Category:Aerial photographs of solar panels",
    "Category:Solar power plants"
  ],
  "required": "(solar.?panel|solar.?farm|solar.?park|photovoltaic|solaranlage|solarkraftwerk|photovoltaik|光伏|太陽光発電)",
  "exclude": "(satellite|sentinel|landsat|map of|diagram|logo|icon|chart|drawing)",
  "tier_a": "\\b(drone|uav|uas|quad.?copter|dji|mavic|phantom|drohne|无人机|ドローン)\\b",
  "tier_b": "\\b(aerial|airborne|air photo|from the air|overhead|top.?down|luftbild|luftaufnahme|航拍|空撮)\\b"
}
```
"""

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_PATTERN_FIELDS = ("required", "exclude", "tier_a", "tier_b")
_KNOWN_FIELDS = ("queries", "categories", *_PATTERN_FIELDS)


def build_ai_prompt(category: str) -> str:
    """根据用户输入的图片类别生成可直接发给大模型的完整提示词。

    category 为空或全是空白时返回空字符串（面板据此禁用复制按钮）。
    """
    category = re.sub(r"\s+", " ", (category or "").strip())
    if not category:
        return ""
    return AI_PROMPT_TEMPLATE.replace(AI_CATEGORY_MARKER, category)


def _candidate_blocks(text: str) -> list[str]:
    """提取可能的 JSON 文本块：优先 ``` 代码块，最后整段文本兜底。"""
    blocks = [
        m.group(1).strip()
        for m in _FENCE_RE.finditer(text)
        if m.group(1).strip()
    ]
    stripped = text.strip()
    if stripped and stripped not in blocks:
        blocks.append(stripped)
    return blocks


def _parse_json_object(candidate: str) -> dict | None:
    """从文本中找出第一个合法的 JSON 对象，且包含约定字段之一。"""
    decoder = json.JSONDecoder()
    idx = candidate.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(candidate, idx)
        except json.JSONDecodeError:
            idx = candidate.find("{", idx + 1)
            continue
        if isinstance(obj, dict) and any(k in obj for k in _KNOWN_FIELDS):
            return obj
        idx = candidate.find("{", idx + 1)
    return None


def _normalize_queries(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ValueError('字段 "queries" 应为字符串数组')
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        if item is None:
            continue
        text = str(item).strip()
        # 去掉 AI 偶尔带上的列表符号（如 "- query" / "* query"）
        text = re.sub(r"^[-*•]\s+", "", text).strip()
        text = re.sub(r"\s+", " ", text)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _normalize_categories(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ValueError('字段 "categories" 应为字符串数组')
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        if item is None:
            continue
        text = str(item).strip().strip("\"'").strip()
        if not text:
            continue
        text = re.sub(r"\s+", " ", text)
        m = re.match(r"(?i)^category\s*:\s*(.+)$", text)
        if m:
            title = m.group(1).strip()
        else:
            title = text.lstrip(":").strip()
        if not title:
            continue
        canonical = f"Category:{title}"
        key = canonical.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(canonical)
    return result


def _normalize_pattern(obj: dict, field: str) -> str:
    value = obj.get(field, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f'字段 "{field}" 应为字符串')
    text = value.strip()
    # 去掉 AI 偶尔包裹的反引号
    if len(text) >= 2 and text.startswith("`") and text.endswith("`"):
        text = text[1:-1].strip()
    if "\n" in text or "\r" in text:
        raise ValueError(f'字段 "{field}" 必须是单行正则表达式')
    if text:
        try:
            re.compile(text, re.I)
        except re.error as exc:
            raise ValueError(f'字段 "{field}" 不是合法的 Python 正则表达式: {exc}') from exc
    return text


def parse_ai_config(text: str) -> dict:
    """解析 AI 回复，返回约定配置字典。

    返回::

        {"queries": list[str], "categories": list[str],
         "required": str, "exclude": str, "tier_a": str, "tier_b": str}

    解析失败或格式不符合约定时抛出 ``ValueError``（消息可直接展示给用户）。
    """
    if not text or not text.strip():
        raise ValueError("请先粘贴 AI 的回复内容")
    obj: dict | None = None
    for block in _candidate_blocks(text):
        obj = _parse_json_object(block)
        if obj is not None:
            break
    if obj is None:
        raise ValueError(
            "未能从回复中识别到约定的 JSON 配置。\n"
            "请确认已完整复制 AI 的回答（需包含 ```json 代码块，"
            "且包含 queries / categories / required / exclude / tier_a / tier_b 字段）。"
        )

    missing_pattern = [
        f for f in _PATTERN_FIELDS if f not in obj
    ]
    if "queries" not in obj and "categories" not in obj:
        raise ValueError(
            '约定的 JSON 中缺少 "queries" 和 "categories" 字段'
        )
    if missing_pattern:
        missing = "、".join(f'"{f}"' for f in missing_pattern)
        raise ValueError(
            f"约定的 JSON 缺少字段：{missing}。\n"
            "请重新发送提示词，让 AI 按约定格式完整输出。"
        )

    queries = _normalize_queries(obj.get("queries"))
    categories = _normalize_categories(obj.get("categories"))
    if not queries and not categories:
        raise ValueError("识别结果为空：queries 和 categories 都没有有效内容")

    result = {
        "queries": queries,
        "categories": categories,
    }
    for field in _PATTERN_FIELDS:
        result[field] = _normalize_pattern(obj, field)
    return result
