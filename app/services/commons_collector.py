"""Wikimedia Commons 通用图片采集（纯逻辑，无 Qt，可在后台线程运行）。

从原先的风机专用脚本通用化而来：
- 检索关键词、分类、必须/排除正则、A/B 线索正则全部可配置
- 支持搜索/元数据本地缓存断点续跑、按目标数量截断、SHA-256 去重
- 合规请求节奏：设置联系方式时 0.4s/请求，否则保守 7.2s/请求；
  遵守 Retry-After 与指数退避，带 maxlag=5
- 下载并发最多 2；所有写盘带磁盘空间保护与原子写入

输出目录结构::

    <out_dir>/
    ├── images/                  下载的图片
    ├── image_links.txt          候选图片直链清单
    ├── metadata.csv             元数据表
    ├── collection_summary.txt   汇总
    ├── download_success.csv     下载成功记录（断点续跑依据）
    ├── download_failures.csv    下载失败记录
    ├── duplicates_sha256.csv    内容重复记录
    └── _cache/                  搜索与元数据缓存
"""
from __future__ import annotations

import csv
import datetime as dt
import email.utils
import hashlib
import html
import http.client
import io
import json
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.services.image_providers import (
    CollectionCancelled,
    FlickrProvider,
    OpenverseProvider,
)
from app.utils.disk import (
    DiskGuard,
    atomic_write_bytes,
    atomic_write_text,
    check_disk_space,
)

API = "https://commons.wikimedia.org/w/api.php"
APP_NAME = "PatchWorkCommonsCollector/1.0"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
MIN_API_INTERVAL_CONTACT = 0.4  # 已提供联系方式：约 150 次/分钟
MIN_API_INTERVAL_ANON = 7.2  # 未提供联系方式：保守低于 10 次/分钟

# ---- 内置示例（风机航拍/无人机，来自原采集脚本） ----
PRESET_QUERIES = [
    '"wind turbine" drone', '"wind turbines" drone', '"wind farm" drone',
    '"wind turbine" aerial', '"wind turbines" aerial', '"wind farm" aerial',
    '"offshore wind farm" aerial', '"offshore wind turbine" drone',
    '"wind turbine" UAV', '"wind turbine" DJI', '"wind park" aerial',
    '"wind farm" "drone footage"', '"wind turbine" "drone footage"',
    'windfarm drone aerial', 'wind turbines aerial photography',
    'wind turbine aerial photograph', 'wind farm aerial photograph',
    'Windkraftanlage Luftaufnahme', 'Windkraftanlagen Luftbild',
    'Windpark Luftaufnahme', 'Windpark Drohne', 'Windenergieanlage Drohne',
    'Windenergieanlage Luftbild', 'Fotoflug Windpark',
    'windturbine drone', 'windpark drone', 'luchtfoto windturbine',
    'aerogenerador drone', 'parque eolico drone', 'aerogeneradores vista aerea',
    'parque eólico vista aérea', 'eolico ripresa drone',
    '風力発電 ドローン', '风力发电 无人机', '풍력발전 드론',
    'deepcategory:"Wind farms" aerial',
    'deepcategory:"Wind turbines" aerial',
    'incategory:"Aerial photographs of wind turbines"',
    'incategory:"Aerial photographs of wind turbines" drone',
]
PRESET_CATEGORIES = [
    "Category:Aerial photographs of wind turbines",
    "Category:Wind turbines",
    "Category:Wind farms",
]
PRESET_REQUIRED = (
    r"(wind.?turbine|wind.?farm|wind.?park|windmill|windkraftanlage|"
    r"windenergieanlage|windrad|aerogenerador|parque.?e[oó]lico|"
    r"風力発電|风力发电|풍력발전)"
)
PRESET_EXCLUDE = (
    r"(satellite|sentinel.?[125]|landsat|orthophoto|orthophot|map of|"
    r"diagram|logo|icon|vector graphic|airliner|airplane|helicopter|"
    r"aircraft interior)"
)
PRESET_TIER_A = (
    r"\b(drone|uav|uas|quad.?copter|dji|mavic|phantom|无人机|ドローン|드론)\b"
)
PRESET_TIER_B = (
    r"\b(aerial|airborne|air photo|air photograph|from the air|overhead view|"
    r"bird.s.eye|top.?down|flight|fotoflug|luftbild|luftaufnahme|luchtfoto|"
    r"vista a[eé]rea|vista dall.alto|ripresa aerea|a[eé]rea)\b|"
    r"航拍|空撮|항공사진"
)


@dataclass
class CollectorConfig:
    out_dir: Path
    queries: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    required_pattern: str = ""   # 标题/描述/分类必须匹配的正则（空=不限）
    exclude_pattern: str = ""    # 命中即排除的正则
    tier_a_pattern: str = ""     # A 类优先线索正则
    tier_b_pattern: str = ""     # B 类次选线索正则
    target: int = 1000
    per_query: int = 500
    max_edge: int = 2048
    workers: int = 2
    contact: str = ""
    drone_only: bool = False     # 仅保留 A 类线索条目
    refresh_search: bool = False
    download: bool = True
    subcat_depth: int = 1        # 递归遍历 Commons 子分类的层数（0=仅当前分类）
    max_categories: int = 200    # 单次运行最多遍历的分类节点数（含子分类）
    min_width: int = 0           # 最小宽度（0=不限）
    min_height: int = 0          # 最小高度（0=不限）
    providers: list[str] = field(default_factory=lambda: ["commons"])
    flickr_api_key: str = ""
    flickr_license: str = "4,5,9,10"
    openverse_source: str = ""   # 空=全部来源；例如 "flickr" 只用 Openverse 里的 Flickr 图


SUPPORTED_PROVIDERS = ("commons", "openverse", "flickr")


def _parse_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _retry_after_seconds(value) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            when = email.utils.parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=dt.timezone.utc)
            return max(0.0, (when - dt.datetime.now(dt.timezone.utc)).total_seconds())
        except Exception:  # noqa: BLE001
            return None


def _clean_html(value) -> str:
    if not value:
        return ""
    value = re.sub(r"<br\s*/?>", " ", str(value), flags=re.I)
    value = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def _safe_filename(name: str) -> str:
    name = re.sub(r'[\\/:*?"<>|]+', "_", name).strip(" .")
    name = re.sub(r"\s+", "_", name)
    return name[:150] or "commons_image"


def _load_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _save_json(path: Path, obj) -> None:
    atomic_write_text(
        path,
        json.dumps(obj, ensure_ascii=False, indent=2),
        action="写入缓存",
    )


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(
        buf, fieldnames=fieldnames, extrasaction="ignore",
        lineterminator="\n",
    )
    w.writeheader()
    w.writerows(rows)
    atomic_write_text(path, buf.getvalue(), encoding="utf-8-sig", action="写入 CSV")


def _compile_optional(pattern: str, label: str) -> re.Pattern | None:
    pattern = (pattern or "").strip()
    if not pattern:
        return None
    try:
        return re.compile(pattern, re.I)
    except re.error as exc:
        raise ValueError(f"{label}正则表达式无效: {exc}") from exc


def resolve_output_dirs(out_dir: str | Path) -> tuple[Path, Path]:
    """解析输出根目录与实际图片目录。

    - 选择 ``.../风机`` → 根目录 ``.../风机``，图片目录 ``.../风机/images``
    - 直接选择 ``.../风机/images``（目录名是 images）→ 自动把其父目录当根目录，
      图片直接存入该 images 目录，不产生 images/images
    """
    path = Path(out_dir)
    if path.name.lower() == "images":
        return path.parent, path
    return path, path / "images"


def validate_config(config: CollectorConfig) -> None:
    """校验采集配置，非法时抛出 ValueError（供 UI 启动前检查）。"""
    if config.target < 1:
        raise ValueError("目标数量必须大于 0")
    providers = list(config.providers or [])
    if not providers:
        raise ValueError("请至少选择一个图片来源（Provider）")
    unknown = [p for p in providers if p not in SUPPORTED_PROVIDERS]
    if unknown:
        raise ValueError(f"不支持的图片来源: {', '.join(unknown)}")
    if not config.queries and not config.categories:
        raise ValueError("请至少填写一个检索关键词或分类")
    if any(p != "commons" for p in providers) and not config.queries:
        raise ValueError("Openverse / Flickr 需要至少填写一个检索关键词")
    if config.subcat_depth < 0:
        raise ValueError("子分类深度不能为负数")
    if config.max_categories < 1:
        raise ValueError("最多分类数必须大于 0")
    if config.min_width < 0 or config.min_height < 0:
        raise ValueError("最小宽高不能为负数")
    _compile_optional(config.required_pattern, "必须包含")
    _compile_optional(config.exclude_pattern, "排除")
    _compile_optional(config.tier_a_pattern, "A 类线索")
    _compile_optional(config.tier_b_pattern, "B 类线索")


class CommonsCollector:
    """Wikimedia Commons 图片采集器（可指定进度/状态/取消回调）。"""

    def __init__(
        self,
        config: CollectorConfig,
        progress_callback: Callable[[int], None] | None = None,
        status_callback: Callable[[str], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        self.cfg = config
        self._progress = progress_callback or (lambda p: None)
        self._status = status_callback or (lambda s: None)
        self._log_cb = log_callback
        self._cancel = cancel_check or (lambda: False)
        self._contact = config.contact.strip()
        self._interval = (
            MIN_API_INTERVAL_CONTACT if self._contact else MIN_API_INTERVAL_ANON
        )
        self._last_api = 0.0
        self._max_pct = 0
        self._metadata_failed_batches: list[int] = []

    # ---- 基础 ----
    def _log(self, msg: str) -> None:
        self._status(msg)
        if self._log_cb is not None:
            self._log_cb(msg)

    def _report(self, pct: float) -> None:
        value = max(0, min(100, int(pct)))
        if value > self._max_pct:
            self._max_pct = value
            self._progress(value)

    def _check_cancel(self) -> None:
        if self._cancel():
            raise CollectionCancelled()

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + max(0.0, seconds)
        while True:
            self._check_cancel()
            remain = end - time.monotonic()
            if remain <= 0:
                return
            time.sleep(min(0.2, remain))

    def _user_agent(self) -> str:
        if self._contact:
            return f"{APP_NAME} ({self._contact}) Python-urllib"
        return (
            f"{APP_NAME} (contact not configured; conservative request rate) "
            "Python-urllib"
        )

    def _pace_api(self) -> None:
        elapsed = time.monotonic() - self._last_api
        if elapsed < self._interval:
            self._sleep(self._interval - elapsed)
        self._last_api = time.monotonic()

    def _request_json(self, params: dict, retries: int = 8) -> dict:
        params = dict(params)
        params.setdefault("format", "json")
        params.setdefault("formatversion", "2")
        params.setdefault("maxlag", "5")
        encoded = urllib.parse.urlencode(params)
        # GET URL 过长时（例如元数据批量查询里含大量长文件名）改用 POST，
        # 否则 Wikimedia 会返回 HTTP 414 URI Too Long。
        use_post = len(API) + 1 + len(encoded) > 4000
        url = API if use_post else f"{API}?{encoded}"
        body = encoded.encode("utf-8") if use_post else None
        last_error: Exception | None = None
        for attempt in range(retries):
            self._check_cancel()
            self._pace_api()
            headers = {
                "User-Agent": self._user_agent(),
                "Api-User-Agent": self._user_agent(),
                "Accept": "application/json",
            }
            if use_post:
                headers["Content-Type"] = "application/x-www-form-urlencoded"
            req = urllib.request.Request(
                url, data=body, method="POST" if use_post else "GET",
                headers=headers,
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                api_error = payload.get("error", {}) if isinstance(payload, dict) else {}
                error_code = api_error.get("code") or ""
                if error_code in (
                    "maxlag", "ratelimited", "readonly",
                    "internal_api_error_DBQueryError",
                ) or error_code.startswith("internal_api_error") or "too-busy" in error_code:
                    last_error = RuntimeError(
                        f"MediaWiki API {api_error.get('code')}: "
                        f"{api_error.get('info', '')}"
                    )
                    if "too-busy" in error_code:
                        wait = min(60.0, 2.0 * (2 ** attempt)) + random.uniform(0, 1)
                    else:
                        wait = min(300.0, max(5.0, 5.0 * (2 ** attempt))) + random.uniform(0, 2)
                    self._log(
                        f"API 暂时限流/繁忙（{error_code}），等待 {wait:.0f} 秒后重试"
                        f"（{attempt + 1}/{retries}）…"
                    )
                    self._sleep(wait)
                    continue
                if error_code:
                    raise RuntimeError(
                        f"MediaWiki API 错误 {error_code}: "
                        f"{api_error.get('info', '')}"
                    )
                return payload
            except urllib.error.HTTPError as e:
                last_error = e
                if e.code not in (429, 500, 502, 503, 504):
                    raise
                retry_after = _retry_after_seconds(e.headers.get("Retry-After"))
                backoff = min(300.0, 5.0 * (2 ** attempt))
                wait = max(5.0, retry_after or 0.0, backoff) + random.uniform(0, 2)
                self._log(
                    f"HTTP {e.code}，等待 {wait:.0f} 秒后重试"
                    f"（{attempt + 1}/{retries}）…"
                )
                self._sleep(wait)
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                OSError,
                TimeoutError,
                json.JSONDecodeError,
                UnicodeDecodeError,
            ) as e:
                last_error = e
                wait = min(120.0, 3.0 * (2 ** attempt)) + random.uniform(0, 1)
                self._log(f"网络/解析异常：{e}；等待 {wait:.0f} 秒后重试…")
                self._sleep(wait)
        raise RuntimeError(f"API 请求在 {retries} 次重试后仍失败：{last_error}")

    # ---- 搜索发现 ----
    def _build_search_query(self, query: str) -> str:
        """自动追加 CirrusSearch 位图/分辨率过滤（查询里已自带则不重复追加）。"""
        query = query.strip()
        extra: list[str] = []
        if not re.search(r"(?i)\bfiletype\s*:", query):
            extra.append("filetype:bitmap")
        if self.cfg.min_width > 0 and not re.search(r"(?i)\bfilew\s*:", query):
            # Commons CirrusSearch 的 filew/fileh 用比较运算符（不支持 >=）
            extra.append(f"filew:>{max(0, int(self.cfg.min_width) - 1)}")
        if self.cfg.min_height > 0 and not re.search(r"(?i)\bfileh\s*:", query):
            extra.append(f"fileh:>{max(0, int(self.cfg.min_height) - 1)}")
        if extra:
            return " ".join([query, *extra]).strip()
        return query

    def _category_members(
        self, category: str, cap: int = 5000,
    ) -> tuple[list[str], list[str]]:
        """读取一个分类下的文件页与子分类名。"""
        files: list[str] = []
        subcats: list[str] = []
        cont: dict = {}
        while len(files) < cap:
            self._check_cancel()
            params = {
                "action": "query", "list": "categorymembers",
                "cmtitle": category, "cmtype": "file|subcat",
                "cmlimit": "max",
                **cont,
            }
            data = self._request_json(params)
            members = data.get("query", {}).get("categorymembers", [])
            for m in members:
                title = m.get("title", "")
                if not title:
                    continue
                if title.startswith("Category:"):
                    subcats.append(title)
                else:
                    files.append(title)
            cont = data.get("continue", {})
            if not cont or not members:
                break
        return files[:cap], subcats

    def _validate_categories(self, categories: list[str]) -> list[str]:
        """用一个 API 请求校验分类是否存在，跳过不存在/无效的分类。"""
        if not categories:
            return []
        params = {
            "action": "query", "titles": "|".join(categories),
            "prop": "categoryinfo", "redirects": "1",
        }
        valid: list[str] = []
        try:
            data = self._request_json(params)
        except CollectionCancelled:
            raise
        except Exception as e:  # noqa: BLE001
            self._log(f"  分类校验失败，将直接尝试: {e}")
            return list(categories)

        existing: list[str] = []
        for page in data.get("query", {}).get("pages", []):
            if page.get("missing") or page.get("invalid"):
                continue
            title = page.get("title", "")
            if title.startswith("Category:"):
                existing.append(title)
        by_lower = {t.lower(): t for t in existing}
        for redirect in data.get("query", {}).get("redirects", []):
            frm = redirect.get("from")
            to = redirect.get("to")
            if frm and to and to.lower() in by_lower:
                by_lower[frm.lower()] = by_lower[to.lower()]

        invalid: list[str] = []
        for cat in categories:
            canonical = by_lower.get(cat.lower())
            if canonical is not None:
                if canonical not in valid:
                    valid.append(canonical)
            else:
                invalid.append(cat)
        if invalid:
            self._log(
                "  以下分类在 Commons 上不存在或无效，已跳过: "
                + "；".join(invalid)
            )
        if valid:
            self._log(f"  已确认 {len(valid)} 个有效分类")
        return valid

    def _search_titles(
        self, query: str, cap: int = 500, log_hits: bool = True,
    ) -> list[str]:
        effective = self._build_search_query(query)
        out: list[str] = []
        cont: dict = {}
        first = True
        while len(out) < cap:
            self._check_cancel()
            params = {
                "action": "query", "list": "search", "srsearch": effective,
                "srnamespace": "6", "srlimit": "max", "srwhat": "text",
                "srinfo": "totalhits", "srprop": "", **cont,
            }
            data = self._request_json(params)
            results = data.get("query", {}).get("search", [])
            if first and log_hits:
                hits = (data.get("query", {}).get("searchinfo") or {}).get("totalhits")
                if hits is not None:
                    self._log(f"    查询表达式: {effective}")
                    self._log(f"    命中约 {hits} 条结果")
                first = False
            out.extend(x.get("title", "") for x in results if x.get("title"))
            cont = data.get("continue", {})
            if not cont or not results:
                break
        return out[:cap]

    def _search_cache_dir(self, out_dir: Path) -> Path:
        key_src = json.dumps(
            {
                "v": 2,
                "queries": self.cfg.queries,
                "categories": self.cfg.categories,
                "subcat_depth": self.cfg.subcat_depth,
                "max_categories": self.cfg.max_categories,
                "min_width": self.cfg.min_width,
                "min_height": self.cfg.min_height,
            },
            ensure_ascii=False, sort_keys=True,
        )
        digest = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:12]
        return out_dir / "_cache" / f"search_{digest}"

    def _discover_titles(
        self, out_dir: Path, target: int, per_query: int,
    ) -> tuple[list[str], dict[str, set[str]]]:
        cfg = self.cfg
        cache_dir = self._search_cache_dir(out_dir)
        candidate_file = cache_dir / "candidate_pages.json"
        progress_file = cache_dir / "search_progress.json"
        cached = _load_json(candidate_file, {}) if candidate_file.exists() else {}
        titles = {t: True for t in cached.get("titles", [])}
        provenance = {
            k: set(v) for k, v in cached.get("provenance", {}).items()
        }
        progress = _load_json(progress_file, {}) if progress_file.exists() else {}

        if cfg.refresh_search:
            progress = {"completed_queries": [], "categories_done": False}
            titles, provenance = {}, {}

        def _save_candidates() -> None:
            check_disk_space(cache_dir, action="写入搜索缓存")
            _save_json(candidate_file, {
                "titles": list(titles),
                "provenance": {k: sorted(v) for k, v in provenance.items()},
            })

        completed = set(progress.get("completed_queries", []))
        all_queries = list(cfg.queries)
        if (
            progress.get("categories_done")
            and all(q in completed for q in all_queries)
        ):
            self._log(
                f"[缓存] 搜索阶段已完成，复用 {len(titles)} 个候选文件页面；"
                "如需重新搜索请勾选「忽略搜索缓存」。"
            )
            return list(titles), provenance

        self._log("[1/3] 收集 Commons 分类文件……")
        if not progress.get("categories_done"):
            valid_categories = self._validate_categories(list(cfg.categories))
            queue: deque[tuple[str, int]] = deque(
                (cat, max(0, int(cfg.subcat_depth)))
                for cat in valid_categories
            )
            visited: set[str] = set()
            files_found = 0
            if valid_categories and cfg.subcat_depth > 0:
                self._log(
                    f"  将递归遍历子分类（深度 {cfg.subcat_depth}，"
                    f"最多 {cfg.max_categories} 个分类）"
                )
            while queue:
                self._check_cancel()
                if len(visited) >= cfg.max_categories:
                    self._log(
                        f"  [达到上限] 已遍历 {len(visited)} 个分类，"
                        "停止展开更多子分类（可调大「最多分类数」）"
                    )
                    break
                cat, depth_left = queue.popleft()
                if cat in visited:
                    continue
                visited.add(cat)
                try:
                    files, subcats = self._category_members(cat)
                except CollectionCancelled:
                    raise
                except Exception as e:  # noqa: BLE001
                    self._log(f"  分类读取失败 {cat}: {e}")
                    continue
                for t in files:
                    titles[t] = True
                    provenance.setdefault(t, set()).add("category:" + cat)
                files_found += len(files)
                if depth_left > 0:
                    for sub in subcats:
                        if sub not in visited:
                            queue.append((sub, depth_left - 1))
                if len(visited) % 5 == 0 or not queue:
                    self._log(
                        f"  分类遍历 {len(visited)} 个（待处理 {len(queue)}）："
                        f"{cat} -> {len(files)} 个文件；累计文件页 {files_found}"
                    )
                _save_candidates()
                self._report(min(10, len(visited) * 0.5))
            if not valid_categories and cfg.categories:
                self._log("  没有可用的有效分类，跳过分类收集")
            progress["categories_done"] = True
            _save_json(progress_file, progress)
        else:
            self._log("  [缓存] 分类文件已收集")

        self._log("[2/3] 按关键词检索图片……")
        total_q = max(1, len(all_queries))
        for i, q in enumerate(all_queries, 1):
            if q in completed:
                continue
            self._check_cancel()
            try:
                found = self._search_titles(q, cap=per_query)
                new_count = 0
                for t in found:
                    if t not in titles:
                        titles[t] = True
                        new_count += 1
                    provenance.setdefault(t, set()).add("search:" + q)
                completed.add(q)
                self._log(
                    f"  [{i:02d}/{len(all_queries)}] {q}: {len(found)} 条，"
                    f"新增 {new_count}；累计 {len(titles)}"
                )
            except CollectionCancelled:
                raise
            except Exception as e:  # noqa: BLE001
                self._log(f"  搜索失败 [{q}]: {e}")
                self._log("  该关键词保留为待重试；下次使用相同输出目录会继续补搜。")
            progress["completed_queries"] = sorted(completed)
            _save_json(progress_file, progress)
            _save_candidates()
            self._report(10 + i / total_q * 15)
        if all(q in completed for q in all_queries):
            progress["all_searches_completed"] = True
            _save_json(progress_file, progress)
        return list(titles), provenance

    # ---- 元数据 ----
    def _fetch_one_metadata_batch(
        self, batch: list[str], max_edge: int,
    ) -> list[dict]:
        params = {
            "action": "query", "prop": "imageinfo|categories",
            "titles": "|".join(batch),
            "iiprop": "url|size|mime|extmetadata|sha1|timestamp|user",
            "iiextmetadatafilter": (
                "Artist|Credit|LicenseShortName|LicenseUrl|"
                "ImageDescription|DateTimeOriginal"
            ),
            "cllimit": "max",
        }
        if max_edge > 0:
            params["iiurlwidth"] = str(max_edge)
        data = self._request_json(params)
        result: list[dict] = []
        for page in data.get("query", {}).get("pages", []):
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = (ii.get("mime") or "").lower()
            original_url = ii.get("url") or ""
            thumb_url = ii.get("thumburl") or ""
            if max_edge > 0:
                url = thumb_url or original_url
            else:
                url = original_url or thumb_url
            if (
                not url
                or not mime.startswith("image/")
                or mime in ("image/svg+xml", "image/gif")
            ):
                continue
            ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
            if ext and ext not in IMAGE_EXTS:
                continue
            fallbacks: list[str] = []
            for fu in (original_url, thumb_url):
                if fu and fu != url and fu not in fallbacks:
                    fallbacks.append(fu)
            meta = ii.get("extmetadata") or {}
            cats = [c.get("title", "") for c in page.get("categories", [])]
            desc = _clean_html((meta.get("ImageDescription") or {}).get("value", ""))
            artist = _clean_html((meta.get("Artist") or {}).get("value", ""))
            credit = _clean_html((meta.get("Credit") or {}).get("value", ""))
            lic = _clean_html((meta.get("LicenseShortName") or {}).get("value", ""))
            lic_url = _clean_html((meta.get("LicenseUrl") or {}).get("value", ""))
            file_title = page.get("title", "")
            file_name = file_title.split(":", 1)[-1]
            result.append({
                "title": file_name,
                "direct_url": url,
                "fallback_urls": fallbacks,
                "file_page": (
                    "https://commons.wikimedia.org/wiki/"
                    + urllib.parse.quote(
                        file_title.replace(" ", "_"),
                        safe=":_()'!,.-",
                    )
                ),
                "width": ii.get("width", ""),
                "height": ii.get("height", ""),
                "size_bytes": ii.get("size", ""),
                "mime": mime,
                "sha1": ii.get("sha1", ""),
                "timestamp": ii.get("timestamp", ""),
                "uploader": ii.get("user", ""),
                "description": desc,
                "categories": "; ".join(cats),
                "author": artist,
                "credit": credit,
                "license": lic or "页面未识别到许可字段，请人工核对",
                "license_url": lic_url,
                "source": "wikimedia_commons",
            })
        return result

    def _compile_filters(self):
        return (
            _compile_optional(self.cfg.required_pattern, "必须包含"),
            _compile_optional(self.cfg.exclude_pattern, "排除"),
            _compile_optional(self.cfg.tier_a_pattern, "A 类线索"),
            _compile_optional(self.cfg.tier_b_pattern, "B 类线索"),
        )

    def _filter_rows(
        self,
        rows: list[dict],
        compiled: tuple,
        provenance: dict[str, set[str]],
    ) -> list[dict]:
        req_re, exc_re, a_re, b_re = compiled
        use_tier = a_re is not None or b_re is not None
        matched: list[dict] = []
        for raw in rows:
            if self.cfg.min_width > 0 or self.cfg.min_height > 0:
                try:
                    rw = int(raw.get("width") or 0)
                    rh = int(raw.get("height") or 0)
                except (TypeError, ValueError):
                    rw = rh = 0
                if rw < self.cfg.min_width or rh < self.cfg.min_height:
                    continue
            text_blob = " ".join([
                str(raw.get("title", "")),
                str(raw.get("description", "")),
                str(raw.get("categories", "")),
            ])
            if req_re is not None and not req_re.search(text_blob):
                continue
            if exc_re is not None and exc_re.search(text_blob):
                continue
            tier_a = bool(a_re and a_re.search(text_blob))
            tier_b = bool(b_re and b_re.search(text_blob))
            if use_tier and not (tier_a or tier_b):
                continue
            row = dict(raw)
            if tier_a:
                row["tier"] = 1
                row["view_class"] = "A-命中优先线索"
            elif tier_b:
                row["tier"] = 2
                row["view_class"] = "B-命中次选线索"
            else:
                row["tier"] = 2
                row["view_class"] = "B-未分级"
            found = "; ".join(
                sorted(provenance.get("File:" + row["title"], set()))
            )
            if found:
                row["found_by"] = found
            elif not row.get("found_by"):
                row["found_by"] = ""
            row.setdefault("source", "wikimedia_commons")
            matched.append(row)
        return matched

    def _fetch_file_metadata(
        self,
        titles: list[str],
        provenance: dict[str, set[str]],
        max_edge: int,
        out_dir: Path,
        compiled: tuple,
    ) -> list[dict]:
        self._log(
            f"[3/3] 获取图片直链、尺寸与许可字段（候选页面 {len(titles)} 个）……"
        )
        cache_dir = out_dir / "_cache" / f"metadata_raw_v2_edge_{max_edge}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        all_rows: list[dict] = []
        total_batches = max(1, (len(titles) + 49) // 50)
        failed_batches: list[int] = []
        for batch_index, start in enumerate(range(0, len(titles), 50), 1):
            self._check_cancel()
            batch = titles[start:start + 50]
            batch_key = hashlib.sha1("\n".join(batch).encode("utf-8")).hexdigest()[:16]
            cache_file = cache_dir / f"batch_{batch_key}.json"
            if cache_file.exists():
                raw_rows = _load_json(cache_file, [])
                self._log(
                    f"  [缓存] 批次 {batch_index}/{total_batches}："
                    f"{len(raw_rows)} 条图片记录"
                )
            else:
                try:
                    raw_rows = self._fetch_one_metadata_batch(batch, max_edge)
                except CollectionCancelled:
                    raise
                except Exception as e:  # noqa: BLE001
                    failed_batches.append(batch_index)
                    self._log(
                        f"  批次 {batch_index}/{total_batches} 失败：{e}"
                    )
                    self._log(
                        "  跳过该批次，继续处理后续批次；重跑相同配置会自动补拿失败批次。"
                    )
                    self._report(25 + batch_index / total_batches * 20)
                    continue
                try:
                    _save_json(cache_file, raw_rows)
                except Exception as e:  # noqa: BLE001
                    self._log(f"  批次 {batch_index} 缓存写入失败：{e}")
                self._log(
                    f"  批次 {batch_index}/{total_batches}："
                    f"{len(raw_rows)} 条图片记录"
                )
            matched = self._filter_rows(raw_rows, compiled, provenance)
            all_rows.extend(matched)
            self._report(25 + batch_index / total_batches * 20)
        self._metadata_failed_batches = failed_batches
        if failed_batches:
            self._log(
                f"⚠ 元数据阶段有 {len(failed_batches)}/{total_batches} 个批次失败"
                f"（批次 {failed_batches[:10]}{'…' if len(failed_batches) > 10 else ''}），"
                "本次候选不完整；重新运行相同配置会自动补拿失败批次。"
            )
        return all_rows

    # ---- 输出 ----
    def _write_outputs(
        self, items: list[dict], out_dir: Path, pages_seen: int,
    ) -> tuple[Path, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Wikimedia Commons 图片采集结果",
            "# 每行：直链<TAB>线索等级<TAB>标题<TAB>文件页<TAB>许可",
            "# A=命中优先线索正则；B=命中次选线索正则或未分级。",
        ]
        for x in items:
            lines.append("\t".join([
                x["direct_url"], x["view_class"], x["title"],
                x["file_page"], x["license"],
            ]))
        atomic_write_text(
            out / "image_links.txt",
            "\n".join(lines) + "\n",
            action="写入直链清单",
        )
        fields = [
            "title", "source", "view_class", "direct_url", "file_page", "width",
            "height", "size_bytes", "mime", "sha1", "timestamp", "uploader",
            "author", "credit", "license", "license_url",
            "description", "categories", "found_by",
        ]
        _write_csv(out / "metadata.csv", fields, items)
        a = sum(1 for x in items if x["tier"] == 1)
        b = len(items) - a
        atomic_write_text(
            out / "collection_summary.txt",
            f"候选页面检索数：{pages_seen}\n"
            f"可下载图片候选：{len(items)}\n"
            f"A类（命中优先线索）：{a}\n"
            f"B类（命中次选线索/未分级）：{b}\n\n"
            "注意：A/B 只是基于元数据的线索分级，不代表逐张人工视觉核验。"
            "正式训练前应人工剔除无关图像和重复场景。\n"
            "Commons 每张图片许可不同，请查看 metadata.csv 的 license、"
            "license_url、author 和 file_page。\n",
            action="写入采集摘要",
        )
        return out / "image_links.txt", out / "metadata.csv"

    # ---- 下载 ----
    def _media_get(self, url: str, retries: int = 5) -> tuple[bytes, str]:
        for attempt in range(retries):
            self._check_cancel()
            req = urllib.request.Request(url, headers={
                "User-Agent": self._user_agent(),
                "Accept": "image/*,*/*;q=0.8",
            })
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    ctype = (resp.headers.get("Content-Type") or "").split(";")[0].lower()
                    if not ctype.startswith("image/"):
                        raise ValueError("response is not an image: " + ctype)
                    data = resp.read()
                if len(data) < 3000:
                    raise ValueError(f"too small: {len(data)} bytes")
                return data, ctype
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                    raise
                wait = max(
                    5.0,
                    _retry_after_seconds(e.headers.get("Retry-After")) or 0.0,
                    min(180.0, 5.0 * (2 ** attempt)),
                )
                self._log(f"    图片服务器 HTTP {e.code}，等待 {wait:.0f} 秒后重试…")
                self._sleep(wait + random.uniform(0, 1.5))
        raise RuntimeError("media download failed")

    def _index_existing_images(self, img_dir: Path) -> dict[str, str]:
        """为已有图片建立 内容 SHA-256 -> 路径 索引，避免重复下载。

        也用于兼容历史手工/旧脚本放进 images/ 的图片（它们没有 download_success.csv）。
        """
        mapping: dict[str, str] = {}
        try:
            files = sorted(
                p for p in img_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
        except OSError:
            return mapping
        if not files:
            return mapping
        self._log(f"  正在索引已有图片内容（{len(files)} 张），用于跳过重复下载……")
        for idx, path in enumerate(files, 1):
            self._check_cancel()
            try:
                digest = hashlib.sha256()
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(chunk)
                mapping.setdefault(digest.hexdigest(), str(path))
            except OSError:
                continue
            if idx % 100 == 0:
                self._log(f"    已索引 {idx}/{len(files)} 张")
        self._log(f"  已有图片索引完成：{len(mapping)} 个不同内容")
        return mapping

    def _download_one(
        self,
        row: dict,
        img_dir: Path,
        existing_sha: dict[str, str],
        sha_lock: threading.Lock,
    ) -> tuple[str, str, int, bool]:
        """下载单张图片，返回 ``(路径, sha256, 字节数, 是否命中已有图片而跳过写入)``。"""
        urls = [row["direct_url"]]
        for fu in row.get("fallback_urls") or []:
            if fu and fu not in urls:
                urls.append(fu)
        data: bytes | None = None
        ctype = ""
        url_used = row["direct_url"]
        last_error: Exception | None = None
        for url in urls:
            try:
                data, ctype = self._media_get(url)
                url_used = url
                break
            except CollectionCancelled:
                raise
            except Exception as e:  # noqa: BLE001
                last_error = e
                continue
        if data is None:
            raise last_error or RuntimeError("media download failed")
        sha = hashlib.sha256(data).hexdigest()

        with sha_lock:
            existing_path = existing_sha.get(sha)
        if existing_path is not None:
            return existing_path, sha, len(data), True

        ext = Path(urllib.parse.urlparse(url_used).path).suffix.lower()
        if ext not in IMAGE_EXTS:
            ext = ".jpg" if "jpeg" in ctype else ".png" if "png" in ctype else ".img"
        path = img_dir / f"{_safe_filename(row['title'])}_{sha[:8]}{ext}"
        if not path.exists():
            atomic_write_bytes(path, data, action="下载图片")
        with sha_lock:
            existing_sha.setdefault(sha, str(path))
        return str(path), sha, len(data), False

    def _download_images(
        self,
        items: list[dict],
        out_dir: Path,
        workers: int,
        img_dir: Path | None = None,
    ) -> tuple[int, int, int, bool, int]:
        out = Path(out_dir)
        if img_dir is None:
            img_dir = out / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        success_file = out / "download_success.csv"
        failed_file = out / "download_failures.csv"
        success_fields = ["title", "path", "sha256", "bytes", "url"]
        old_success: list[dict] = []
        if success_file.exists():
            try:
                with success_file.open("r", encoding="utf-8-sig", newline="") as f:
                    old_success = list(csv.DictReader(f))
            except Exception:  # noqa: BLE001
                old_success = []
        success_by_url = {
            x.get("url"): x for x in old_success
            if x.get("url") and x.get("path") and Path(x["path"]).exists()
        }
        pending = [x for x in items if x["direct_url"] not in success_by_url]
        successes = list(success_by_url.values())
        failures: list[dict] = []
        cancelled = False

        existing_sha = self._index_existing_images(img_dir)
        sha_lock = threading.Lock()

        self._log(
            f"开始下载：待下载 {len(pending)} 张；已有成功记录 {len(successes)} 张；"
            f"已有图片 {len(existing_sha)} 个不同内容；"
            f"并发数 {max(1, min(workers, 2))}。"
        )
        guard = DiskGuard(img_dir, action="采集图片写入")
        # 下载阶段占 50% → 100%
        downloaded_count = 0
        total_pending = max(1, len(pending))
        skipped_existing = 0
        new_written = 0
        try:
            pool = ThreadPoolExecutor(max_workers=max(1, min(workers, 2)))
            futures = {
                pool.submit(
                    self._download_one, row, img_dir, existing_sha, sha_lock,
                ): row
                for row in pending
            }
            try:
                for idx, fut in enumerate(as_completed(futures), 1):
                    guard.check()
                    row = futures[fut]
                    try:
                        path, sha, size, skipped = fut.result()
                        if skipped:
                            skipped_existing += 1
                        else:
                            new_written += 1
                        successes.append({
                            "title": row["title"], "path": path,
                            "sha256": sha, "bytes": size,
                            "url": row["direct_url"],
                        })
                    except CollectionCancelled:
                        cancelled = True
                    except Exception as e:  # noqa: BLE001
                        failures.append({
                            "title": row["title"],
                            "url": row["direct_url"],
                            "error": str(e),
                        })
                    downloaded_count += 1
                    self._report(50 + downloaded_count / total_pending * 48)
                    if idx % 25 == 0 or idx == len(futures):
                        self._log(
                            f"  下载进度 {idx}/{len(futures)}；"
                            f"本次新增 {new_written}；"
                            f"已有内容跳过 {skipped_existing}；"
                            f"失败 {len(failures)}"
                        )
                        _write_csv(success_file, success_fields, successes)
                    if self._cancel():
                        cancelled = True
                        for f in futures:
                            f.cancel()
                        break
            finally:
                # 未开始的任务直接取消，只等待正在运行的下载结束
                pool.shutdown(wait=True, cancel_futures=True)
        finally:
            try:
                _write_csv(success_file, success_fields, successes)
                _write_csv(
                    failed_file, ["title", "url", "error"], failures,
                )
            except Exception:  # noqa: BLE001
                pass

        # 记录文件级 SHA-256 重复，便于后续筛选（不算下载失败）
        seen: dict = {}
        duplicates: list[dict] = []
        for item in successes:
            old = seen.get(item.get("sha256"))
            if old:
                duplicates.append({
                    "title": item.get("title"),
                    "duplicate_of": old,
                    "path": item.get("path"),
                    "sha256": item.get("sha256"),
                })
            else:
                seen[item.get("sha256")] = item.get("title")
        _write_csv(
            out / "duplicates_sha256.csv",
            ["title", "duplicate_of", "path", "sha256"],
            duplicates,
        )
        self._log(
            f"下载结束：本次新增 {new_written} 张，已有内容跳过 "
            f"{skipped_existing} 张，本次失败 {len(failures)} 张，"
            f"内容重复 {len(duplicates)} 张（成功记录累计 {len(successes)}）。"
        )
        return (
            new_written, len(failures), len(duplicates),
            cancelled, skipped_existing,
        )

    def _search_provider(
        self,
        name: str,
        out_dir: Path,
        per_query: int,
        progress_cb: Callable[[float], None],
    ) -> list[dict]:
        providers = list(self.cfg.providers or ["commons"])
        if name == "openverse":
            source = (self.cfg.openverse_source or "").strip()
            exclude = (
                []
                if source
                else (["wikimedia"] if "commons" in providers else [])
            )
            provider = OpenverseProvider(
                self.cfg.queries,
                per_query,
                out_dir,
                contact=self.cfg.contact,
                cancel_check=self._cancel,
                log=self._log,
                progress_callback=progress_cb,
                exclude_sources=exclude,
                source=source,
            )
            return provider.search()
        if name == "flickr":
            provider = FlickrProvider(
                self.cfg.queries,
                per_query,
                out_dir,
                api_key=self.cfg.flickr_api_key,
                license_ids=self.cfg.flickr_license,
                max_edge=self.cfg.max_edge,
                contact=self.cfg.contact,
                cancel_check=self._cancel,
                log=self._log,
                progress_callback=progress_cb,
            )
            return provider.search()
        return []

    # ---- 入口 ----
    def run(self) -> dict:
        cfg = self.cfg
        validate_config(cfg)
        providers = list(cfg.providers or ["commons"])
        out, img_dir = resolve_output_dirs(cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)
        compiled = self._compile_filters()

        if self._contact:
            self._log(
                "已设置联系方式：使用合规 User-Agent，API 请求间隔约 "
                f"{MIN_API_INTERVAL_CONTACT}s。"
            )
        else:
            self._log(
                "未设置联系方式：采用保守速率，API 请求间隔 "
                f"{MIN_API_INTERVAL_ANON}s（低于 10 次/分钟）。"
            )
        self._log(f"图片来源: {', '.join(providers)}")
        self._log(f"图片目录: {img_dir}")
        self._log("遇到 429/503 会遵守 Retry-After 并退避；搜索及元数据均有本地缓存。")

        rows: list[dict] = []
        titles: list[str] = []
        external_raw_count = 0
        try:
            per_query = max(1, min(int(cfg.per_query), 10000))
            if "commons" in providers:
                titles, provenance = self._discover_titles(
                    out, cfg.target, per_query,
                )
                rows.extend(self._fetch_file_metadata(
                    titles, provenance, cfg.max_edge, out, compiled,
                ))
            external_providers = [
                p for p in providers if p in ("openverse", "flickr")
            ]
            if external_providers:
                ext_start = 45 if "commons" in providers else 0
                ext_end = 50 if "commons" in providers else 45
                span = ext_end - ext_start
                n_ext = len(external_providers)
                for i, pname in enumerate(external_providers):
                    lo = ext_start + span * i / n_ext
                    hi = ext_start + span * (i + 1) / n_ext

                    def _cb(frac: float, lo=lo, hi=hi) -> None:
                        self._report(lo + max(0.0, min(1.0, frac)) * (hi - lo))

                    self._log(f"[来源] 开始 {pname} 检索……")
                    ext_rows = self._search_provider(
                        pname, out, per_query, _cb,
                    )
                    filtered = self._filter_rows(ext_rows, compiled, {})
                    self._log(
                        f"[来源] {pname}：原始 {len(ext_rows)} 条，"
                        f"过滤/分级后 {len(filtered)} 条"
                    )
                    rows.extend(filtered)
                    external_raw_count += len(ext_rows)
        except CollectionCancelled:
            self._log("已停止。已写入的缓存会保留，下次使用相同输出目录可续跑。")
            return {
                "cancelled": True, "out_dir": str(out),
                "images_dir": str(img_dir),
                "pages_seen": 0, "candidates": 0,
                "downloaded": 0, "failed": 0, "duplicates": 0,
                "existing_skipped": 0,
            }

        pages_seen = len(titles) + external_raw_count
        if cfg.drone_only:
            rows = [x for x in rows if x["tier"] == 1]
        dedup: dict[str, dict] = {}
        for row in rows:
            key = row["direct_url"].split("?", 1)[0]
            if key not in dedup or row["tier"] < dedup[key]["tier"]:
                dedup[key] = row
        items = list(dedup.values())
        items.sort(key=lambda x: (
            x["tier"],
            -(int(x["width"] or 0) * int(x["height"] or 0)),
            x["title"].lower(),
        ))
        if len(items) > cfg.target:
            items = items[:cfg.target]

        txt, csv_path = self._write_outputs(items, out, pages_seen)
        self._report(50)
        self._log(
            f"元数据处理完成：{len(items)} 张可下载候选"
            f"（目标 {cfg.target}；候选页面 {len(titles)}；"
            f"其他来源原始 {external_raw_count} 条）。"
        )
        self._log(f"链接清单：{txt.resolve()}")
        self._log(f"元数据表：{csv_path.resolve()}")
        if len(items) < cfg.target:
            self._log(
                "提示：公开库中当前匹配结果不足目标数；可调整关键词或放宽过滤条件。"
            )

        downloaded = failed = duplicates = skipped_existing = 0
        cancelled = False
        if cfg.download and items:
            try:
                (
                    downloaded, failed, duplicates,
                    cancelled, skipped_existing,
                ) = self._download_images(items, out, cfg.workers, img_dir)
            except CollectionCancelled:
                cancelled = True
                self._log("已停止下载。已下载图片与成功记录已保留，可续跑。")
        if cancelled:
            self._report(self._max_pct)
            return {
                "cancelled": True, "out_dir": str(out),
                "images_dir": str(img_dir),
                "pages_seen": pages_seen, "candidates": len(items),
                "downloaded": downloaded, "failed": failed,
                "duplicates": duplicates,
                "existing_skipped": skipped_existing,
            }
        self._report(100)
        self._log(
            "注意：元数据线索分级不等于人工确认；训练前请人工抽查，"
            "并遵守每张图片各自的许可。"
        )
        return {
            "cancelled": False,
            "out_dir": str(out),
            "images_dir": str(img_dir),
            "pages_seen": pages_seen,
            "candidates": len(items),
            "downloaded": downloaded,
            "failed": failed,
            "duplicates": duplicates,
            "existing_skipped": skipped_existing,
            "metadata_failed_batches": len(self._metadata_failed_batches),
            "links": str(txt),
            "metadata": str(csv_path),
        }


def collect(
    config: CollectorConfig,
    progress_callback: Callable[[int], None] | None = None,
    status_callback: Callable[[str], None] | None = None,
    log_callback: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict:
    """便捷入口：运行一次采集并返回结果摘要。"""
    return CommonsCollector(
        config,
        progress_callback=progress_callback,
        status_callback=status_callback,
        log_callback=log_callback,
        cancel_check=cancel_check,
    ).run()
