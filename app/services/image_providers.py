"""额外的图片元数据来源（Provider）：Openverse 与 Flickr。

两者都输出与 Wikimedia Commons 相同的「原始元数据行」结构，供
``CommonsCollector`` 统一做正则过滤、去重、写入 metadata.csv 与下载：
::

    title         文件名/标题
    direct_url    图片直链（下载主地址）
    fallback_urls 备用直链列表
    file_page     图片详情页
    width/height  像素宽高
    size_bytes    文件字节数（未知可为 ""）
    mime          MIME 类型
    sha1          源站 SHA1（可为 ""）
    timestamp     上传/拍摄时间（可为 ""）
    uploader      上传者
    description   描述（参与必须/排除/线索正则匹配）
    categories    标签/分类文本（参与正则匹配）
    author/credit/license/license_url
    source        来源标识（"openverse" / "flickr"）
    found_by      命中的检索关键词

纯逻辑无 Qt，可在后台线程调用；所有请求带重试、限速与取消检查。
"""
from __future__ import annotations

import email.utils
import hashlib
import html
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from app.utils.disk import atomic_write_text, check_disk_space

APP_NAME = "PatchWorkCommonsCollector/1.0"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
OPENVERSE_TOKEN_URL = "https://api.openverse.org/v1/auth_tokens/token/"
FLICKR_API = "https://api.flickr.com/services/rest/"
OPENVERSE_PACE_ANON = 3.2   # 匿名约 20 次/分钟
OPENVERSE_PACE_AUTH = 0.6
FLICKR_PACE = 0.5

FLICKR_LICENSE_NAMES = {
    0: "All Rights Reserved",
    1: "CC BY-NC-SA 2.0",
    2: "CC BY-NC 2.0",
    3: "CC BY-NC-ND 2.0",
    4: "CC BY 2.0",
    5: "CC BY-SA 2.0",
    6: "CC BY-ND 2.0",
    7: "No known copyright restrictions",
    8: "United States Government Work",
    9: "CC0 1.0",
    10: "Public Domain Mark 1.0",
}
FLICKR_LICENSE_URLS = {
    1: "https://creativecommons.org/licenses/by-nc-sa/2.0/",
    2: "https://creativecommons.org/licenses/by-nc/2.0/",
    3: "https://creativecommons.org/licenses/by-nc-nd/2.0/",
    4: "https://creativecommons.org/licenses/by/2.0/",
    5: "https://creativecommons.org/licenses/by-sa/2.0/",
    6: "https://creativecommons.org/licenses/by-nd/2.0/",
    9: "https://creativecommons.org/publicdomain/zero/1.0/",
    10: "https://creativecommons.org/publicdomain/mark/1.0/",
}

_OPENVERSE_LICENSE_NAMES = {
    "by": "CC BY",
    "by-sa": "CC BY-SA",
    "by-nc": "CC BY-NC",
    "by-nd": "CC BY-ND",
    "by-nc-sa": "CC BY-NC-SA",
    "by-nc-nd": "CC BY-NC-ND",
    "cc0": "CC0",
    "pdm": "Public Domain Mark",
}


class CollectionCancelled(Exception):
    """用户取消采集/检索。"""


def _parse_retry_after(value) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            when = email.utils.parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=time.timezone)
            return max(0.0, (when.timestamp() - time.time()))
        except Exception:  # noqa: BLE001
            return None


def _clean(value) -> str:
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(value))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _mime_from_filetype(filetype: str, url: str = "") -> str:
    ft = (filetype or "").lower().lstrip(".")
    if not ft:
        ft = Path(urllib.parse.urlparse(url).path).suffix.lower().lstrip(".")
    return {
        "jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
        "webp": "image/webp", "gif": "image/gif", "tif": "image/tiff",
        "tiff": "image/tiff", "bmp": "image/bmp",
    }.get(ft, "image/" + (ft or "jpeg"))


class _HttpClient:
    """带限速/重试/取消的简单 JSON HTTP 客户端。"""

    def __init__(
        self,
        contact: str = "",
        interval: float = 1.0,
        cancel_check: Callable[[], bool] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self._contact = contact.strip()
        self._interval = max(0.0, float(interval))
        self._cancel = cancel_check or (lambda: False)
        self._log = log or (lambda s: None)
        self._last = 0.0

    def _user_agent(self) -> str:
        if self._contact:
            return f"{APP_NAME} ({self._contact}) Python-urllib"
        return (
            f"{APP_NAME} (contact not configured; conservative request rate) "
            "Python-urllib"
        )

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

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last
        if elapsed < self._interval:
            self._sleep(self._interval - elapsed)
        self._last = time.monotonic()

    def request_json(
        self,
        url: str,
        params: dict | None = None,
        *,
        method: str = "GET",
        form: dict | None = None,
        headers: dict | None = None,
        retries: int = 6,
    ) -> dict:
        if params:
            url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        data_bytes = urllib.parse.urlencode(form).encode("utf-8") if form else None
        req_headers = {
            "User-Agent": self._user_agent(),
            "Accept": "application/json",
        }
        if headers:
            req_headers.update(headers)
        last_error: Exception | None = None
        for attempt in range(retries):
            self._check_cancel()
            self._pace()
            req = urllib.request.Request(
                url, data=data_bytes, method=method, headers=req_headers,
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                last_error = e
                if e.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                    raise
                retry_after = _parse_retry_after(e.headers.get("Retry-After"))
                wait = max(
                    3.0,
                    retry_after or 0.0,
                    min(180.0, 3.0 * (2 ** attempt)),
                ) + random.uniform(0, 1)
                self._log(f"    HTTP {e.code}，等待 {wait:.0f} 秒后重试…")
                self._sleep(wait)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last_error = e
                wait = min(120.0, 2.0 * (2 ** attempt)) + random.uniform(0, 1)
                self._log(f"    网络/解析异常：{e}；等待 {wait:.0f} 秒后重试…")
                self._sleep(wait)
        raise RuntimeError(f"请求失败（重试 {retries} 次后）：{last_error}")


def _cache_write(path: Path, rows: list[dict], action: str) -> None:
    check_disk_space(path, action=action)
    atomic_write_text(
        path,
        json.dumps(rows, ensure_ascii=False, indent=2),
        action=action,
    )


def _cache_read(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return None


# ---------------------------------------------------------------------------
# Openverse
# ---------------------------------------------------------------------------
class OpenverseProvider:
    """Openverse API（聚合多来源 CC 图片；匿名无需 Key，有速率限制）。"""

    def __init__(
        self,
        queries: list[str],
        per_query: int,
        out_dir: Path,
        contact: str = "",
        cancel_check: Callable[[], bool] | None = None,
        log: Callable[[str], None] | None = None,
        progress_callback: Callable[[float], None] | None = None,
        exclude_sources: list[str] | None = None,
        source: str = "",
    ) -> None:
        self.queries = [q.strip() for q in queries if q.strip()]
        self.per_query = max(1, int(per_query))
        self.out_dir = Path(out_dir)
        self._cancel = cancel_check or (lambda: False)
        self._log = log or (lambda s: None)
        self._progress = progress_callback or (lambda f: None)
        self._exclude_sources = [s for s in (exclude_sources or []) if s]
        self._source = (source or "").strip()
        self._token = self._fetch_token(contact)
        interval = OPENVERSE_PACE_AUTH if self._token else OPENVERSE_PACE_ANON
        self._client = _HttpClient(
            contact=contact, interval=interval,
            cancel_check=cancel_check, log=log,
        )

    def _fetch_token(self, contact: str) -> str:
        client_id = (os.environ.get("OPENVERSE_CLIENT_ID") or "").strip()
        client_secret = (os.environ.get("OPENVERSE_CLIENT_SECRET") or "").strip()
        if not client_id or not client_secret:
            return ""
        try:
            client = _HttpClient(
                contact=contact, interval=0.5,
                cancel_check=self._cancel, log=self._log,
            )
            data = client.request_json(
                OPENVERSE_TOKEN_URL,
                method="POST",
                form={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "grant_type": "client_credentials",
                },
                retries=2,
            )
            token = data.get("access_token") or ""
            if token:
                self._log("  Openverse 已使用 API 凭证（更高限额）")
            return token
        except CollectionCancelled:
            raise
        except Exception as e:  # noqa: BLE001
            self._log(f"  Openverse 凭证获取失败，退回匿名限速: {e}")
            return ""

    def _get(self, url: str, params: dict) -> dict:
        headers = {}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return self._client.request_json(url, params=params, headers=headers)

    @staticmethod
    def _row_from_item(item: dict, query: str) -> dict | None:
        url = (item.get("url") or "").strip()
        thumb = (item.get("thumbnail") or "").strip()
        if not url:
            url = thumb
        if not url:
            return None
        tags_raw = item.get("tags") or []
        tags: list[str] = []
        for t in tags_raw:
            if isinstance(t, dict):
                name = t.get("name")
            else:
                name = t
            if name:
                tags.append(str(name))
        tags_text = "; ".join(tags)
        title = _clean(item.get("title")) or str(item.get("id") or "openverse_image")
        lic_code = str(item.get("license") or "").strip().lower()
        lic_name = _OPENVERSE_LICENSE_NAMES.get(lic_code, lic_code or "未识别许可")
        lic_version = str(item.get("license_version") or "").strip()
        if lic_version and lic_name.startswith("CC"):
            lic_name = f"{lic_name} {lic_version}"
        description = title
        if tags_text:
            description = f"{description} {tags_text}".strip()
        fallbacks = [thumb] if thumb and thumb != url else []
        width = item.get("width") or 0
        height = item.get("height") or 0
        try:
            width = int(width)
            height = int(height)
        except (TypeError, ValueError):
            width = height = 0
        return {
            "title": title,
            "direct_url": url,
            "fallback_urls": fallbacks,
            "file_page": str(item.get("foreign_landing_url") or ""),
            "width": width,
            "height": height,
            "size_bytes": item.get("filesize") or "",
            "mime": _mime_from_filetype(item.get("filetype") or "", url),
            "sha1": "",
            "timestamp": "",
            "uploader": _clean(item.get("creator") or ""),
            "description": description,
            "categories": tags_text or _clean(item.get("source") or ""),
            "author": _clean(item.get("creator") or ""),
            "credit": _clean(item.get("source") or "Openverse"),
            "license": lic_name,
            "license_url": str(item.get("license_url") or ""),
            "source": "openverse",
            "found_by": "search:" + query,
        }

    def _search_query(self, query: str) -> list[dict]:
        cache_dir = self.out_dir / "_cache" / "openverse"
        key_src = json.dumps(
            {
                "q": query,
                "per_query": self.per_query,
                "exclude_sources": self._exclude_sources,
                "source": self._source,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        key = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:16]
        cache_file = cache_dir / f"query_{key}.json"
        cached = _cache_read(cache_file)
        if cached is not None:
            self._log(f"  [缓存] Openverse「{query}」：{len(cached)} 条")
            return cached

        page_size = 20
        page = 1
        rows: list[dict] = []
        while len(rows) < self.per_query:
            if self._cancel():
                raise CollectionCancelled()
            params = {"q": query, "page": page, "page_size": page_size}
            if self._source:
                params["source"] = self._source
            elif self._exclude_sources:
                params["excluded_source"] = ",".join(self._exclude_sources)
            data = self._get(OPENVERSE_API, params)
            results = data.get("results") or []
            if not results:
                break
            added = 0
            for item in results:
                if len(rows) >= self.per_query:
                    break
                row = self._row_from_item(item, query)
                if row is not None:
                    rows.append(row)
                    added += 1
            page_count = int(data.get("page_count") or 1)
            total = data.get("result_count")
            if page == 1:
                self._log(
                    f"    Openverse 命中约 {total} 条（每页 {page_size}，共 {page_count} 页）"
                )
            self._progress(min(1.0, len(rows) / max(1, self.per_query)))
            if page >= page_count or added == 0:
                break
            page += 1
        self._log(f"  Openverse「{query}」：获取 {len(rows)} 条")
        try:
            _cache_write(cache_file, rows, action="写入 Openverse 缓存")
        except Exception:  # noqa: BLE001
            pass
        return rows

    def search(self) -> list[dict]:
        if not self.queries:
            return []
        if not self._token:
            self._log(
                "  Openverse 匿名访问限速约 20 次/分钟（每页等待约 "
                f"{OPENVERSE_PACE_ANON:.1f}s）；可设置环境变量 "
                "OPENVERSE_CLIENT_ID / OPENVERSE_CLIENT_SECRET 提速。"
            )
        all_rows: list[dict] = []
        total_q = max(1, len(self.queries))
        for idx, q in enumerate(self.queries, 1):
            if self._cancel():
                raise CollectionCancelled()
            self._log(f"  Openverse [{idx}/{len(self.queries)}] 检索：{q}")
            try:
                rows = self._search_query(q)
            except CollectionCancelled:
                raise
            except Exception as e:  # noqa: BLE001
                self._log(f"  Openverse 检索失败 [{q}]: {e}")
                rows = []
            all_rows.extend(rows)
        return all_rows


# ---------------------------------------------------------------------------
# Flickr
# ---------------------------------------------------------------------------
class FlickrProvider:
    """Flickr 公共图片搜索（需要免费 API Key）。"""

    _CIRRUS_OP_RE = re.compile(
        r"\b(deepcategory|incategory|haswbstatement|filetype|filew|fileh|"
        r"insource|intitle)\s*:",
        re.I,
    )
    _SIZES = (("o", 0), ("k", 2048), ("h", 1600), ("l", 1024), ("m", 640))

    def __init__(
        self,
        queries: list[str],
        per_query: int,
        out_dir: Path,
        api_key: str,
        license_ids: str = "4,5,9,10",
        max_edge: int = 2048,
        contact: str = "",
        cancel_check: Callable[[], bool] | None = None,
        log: Callable[[str], None] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> None:
        self.queries = [q.strip() for q in queries if q.strip()]
        self.per_query = max(1, int(per_query))
        self.out_dir = Path(out_dir)
        self.api_key = api_key.strip()
        self.license_ids = license_ids.strip()
        self.max_edge = max(0, int(max_edge))
        self._cancel = cancel_check or (lambda: False)
        self._log = log or (lambda s: None)
        self._progress = progress_callback or (lambda f: None)
        self._client = _HttpClient(
            contact=contact, interval=FLICKR_PACE,
            cancel_check=cancel_check, log=log,
        )

    @staticmethod
    def _flickr_text(query: str) -> str:
        text = query.replace('"', " ")
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _usable_queries(self) -> list[str]:
        result = []
        for q in self.queries:
            if self._CIRRUS_OP_RE.search(q):
                self._log(f"  Flickr 跳过 Commons 专用语法查询：{q}")
                continue
            text = self._flickr_text(q)
            if text:
                result.append(text)
        return result

    @staticmethod
    def _size_candidates(photo: dict) -> list[dict]:
        """收集所有可用尺寸：{url, w, h, edge}，按大→小排序。"""
        o_w = _to_int(photo.get("width_o") or photo.get("o_width"))
        o_h = _to_int(photo.get("height_o") or photo.get("o_height"))
        cands: list[dict] = []
        for suffix, edge in FlickrProvider._SIZES:
            url = photo.get(f"url_{suffix}")
            if not url:
                continue
            w = _to_int(
                photo.get(f"width_{suffix}")
                or (photo.get("o_width") if suffix == "o" else 0)
            )
            h = _to_int(
                photo.get(f"height_{suffix}")
                or (photo.get("o_height") if suffix == "o" else 0)
            )
            if suffix == "o":
                if not w and o_w:
                    w = o_w
                if not h and o_h:
                    h = o_h
            elif (not w or not h) and o_w and o_h and edge:
                scale = edge / max(o_w, o_h)
                w = w or max(1, int(round(o_w * scale)))
                h = h or max(1, int(round(o_h * scale)))
            cands.append({
                "url": url, "w": w, "h": h, "edge": edge, "suffix": suffix,
            })
        return cands

    @staticmethod
    def _pick_size(photo: dict, max_edge: int) -> tuple[dict | None, list[str]]:
        cands = FlickrProvider._size_candidates(photo)
        if not cands:
            return None, []
        if max_edge <= 0:
            ordered = sorted(
                cands, key=lambda c: (c["edge"] == 0, -c["edge"]),
            )
            chosen = ordered[0]
        else:
            fits = [
                c for c in cands
                if c["edge"] and c["edge"] <= max_edge
                or (c["edge"] == 0 and c["w"] and max(c["w"], c["h"]) <= max_edge)
            ]
            if fits:
                chosen = max(fits, key=lambda c: max(c["w"], c["h"], c["edge"]))
            else:
                chosen = min(
                    cands,
                    key=lambda c: c["edge"] or max(c["w"], c["h"]) or 10**9,
                )
        fallbacks = [c["url"] for c in cands if c["url"] != chosen["url"]]
        return chosen, fallbacks

    def _row_from_photo(self, photo: dict, query: str) -> dict | None:
        pid = str(photo.get("id") or "")
        if not pid:
            return None
        chosen, fallbacks = self._pick_size(photo, self.max_edge)
        if chosen is None:
            return None
        url = chosen["url"]
        title = _clean(photo.get("title")) or f"flickr_{pid}"
        desc_raw = photo.get("description")
        if isinstance(desc_raw, dict):
            desc = _clean(desc_raw.get("_content") or "")
        else:
            desc = _clean(desc_raw or "")
        tags = photo.get("tags")
        if isinstance(tags, dict):
            tags_text = _clean(tags.get("_content") or "")
        else:
            tags_text = _clean(tags or "")
        owner = str(photo.get("owner") or "")
        owner_name = _clean(photo.get("ownername") or "")
        lic_id = _to_int(photo.get("license"))
        lic_name = FLICKR_LICENSE_NAMES.get(
            lic_id, f"Flickr license {lic_id}" if lic_id is not None else "未识别许可"
        )
        lic_url = FLICKR_LICENSE_URLS.get(lic_id, "")
        if not lic_url and owner and pid:
            lic_url = f"https://www.flickr.com/photos/{owner}/{pid}"
        page_url = (
            f"https://www.flickr.com/photos/{owner}/{pid}"
            if owner else f"https://www.flickr.com/photo.gne?id={pid}"
        )
        description = " ".join(x for x in (title, desc, tags_text) if x)
        width = chosen["w"] or _to_int(photo.get("width_o") or photo.get("o_width"))
        height = chosen["h"] or _to_int(photo.get("height_o") or photo.get("o_height"))
        timestamp = str(photo.get("datetaken") or photo.get("dateupload") or "")
        return {
            "title": title,
            "direct_url": url,
            "fallback_urls": fallbacks,
            "file_page": page_url,
            "width": width,
            "height": height,
            "size_bytes": "",
            "mime": _mime_from_filetype("", url),
            "sha1": "",
            "timestamp": timestamp,
            "uploader": owner_name or owner,
            "description": description,
            "categories": tags_text,
            "author": owner_name or owner,
            "credit": "Flickr",
            "license": lic_name,
            "license_url": lic_url,
            "source": "flickr",
            "found_by": "search:" + query,
        }

    def _search_query(self, query: str) -> list[dict]:
        cache_dir = self.out_dir / "_cache" / "flickr"
        key_src = json.dumps(
            {
                "q": query,
                "per_query": self.per_query,
                "license": self.license_ids,
                "max_edge": self.max_edge,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        key = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:16]
        cache_file = cache_dir / f"query_{key}.json"
        cached = _cache_read(cache_file)
        if cached is not None:
            self._log(f"  [缓存] Flickr「{query}」：{len(cached)} 条")
            return cached

        per_page = 250
        page = 1
        rows: list[dict] = []
        while len(rows) < self.per_query:
            if self._cancel():
                raise CollectionCancelled()
            params = {
                "method": "flickr.photos.search",
                "api_key": self.api_key,
                "text": query,
                "sort": "relevance",
                "safe_search": "1",
                "content_type": "1",
                "media": "photos",
                "per_page": str(per_page),
                "page": str(page),
                "extras": (
                    "url_o,url_k,url_h,url_l,url_m,o_dims,owner_name,"
                    "description,tags,date_taken,date_upload,license"
                ),
                "format": "json",
                "nojsoncallback": "1",
            }
            if self.license_ids:
                params["license"] = self.license_ids
            data = self._client.request_json(FLICKR_API, params=params)
            if data.get("stat") != "ok":
                raise RuntimeError(
                    f"Flickr API 错误: {data.get('message') or data.get('code')}"
                )
            photos_obj = data.get("photos") or {}
            photos = photos_obj.get("photo") or []
            if not photos:
                break
            added = 0
            for photo in photos:
                if len(rows) >= self.per_query:
                    break
                row = self._row_from_photo(photo, query)
                if row is not None:
                    rows.append(row)
                    added += 1
            pages = int(photos_obj.get("pages") or 1)
            total = photos_obj.get("total")
            if page == 1:
                self._log(
                    f"    Flickr 命中约 {total} 条（每页 {per_page}，共 {pages} 页）"
                )
            self._progress(min(1.0, len(rows) / max(1, self.per_query)))
            if page >= pages or added == 0:
                break
            page += 1
        self._log(f"  Flickr「{query}」：获取 {len(rows)} 条")
        try:
            _cache_write(cache_file, rows, action="写入 Flickr 缓存")
        except Exception:  # noqa: BLE001
            pass
        return rows

    def search(self) -> list[dict]:
        if not self.api_key:
            self._log("  未填写 Flickr API Key，跳过 Flickr 来源")
            return []
        queries = self._usable_queries()
        if not queries:
            self._log("  Flickr 没有可用的普通关键词查询，跳过")
            return []
        all_rows: list[dict] = []
        for idx, q in enumerate(queries, 1):
            if self._cancel():
                raise CollectionCancelled()
            self._log(f"  Flickr [{idx}/{len(queries)}] 检索：{q}")
            try:
                all_rows.extend(self._search_query(q))
            except CollectionCancelled:
                raise
            except Exception as e:  # noqa: BLE001
                self._log(f"  Flickr 检索失败 [{q}]: {e}")
        return all_rows


def _to_int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
