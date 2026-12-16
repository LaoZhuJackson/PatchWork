"""GeoTIFF 按多边形裁剪（纯逻辑，不 import QtWidgets）

把大幅正射影像按地块多边形裁开，替代手工「QGIS 画多边形 → 存 shp →
按掩膜图层裁剪栅格」的链路。

两个引擎
--------
1. **rasterio（首选）**：进程内调用。`rasterio.mask` 不做重投影，直接按栅格 CRS
   解释多边形坐标 —— 这点很关键：手工画的 GeoJSON 往往没有 `crs` 成员，
   GDAL 会默认当成 WGS84，投影坐标就成了「纬度 37422514 度」而报错。
2. **gdalwarp 子进程（兜底）**：机器上没装 rasterio 时，用 QGIS 自带的 gdalwarp。
   这条路径必须显式传 `-cutline_srs`，原因同上。

⚠️ 为什么不用 Pillow：`Image.crop()` 后重存 TIFF **不会更新 `ModelTiepoint`**，
   输出图的地理配准仍是原图原点，下游会当成「还在原地」—— 比直接报错更危险。
   Pillow 也没有 CRS API。故本模块不含 Pillow 裁剪路径。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from app.utils.disk import DiskGuard, DiskSpaceError, check_disk_space, atomic_write_text

try:  # 首选引擎
    import rasterio
    from rasterio.mask import mask as _rio_mask

    HAS_RASTERIO = True
except ImportError:  # pragma: no cover - 取决于运行环境
    HAS_RASTERIO = False

RASTER_EXTS = {".tif", ".tiff", ".gtif", ".vrt"}

# 建 GTiff 时统一用这些参数（有 COG 风格的分块 + 压缩，下游 rasterio/cv2 都能读）
GTIFF_CREATION_OPTIONS = {
    "driver": "GTiff",
    "tiled": True,
    "blockxsize": 256,
    "blockysize": 256,
    "compress": "deflate",
    "predictor": 2,
}


# ══════════════════════════════════════════════════════════════
# 数据结构
# ══════════════════════════════════════════════════════════════


@dataclass
class RasterInfo:
    """栅格元信息。transform 一律用 GDAL geotransform 顺序：

        (gt0, gt1, gt2, gt3, gt4, gt5) = (ulx, xres, xskew, uly, yskew, yres)
        x = gt0 + col*gt1 + row*gt2
        y = gt3 + col*gt4 + row*gt5
    """

    path: Path
    width: int
    height: int
    count: int
    dtype: str
    crs: str | None = None
    transform: tuple[float, float, float, float, float, float] = (0, 1, 0, 0, 0, -1)
    nodata: float | None = None
    bounds: tuple[float, float, float, float] | None = None
    crs_wkt: str | None = None
    is_projected: bool = False
    linear_unit_factor: float = 1.0  # 1 个地图单位 = 多少米

    @property
    def res_x(self) -> float:
        return abs(self.transform[1])

    @property
    def res_y(self) -> float:
        return abs(self.transform[5])

    @property
    def has_crs(self) -> bool:
        return bool(self.crs)

    def summary(self) -> str:
        """一行摘要，给 UI 显示。"""
        parts = [f"{self.width} × {self.height}", f"{self.count} 波段", self.dtype]
        if self.has_crs:
            parts.append(self.crs)
            if self.is_projected:
                parts.append(f"{self.res_x:.4g} m/px")
            else:
                parts.append(f"{self.res_x:.3g}°/px")
        else:
            parts.append("无地理坐标")
        return " · ".join(parts)

    def pixel_to_geo(self, pts_px: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
        """像素坐标 (col, row) → 地图坐标 (x, y)。"""
        gt = self.transform
        return [(gt[0] + c * gt[1] + r * gt[2], gt[3] + c * gt[4] + r * gt[5])
                for c, r in pts_px]


@dataclass
class ClipPolygon:
    """一个待裁剪的地块。points_px 是**原始栅格像素坐标**（不是预览坐标）。"""

    name: str
    points_px: list[tuple[float, float]]


@dataclass
class ClipResult:
    raster_path: Path | None = None
    vector_path: Path | None = None
    width: int = 0
    height: int = 0
    message: str = ""


class TifClipError(RuntimeError):
    """裁剪流程中可直接展示给用户的错误。"""


# ══════════════════════════════════════════════════════════════
# 引擎探测
# ══════════════════════════════════════════════════════════════

# QGIS 常见安装位置（gdalwarp 与 DLL 同目录，绝对路径直接可调，无需环境变量）
_QGIS_GLOBS = (
    r"C:\Program Files\QGIS*",
    r"C:\OSGeo4W*\apps\qgis*\bin",
    r"C:\OSGeo4W\bin",
    r"D:\Program Files\QGIS*",
)


def find_gdalwarp(config_path: str = "") -> Path | None:
    """按「配置路径 → 系统 PATH → QGIS 安装目录」的顺序找 gdalwarp。"""
    if config_path:
        p = Path(config_path)
        if p.is_file():
            return p

    found = shutil.which("gdalwarp")
    if found:
        return Path(found)

    import glob

    for pattern in _QGIS_GLOBS:
        for base in glob.glob(pattern):
            cand = Path(base) / "bin" / "gdalwarp.exe"
            if cand.is_file():
                return cand
    return None


def engine_info(config_path: str = "") -> dict:
    """返回当前可用的引擎信息，供 UI 显示。"""
    if HAS_RASTERIO:
        return {
            "engine": "rasterio",
            "detail": f"rasterio {rasterio.__version__} (GDAL {rasterio.__gdal_version__})",
            "gdalwarp": None,
        }
    gw = find_gdalwarp(config_path)
    return {
        "engine": "gdalwarp" if gw else "none",
        "detail": str(gw) if gw else "未找到 gdalwarp",
        "gdalwarp": gw,
    }


def _require_engine(config_path: str = "") -> str:
    info = engine_info(config_path)
    if info["engine"] == "none":
        raise TifClipError(
            "没有可用的裁剪引擎。二选一：\n"
            "  1) 安装 rasterio：pip install rasterio\n"
            "  2) 安装 QGIS / GDAL，或在面板里手动指定 gdalwarp.exe 路径"
        )
    return info["engine"]


# ══════════════════════════════════════════════════════════════
# 元信息
# ══════════════════════════════════════════════════════════════


def probe_raster(path: str | Path) -> RasterInfo:
    """读取栅格元信息。rasterio 优先，否则走 gdalinfo -json。"""
    path = Path(path)
    if not path.is_file():
        raise TifClipError(f"文件不存在：{path}")

    if HAS_RASTERIO:
        return _probe_rasterio(path)
    return _probe_gdalinfo(path, find_gdalwarp())


def _probe_rasterio(path: Path) -> RasterInfo:
    with rasterio.open(path) as src:
        crs = src.crs
        gt = src.transform
        is_proj = bool(crs and crs.is_projected)
        factor = 1.0
        if crs:
            try:
                _, factor = crs.linear_units_factor
            except Exception:
                factor = 1.0
        return RasterInfo(
            path=path,
            width=src.width,
            height=src.height,
            count=src.count,
            dtype=src.dtypes[0] if src.count else "uint8",
            crs=crs.to_string() if crs else None,
            transform=(gt.c, gt.a, gt.b, gt.f, gt.d, gt.e),
            nodata=src.nodata,
            bounds=tuple(src.bounds),
            crs_wkt=crs.to_wkt() if crs else None,
            is_projected=is_proj,
            linear_unit_factor=float(factor or 1.0),
        )


def _gdalinfo_json(path: Path, gdalwarp: Path | None) -> dict:
    """调 gdalinfo -json 并解析。找不到 gdalinfo 则报错。"""
    exe = None
    if gdalwarp is not None:
        cand = gdalwarp.with_name("gdalinfo.exe")
        if cand.is_file():
            exe = cand
    if exe is None:
        exe = shutil.which("gdalinfo")
    if exe is None:
        raise TifClipError("需要 gdalinfo 读取栅格元信息，但没找到（装 rasterio 或 QGIS）")

    proc = subprocess.run(
        [str(exe), "-json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        raise TifClipError(f"gdalinfo 执行失败：\n{(proc.stderr or proc.stdout or '').strip()}")
    return json.loads(proc.stdout)


def _probe_gdalinfo(path: Path, gdalwarp: Path | None) -> RasterInfo:
    data = _gdalinfo_json(path, gdalwarp)
    size = data.get("size") or [0, 0]
    gt = data.get("geoTransform")
    if not gt:
        gt = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]

    bands = data.get("bands") or [{}]
    dtype = str(bands[0].get("type", "Byte"))
    nodata = bands[0].get("noDataValue")

    crs_wkt = data.get("coordinateSystem", {}).get("wkt") or None
    crs_str = None
    is_proj = False
    factor = 1.0
    if crs_wkt:
        # gdalinfo -json 的 wkt 里带 ID["EPSG",xxxx]，抠出来转成 "EPSG:xxxx"
        import re

        m = re.search(r'ID\["EPSG",\s*(\d+)\]', crs_wkt)
        crs_str = f"EPSG:{m.group(1)}" if m else crs_wkt.split("\n")[0][:40]
        is_proj = "PROJCRS" in crs_wkt
        if is_proj:
            mm = re.search(r'LENGTHUNIT\["[^"]*",\s*([0-9.]+)\]', crs_wkt)
            factor = float(mm.group(1)) if mm else 1.0

    corner = data.get("cornerCoordinates") or {}
    lo, hi = corner.get("lowerLeft"), corner.get("upperRight")
    bounds = (lo[0], lo[1], hi[0], hi[1]) if lo and hi else None

    return RasterInfo(
        path=path,
        width=int(size[0]), height=int(size[1]),
        count=len(data.get("bands") or []),
        dtype=dtype,
        crs=crs_str,
        transform=tuple(float(v) for v in gt[:6]),
        nodata=nodata,
        bounds=bounds,
        crs_wkt=crs_wkt,
        is_projected=is_proj,
        linear_unit_factor=factor,
    )


# ══════════════════════════════════════════════════════════════
# 预览
# ══════════════════════════════════════════════════════════════


def read_preview(path: str | Path, max_size: int = 1600) -> tuple[np.ndarray, float]:
    """读一张降采样预览图。

    返回 ``(rgb_uint8, scale)``，``scale = 原始宽度 / 预览宽度``。
    调用方把预览上的像素坐标乘以 scale 即得原始栅格像素坐标。
    """
    path = Path(path)
    if HAS_RASTERIO:
        return _preview_rasterio(path, max_size)
    return _preview_gdal_translate(path, max_size, find_gdalwarp())


def _stretch_to_uint8(arr: np.ndarray) -> np.ndarray:
    """把任意数值范围拉伸到 0-255（浮点高程/单波段用）。"""
    a = arr.astype(np.float32)
    finite = np.isfinite(a)
    if not finite.any():
        return np.zeros(a.shape, dtype=np.uint8)
    lo, hi = np.percentile(a[finite], [2, 98])
    if hi <= lo:
        lo, hi = float(a[finite].min()), float(a[finite].max())
    if hi <= lo:
        return np.zeros(a.shape, dtype=np.uint8)
    out = (a - lo) / (hi - lo) * 255.0
    return np.clip(np.nan_to_num(out), 0, 255).astype(np.uint8)


def _to_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    """(bands, h, w) → (h, w, 3) uint8。"""
    if arr.ndim == 2:
        arr = arr[None, ...]
    n = arr.shape[0]
    if n == 1:
        g = _stretch_to_uint8(arr[0])
        return np.dstack([g, g, g])
    # 取前 3 个波段当 RGB（4 波段时第 4 个是 alpha，忽略）
    rgb = arr[:3]
    if rgb.dtype == np.uint8:
        out = np.transpose(rgb, (1, 2, 0))
    else:
        out = np.dstack([_stretch_to_uint8(rgb[i]) for i in range(3)])
    return np.ascontiguousarray(out)


def _preview_rasterio(path: Path, max_size: int) -> tuple[np.ndarray, float]:
    with rasterio.open(path) as src:
        scale = max(src.width / max_size, src.height / max_size, 1.0)
        out_w = max(1, int(round(src.width / scale)))
        out_h = max(1, int(round(src.height / scale)))
        # 抽取式读取：有 overview 时走 overview，没有则逐块重采样，内存只占预览大小
        arr = src.read(out_shape=(src.count, out_h, out_w))
        if src.nodata is not None and np.issubdtype(arr.dtype, np.floating):
            arr = np.where(arr == src.nodata, np.nan, arr)
    return _to_rgb_uint8(arr), float(scale)


def _preview_gdal_translate(path: Path, max_size: int, gdalwarp: Path | None) -> tuple[np.ndarray, float]:
    """兜底：gdal_translate 转一张临时 PNG 再读。"""
    from PIL import Image  # PatchWork 环境必有 Pillow

    exe = None
    if gdalwarp is not None:
        cand = gdalwarp.with_name("gdal_translate.exe")
        if cand.is_file():
            exe = cand
    if exe is None:
        exe = shutil.which("gdal_translate")
    if exe is None:
        raise TifClipError("没有可用的预览引擎（装 rasterio 或 QGIS）")

    info = probe_raster(path)
    scale = max(info.width / max_size, info.height / max_size, 1.0)
    out_w = max(1, int(round(info.width / scale)))
    out_h = max(1, int(round(info.height / scale)))

    with tempfile.TemporaryDirectory() as td:
        tmp_png = Path(td) / "preview.png"
        cmd = [str(exe), "-q", "-of", "PNG", "-outsize", str(out_w), str(out_h)]
        if info.dtype.lower() not in ("byte", "uint8"):
            cmd += ["-scale"]
        if info.count >= 3:
            cmd += ["-b", "1", "-b", "2", "-b", "3"]
        cmd += [str(path), str(tmp_png)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proc.returncode != 0 or not tmp_png.is_file():
            raise TifClipError(
                f"gdal_translate 生成预览失败：\n{(proc.stderr or proc.stdout or '').strip()}")
        with Image.open(tmp_png) as im:
            rgb = np.asarray(im.convert("RGB"))
    return rgb, float(scale)


# ══════════════════════════════════════════════════════════════
# 面积估算（仅用于 UI 提示）
# ══════════════════════════════════════════════════════════════


def polygon_area_m2(info: RasterInfo, pts_px: list[tuple[float, float]]) -> float | None:
    """多边形面积（平方米）。算不出来返回 None。

    投影坐标系：像素面积 × (单位米数 × 分辨率)²。
    地理坐标系：按所在纬度做局部近似（1° 纬 ≈ 110540 m，1° 经 ≈ 111320·cos(lat) m）。
    只做量级提示，不用于结算。
    """
    if len(pts_px) < 3:
        return None
    geo = info.pixel_to_geo(pts_px)
    # 鞋带公式，先算「坐标单位²」
    s = 0.0
    for i in range(len(geo)):
        x1, y1 = geo[i]
        x2, y2 = geo[(i + 1) % len(geo)]
        s += x1 * y2 - x2 * y1
    area_units = abs(s) / 2.0

    if not info.has_crs:
        return None
    if info.is_projected:
        k = info.linear_unit_factor
        return area_units * k * k
    # 地理坐标：局部尺度换算
    lat = sum(p[1] for p in geo) / len(geo)
    mx = 111320.0 * max(0.05, math.cos(math.radians(lat)))
    return area_units * mx * 110540.0


def area_text(info: RasterInfo, pts_px: list[tuple[float, float]]) -> str:
    """统一用「亩」显示，保证地块列表里各单位可比。"""
    a = polygon_area_m2(info, pts_px)
    if not a:
        return "—"
    mu = a / 666.6667
    if mu >= 10:
        return f"约 {mu:.1f} 亩"
    if mu >= 0.01:
        return f"约 {mu:.2f} 亩"
    return f"约 {a:.0f} m²"


# ══════════════════════════════════════════════════════════════
# GeoJSON 导出
# ══════════════════════════════════════════════════════════════


def _crs_member(info: RasterInfo) -> dict | None:
    """GeoJSON 的 crs 成员。写上它，同事拿去 QGIS/gdalwarp 时才不会再踩投影坑。"""
    if not info.crs:
        return None
    code = info.crs
    if not code.upper().startswith("EPSG:"):
        return None
    return {"type": "name", "properties": {"name": f"urn:ogc:def:crs:{code}"}}


def build_geojson(info: RasterInfo, polys: list[ClipPolygon], use_pixel: bool = False) -> dict:
    """构造 GeoJSON FeatureCollection。

    ``use_pixel=True``（栅格无 CRS）时坐标为像素坐标。
    """
    feats = []
    for poly in polys:
        coords = info.pixel_to_geo(poly.points_px) if not use_pixel else list(poly.points_px)
        if len(coords) < 3:
            continue
        ring = [[float(x), float(y)] for x, y in coords]
        ring.append(ring[0])  # GeoJSON 要求首尾闭合
        feats.append({
            "type": "Feature",
            "properties": {"name": poly.name},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        })
    fc: dict = {"type": "FeatureCollection", "features": feats}
    crs = _crs_member(info) if not use_pixel else None
    if crs:
        fc["crs"] = crs
    return fc


def _geom_dict(info: RasterInfo, poly: ClipPolygon) -> dict:
    """给 rasterio.mask 用的 GeoJSON-like 几何（地理坐标）。"""
    coords = info.pixel_to_geo(poly.points_px)
    ring = [[float(x), float(y)] for x, y in coords]
    if ring and ring[0] != ring[-1]:
        ring.append(ring[0])
    return {"type": "Polygon", "coordinates": [ring]}


# ══════════════════════════════════════════════════════════════
# 裁剪
# ══════════════════════════════════════════════════════════════


def clip_polygons(
    raster_path: str | Path,
    polygons: list[ClipPolygon],
    out_dir: str | Path,
    gdalwarp_path: str = "",
    progress_callback: Callable[[int], None] | None = None,
) -> dict:
    """按多边形逐个裁剪，每个输出 ``<名称>.tif`` + ``<名称>.geojson``。

    返回 ``{"total", "success", "results": [ClipResult], "failed": [(名称, 原因)]}``。
    单个地块失败不影响其它地块（错误收集进 failed）。
    """
    raster_path = Path(raster_path)
    out_dir = Path(out_dir)
    guard = DiskGuard(out_dir, action="裁剪 GeoTIFF")
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = _require_engine(gdalwarp_path)
    info = probe_raster(raster_path)
    use_pixel = not info.has_crs

    total = len(polygons)
    results: list[ClipResult] = []
    failed: list[tuple[str, str]] = []

    for i, poly in enumerate(polygons):
        guard.check()
        try:
            if len(poly.points_px) < 3:
                raise TifClipError("顶点少于 3 个，构不成多边形")

            tif_out = out_dir / f"{poly.name}.tif"
            gj_out = out_dir / f"{poly.name}.geojson"

            # 矢量文件始终导出（无 CRS 时坐标为像素坐标）
            fc = build_geojson(info, [poly], use_pixel=use_pixel)
            atomic_write_text(
                gj_out,
                json.dumps(fc, ensure_ascii=False, indent=2),
                action="写入地块 GeoJSON",
            )

            if engine == "rasterio":
                w, h = _clip_one_rasterio(raster_path, info, poly, tif_out)
            else:
                w, h = _clip_one_gdalwarp(
                    raster_path, info, poly, tif_out,
                    gj_out if not use_pixel else None,
                    find_gdalwarp(gdalwarp_path), use_pixel,
                )

            results.append(ClipResult(
                raster_path=tif_out, vector_path=gj_out, width=w, height=h,
                message=f"{w} × {h}",
            ))
        except DiskSpaceError:
            raise
        except Exception as exc:  # 单个地块失败不中断整批
            guard.check(force=True)  # 若是磁盘写满导致，直接抛出 DiskSpaceError
            failed.append((poly.name, str(exc)))

        if progress_callback:
            progress_callback(int((i + 1) / max(total, 1) * 100))

    return {
        "total": total,
        "success": len(results),
        "results": results,
        "failed": failed,
    }


def _clip_one_rasterio(raster_path: Path, info: RasterInfo,
                       poly: ClipPolygon, tif_out: Path) -> tuple[int, int]:
    import warnings

    with rasterio.open(raster_path) as src:
        with warnings.catch_warnings():
            # 带 alpha 又带 nodata 的 RGBA 正射图（DJI Terra 常见）会触发
            # NodataShadowWarning。这里就是想要 nodata 生效（多边形外填 nodata），
            # 属于预期行为，压掉避免刷日志。
            warnings.filterwarnings("ignore", category=UserWarning, module="rasterio")
            out_arr, out_transform = _rio_mask(
                src, [_geom_dict(info, poly)], crop=True, filled=True, all_touched=True)
        profile = src.profile.copy()
        profile.update(
            height=out_arr.shape[1],
            width=out_arr.shape[2],
            transform=out_transform,
        )
        # 磁盘保护：按源文件压缩率估算输出 GeoTIFF 大小
        try:
            src_size = raster_path.stat().st_size
        except OSError:
            src_size = 0
        src_pixels = max(1, src.width * src.height)
        ratio = (out_arr.shape[1] * out_arr.shape[2]) / src_pixels
        check_disk_space(
            tif_out,
            max(1, int(src_size * ratio)),
            action="写入裁剪 GeoTIFF",
        )
        for k, v in GTIFF_CREATION_OPTIONS.items():
            profile[k] = v
        with rasterio.open(tif_out, "w", **profile) as dst:
            dst.write(out_arr)
    return out_arr.shape[2], out_arr.shape[1]


def _clip_one_gdalwarp(raster_path: Path, info: RasterInfo, poly: ClipPolygon,
                       tif_out: Path, gj_path: Path | None,
                       gdalwarp: Path | None, use_pixel: bool) -> tuple[int, int]:
    if gdalwarp is None:
        raise TifClipError("找不到 gdalwarp")

    # 磁盘保护：按多边形外接框占比估算输出大小
    try:
        src_size = raster_path.stat().st_size
        xs = [p[0] for p in poly.points_px]
        ys = [p[1] for p in poly.points_px]
        area = max(1.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
        ratio = min(1.0, area / max(1, info.width * info.height))
    except OSError:
        src_size, ratio = 0, 0.0
    check_disk_space(tif_out, max(1, int(src_size * ratio)), action="写入裁剪 GeoTIFF")

    # 矢量文件已经写过一份（可能没带 crs），这里重新写一份给 gdalwarp 用
    with tempfile.TemporaryDirectory() as td:
        if use_pixel:
            cut = Path(td) / "cut.geojson"
            cut.write_text(
                json.dumps(build_geojson(info, [poly], use_pixel=True), ensure_ascii=False),
                encoding="utf-8")
            srs_args: list[str] = []
        else:
            cut = Path(td) / "cut.geojson"
            cut.write_text(
                json.dumps(build_geojson(info, [poly], use_pixel=False), ensure_ascii=False),
                encoding="utf-8")
            # ⚠️ 必须显式给 cutline 的 SRS：手工画的 GeoJSON 常无 crs 成员，
            #    GDAL 会默认按 WGS84 解释投影坐标 → "PROJ: tmerc: Invalid latitude"
            srs_args = ["-cutline_srs", info.crs] if info.crs else []

        cmd = [
            str(gdalwarp), "-overwrite", "-q",
            "-of", "GTiff",
            "-cutline", str(cut), "-cl", poly.name,
            *srs_args,
            "-crop_to_cutline",
            "-co", "TILED=YES", "-co", "COMPRESS=DEFLATE", "-co", "PREDICTOR=2",
            str(raster_path), str(tif_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proc.returncode != 0:
            raise TifClipError(
                f"gdalwarp 失败：\n{(proc.stderr or proc.stdout or '').strip()}")

    # 读回输出尺寸
    out_info = probe_raster(tif_out)
    return out_info.width, out_info.height
