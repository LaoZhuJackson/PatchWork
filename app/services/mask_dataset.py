"""语义分割掩码数据集读取与着色（单通道 PNG mask，像素值 = 类别 id）。

典型数据集结构（如 FWISD）::

    img_dir/train/00001.png    # RGB 原图
    ann_dir/train/00001.png    # L 模式掩码，像素值即类别 id
    img_dir/val/...
    ann_dir/val/...

类别名优先从标注目录（或其上级目录）的 ``classes.txt`` 读取（行号 = 类别 id），
找不到时回退到内置的 FWISD 12 类名称（id 0..11）。未知 id 回退 ``class_<id>``。

本模块只做读取/数组转换，不绘制 QPixmap，可在后台线程调用。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtGui import QImage

from app.services.label_reader import get_color

# FWISD (Flood and Waterfront Infrastructure Segmentation Dataset) 类别定义
FWISD_CLASS_NAMES: dict[int, str] = {
    0: "Background",
    1: "Natural Water",
    2: "Tree",
    3: "Road-Passable",
    4: "Road-Flooded",
    5: "Building-Intact",
    6: "Building-Damaged",
    7: "Waterfront Structure-Intact",
    8: "Waterfront Structure-Damaged",
    9: "Vehicle-Land",
    10: "Vehicle-Water",
    11: "Floodwater",
}

MASK_ALPHA = 130  # 非背景类别的叠加不透明度（0-255）
BG_FILTER_ALPHA = 110  # 仅筛背景时的灰色叠加不透明度

_MASK_SUFFIXES = (".png", ".tif", ".tiff", ".bmp")


def load_mask_class_names(
    label_dir: Path | None,
    img_dir: Path | None = None,
) -> dict[int, str]:
    """读取类别名映射。优先 classes.txt，否则回退 FWISD 内置名称。"""
    candidates: list[Path] = []
    for base in (label_dir, img_dir):
        if base is None:
            continue
        candidates.append(base / "classes.txt")
        candidates.append(base / "labels.txt")
        candidates.append(base.parent / "classes.txt")
    for path in candidates:
        try:
            if not path.is_file():
                continue
            names: dict[int, str] = {}
            for idx, line in enumerate(
                path.read_text(encoding="utf-8").splitlines()
            ):
                name = line.strip()
                if not name or name.startswith("#"):
                    continue
                names[idx] = name
            if names:
                return names
        except OSError:
            continue
    return dict(FWISD_CLASS_NAMES)


def find_mask_path(label_dir: Path | None, image_path: Path) -> Path | None:
    """按同名规则查找图片对应的掩码文件。"""
    if label_dir is None:
        return None
    stem = image_path.stem
    for suffix in (image_path.suffix, *_MASK_SUFFIXES):
        p = label_dir / f"{stem}{suffix}"
        if p.is_file():
            return p
    return None


def read_mask_array(mask_path: Path) -> np.ndarray:
    """读取掩码为 (H, W) 的整型索引数组。"""
    with Image.open(mask_path) as im:
        if im.mode == "P":
            # 调色板掩码：像素值本身即类别索引，不能 convert("L")
            arr = np.asarray(im)
        elif im.mode in ("L", "I", "I;16", "I;16B", "I;16L"):
            arr = np.asarray(im)
        else:
            arr = np.asarray(im.convert("L"))
    return np.ascontiguousarray(arr)


def mask_present_classes(arr: np.ndarray) -> set[int]:
    """掩码中出现的前景类别 id（不含 0 背景）。"""
    values = np.unique(arr)
    return {int(v) for v in values if int(v) != 0}


def scan_mask_class_map(
    label_dir: Path,
    images: list[Path],
    progress_callback=None,
) -> dict[str, set[int]]:
    """扫描每张图片的掩码，返回 ``{图片 stem: 包含的前景类别 id 集合}``。"""
    result: dict[str, set[int]] = {}
    total = len(images)
    for i, img in enumerate(images):
        mask_path = find_mask_path(label_dir, img)
        if mask_path is not None:
            try:
                with Image.open(mask_path) as im:
                    if im.mode == "L":
                        hist = im.histogram()
                        classes = {
                            cid for cid in range(1, 256) if hist[cid] > 0
                        }
                    else:
                        arr = read_mask_array(mask_path)
                        classes = mask_present_classes(arr)
                result[img.stem] = classes
            except Exception:  # noqa: BLE001
                result[img.stem] = set()
        if progress_callback is not None and total:
            progress_callback(int((i + 1) * 100 / total))
    return result


def render_mask_overlay(
    mask_path: Path,
    filter_id: int | None = None,
) -> tuple[QImage | None, set[int]]:
    """把掩码着色成 RGBA QImage（可直接转 QPixmap 叠加到原图上）。

    - ``filter_id is None``：所有前景类别按类别色半透明叠加，背景透明
    - ``filter_id`` 指定类别：只显示该类别，其余全透明
    - ``filter_id == 0``：背景以灰色半透明显示

    返回 ``(image, 该图包含的前景类别集合)``。
    """
    arr = read_mask_array(mask_path)
    if arr.size == 0:
        return None, set()
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    present = mask_present_classes(arr)

    lut = np.zeros((256, 4), dtype=np.uint8)
    for cid in present:
        if filter_id is not None and cid != filter_id:
            continue
        color = get_color(cid)
        lut[cid] = (color.red(), color.green(), color.blue(), MASK_ALPHA)
    if filter_id == 0:
        lut[0] = (180, 180, 180, BG_FILTER_ALPHA)
    else:
        lut[0] = (0, 0, 0, 0)

    rgba = np.ascontiguousarray(lut[arr])
    h, w = arr.shape[:2]
    image = QImage(
        rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888
    ).copy()
    return image, present
