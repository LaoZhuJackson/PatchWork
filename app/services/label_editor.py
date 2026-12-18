"""标注编辑服务：YOLO / COCO 标注的读取、编辑状态与回写。

Label 预览面板使用本模块的 ``LabelDocument`` 持有「当前图片」的标注：

- ``YoloDocument``  读写 ``<stem>.txt``（归一化 bbox / 分割多边形）
- ``CocoDocument``  读写 COCO JSON 中当前图片对应的 annotations

所有标注坐标均为**原始图像像素坐标**（与 ImageViewer 场景坐标一致），
保存时再换算成各格式需要的坐标。修改会直接写回原文件，并在覆盖前
生成一份 ``<文件名>.bak`` 备份。
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF

from app.services.label_reader import get_color, parse_yolo_label
from app.utils.disk import check_disk_space
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def class_label(class_id: int, class_names: dict[int, str]) -> str:
    """类别名，缺失时回退为 class_<id>"""
    return class_names.get(int(class_id), f"class_{class_id}")


def _style_annotation(ann: dict, class_names: dict[int, str]) -> None:
    ann["color"] = get_color(int(ann["class_id"]))
    ann["label"] = class_label(int(ann["class_id"]), class_names)


def make_bbox_annotation(
    rect: QRectF,
    class_id: int,
    class_names: dict[int, str],
    *,
    coco_id: int | None = None,
    coco_raw: dict | None = None,
) -> dict:
    ann = {
        "type": "bbox",
        "rect": QRectF(rect).normalized(),
        "class_id": int(class_id),
        "coco_id": coco_id,
        "coco_raw": coco_raw,
    }
    _style_annotation(ann, class_names)
    return ann


def make_polygon_annotation(
    points: list[QPointF],
    class_id: int,
    class_names: dict[int, str],
    *,
    coco_id: int | None = None,
    coco_raw: dict | None = None,
) -> dict:
    ann = {
        "type": "polygon",
        "points": [QPointF(p) for p in points],
        "class_id": int(class_id),
        "coco_id": coco_id,
        "coco_raw": coco_raw,
    }
    _style_annotation(ann, class_names)
    return ann


def _atomic_write_text(path: Path, text: str) -> None:
    """覆盖前备份为 .bak，再原子替换目标文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    # 磁盘保护：峰值占用 = 原文件 + .bak 备份 + 新文件临时文件
    required = len(data)
    if path.exists():
        try:
            required += path.stat().st_size * 2
        except OSError:
            pass
    check_disk_space(path, required, action="保存标注")
    if path.exists():
        backup = path.with_name(path.name + ".bak")
        try:
            shutil.copy2(path, backup)
        except OSError:
            logger.warning("标注备份失败: %s", backup, exc_info=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


# ---------------------------------------------------------------------------
# YOLO 类别
# ---------------------------------------------------------------------------

_YOLO_CLASS_CACHE: dict[Path, tuple[float, dict[int, str]]] = {}


def _class_dir_candidates(*dirs: Path | None) -> list[Path]:
    """候选查找目录：给定目录自身及最多 2 级父目录（去重保序）。

    常见数据集布局是 ``<root>/images``、``<root>/labels``、``<root>/classes.txt``，
    用户往往只选择 images / labels 子目录，因此需要向上找各级父目录。
    """
    result: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        if d is None:
            continue
        try:
            p = Path(d).resolve()
        except OSError:
            continue
        for _ in range(3):  # 自身、父目录、祖父目录
            if p not in seen:
                seen.add(p)
                result.append(p)
            if p.parent == p:
                break
            p = p.parent
    return result


def load_yolo_class_names(*dirs: Path | None) -> dict[int, str]:
    """从目录（含其最多 2 级父目录）中的 classes.txt 读取类别名（行号即类别 id）。"""
    for d in _class_dir_candidates(*dirs):
        p = d / "classes.txt"
        if not p.is_file():
            continue
        resolved = p.resolve()
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        cached = _YOLO_CLASS_CACHE.get(resolved)
        if cached is not None and cached[0] == mtime:
            if cached[1]:
                return dict(cached[1])
            continue
        try:
            lines = p.read_text(
                encoding="utf-8-sig", errors="ignore",
            ).splitlines()
        except OSError:
            logger.warning("读取 classes.txt 失败: %s", p, exc_info=True)
            continue
        names = {i: line.strip() for i, line in enumerate(lines) if line.strip()}
        _YOLO_CLASS_CACHE[resolved] = (mtime, names)
        if names:
            return dict(names)
    return {}


def scan_yolo_class_map(label_dir: Path) -> dict[str, set[int]]:
    """扫描标签目录，返回 ``{图片 stem: 该图出现的类别 id 集合}``。

    用于按类别筛选图片列表；标签文件不存在或为空时返回空集合。
    """
    result: dict[str, set[int]] = {}
    if not label_dir or not Path(label_dir).is_dir():
        return result
    for p in Path(label_dir).glob("*.txt"):
        if p.name.lower() == "classes.txt":
            continue
        ids: set[int] = set()
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            head = line.split(None, 1)[0]
            try:
                ids.add(int(float(head)))
            except ValueError:
                continue
        result[p.stem] = ids
    return result


def scan_yolo_class_ids(label_dir: Path) -> set[int]:
    """扫描标签目录下所有 .txt，收集出现过的类别 id。"""
    ids: set[int] = set()
    for cls_ids in scan_yolo_class_map(label_dir).values():
        ids.update(cls_ids)
    return ids


# ---------------------------------------------------------------------------
# 文档基类
# ---------------------------------------------------------------------------

class LabelDocument:
    """当前图片的标注集合（内存状态）。"""

    format = ""

    def __init__(
        self,
        annotations: list[dict],
        class_names: dict[int, str],
        img_w: int,
        img_h: int,
    ) -> None:
        self.annotations: list[dict] = list(annotations)
        self.class_names = dict(class_names)
        self.img_w = max(1, int(img_w))
        self.img_h = max(1, int(img_h))
        self.dirty = False

    # ---- 编辑操作 ----

    def add_bbox(self, rect: QRectF, class_id: int) -> dict:
        ann = make_bbox_annotation(rect, class_id, self.class_names)
        self.annotations.append(ann)
        self.dirty = True
        return ann

    def remove(self, index: int) -> None:
        if 0 <= index < len(self.annotations):
            del self.annotations[index]
            self.dirty = True

    def set_class(self, index: int, class_id: int) -> None:
        if not (0 <= index < len(self.annotations)):
            return
        ann = self.annotations[index]
        if int(ann["class_id"]) == int(class_id):
            return
        ann["class_id"] = int(class_id)
        _style_annotation(ann, self.class_names)
        self.dirty = True

    # ---- 保存 ----

    def save(self) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# YOLO
# ---------------------------------------------------------------------------

class YoloDocument(LabelDocument):
    format = "yolo"

    def __init__(
        self,
        label_path: Path | None,
        img_w: int,
        img_h: int,
        annotations: list[dict],
        class_names: dict[int, str],
    ) -> None:
        super().__init__(annotations, class_names, img_w, img_h)
        self.label_path = Path(label_path) if label_path else None

    def save(self) -> None:
        if self.label_path is None:
            raise ValueError("未选择 YOLO 标签目录，无法保存")

        w, h = self.img_w, self.img_h
        lines: list[str] = []
        for ann in self.annotations:
            cid = int(ann["class_id"])
            if ann["type"] == "bbox":
                r = ann["rect"].normalized()
                x1 = max(0.0, min(r.left(), w))
                x2 = max(0.0, min(r.right(), w))
                y1 = max(0.0, min(r.top(), h))
                y2 = max(0.0, min(r.bottom(), h))
                cx = (x1 + x2) / 2 / w
                cy = (y1 + y2) / 2 / h
                bw = max(1e-6, (x2 - x1) / w)
                bh = max(1e-6, (y2 - y1) / h)
                lines.append(
                    f"{cid} {_clamp01(cx):.6f} {_clamp01(cy):.6f} "
                    f"{_clamp01(bw):.6f} {_clamp01(bh):.6f}"
                )
            else:
                pts = ann.get("points") or []
                if len(pts) < 3:
                    continue
                coords: list[str] = []
                for p in pts:
                    coords.append(f"{_clamp01(p.x() / w):.6f}")
                    coords.append(f"{_clamp01(p.y() / h):.6f}")
                lines.append(f"{cid} " + " ".join(coords))

        text = "\n".join(lines)
        if text:
            text += "\n"
        _atomic_write_text(self.label_path, text)
        self.dirty = False


def load_yolo_document(
    label_path: Path | None,
    image_path: Path,
    img_w: int,
    img_h: int,
    label_dir: Path | None,
) -> YoloDocument:
    class_names = load_yolo_class_names(label_dir, image_path.parent)
    annotations = (
        parse_yolo_label(label_path, img_w, img_h)
        if label_path is not None and label_path.exists()
        else []
    )
    for ann in annotations:
        ann.setdefault("coco_id", None)
        ann.setdefault("coco_raw", None)
        _style_annotation(ann, class_names)
    return YoloDocument(label_path, img_w, img_h, annotations, class_names)


# ---------------------------------------------------------------------------
# COCO
# ---------------------------------------------------------------------------

_COCO_CACHE: dict[Path, tuple[float, dict]] = {}
_COCO_INDEX_CACHE: dict[Path, tuple[float, dict]] = {}


def _coco_basename(name: Any) -> str:
    return Path(str(name).replace("\\", "/")).name.lower()


def _drop_coco_caches(path: Path) -> None:
    _COCO_CACHE.pop(path, None)
    _COCO_INDEX_CACHE.pop(path, None)


def load_coco_data(json_path: Path) -> dict:
    """读取并缓存 COCO JSON（按文件 mtime 失效）。

    只保留当前数据集的缓存，避免切换大 JSON 时旧数据长期占用内存。
    """
    path = Path(json_path).resolve()
    mtime = path.stat().st_mtime
    cached = _COCO_CACHE.get(path)
    if cached is not None and cached[0] == mtime:
        # 清掉其它数据集的缓存
        for other in [p for p in _COCO_CACHE if p != path]:
            _drop_coco_caches(other)
        return cached[1]

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"COCO JSON 解析失败: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("COCO JSON 顶层必须是对象")
    data.setdefault("images", [])
    data.setdefault("annotations", [])
    data.setdefault("categories", [])
    for other in [p for p in _COCO_CACHE if p != path]:
        _drop_coco_caches(other)
    _COCO_CACHE[path] = (mtime, data)
    _COCO_INDEX_CACHE.pop(path, None)
    return data


def _coco_index(json_path: Path, data: dict) -> dict:
    """建立 ``file_name/stem → 图片条目`` 与 ``image_id → 标注列表`` 索引。"""
    path = Path(json_path).resolve()
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = -1.0
    cached = _COCO_INDEX_CACHE.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]

    by_name: dict[str, dict] = {}
    by_stem: dict[str, dict] = {}
    by_image_id: dict[Any, list[dict]] = {}

    for im in data.get("images", []):
        if not isinstance(im, dict):
            continue
        base = _coco_basename(im.get("file_name", ""))
        if base and base not in by_name:
            by_name[base] = im
        stem = base.rsplit(".", 1)[0]
        if stem and stem not in by_stem:
            by_stem[stem] = im

    for raw in data.get("annotations", []):
        if not isinstance(raw, dict):
            continue
        try:
            by_image_id.setdefault(raw.get("image_id"), []).append(raw)
        except TypeError:
            continue

    index = {
        "by_name": by_name,
        "by_stem": by_stem,
        "by_image_id": by_image_id,
    }
    _COCO_INDEX_CACHE[path] = (mtime, index)
    return index


def _coco_ann_to_annotation(
    raw: dict,
    img_w: int,
    img_h: int,
    class_names: dict[int, str],
) -> dict | None:
    try:
        class_id = int(raw.get("category_id", 0))
    except (TypeError, ValueError):
        class_id = 0

    bbox = raw.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            x, y, bw, bh = (float(v) for v in bbox[:4])
        except (TypeError, ValueError):
            x = y = bw = bh = 0.0
        rect = QRectF(x, y, bw, bh).normalized()
        ann = make_bbox_annotation(
            rect, class_id, class_names,
            coco_id=raw.get("id"), coco_raw=raw,
        )
        return ann

    segmentation = raw.get("segmentation")
    if isinstance(segmentation, list) and segmentation:
        ring = segmentation[0]
        if isinstance(ring, (list, tuple)) and len(ring) >= 6 and len(ring) % 2 == 0:
            points = [
                QPointF(float(ring[i]), float(ring[i + 1]))
                for i in range(0, len(ring), 2)
            ]
            ann = make_polygon_annotation(
                points, class_id, class_names,
                coco_id=raw.get("id"), coco_raw=raw,
            )
            return ann
    return None


def _polygon_area(points: list[QPointF]) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = points[i].x(), points[i].y()
        x2, y2 = points[(i + 1) % n].x(), points[(i + 1) % n].y()
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


class CocoDocument(LabelDocument):
    format = "coco"

    def __init__(
        self,
        json_path: Path,
        data: dict,
        image_entry: dict | None,
        image_name: str,
        img_w: int,
        img_h: int,
        annotations: list[dict],
        class_names: dict[int, str],
    ) -> None:
        super().__init__(annotations, class_names, img_w, img_h)
        self.json_path = Path(json_path)
        self.data = data
        self.image_entry = image_entry
        self.image_name = image_name

    @property
    def image_id(self) -> int | None:
        if self.image_entry is None:
            return None
        return self.image_entry.get("id")

    def save(self) -> None:
        data = self.data
        images = data.setdefault("images", [])
        all_anns = data.setdefault("annotations", [])
        categories = data.setdefault("categories", [])

        # 1) 确保图片条目存在
        if self.image_entry is None:
            next_img_id = max(
                (int(im.get("id", -1)) for im in images if isinstance(im, dict)),
                default=-1,
            ) + 1
            entry = {
                "id": next_img_id,
                "file_name": self.image_name,
                "width": self.img_w,
                "height": self.img_h,
            }
            images.append(entry)
            self.image_entry = entry
        else:
            self.image_entry.setdefault("file_name", self.image_name)
            self.image_entry["width"] = self.img_w
            self.image_entry["height"] = self.img_h

        image_id = int(self.image_entry["id"])

        # 2) 确保类别存在
        cat_ids = {
            int(c.get("id"))
            for c in categories
            if isinstance(c, dict) and c.get("id") is not None
        }
        for ann in self.annotations:
            cid = int(ann["class_id"])
            if cid not in cat_ids:
                categories.append({
                    "id": cid,
                    "name": class_label(cid, self.class_names),
                    "supercategory": "none",
                })
                cat_ids.add(cid)

        # 3) 删除当前图片的旧标注，按当前内存状态重建
        all_anns[:] = [
            a for a in all_anns
            if not (isinstance(a, dict) and a.get("image_id") == image_id)
        ]
        max_id = max(
            (
                int(a.get("id", 0))
                for a in all_anns
                if isinstance(a, dict) and isinstance(a.get("id"), int)
            ),
            default=0,
        )

        for ann in self.annotations:
            raw = ann.get("coco_raw")
            if isinstance(raw, dict):
                out = dict(raw)
                out_id = out.get("id", ann.get("coco_id"))
            else:
                out = {}
                out_id = ann.get("coco_id")

            if not isinstance(out_id, int) or out_id <= 0:
                max_id += 1
                out_id = max_id
            else:
                max_id = max(max_id, out_id)

            out["id"] = int(out_id)
            out["image_id"] = image_id
            out["category_id"] = int(ann["class_id"])
            out.setdefault("iscrowd", 0)

            if ann["type"] == "bbox":
                r = ann["rect"].normalized()
                new_bbox = [r.x(), r.y(), r.width(), r.height()]
                old_bbox = raw.get("bbox") if isinstance(raw, dict) else None
                if old_bbox is not None and "segmentation" in out:
                    same = (
                        isinstance(old_bbox, (list, tuple))
                        and len(old_bbox) >= 4
                        and all(
                            abs(float(old_bbox[i]) - new_bbox[i]) < 0.5
                            for i in range(4)
                        )
                    )
                    if not same:
                        # 框已改动，旧的 segmentation 已经失配，删掉避免脏数据
                        out.pop("segmentation", None)
                out["bbox"] = [round(v, 2) for v in new_bbox]
                out["area"] = round(r.width() * r.height(), 2)
            else:
                pts = ann.get("points") or []
                flat = [round(v, 2) for p in pts for v in (p.x(), p.y())]
                if pts:
                    xs = [p.x() for p in pts]
                    ys = [p.y() for p in pts]
                    bounds = QRectF(
                        min(xs), min(ys),
                        max(xs) - min(xs), max(ys) - min(ys),
                    )
                else:
                    bounds = QRectF()
                out["segmentation"] = [flat]
                out["bbox"] = [
                    round(bounds.x(), 2),
                    round(bounds.y(), 2),
                    round(bounds.width(), 2),
                    round(bounds.height(), 2),
                ]
                out["area"] = round(_polygon_area(pts), 2)
            all_anns.append(out)

        # 4) 原子写回（覆盖前备份）
        text = json.dumps(data, ensure_ascii=False, indent=2)
        _atomic_write_text(self.json_path, text + "\n")
        try:
            resolved = self.json_path.resolve()
            _COCO_CACHE[resolved] = (
                self.json_path.stat().st_mtime, data,
            )
            _COCO_INDEX_CACHE.pop(resolved, None)
        except OSError:
            pass
        self.dirty = False


def load_coco_document(
    json_path: Path,
    image_path: Path,
    img_w: int,
    img_h: int,
) -> CocoDocument:
    data = load_coco_data(json_path)
    categories = data.get("categories", [])

    class_names: dict[int, str] = {}
    for cat in categories:
        if not isinstance(cat, dict):
            continue
        try:
            cid = int(cat.get("id"))
        except (TypeError, ValueError):
            continue
        class_names[cid] = str(cat.get("name", f"class_{cid}"))

    # 匹配图片：优先完整文件名，其次 stem（走索引，避免每次点图线性扫描）
    target_name = image_path.name.lower()
    target_stem = image_path.stem.lower()
    index = _coco_index(json_path, data)
    entry: dict | None = index["by_name"].get(target_name)
    if entry is None:
        entry = index["by_stem"].get(target_stem)

    annotations: list[dict] = []
    if entry is not None:
        image_id = entry.get("id")
        raw_anns = index["by_image_id"].get(image_id, [])
        for raw in raw_anns:
            if not isinstance(raw, dict) or raw.get("image_id") != image_id:
                continue
            ann = _coco_ann_to_annotation(raw, img_w, img_h, class_names)
            if ann is not None:
                annotations.append(ann)

    for ann in annotations:
        class_names.setdefault(int(ann["class_id"]), f"class_{ann['class_id']}")

    return CocoDocument(
        json_path, data, entry, image_path.name,
        img_w, img_h, annotations, class_names,
    )
