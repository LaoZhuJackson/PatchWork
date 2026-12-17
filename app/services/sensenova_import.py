"""X-AnyLabeling / labelme JSON 导入解析（批量目标合成的输入）

批量流程的输入是 X-AnyLabeling 标注产物：图 + 同名 JSON（同目录）。
JSON 的 shape.label + 框坐标就是"假设标注"——画框处即要生成目标的位置。
"""
from __future__ import annotations

import json
from pathlib import Path

from app.services.label_reader import IMAGE_EXTS


def parse_xanylabeling_json(
    json_path,
    image_w: int | None = None,
    image_h: int | None = None,
) -> list[dict]:
    """解析 X-AnyLabeling/labelme JSON → [{label, xyxy}]（图像像素坐标）。

    兼容 rectangle 的两种 points 写法：4 角点 / 2 对角点。
    若给出实际图尺寸且 JSON 的 imageWidth/Height 不一致，坐标按比例缩放。
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    json_w = data.get("imageWidth")
    json_h = data.get("imageHeight")
    sx = (image_w / json_w) if (image_w and json_w and image_w != json_w) else 1.0
    sy = (image_h / json_h) if (image_h and json_h and image_h != json_h) else 1.0

    shapes = data.get("shapes") or []
    out: list[dict] = []
    for s in shapes:
        st = s.get("shape_type")
        if st and st != "rectangle":
            continue
        pts = s.get("points") or []
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1 = round(min(xs) * sx)
        y1 = round(min(ys) * sy)
        x2 = round(max(xs) * sx)
        y2 = round(max(ys) * sy)
        out.append({
            "label": s.get("label") or "",
            "xyxy": (x1, y1, x2, y2),
        })
    return out


def scan_batch_pairs(image_dir) -> list[tuple[Path, Path]]:
    """扫描目录：图 + 同名 JSON 配对，只返回有 JSON 的图。

    Returns: [(image_path, json_path), ...]（按文件名排序）
    """
    img_dir = Path(image_dir)
    if not img_dir.is_dir():
        return []
    pairs: list[tuple[Path, Path]] = []
    for img in sorted(img_dir.iterdir()):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        jp = img.with_suffix(".json")
        if jp.exists():
            pairs.append((img, jp))
    return pairs


def collect_labels(pairs) -> list[str]:
    """提取所有 JSON 中的去重 label（保持出现顺序）"""
    seen: list[str] = []
    for _, jp in pairs:
        for shape in parse_xanylabeling_json(jp):
            lbl = shape["label"]
            if lbl and lbl not in seen:
                seen.append(lbl)
    return seen


def shapes_by_label(pairs, json_path) -> list[dict]:
    """某图的全部 shape（供预览叠加 / 导出含原有框时用）"""
    return parse_xanylabeling_json(json_path)
