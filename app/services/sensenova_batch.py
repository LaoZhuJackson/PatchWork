"""批量目标合成执行（纯逻辑，供 Worker 调用）

输入：X-AnyLabeling 标注的 (图, JSON) 对
流程：解析 JSON → 过滤出「需要生成的标签」的框 → 画红框调云端 → 存结果图
→ 记录生成的框（即标注）
"""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from app.services.sensenova import build_prompt, edit_image
from app.services.sensenova_import import parse_xanylabeling_json
from app.utils.disk import DiskGuard, DiskSpaceError, check_disk_space


def class_for_label(classes, label: str) -> dict | None:
    """按 label 匹配类别（name 或 detector_class）"""
    for c in classes:
        if c.get("name") == label or c.get("detector_class") == label:
            return c
    return None


def build_image_prompt(json_path, image_w, image_h, generate_labels, classes) -> str:
    """为单张图构建将发送的提示词（预览用，与 run_batch 逻辑一致）。

    json_path: 该图的 X-AnyLabeling JSON
    image_w/h: 实际图尺寸（JSON 坐标按此缩放）
    generate_labels: 需要生成的标签集合/列表
    classes: 类别配置
    无生成框返回空串。
    """
    shapes = parse_xanylabeling_json(json_path, image_w, image_h)
    gen = [s for s in shapes if s["label"] in set(generate_labels)]
    if not gen:
        return ""
    items, refs, seen = [], [], set()
    for s in gen:
        cls = class_for_label(classes, s["label"])
        name = cls["name"] if cls else s["label"]          # 头部标签用类别名（如"压路机"）
        desc = (cls.get("prompt") or s["label"]) if cls else s["label"]
        ref = (cls.get("reference") or "") if cls else ""
        if ref and not Path(ref).exists():
            ref = ""
        items.append((name, desc, ref or None))
        if ref and ref not in seen:
            seen.add(ref)
            refs.append((name, ref))
    return build_prompt(items, refs)


def run_batch(
    pairs,
    generate_labels,
    classes,
    cfg: dict,
    export_dir: str,
    progress_cb=None,
    cancel=None,
):
    """批量生成。

    Args:
        pairs: [(image_path, json_path), ...]
        generate_labels: 需要生成的 label 集合/列表
        classes: 类别配置（id/name/prompt/detector_class）
        cfg: {api_key, model, keep_size, watermark, prompt_extend, timeout, delay}
        export_dir: 结果图存 <export_dir>/images/<stem>.png
        progress_cb: (done, total, stem, msg)
        cancel: 可调用，返回 True 停止

    Returns:
        (stats dict, records list)
    """
    img_dir = Path(export_dir) / "images"
    guard = DiskGuard(img_dir, action="批量目标合成保存")
    img_dir.mkdir(parents=True, exist_ok=True)

    gen_labels = set(generate_labels)
    delay = float(cfg.get("delay", 1.0))

    # 未配置的生成标签自动补一个临时类别（本地，不持久化），保证 prompt/导出有兜底
    work_classes = [dict(c) for c in classes]
    used_ids = {int(c.get("id", 0)) for c in work_classes}
    next_id = (max(used_ids) + 1) if used_ids else 0
    for lbl in gen_labels:
        if class_for_label(work_classes, lbl) is None:
            work_classes.append({
                "id": next_id, "name": lbl,
                "prompt": lbl,  # build_prompt 会包成「在红框内生成{lbl}」
                "detector_class": lbl,
            })
            next_id += 1

    stats = {
        "total": len(pairs), "generated": 0,
        "skipped_no_box": 0, "skipped_exists": 0,
        "failed": [], "time_s": 0.0,
    }
    records: list[dict] = []
    t0 = time.time()

    for i, (img_path, json_path) in enumerate(pairs):
        if cancel is not None and cancel():
            break
        guard.check()
        stem = img_path.stem
        result_name = f"{stem}.png"
        result_path = img_dir / result_name

        if result_path.exists():  # 断点续跑：已生成则跳过
            stats["skipped_exists"] += 1
            if progress_cb:
                progress_cb(i + 1, len(pairs), stem, "已存在，跳过")
            continue

        try:
            image = Image.open(img_path).convert("RGB")
            w, h = image.size
            shapes = parse_xanylabeling_json(json_path, w, h)
            all_boxes = [_map_box(s, work_classes) for s in shapes]
            gen_shapes = [s for s in shapes if s["label"] in gen_labels]
            if not gen_shapes:
                stats["skipped_no_box"] += 1
                if progress_cb:
                    progress_cb(i + 1, len(pairs), stem, "无生成框，跳过")
                continue

            # 提示词：每个生成框用其类别的 prompt（build_prompt 负责编号/约束/参考图）
            items, refs, seen = [], [], set()
            for s in gen_shapes:
                cls = class_for_label(work_classes, s["label"])
                name = cls["name"] if cls else s["label"]   # 头部标签用类别名
                desc = (cls.get("prompt") or s["label"]) if cls else s["label"]
                ref = (cls.get("reference") or "") if cls else ""
                if ref and not Path(ref).exists():
                    ref = ""
                items.append((name, desc, ref or None))
                if ref and ref not in seen:
                    seen.add(ref)
                    refs.append((name, ref))
            prompt = build_prompt(items, refs)

            boxes_xyxy = [s["xyxy"] for s in gen_shapes]
            out, _meta = edit_image(
                image, prompt, boxes=boxes_xyxy,
                references=[p for _, p in refs],
                api_key=cfg.get("api_key", ""),
                model=cfg.get("model") or "sensenova-u1.5-lite",
                keep_size=cfg.get("keep_size", True),
                watermark=cfg.get("watermark", False),
                prompt_extend=cfg.get("prompt_extend", False),
                timeout=cfg.get("timeout", 180),
            )
            check_disk_space(result_path, out.nbytes, action="保存合成结果图片")
            Image.fromarray(out).save(result_path)

            gen_boxes = [_map_box(s, work_classes) for s in gen_shapes]
            records.append({
                "stem": stem, "result_name": result_name,
                "width": w, "height": h,
                "boxes": gen_boxes,
                "all_boxes": all_boxes,
            })
            stats["generated"] += 1
            if progress_cb:
                progress_cb(i + 1, len(pairs), stem, "OK")
            time.sleep(delay)
        except DiskSpaceError:
            raise
        except Exception as e:  # noqa: BLE001
            guard.check(force=True)  # 若是磁盘写满导致，直接抛出 DiskSpaceError
            stats["failed"].append((stem, str(e)))
            if progress_cb:
                progress_cb(i + 1, len(pairs), stem, f"失败: {e}")

    stats["time_s"] = round(time.time() - t0, 1)
    return stats, records


def _map_box(shape: dict, classes) -> dict:
    """shape {label, xyxy} → 导出用 box {cls_id, cls_name, xyxy}"""
    cls = class_for_label(classes, shape["label"])
    if cls:
        return {
            "cls_id": int(cls["id"]),
            "cls_name": cls["name"],
            "xyxy": shape["xyxy"],
        }
    return {
        "cls_id": 0,
        "cls_name": shape["label"] or "unknown",
        "xyxy": shape["xyxy"],
    }
