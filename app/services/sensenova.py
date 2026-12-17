"""SenseNova U1.5 云端图片编辑 API 客户端（红框控制目标合成）

对应 YOLO-Synth-U15 的第②步：把本地 U1.5 8B 推理替换为商汤云端 API。
用户画的红框坐标即标注（零成本），模型在框内"种"出目标并自动移除红框。

接口契约（已实测）:
    POST https://token.sensenova.cn/v1/images/edits
    model: sensenova-u1.5-lite
    images: [{"image_url": data:image/png;base64,...}]
    size: "auto" 或 "WxH"（宽高为 32 倍数、[512,4096]、宽高比≤3:1）
    返回: json["data"][0]["url"]（24h 临时链接，需立即下载）
"""
from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

BASE_URL = "https://token.sensenova.cn/v1/images/edits"
DEFAULT_MODEL = "sensenova-u1.5-lite"

MIN_SIZE = 512      # API 允许的最小边长
MAX_SIZE = 4096     # API 允许的最大边长
STEP = 32           # 尺寸必须是 32 的倍数
MAX_ASPECT = 3.0    # 宽高比上限

RED = (255, 0, 0)

# 默认类别：光伏面板裂缝（提示词在最小测试中已验证）
DEFAULT_CLASSES = [
    {
        "id": 0,
        "name": "光伏面板裂缝",
        "prompt": "在光伏面板上生成细长的裂缝，符合自然光伏板会产生的裂缝",
        "detector_class": "crack",
    },
]


def resolve_key() -> str:
    """API Key 解析：环境变量 SENSENOVA_API_KEY -> 同目录 sensenova_key.txt"""
    key = os.environ.get("SENSENOVA_API_KEY", "").strip()
    if key:
        return key
    kf = Path(__file__).resolve().parent / "sensenova_key.txt"
    if kf.exists():
        key = kf.read_text(encoding="utf-8").strip()
        if key:
            return key
    return ""


def nearest_valid_size(w: int, h: int) -> tuple[int, int]:
    """最近的有效 API 尺寸：宽高为 32 倍数、[512,4096]、宽高比≤3:1"""
    w = min(max(int(w), MIN_SIZE), MAX_SIZE)
    h = min(max(int(h), MIN_SIZE), MAX_SIZE)

    def _round32(v: int) -> int:
        return max(MIN_SIZE, min(MAX_SIZE, int(round(v / STEP)) * STEP))

    w = _round32(w)
    h = _round32(h)

    if w > h * MAX_ASPECT:
        w = _round32(h * MAX_ASPECT)
    if h > w * MAX_ASPECT:
        h = _round32(w * MAX_ASPECT)
    return w, h


def draw_boxes(image: Image.Image, boxes, with_index: bool = False) -> Image.Image:
    """在图上画纯红矩形（线宽随图自适应），多框时左上角画红色编号。

    boxes: list of (x1, y1, x2, y2) 像素坐标
    移植自 YOLO-Synth 的 synth_layout.draw_boxes
    """
    d = ImageDraw.Draw(image)
    W, H = image.size
    lw = max(3, W // 400)
    fs = max(16, W // 40)
    try:
        font = ImageFont.truetype("arial.ttf", fs)
    except OSError:
        font = ImageFont.load_default()
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        d.rectangle([x1, y1, x2, y2], outline=RED, width=lw)
        if with_index:
            d.text((x1 + lw, max(0, y1 - fs - lw)), str(i + 1),
                   fill=RED, font=font)
    return image


_CN_DIGITS = "零一二三四五六七八九"


def _cn_ordinal(n: int) -> str:
    """中文序数：1→一, 2→二, ...（>9 用阿拉伯数字）"""
    if 1 <= n <= 9:
        return _CN_DIGITS[n]
    return str(n)


def build_prompt(items: list, references=None) -> str:
    """四段式红框编辑提示词：定位 -> 内容 -> 框内约束 -> 移除红框+保持不变

    items: 每个红框 (类别名, 内容描述[, 参考图路径或 None])
    references: 去重参考图 [(类别名, 路径), ...]，将作为 images 数组第 2..N 张。
        prompt 用「第 N 张图」序数引用，语义锚定外观，缓解语义漂移。
    移植自 YOLO-Synth 的 synth_layout.build_prompt
    """
    norm = [(it[0], it[1], it[2] if len(it) >= 3 else None) for it in items]
    references = references or []
    ord_map = {p: 2 + i for i, (_, p) in enumerate(references)}
    ref_present = bool(references) and any(r is not None for _, _, r in norm)

    header = ""
    if ref_present:
        scan = "；".join(
            f"第{_cn_ordinal(i + 2)}张图是{label}的参考图"
            for i, (label, _) in enumerate(references))
        header = f"第一张图是需要编辑的图片。{scan}。"

    def _ref_clause(ref: str | None, label: str) -> str:
        # 参考子句里的对象名一律用类别名（如"压路机"），绝不用 JSON 原始 label
        if ref and ref in ord_map:
            return f"，外观特征参考第{_cn_ordinal(ord_map[ref])}张图中的{label}"
        return ""

    if len(norm) == 1:
        _, desc, ref = norm[0]
        return (f"{header}在红框内生成{desc}{_ref_clause(ref, norm[0][0])}。"
                f"物体必须完全位于红框内部，不得超出红框边界。"
                f"生成完成后移除红框。"
                f"保持红框以外的背景、光照、色调与构图完全不变。")

    parts = "；".join(
        f"在编号{i + 1}的红框内生成{desc}{_ref_clause(ref, label)}"
        for i, (label, desc, ref) in enumerate(norm))
    return (f"{header}图中共有{len(norm)}个红框，每个红框左上角标有红色编号。{parts}。"
            f"每个物体都必须完全位于各自红框内部，不得超出边界。"
            f"生成完成后移除所有红框和编号。"
            f"保持红框以外的所有内容完全不变。")


def _load_rgb_image(image) -> Image.Image:
    """路径 / ndarray / PIL Image → RGB PIL Image"""
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    raise TypeError("image 需为 ndarray / PIL Image / 路径")


def image_to_data_url(image: Image.Image) -> str:
    """PIL 图 -> base64 data-URL（RGB PNG；超 10MB 上限自动换 JPEG 压缩）"""
    image = image.convert("RGB")
    buf = io.BytesIO()
    # compress_level=1 编码速度远快于默认 6，仍然是无损 PNG；
    # 若超过 API 上限，再按原默认压缩级别确认一次（保持与原实现一致的
    # 体积判定），仍超限才回退到 JPEG。
    image.save(buf, format="PNG", compress_level=1)
    mime = "png"
    if buf.tell() > 9_500_000:   # API 上限 10MB
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        if buf.tell() > 9_500_000:
            mime = "jpeg"
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=92)
    return f"data:image/{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _normalize_for_api(image: Image.Image, boxes):
    """把输入图归一化到 API 的输入约束（宽高 ∈ [256,4096]、宽高比 ≤ 2:1）。

    超限处理（内容不丢失）：
      - 边长 > 4096 或 < 256：等比缩放到约束内
      - 宽高比 > 2:1：letterbox 补灰边（补在短边方向）
    返回 (归一化画布 PIL, 变换后的框坐标, 变换参数 dict)
    """
    orig_w, orig_h = image.size
    boxes = list(boxes or [])

    # 1) 等比缩放：长边 ≤ 4096，短边 ≥ 256
    scale = min(1.0, 4096 / orig_w, 4096 / orig_h)
    if min(orig_w, orig_h) * scale < 256:
        scale = 256 / min(orig_w, orig_h)
    nw = max(256, int(round(orig_w * scale)))
    nh = max(256, int(round(orig_h * scale)))
    sx, sy = nw / orig_w, nh / orig_h

    # 2) 宽高比 > 2:1 → 短边方向 letterbox 补灰边
    pad_left = pad_top = 0
    if nw > 2 * nh:
        canvas_w, canvas_h = nw, max(nh, int(round(nw / 2)))
        pad_total = canvas_h - nh
        pad_top = pad_total // 2
    elif nh > 2 * nw:
        canvas_w, canvas_h = max(nw, int(round(nh / 2))), nh
        pad_total = canvas_w - nw
        pad_left = pad_total // 2
    else:
        canvas_w, canvas_h = nw, nh

    # 3) 缩放内容并贴到画布
    content = image.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (128, 128, 128))
    canvas.paste(content, (pad_left, pad_top))

    # 4) 框坐标换算到画布
    norm_boxes = [
        (int(round(x1 * sx)) + pad_left, int(round(y1 * sy)) + pad_top,
         int(round(x2 * sx)) + pad_left, int(round(y2 * sy)) + pad_top)
        for (x1, y1, x2, y2) in boxes
    ]
    tf = {
        "orig_w": orig_w, "orig_h": orig_h,
        "nw": nw, "nh": nh,
        "canvas_w": canvas_w, "canvas_h": canvas_h,
        "pad_left": pad_left, "pad_top": pad_top,
    }
    return canvas, norm_boxes, tf


def edit_image(
    image,
    prompt: str,
    boxes=None,
    references=None,
    api_key: str = "",
    model: str = DEFAULT_MODEL,
    keep_size: bool = True,
    watermark: bool = False,
    prompt_extend: bool = False,
    timeout: int = 180,
) -> tuple[np.ndarray, dict]:
    """调云端图片编辑 API，返回 (编辑后 RGB ndarray, meta)。

    Args:
        image: 输入图（RGB ndarray / PIL Image / 文件路径）
        prompt: 编辑提示词
        boxes: list of (x1,y1,x2,y2) 像素坐标；多框时自动画红色编号
        references: 参考图列表（路径/ndarray/PIL），作为 images 数组第 2..N 张，
            prompt 里用「第 N 张图」序数引用；每张会归一化到 API 输入约束
        keep_size: True=传最近 32 倍数尺寸并在返回后精确回原分辨率；
                   False=用 "auto"（模型会放大，不保证同分辨率）
        meta: {http_status, size_used, elapsed_s, response}
    """
    image = _load_rgb_image(image)
    orig_w, orig_h = image.size

    # 1) 归一化到 API 输入约束（缩放 + letterbox），并把框坐标换算到画布
    canvas, norm_boxes, tf = _normalize_for_api(image, boxes or [])
    canvas_w, canvas_h = tf["canvas_w"], tf["canvas_h"]

    # 2) 画红框（画布副本）
    if norm_boxes:
        draw_boxes(canvas, norm_boxes, with_index=len(norm_boxes) > 1)

    # 3) 尺寸
    if keep_size:
        size_w, size_h = nearest_valid_size(canvas_w, canvas_h)
        size = f"{size_w}x{size_h}"
    else:
        size = "auto"

    # 4) 请求：images 数组 = [目标画布] + 参考图（参考图逐张归一化到输入约束）
    images = [{"image_url": image_to_data_url(canvas)}]
    for ref in (references or []):
        ref_canvas, _, _ = _normalize_for_api(_load_rgb_image(ref), [])
        images.append({"image_url": image_to_data_url(ref_canvas)})
    payload = {
        "model": model,
        "images": images,
        "prompt": prompt,
        "n": 1,
        "size": size,
        "watermark": watermark,
        "prompt_extend": prompt_extend,
        "response_format": "url",
    }
    headers = {
        "Authorization": f"Bearer {api_key or resolve_key()}",
        "Content-Type": "application/json",
    }

    t0 = time.time()
    resp = requests.post(BASE_URL, json=payload, headers=headers, timeout=timeout)
    meta = {"http_status": resp.status_code, "size_used": size,
            "elapsed_s": round(time.time() - t0, 1)}

    if resp.status_code != 200:
        try:
            err = resp.json()
        except ValueError:
            err = {"raw": resp.text[:500]}
        raise RuntimeError(
            f"接口返回 {resp.status_code}: {err}\n"
            f"提示：检查 API Key 是否正确、model 名是否可用、图片是否超长/超宽。")

    data = resp.json()
    item = (data.get("data") or [{}])[0]
    url = item.get("url")
    if url and url.startswith("data:"):
        out = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
    elif url:
        dl = requests.get(url, timeout=timeout)
        dl.raise_for_status()
        out = Image.open(io.BytesIO(dl.content)).convert("RGB")
    else:
        raise RuntimeError(f"响应中未找到图片 url: {data}")

    meta["response"] = data

    # 5) 去补边（两种模式都去，避免返回图带灰边），keep_size 再精确回原分辨率
    pad_l, pad_t = tf["pad_left"], tf["pad_top"]
    if pad_l or pad_t:
        out = out.resize((canvas_w, canvas_h), Image.LANCZOS)
        out = out.crop((pad_l, pad_t, pad_l + tf["nw"], pad_t + tf["nh"]))
    if keep_size and out.size != (orig_w, orig_h):
        out = out.resize((orig_w, orig_h), Image.LANCZOS)

    return np.asarray(out), meta
