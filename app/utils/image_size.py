"""只读文件头获取图片尺寸，避免为了宽高整张解码。"""
from __future__ import annotations

from pathlib import Path


def read_image_size(path: str | Path) -> tuple[int, int] | None:
    """返回 ``(width, height)``；无法读取时返回 None。

    先用 Pillow 只读文件头（``Image.open`` 是惰性的，不会解码像素），
    Pillow 不支持的格式再回退到 OpenCV 完整解码。
    """
    try:
        from PIL import Image

        with Image.open(str(path)) as im:
            w, h = im.size
        if w > 0 and h > 0:
            return int(w), int(h)
    except Exception:  # noqa: BLE001
        pass

    try:
        import cv2
        import numpy as np

        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is not None:
            h, w = img.shape[:2]
            if w > 0 and h > 0:
                return int(w), int(h)
    except Exception:  # noqa: BLE001
        pass
    return None
