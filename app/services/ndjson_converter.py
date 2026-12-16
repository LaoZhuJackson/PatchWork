"""NDJSON → YOLO 格式转换服务"""
from __future__ import annotations

import asyncio
from pathlib import Path

from app.utils.disk import check_disk_space
from app.utils.ml_boot import ensure_ultralytics_ready


def convert(ndjson_path: str | Path, output_dir: str | Path) -> Path:
    """将 NDJSON 数据集转换为 YOLO 格式。

    Args:
      ndjson_path: NDJSON 文件路径
      output_dir:  输出目录

    Returns:
      生成的 data.yaml 文件路径
    """
    try:
        required = Path(ndjson_path).stat().st_size
    except OSError:
        required = 0
    check_disk_space(output_dir, required, action="转换 NDJSON 数据集")
    ensure_ultralytics_ready()
    from ultralytics.data.converter import convert_ndjson_to_yolo

    return asyncio.run(
        convert_ndjson_to_yolo(
            ndjson_path=Path(ndjson_path),
            output_path=Path(output_dir),
        )
    )


