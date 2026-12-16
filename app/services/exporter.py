"""ONNX 导出服务：封装 ultralytics model.export"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from app.utils.disk import check_disk_space
from app.utils.logger import get_logger
from app.utils.ml_boot import ensure_ultralytics_ready

logger = get_logger(__name__)

class ONNXExporter:
    """YOLO → ONNX 导出器"""

    def __init__(self) -> None:
        self._model = None

    def export(self, model_path: str | Path, output_dir: str | Path | None = None, imgsz: int | None = None,
               simplify: bool = True, dynamic: bool = True,
               progress_callback: Callable[[int], None] | None = None) -> Path:
        """导出 ONNX 模型（在后台线程中调用）"""
        ensure_ultralytics_ready()
        from ultralytics import YOLO

        self._model = YOLO(str(model_path))

        overrides = self._model.overrides
        i = overrides.get("imgsz", 640)
        if isinstance(imgsz, (list, tuple)):
            i = imgsz[0]
        logger.info(f"模型中获取到的imgsz: {i}")
        if imgsz == 0:
            imgsz = i

        # 磁盘保护：导出 ONNX 预计占用约模型文件 2 倍空间
        try:
            est_size = Path(model_path).stat().st_size * 2
        except OSError:
            est_size = 0
        check_disk_space(
            output_dir or Path.cwd(),
            est_size,
            action="导出 ONNX 模型",
        )

        # 如果指定了输出目录，先 cd 进去（ultralytics export 输出到 CWD）
        cwd = os.getcwd()
        try:
            if output_dir:
                os.chdir(str(output_dir))

            if progress_callback:
                progress_callback(10)
            export_path = self._model.export(
                format="onnx",
                imgsz = imgsz,
                simplify = simplify,
                dynamic = dynamic,
                verbose = False
            )

            if progress_callback:
                progress_callback(90)

            # export() 返回导出文件的路径（可能是 str 或 Path）
            result = Path(export_path) if isinstance(export_path, str) else export_path
            if not result.is_absolute():
                result = Path.cwd() / result
            if progress_callback:
                progress_callback(100)

            return result
        finally:
            os.chdir(cwd)


