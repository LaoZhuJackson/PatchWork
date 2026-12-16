"""延迟初始化 ML 运行时（只在真正加载模型前调用）。

启动时不再顶层 import ultralytics / torch / albumentations：
- albumentations 1.x → 2.x 兼容 shim 移到首次用模型之前安装
- ultralytics 下载目录统一到项目 ``models/`` 也在这里设置
两个函数均为幂等，重复调用无额外开销。
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

_shim_done = False
_ultralytics_done = False


def _project_models_dir() -> Path:
    # app/utils/ml_boot.py -> 项目根目录
    return Path(__file__).resolve().parents[2] / "models"


def ensure_albumentations_shim() -> None:
    """安装 albumentations 旧路径 shim（幂等）。"""
    global _shim_done
    if _shim_done:
        return
    _shim_done = True

    _OLD = "albumentations.augmentations.transforms"
    if _OLD in sys.modules:
        return
    try:
        __import__(_OLD)
    except ImportError:
        try:
            import albumentations as A  # noqa: F811
        except ImportError:
            return  # albumentations 没装，无需 shim
        # 注册父模块
        _parent = "albumentations.augmentations"
        if _parent not in sys.modules:
            sys.modules[_parent] = types.ModuleType(_parent)
        # 创建 shim：从新版导入路径收集所有类名，挂到旧路径
        _shim = types.ModuleType(_OLD)
        _shim.__all__ = []
        for _src in (A, A.core):
            for _name in dir(_src):
                if _name and _name[0].isupper():
                    setattr(_shim, _name, getattr(_src, _name))
                    _shim.__all__.append(_name)
        sys.modules[_OLD] = _shim


def ensure_ultralytics_ready() -> None:
    """安装 shim 并把 ultralytics 下载目录统一到项目 ``models/``（幂等）。"""
    global _ultralytics_done
    ensure_albumentations_shim()
    if _ultralytics_done:
        return
    _ultralytics_done = True
    try:
        from ultralytics import settings as ultralytics_settings
    except ImportError:
        return
    models_dir = _project_models_dir()
    try:
        models_dir.mkdir(exist_ok=True)
    except OSError:
        pass
    try:
        ultralytics_settings.update(weights_dir=str(models_dir))
    except Exception:  # noqa: BLE001 - 设置失败不应阻塞模型加载
        pass
