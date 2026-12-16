"""磁盘写入保护工具。

所有会向磁盘写文件的流程在写入前调用 `check_disk_space()` 或使用
`DiskGuard` 做周期检查，避免磁盘写满后出现半截文件/静默失败。

约定：
- 始终保留 `DEFAULT_RESERVE_BYTES`（默认 256 MB）的安全余量；
- 需要的空间 = 本次写入预计产生的字节数；
- 剩余空间 < 安全余量 + 需要空间 时抛出 `DiskSpaceError`。
"""
from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path
from typing import Iterable

# 写入时必须保留的安全余量（默认 256 MiB）
DEFAULT_RESERVE_BYTES = 256 * 1024 * 1024
# DiskGuard 周期检查间隔（秒）
DEFAULT_CHECK_INTERVAL = 1.0


class DiskSpaceError(RuntimeError):
    """磁盘剩余空间不足，写入操作被中止。"""


def format_bytes(num: int | float) -> str:
    """把字节数格式化为易读字符串。"""
    value = float(max(0.0, num))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"


def _existing_dir(path: str | Path) -> Path:
    """找到目标路径最近的存在目录（用于查询所在磁盘剩余空间）。"""
    p = Path(path)
    try:
        if p.exists():
            return p if p.is_dir() else p.parent
        for parent in p.parents:
            if parent.exists():
                return parent
    except OSError:
        pass
    return Path.cwd()


def get_free_space(path: str | Path) -> int | None:
    """返回目标路径所在磁盘的剩余字节数；无法获取时返回 None。"""
    try:
        return int(shutil.disk_usage(_existing_dir(path)).free)
    except OSError:
        return None


def check_disk_space(
    path: str | Path,
    required_bytes: int = 0,
    *,
    reserve_bytes: int | None = None,
    action: str = "写入",
) -> None:
    """检查目标磁盘剩余空间是否足够，不足时抛出 DiskSpaceError。

    Args:
        path: 目标写入路径/目录（不存在时按其最近存在的父目录所在磁盘检查）
        required_bytes: 本次操作预计需要的字节数
        reserve_bytes: 需要保留的安全余量，None 使用默认 256 MB
        action: 操作描述，用于错误提示
    """
    reserve = DEFAULT_RESERVE_BYTES if reserve_bytes is None else max(0, int(reserve_bytes))
    required = max(0, int(required_bytes))
    free = get_free_space(path)
    if free is None:
        return
    if free >= reserve + required:
        return
    avail = max(0, free - reserve)
    raise DiskSpaceError(
        f"磁盘空间不足，无法{action}。\n"
        f"目标路径: {path}\n"
        f"本次至少需要: {format_bytes(required)}"
        f"（另需保留安全余量 {format_bytes(reserve)}）\n"
        f"当前剩余空间: {format_bytes(free)}\n"
        f"可用空间: {format_bytes(avail)}\n"
        f"请清理该磁盘空间后重试。"
    )


class DiskGuard:
    """循环写入场景的周期磁盘检查器。

    进入时立即检查一次；循环中调用 `check()` 按时间间隔（默认 1 秒）
    检查剩余空间，磁盘告急时抛出 DiskSpaceError 中止任务。
    """

    def __init__(
        self,
        path: str | Path,
        *,
        required_bytes: int = 0,
        reserve_bytes: int | None = None,
        action: str = "写入",
        interval: float = DEFAULT_CHECK_INTERVAL,
    ) -> None:
        self.path = Path(path)
        self.reserve_bytes = reserve_bytes
        self.action = action
        self.interval = max(0.0, float(interval))
        self._last = 0.0
        # 首次检查（立即执行）
        check_disk_space(
            self.path,
            required_bytes,
            reserve_bytes=self.reserve_bytes,
            action=self.action,
        )
        self._last = time.monotonic()

    def check(self, required_bytes: int = 0, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last) < self.interval:
            return
        check_disk_space(
            self.path,
            required_bytes,
            reserve_bytes=self.reserve_bytes,
            action=self.action,
        )
        self._last = time.monotonic()


def total_size(paths: Iterable[str | Path]) -> int:
    """估算一组文件/目录占用字节数（用于复制类操作的空间预估）。"""
    total = 0
    for p in paths:
        path = Path(p)
        try:
            if path.is_file():
                total += path.stat().st_size
            elif path.is_dir():
                for f in path.rglob("*"):
                    if f.is_file():
                        try:
                            total += f.stat().st_size
                        except OSError:
                            pass
        except OSError:
            pass
    return total


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    action: str = "写入文件",
) -> None:
    """带磁盘检查的原子文本写入（先写临时文件再替换，避免半截文件）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode(encoding)
    required = len(data)
    try:
        if p.exists():
            required += p.stat().st_size
    except OSError:
        pass
    check_disk_space(p, required, action=action)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(text, encoding=encoding)
        tmp.replace(p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_bytes(
    path: str | Path,
    data: bytes,
    *,
    action: str = "写入文件",
) -> None:
    """带磁盘检查的原子二进制写入。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    required = len(data)
    try:
        if p.exists():
            required += p.stat().st_size
    except OSError:
        pass
    check_disk_space(p, required, action=action)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
