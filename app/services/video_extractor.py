"""视频抽帧逻辑"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2

from app.utils.disk import DiskGuard, DiskSpaceError, check_disk_space

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v", ".webm", ".ts"}


def list_videos(video_dir: str | Path) -> list[Path]:
    """列出目录下（非递归）所有视频文件，按文件名排序。"""
    directory = Path(video_dir)
    if not directory.is_dir():
        return []
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    mode: str = "time",
    interval: float = 1.0,
    fmt: str = "jpg",
    progress_callback: Callable[[int], None] | None = None,
    _fraction_callback: Callable[[float], None] | None = None,
) -> dict:
    """从视频中抽帧。

    Args:
      video_path: 视频文件路径
      output_dir: 输出目录
      mode: "time" 按秒抽帧 / "frame" 按帧间隔抽帧
      interval: 间隔（秒或帧数）
      fmt: 输出格式 "jpg" 或 "png"
      progress_callback: 进度回调 0-100

    Returns:
      {"total_frames": int, "fps": float, "duration": float, "extracted": int, "output_dir": Path}
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = total_frames / fps if fps > 0 else 0

    output_dir = Path(output_dir)
    guard = DiskGuard(output_dir, action="抽帧写入")
    output_dir.mkdir(parents=True, exist_ok=True)

    video_name = Path(video_path).stem
    ext = fmt.lower().lstrip(".")
    encode_ext = f".{ext}"

    # 计算多少帧取一帧
    if mode == "time":
        step = max(0.01, int(interval * fps))
    else:
        step = max(1, int(interval))

    # 抽帧
    extracted = 0
    frame_idx = 0
    last_pct = -1

    try:
        while True:
            guard.check()
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                out_path = output_dir / f"{video_name}_{frame_idx:06d}.{ext}"
                # 不用 cv2.imwrite：Windows 上它无法写中文/UNC 路径。
                # imencode + Python open() 支持中文路径与 NAS 共享路径。
                ok, buf = cv2.imencode(encode_ext, frame)
                if not ok:
                    raise RuntimeError(
                        f"写入帧图片失败（图像编码失败）: {out_path}"
                    )
                try:
                    with open(out_path, "wb") as f:
                        f.write(buf.tobytes())
                except OSError as exc:
                    raise RuntimeError(
                        f"写入帧图片失败（可能是磁盘已满或路径不可写）: {out_path}"
                    ) from exc
                extracted += 1
            frame_idx += 1
            if total_frames > 0:
                fraction = frame_idx / total_frames
                pct = int(fraction * 100)
                # 进度只在百分比变化时回调，避免每帧一次跨线程信号
                if pct != last_pct:
                    last_pct = pct
                    if _fraction_callback:
                        _fraction_callback(fraction)
                    elif progress_callback:
                        progress_callback(pct)
    finally:
        cap.release()

    return {
        "total_frames": total_frames,
        "fps": fps,
        "duration": duration,
        "extracted": extracted,
        "output_dir": output_dir,
    }


def extract_frames_batch(
    video_dir: str | Path,
    output_root: str | Path,
    mode: str = "time",
    interval: float = 1.0,
    fmt: str = "jpg",
    progress_callback: Callable[[int], None] | None = None,
    status_callback: Callable[[str], None] | None = None,
) -> dict:
    """批量抽帧：目录下每个视频抽取到 `output_root/<视频名>/` 子文件夹。

    单个视频失败不会中断整批，失败信息记录在返回值 `failed` 中。
    """
    videos = list_videos(video_dir)
    if not videos:
        raise RuntimeError(f"目录中没有找到视频文件: {video_dir}")

    output_root = Path(output_root)
    check_disk_space(output_root, action="批量抽帧写入")
    output_root.mkdir(parents=True, exist_ok=True)

    total = len(videos)
    total_extracted = 0
    failed: list[dict] = []
    details: list[dict] = []

    for idx, video in enumerate(videos):
        sub_dir = output_root / video.stem
        if status_callback:
            status_callback(f"({idx + 1}/{total}) 正在抽帧: {video.name}")

        def _fraction(fraction: float, _idx: int = idx) -> None:
            if progress_callback:
                progress_callback(int((_idx + fraction) / total * 100))

        try:
            result = extract_frames(
                video, sub_dir, mode, interval, fmt, _fraction_callback=_fraction
            )
            total_extracted += result["extracted"]
            details.append({
                "video": video,
                "extracted": result["extracted"],
                "total_frames": result["total_frames"],
                "fps": result["fps"],
                "duration": result["duration"],
                "output_dir": sub_dir,
            })
        except DiskSpaceError:
            # 磁盘空间不足是全局问题，直接中止整批
            raise
        except Exception as exc:
            failed.append({"video": video, "error": str(exc)})

        if progress_callback:
            progress_callback(int((idx + 1) / total * 100))

    return {
        "total_videos": total,
        "extracted": total_extracted,
        "failed": failed,
        "details": details,
        "output_dir": output_root,
    }
