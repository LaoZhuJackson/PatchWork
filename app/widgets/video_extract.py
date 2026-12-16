"""F8: 视频抽帧面板"""
from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    PushButton, PrimaryPushButton, LineEdit, ProgressBar,
    BodyLabel, StrongBodyLabel, SubtitleLabel,
    ComboBox, CardWidget, RadioButton, DoubleSpinBox,
)

from app.services.video_extractor import extract_frames, extract_frames_batch, list_videos
from app.utils.config import get_float, get_str, set_float, set_str
from app.utils.message import error, info, warning
from app.utils.worker import Worker

from app.utils.logger import get_logger

logger = get_logger(__name__)


class ExtractWorker(Worker):
    """后台抽帧（单文件 / 批量目录）"""

    status = Signal(str)

    def __init__(self, target_path: str, output_dir: str, mode: str, interval: float,
                 fmt: str, batch: bool = False) -> None:
        super().__init__()
        self.target_path = target_path
        self.output_dir = output_dir
        self.mode = mode
        self.interval = interval
        self.fmt = fmt
        self.batch = batch

    def do_work(self) -> dict:
        if self.batch:
            result = extract_frames_batch(
                self.target_path,
                self.output_dir,
                self.mode,
                self.interval,
                self.fmt,
                progress_callback=lambda p: self.progress.emit(p),
                status_callback=lambda s: self.status.emit(s),
            )
            result["batch"] = True
            return result
        result = extract_frames(
            self.target_path,
            self.output_dir,
            self.mode,
            self.interval,
            self.fmt,
            progress_callback=lambda p: self.progress.emit(p),
        )
        result["batch"] = False
        return result


class VideoExtractPanel(QWidget):
    """视频抽帧面板"""

    status_message = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("video_extract_panel")
        self._worker: ExtractWorker | None = None

        self._video_total: int = 0
        self._video_fps: float = 0.0
        self._batch_videos = 0

        # 单文件/批量 各自记住的路径
        self._single_video = ""
        self._batch_dir = ""

        self._setup_ui()
        self._load_settings()

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._shutdown_worker)

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 24, 24, 24)

        # ---- 标题 ----
        layout.addWidget(SubtitleLabel("视频抽帧"))

        # ---- 路径设置 ----
        layout.addWidget(StrongBodyLabel("路径设置"))
        path_card = CardWidget()
        path_form = QFormLayout(path_card)

        target_row = QHBoxLayout()
        self.single_radio = RadioButton("单文件")
        self.batch_radio = RadioButton("批量目录")
        self.single_radio.setChecked(True)
        self._target_group = QButtonGroup(self)
        self._target_group.addButton(self.single_radio, 0)
        self._target_group.addButton(self.batch_radio, 1)
        self._target_group.buttonClicked.connect(self._on_target_mode_changed)
        target_row.addWidget(self.single_radio)
        target_row.addWidget(self.batch_radio)
        target_row.addStretch()
        path_form.addRow(BodyLabel("抽帧模式:"), target_row)

        video_row = QHBoxLayout()
        self.video_edit = LineEdit()
        self.video_edit.setPlaceholderText("选择视频文件...")
        self.video_edit.setReadOnly(True)
        self.video_btn = PushButton("📄")
        self.video_btn.clicked.connect(self._browse_video)
        video_row.addWidget(self.video_edit, 1)
        video_row.addWidget(self.video_btn)
        self.video_label = BodyLabel("视频文件:")
        path_form.addRow(self.video_label, video_row)

        out_row = QHBoxLayout()
        self.out_edit = LineEdit()
        self.out_edit.setPlaceholderText("选择输出目录...")
        self.out_btn = PushButton("📁")
        self.out_btn.clicked.connect(self._browse_out)
        out_row.addWidget(self.out_edit, 1)
        out_row.addWidget(self.out_btn)
        self.out_label = BodyLabel("输出目录:")
        path_form.addRow(self.out_label, out_row)

        layout.addWidget(path_card)

        # ---- 视频信息 ----
        self.video_info = BodyLabel("")
        layout.addWidget(self.video_info)

        # ---- 抽帧设置 ----
        layout.addWidget(StrongBodyLabel("抽帧设置"))
        mode_card = CardWidget()
        mode_layout = QVBoxLayout(mode_card)

        # 模式选择
        mode_row = QHBoxLayout()
        self.time_radio = RadioButton("按时间间隔")
        self.frame_radio = RadioButton("按帧间隔")
        self.time_radio.setChecked(True)
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self.time_radio, 0)
        self._mode_group.addButton(self.frame_radio, 1)
        self._mode_group.buttonClicked.connect(self._on_mode_changed)
        mode_row.addWidget(self.time_radio)
        mode_row.addWidget(self.frame_radio)
        mode_row.addStretch()
        mode_layout.addLayout(mode_row)

        # 间隔设置
        interval_row = QHBoxLayout()
        interval_row.addWidget(BodyLabel("间隔:"))
        self.interval_spin = DoubleSpinBox()
        self.interval_spin.setRange(0.1, 9999.0)
        self.interval_spin.setSingleStep(0.1)
        self.interval_spin.setDecimals(1)
        self.interval_spin.setValue(1.0)
        self.interval_spin.valueChanged.connect(self._on_interval_changed)
        interval_row.addWidget(self.interval_spin)
        self.interval_unit = BodyLabel("秒")
        interval_row.addWidget(self.interval_unit)
        interval_row.addStretch()
        mode_layout.addLayout(interval_row)

        # 输出格式
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(BodyLabel("输出格式:"))
        self.fmt_combo = ComboBox()
        self.fmt_combo.addItems(["jpg", "png"])
        self.fmt_combo.currentTextChanged.connect(
            lambda v: (set_str("extract_format", v), self._update_estimate())
        )
        fmt_row.addWidget(self.fmt_combo)
        fmt_row.addStretch()
        mode_layout.addLayout(fmt_row)

        # 预估产出
        self.estimate_label = BodyLabel("")
        mode_layout.addWidget(self.estimate_label)

        layout.addWidget(mode_card)

        # ---- 执行 ----
        self.extract_btn = PrimaryPushButton("开始抽帧")
        self.extract_btn.clicked.connect(self._on_extract)
        layout.addWidget(self.extract_btn, alignment=Qt.AlignmentFlag.AlignRight)

        self.status_label = BodyLabel("")
        layout.addWidget(self.status_label)

        self.progress = ProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        layout.addStretch()

    # ---- 单文件 / 批量 切换 ----

    def _is_batch(self) -> bool:
        return self._target_group.checkedId() == 1

    def _on_target_mode_changed(self) -> None:
        batch = self._is_batch()
        set_str("extract_target_mode", "batch" if batch else "single")

        if batch:
            self.video_label.setText("视频目录:")
            self.out_label.setText("输出根目录:")
            self.video_edit.setPlaceholderText("选择视频所在目录...")
            self.video_btn.setText("📁")
            self._single_video = self.video_edit.text().strip() or self._single_video
            self.video_edit.setText(self._batch_dir)
            self.video_info.setText("")
            self._batch_videos = 0
            self._update_estimate()
            if self._batch_dir:
                self._scan_batch_dir(self._batch_dir)
        else:
            self.video_label.setText("视频文件:")
            self.out_label.setText("输出目录:")
            self.video_edit.setPlaceholderText("选择视频文件...")
            self.video_btn.setText("📄")
            self._batch_dir = self.video_edit.text().strip() or self._batch_dir
            self.video_edit.setText(self._single_video)
            if self._single_video and Path(self._single_video).is_file():
                self._load_video(self._single_video)
            else:
                self.video_info.setText("")
                self._video_total = 0
                self._video_fps = 0.0
                self._update_estimate()

    # ---- 预估 ----

    def _update_estimate(self) -> None:
        if self._is_batch():
            if self._batch_videos > 0:
                self.estimate_label.setText(
                    f"共 {self._batch_videos} 个视频，每个视频输出到输出根目录下的同名子文件夹"
                )
            else:
                self.estimate_label.setText("")
            return

        if self._video_total <= 0 or self._video_fps <= 0:
            self.estimate_label.setText("")
            return

        mode = "frame" if self._mode_group.checkedId() == 1 else "time"
        interval = self.interval_spin.value()

        if mode == "time":
            step = max(1, int(interval * self._video_fps))
        else:
            step = max(1, int(interval))

        estimated = math.ceil(self._video_total / step)
        self.estimate_label.setText(
            f"预计产出: {estimated} 张 ({self.fmt_combo.currentText().upper()})"
        )

    # ---- 模式/间隔变更 ----

    def _on_mode_changed(self) -> None:
        mode = "frame" if self._mode_group.checkedId() == 1 else "time"
        set_str("extract_mode", mode)

        self.interval_spin.blockSignals(True)

        if mode == "time":
            self.interval_unit.setText("秒")
            self.interval_spin.setRange(0.1, 9999.0)
            self.interval_spin.setSingleStep(0.1)
            self.interval_spin.setDecimals(1)
            self.interval_spin.setValue(get_float("extract_time_interval", 1.0))
        else:
            self.interval_unit.setText("帧")
            self.interval_spin.setRange(1.0, 9999.0)
            self.interval_spin.setSingleStep(1.0)
            self.interval_spin.setDecimals(0)
            self.interval_spin.setValue(get_float("extract_frame_interval", 5.0))

        self.interval_spin.blockSignals(False)
        self._update_estimate()

    def _on_interval_changed(self, value: float) -> None:
        mode = "frame" if self._mode_group.checkedId() == 1 else "time"
        if mode == "time":
            set_float("extract_time_interval", value)
        else:
            set_float("extract_frame_interval", value)
        self._update_estimate()

    # ---- 路径 ----

    def _browse_video(self) -> None:
        if self._is_batch():
            path = QFileDialog.getExistingDirectory(
                self, "选择视频目录", self.video_edit.text()
            )
            if not path:
                return
            self.video_edit.setText(path)
            self._batch_dir = path
            set_str("extract_video_dir", path)
            self._scan_batch_dir(path)
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", self.video_edit.text(),
            "Video Files (*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.m4v *.webm *.ts);;All Files (*)"
        )
        if not path:
            return
        self.video_edit.setText(path)
        self._single_video = path
        set_str("extract_video_path", path)
        self._load_video(path)

    def _browse_out(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "选择输出目录", self.out_edit.text()
        )
        if path:
            self.out_edit.setText(path)
            set_str("extract_output_dir", path)

    def _scan_batch_dir(self, path: str) -> None:
        videos = list_videos(path)
        self._batch_videos = len(videos)
        if videos:
            preview = "、".join(v.name for v in videos[:3])
            more = f" 等 {len(videos)} 个" if len(videos) > 3 else ""
            self.video_info.setText(f"共找到 {len(videos)} 个视频: {preview}{more}")
        elif Path(path).is_dir():
            self.video_info.setText("⚠ 目录中没有找到视频文件")
        else:
            self.video_info.setText("⚠ 目录不存在")
        self._update_estimate()

    def _load_video(self, path: str) -> None:
        import cv2
        cap = cv2.VideoCapture(path)
        if cap.isOpened():
            self._video_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self._video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            duration = self._video_total / self._video_fps if self._video_fps > 0 else 0
            self.video_info.setText(
                f"总帧数: {self._video_total}  |  FPS: {self._video_fps:.1f}  |  时长: {duration:.1f}s"
            )
            cap.release()
        else:
            self.video_info.setText("⚠ 无法读取视频信息")
            self._video_total = 0
            self._video_fps = 0.0
        self._update_estimate()

    # ---- 抽帧 ----

    def _on_extract(self) -> None:
        target = self.video_edit.text().strip()
        out = self.out_edit.text().strip()
        batch = self._is_batch()

        if batch:
            if not target or not Path(target).is_dir():
                warning("错误", "请选择有效的视频目录", self)
                return
        else:
            if not target or not Path(target).is_file():
                warning("错误", "请选择有效的视频文件", self)
                return
        if not out:
            warning("错误", "请选择输出目录", self)
            return

        if self._worker is not None and self._worker.isRunning():
            warning("提示", "抽帧正在进行中，请等待完成", self)
            return

        mode = "frame" if self._mode_group.checkedId() == 1 else "time"
        interval = float(self.interval_spin.value())
        fmt = self.fmt_combo.currentText()

        if mode == "time":
            set_float("extract_time_interval", interval)
        else:
            set_float("extract_frame_interval", interval)

        self.extract_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.status_label.setText("正在抽帧..." if not batch else "正在批量抽帧...")
        self._set_inputs_enabled(False)

        self._worker = ExtractWorker(target, out, mode, interval, fmt, batch=batch)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.progress.connect(self.progress.setValue)
        self._worker.status.connect(self.status_label.setText)
        self._worker.start()

    def _set_inputs_enabled(self, enabled: bool) -> None:
        """抽帧期间禁用输入控件，防止嵌套对话框"""
        self.single_radio.setEnabled(enabled)
        self.batch_radio.setEnabled(enabled)
        self.video_edit.setEnabled(enabled)
        self.video_btn.setEnabled(enabled)
        self.out_edit.setEnabled(enabled)
        self.out_btn.setEnabled(enabled)
        self.time_radio.setEnabled(enabled)
        self.frame_radio.setEnabled(enabled)
        self.interval_spin.setEnabled(enabled)
        self.fmt_combo.setEnabled(enabled)

    def _on_finished(self, result: dict) -> None:
        self._set_inputs_enabled(True)
        self.extract_btn.setEnabled(True)
        self.progress.setVisible(False)

        if result.get("batch"):
            failed = result.get("failed", [])
            self.status_label.setText(
                f"✅ 批量完成！{result['total_videos']} 个视频，共抽取 {result['extracted']} 帧"
                f" → {result['output_dir']}"
            )
            lines = [
                f"视频数量: {result['total_videos']}",
                f"成功: {len(result.get('details', []))}",
                f"失败: {len(failed)}",
                f"共抽取: {result['extracted']} 帧",
                f"输出根目录: {result['output_dir']}",
            ]
            if failed:
                lines.append("")
                lines.append("失败列表:")
                for item in failed[:10]:
                    lines.append(f"  {item['video'].name}: {item['error']}")
                if len(failed) > 10:
                    lines.append(f"  ... 另有 {len(failed) - 10} 个")
            info("批量抽帧完成", "\n".join(lines), self)
            return

        self.status_label.setText(
            f"✅ 完成！共抽取 {result['extracted']} 帧 → {result['output_dir']}"
        )
        info(
            "抽帧完成",
            f"总帧数: {result['total_frames']}\n"
            f"FPS: {result['fps']:.1f}\n"
            f"时长: {result['duration']:.1f}s\n"
            f"抽取: {result['extracted']} 帧\n"
            f"输出: {result['output_dir']}",
            self,
        )

    def _on_error(self, err_msg: str) -> None:
        self._set_inputs_enabled(True)
        self.extract_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.status_label.setText("❌ 抽帧失败")
        error("抽帧失败", err_msg, self)

    def _shutdown_worker(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.terminate()
            self._worker.wait(2000)

    # ---- 持久化 ----

    def _load_settings(self) -> None:
        self._single_video = get_str("extract_video_path")
        self._batch_dir = get_str("extract_video_dir")
        self.out_edit.setText(get_str("extract_output_dir"))

        fmt = get_str("extract_format", "jpg")
        self.fmt_combo.setCurrentText(fmt)

        mode = get_str("extract_mode", "time")
        if mode == "frame":
            self.frame_radio.setChecked(True)
        else:
            self.time_radio.setChecked(True)
        self._on_mode_changed()

        target_mode = get_str("extract_target_mode", "single")
        if target_mode == "batch":
            self.batch_radio.setChecked(True)
            self._on_target_mode_changed()
        else:
            self.single_radio.setChecked(True)
            if self._single_video:
                self.video_edit.setText(self._single_video)
                if Path(self._single_video).is_file():
                    self._load_video(self._single_video)

        self._update_estimate()
