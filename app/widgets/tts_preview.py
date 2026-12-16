"""TTS 试听面板

功能：
  - 选择模型根目录（默认 I:\\work\\project\\mywork\\tts-models），自动扫描子目录模型
  - 选择音色模型，查看语种 / 采样率 / 后端信息
  - 输入试听文本、切换粤语、调整语速
  - 后台线程合成（首次加载模型较慢，后续复用缓存的引擎）
  - 试听记录按「音色 | 时长 | 速度 | RTF | 播放按钮 | ✕ 删除」逐条展示，
    新记录追加在下方，可重复播放 / 停止 / 删除
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QApplication, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CardWidget,
    CheckBox,
    ComboBox,
    FluentIcon as FIF,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    ScrollArea,
    Slider,
    StrongBodyLabel,
    SubtitleLabel,
    ToolButton,
)

from app.services.tts import (
    DEFAULT_MODEL_ROOT,
    TtsModel,
    TtsResult,
    create_tts_engine,
    scan_tts_models,
    synthesize_to_wav,
)
from app.utils.config import get_bool, get_float, get_str, set_bool, set_float, set_str
from app.utils.logger import get_logger
from app.utils.message import error
from app.utils.worker import Worker
from app.widgets.path_browser import PathBrowser

logger = get_logger(__name__)


def _unlink_wav(path: Path, retry: bool = True) -> None:
    """尽力删除临时 WAV；播放器可能短暂占用文件，失败后延时重试一次。"""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        if retry:
            QTimer.singleShot(800, lambda p=path: _unlink_wav(p, retry=False))


class TtsSynthWorker(Worker):
    """后台合成一段试听语音并写 WAV。"""

    def __init__(
        self,
        model: TtsModel,
        text: str,
        speed: float,
        lang: str,
        stable: bool,
        cached_engine=None,
    ) -> None:
        super().__init__()
        self.setTerminationEnabled(True)
        self.model = model
        self.text = text
        self.speed = speed
        self.lang = lang
        self.stable = stable
        self.cached_engine = cached_engine

    def do_work(self) -> dict:
        engine = self.cached_engine
        if engine is None:
            engine = create_tts_engine(self.model, stable=self.stable)
        result = synthesize_to_wav(
            engine,
            self.model,
            self.text,
            speed=self.speed,
            lang=self.lang,
        )
        return {
            "result": result,
            "engine": engine,
            "model_dir": str(self.model.model_dir),
            "stable": self.stable,
        }


class TtsPreviewPanel(QWidget):
    """TTS 试听面板"""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("tts_preview_panel")

        self._models: list[TtsModel] = []
        self._syncing_model = False
        self._busy = False
        self._engine = None
        self._engine_key: str | None = None
        self._worker: TtsSynthWorker | None = None
        self._history_rows: list[dict] = []
        self._playing_info: dict | None = None
        self._scroll_to_bottom_pending = False

        self._setup_ui()
        self._setup_player()
        self._load_settings()

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._shutdown_worker)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 24, 24, 24)

        layout.addWidget(SubtitleLabel("TTS 试听"))

        # ---- 模型设置 ----
        model_card = CardWidget()
        mv = QVBoxLayout(model_card)
        mv.setContentsMargins(12, 10, 12, 10)
        mv.setSpacing(8)

        root_row = QHBoxLayout()
        root_label = BodyLabel("模型目录:")
        root_label.setFixedWidth(80)
        root_row.addWidget(root_label)
        self.root_browser = PathBrowser(
            label="",
            mode="dir",
            placeholder="选择 TTS 模型根目录...",
            config_key="tts_model_root",
        )
        self.root_browser.path_changed.connect(self._on_root_changed)
        root_row.addWidget(self.root_browser, 1)
        mv.addLayout(root_row)

        opt_row = QHBoxLayout()
        model_label = BodyLabel("选择模型:")
        model_label.setFixedWidth(80)
        opt_row.addWidget(model_label)
        self.model_combo = ComboBox()
        self.model_combo.setMinimumWidth(260)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        opt_row.addWidget(self.model_combo, 1)

        self.refresh_btn = PushButton("刷新")
        self.refresh_btn.setToolTip("重新扫描模型目录")
        self.refresh_btn.clicked.connect(self._scan_root)
        opt_row.addWidget(self.refresh_btn)

        opt_row.addSpacing(8)
        self.yue_check = CheckBox("粤语")
        self.yue_check.setToolTip("勾选使用粤语（粤拼）合成")
        self.yue_check.toggled.connect(self._on_yue_toggled)
        opt_row.addWidget(self.yue_check)

        opt_row.addSpacing(8)
        opt_row.addWidget(BodyLabel("语速:"))
        self.speed_slider = Slider()
        self.speed_slider.setOrientation(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(50, 200)
        self.speed_slider.setSingleStep(5)
        self.speed_slider.setPageStep(10)
        self.speed_slider.setFixedWidth(170)
        self.speed_slider.valueChanged.connect(self._on_speed_changed)
        opt_row.addWidget(self.speed_slider)
        self.speed_label = BodyLabel("1.00x")
        self.speed_label.setFixedWidth(46)
        opt_row.addWidget(self.speed_label)
        mv.addLayout(opt_row)

        self.model_info = BodyLabel("")
        self.model_info.setWordWrap(True)
        mv.addWidget(self.model_info)

        layout.addWidget(model_card)

        # ---- 试听文本 ----
        text_card = CardWidget()
        tv = QVBoxLayout(text_card)
        tv.setContentsMargins(12, 10, 12, 10)
        tv.setSpacing(8)

        self.text_edit = PlainTextEdit()
        self.text_edit.setPlaceholderText(
            "输入要试听的文本（支持中英文；长文本会按句切分后合成）..."
        )
        self.text_edit.setFixedHeight(110)
        tv.addWidget(self.text_edit)

        action_row = QHBoxLayout()
        self.synth_btn = PrimaryPushButton(FIF.PLAY, "试听")
        self.synth_btn.setToolTip("合成并播放试听语音")
        self.synth_btn.clicked.connect(self._on_synth_clicked)
        action_row.addWidget(self.synth_btn)
        action_row.addSpacing(8)
        self.stable_check = CheckBox("固定结果")
        self.stable_check.setChecked(True)
        self.stable_check.setToolTip(
            "开启：固定 Matcha 的随机噪声（保持正常音质，不关闭噪声），\n"
            "同一文本/模型/语速每次生成完全一致；\n"
            "关闭：每次重新采样随机噪声，保留自然韵律变化（每次略有不同）"
        )
        self.stable_check.toggled.connect(self._on_stable_toggled)
        action_row.addWidget(self.stable_check)
        action_row.addSpacing(8)
        self.status_label = BodyLabel("")
        action_row.addWidget(self.status_label, 1)
        tv.addLayout(action_row)

        layout.addWidget(text_card)

        # ---- 试听记录 ----
        history_header = QHBoxLayout()
        history_header.addWidget(StrongBodyLabel("试听记录"))
        history_header.addStretch()
        self.clear_btn = PushButton("清空记录")
        self.clear_btn.setEnabled(False)
        self.clear_btn.clicked.connect(self._clear_history)
        history_header.addWidget(self.clear_btn)
        layout.addLayout(history_header)

        self.history_scroll = ScrollArea()
        self.history_scroll.setWidgetResizable(True)
        self.history_scroll.setMinimumHeight(180)
        self.history_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.history_scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            "QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        self.history_scroll.viewport().setStyleSheet("background: transparent;")

        self.history_container = QWidget()
        self._history_layout = QVBoxLayout(self.history_container)
        self._history_layout.setContentsMargins(0, 0, 0, 0)
        self._history_layout.setSpacing(6)
        self.empty_label = BodyLabel("暂无试听记录")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setContentsMargins(0, 24, 0, 24)
        self._history_layout.addWidget(self.empty_label)
        self._history_layout.addStretch(1)
        self.history_scroll.setWidget(self.history_container)
        self.history_scroll.verticalScrollBar().rangeChanged.connect(
            self._on_history_range_changed
        )
        self._scroll_reset_timer = QTimer(self)
        self._scroll_reset_timer.setSingleShot(True)
        self._scroll_reset_timer.setInterval(150)
        self._scroll_reset_timer.timeout.connect(self._clear_scroll_pending)

        layout.addWidget(self.history_scroll, 1)

    def _setup_player(self) -> None:
        self._player = QMediaPlayer(self)
        self._audio_output = QAudioOutput(self)
        self._audio_output.setVolume(0.9)
        self._player.setAudioOutput(self._audio_output)
        self._player.mediaStatusChanged.connect(self._on_media_status)
        self._player.errorOccurred.connect(self._on_player_error)

    # ------------------------------------------------------------------
    # 模型扫描 / 选择
    # ------------------------------------------------------------------

    def _on_root_changed(self, path: str) -> None:
        self._scan_root()

    def _scan_root(self) -> None:
        root = self.root_browser.path.strip()
        self._models = scan_tts_models(root) if root else []

        self._syncing_model = True
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for m in self._models:
            self.model_combo.addItem(m.display_name, userData=m.dir_name)
        saved = get_str("tts_model", "")
        idx = self.model_combo.findData(saved) if saved else -1
        if idx < 0 and self._models:
            idx = 0
        self.model_combo.setCurrentIndex(idx if idx >= 0 else -1)
        self.model_combo.blockSignals(False)
        self._syncing_model = False

        self._on_model_changed(idx if idx >= 0 else -1)

    def _selected_model(self) -> TtsModel | None:
        idx = self.model_combo.currentIndex()
        if 0 <= idx < len(self._models):
            return self._models[idx]
        return None

    def _on_model_changed(self, index: int) -> None:
        if self._syncing_model:
            return
        model = (
            self._models[index]
            if 0 <= index < len(self._models)
            else None
        )
        if model is None:
            self._engine = None
            self._engine_key = None
            self.model_info.setText(
                "未找到有效的 TTS 模型（目录下需包含带 voice.json 的音色子目录）"
            )
            self.yue_check.blockSignals(True)
            self.yue_check.setChecked(False)
            self.yue_check.setEnabled(False)
            self.yue_check.setToolTip("未选择模型")
            self.yue_check.blockSignals(False)
            self._update_synth_enabled()
            return

        key = str(model.model_dir)
        if key != self._engine_key:
            # 切换模型后释放旧引擎，避免多个大模型同时占内存
            self._engine = None
            self._engine_key = None

        set_str("tts_model", model.dir_name)
        self._configure_yue(model)
        self._show_model_info(model)
        self._update_synth_enabled()

    def _configure_yue(self, model: TtsModel) -> None:
        self.yue_check.blockSignals(True)
        if model.yue_only:
            self.yue_check.setChecked(True)
            self.yue_check.setEnabled(False)
            self.yue_check.setToolTip("该模型为粤语专用")
        elif model.supports_yue:
            self.yue_check.setChecked(get_bool("tts_yue", False))
            self.yue_check.setEnabled(True)
            self.yue_check.setToolTip("勾选使用粤语（粤拼）；取消使用普通话")
        else:
            self.yue_check.setChecked(False)
            self.yue_check.setEnabled(False)
            self.yue_check.setToolTip("该模型不支持粤语")
        if self._is_busy():
            self.yue_check.setEnabled(False)
        self.yue_check.blockSignals(False)

    def _show_model_info(self, model: TtsModel) -> None:
        backend = "onnx 自建前端" if model.use_custom_engine else "sherpa-onnx"
        langs = " / ".join(model.languages)
        self.model_info.setText(
            f"音色：{model.name}  ｜  语种：{langs}  ｜  "
            f"采样率：{model.sample_rate} Hz  ｜  引擎：{backend}  ｜  "
            f"默认语速：{model.default_speed:.2f}x"
        )

    def _on_yue_toggled(self, checked: bool) -> None:
        set_bool("tts_yue", checked)

    def _on_stable_toggled(self, checked: bool) -> None:
        set_bool("tts_stable", checked)
        # 随机噪声强度在引擎加载时生效，切换后丢弃已加载引擎
        self._engine = None
        self._engine_key = None

    def _on_speed_changed(self, value: int) -> None:
        speed = value / 100.0
        self.speed_label.setText(f"{speed:.2f}x")
        set_float("tts_speed", speed)

    def _current_speed(self) -> float:
        return self.speed_slider.value() / 100.0

    # ------------------------------------------------------------------
    # 合成
    # ------------------------------------------------------------------

    def _is_busy(self) -> bool:
        return self._busy

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.root_browser.setEnabled(not busy)
        self.model_combo.setEnabled(not busy)
        self.refresh_btn.setEnabled(not busy)
        self.speed_slider.setEnabled(not busy)
        self.stable_check.setEnabled(not busy)
        self.text_edit.setEnabled(not busy)
        if busy:
            self.yue_check.setEnabled(False)
        else:
            model = self._selected_model()
            self.yue_check.setEnabled(
                model is not None
                and model.supports_yue
                and not model.yue_only
            )
        self.synth_btn.setText("合成中..." if busy else "试听")
        self._update_synth_enabled()

    def _update_synth_enabled(self) -> None:
        self.synth_btn.setEnabled(
            self._selected_model() is not None and not self._busy
        )

    def _on_synth_clicked(self) -> None:
        if self._is_busy():
            return
        model = self._selected_model()
        if model is None:
            error("无法试听", "请先选择有效的模型目录并选择模型", self)
            return
        text = self.text_edit.toPlainText().strip()
        if not text:
            error("无法试听", "请输入试听文本", self)
            return

        speed = self._current_speed()
        lang = model.resolve_lang(self.yue_check.isChecked())
        stable = self.stable_check.isChecked()
        set_str("tts_text", text)
        set_float("tts_speed", speed)

        engine_key = f"{model.model_dir}|stable={stable}"
        cached = None
        if self._engine is not None and self._engine_key == engine_key:
            cached = self._engine

        if cached is None:
            self.status_label.setText("正在加载模型并合成，首次可能需要几秒...")
        else:
            self.status_label.setText("正在合成，请稍候...")
        self._set_busy(True)

        worker = TtsSynthWorker(
            model,
            text,
            speed,
            lang,
            stable,
            cached_engine=cached,
        )
        worker.finished.connect(self._on_synth_done)
        worker.error.connect(self._on_synth_error)
        self._worker = worker
        worker.start()

    def _finish_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            # 确保线程真正退出后再丢弃引用（QThread 运行中被销毁会硬崩溃）
            worker.wait(2000)

    def _on_synth_done(self, payload: dict) -> None:
        self._finish_worker()
        self._set_busy(False)

        result: TtsResult = payload["result"]
        engine = payload.get("engine")
        model_dir = payload.get("model_dir")
        stable = bool(payload.get("stable", True))
        model = self._selected_model()
        if (
            engine is not None
            and model is not None
            and model_dir == str(model.model_dir)
        ):
            self._engine = engine
            self._engine_key = f"{model_dir}|stable={stable}"

        info = self._add_history_row(result)
        self.status_label.setText(
            f"合成完成：时长 {result.duration:.2f}s，"
            f"合成耗时 {result.synth_seconds:.2f}s，RTF {result.rtf:.2f}"
        )
        # 试听：合成完自动播放，下方记录里也能再次播放
        self._toggle_play(info)

    def _on_synth_error(self, err: str) -> None:
        self._finish_worker()
        self._set_busy(False)
        self.status_label.setText("合成失败")
        error("合成失败", err, self)

    def _shutdown_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None and worker.isRunning():
            worker.terminate()
            worker.wait(1500)
        try:
            self._player.stop()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 试听记录
    # ------------------------------------------------------------------

    def _add_history_row(self, result: TtsResult) -> dict:
        row_card = CardWidget()
        row = QHBoxLayout(row_card)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(12)

        lang_tag = "粤语" if result.lang == "yue" else ""
        voice_text = result.voice_name + (f" · {lang_tag}" if lang_tag else "")
        voice_label = StrongBodyLabel(voice_text)
        voice_label.setMinimumWidth(200)
        row.addWidget(voice_label)

        duration_label = BodyLabel(f"时长 {result.duration:.2f}s")
        duration_label.setMinimumWidth(100)
        row.addWidget(duration_label)

        speed_label = BodyLabel(f"速度 {result.speed:.2f}x")
        speed_label.setMinimumWidth(90)
        row.addWidget(speed_label)

        rtf_label = BodyLabel(f"RTF {result.rtf:.2f}")
        rtf_label.setMinimumWidth(80)
        row.addWidget(rtf_label)

        row.addStretch(1)

        play_btn = PushButton("▶ 播放")
        play_btn.setFixedWidth(90)
        row.addWidget(play_btn)

        delete_btn = ToolButton(FIF.CLOSE)
        delete_btn.setFixedSize(32, 32)
        delete_btn.setToolTip("删除这条试听记录")
        row.addWidget(delete_btn)

        preview_text = (
            result.text
            if len(result.text) <= 160
            else result.text[:160] + "..."
        )
        row_card.setToolTip(
            f"文本：{preview_text}\n"
            f"文件：{result.wav_path}\n"
            f"采样率：{result.sample_rate} Hz"
        )

        info = {
            "wav": Path(result.wav_path),
            "button": play_btn,
            "delete_button": delete_btn,
            "row": row_card,
            "result": result,
            "rtf_label": rtf_label,
        }
        play_btn.clicked.connect(
            lambda _checked=False, inf=info: self._toggle_play(inf)
        )
        delete_btn.clicked.connect(
            lambda _checked=False, inf=info: self._delete_history_row(inf)
        )

        # 新记录追加在最下方（stretch 之前），并自动滚到底部
        self._history_rows.append(info)
        self._history_layout.insertWidget(
            self._history_layout.count() - 1, row_card
        )
        self.empty_label.setVisible(False)
        self.clear_btn.setEnabled(True)
        self.history_container.adjustSize()
        self._scroll_to_bottom_pending = True
        self._scroll_reset_timer.start()
        QTimer.singleShot(0, self._scroll_history_to_bottom)
        return info

    def _on_history_range_changed(self, _minimum: int, maximum: int) -> None:
        # 新行加入后滚动范围会延后更新，pending 期间始终贴底
        if self._scroll_to_bottom_pending:
            self.history_scroll.verticalScrollBar().setValue(maximum)

    def _clear_scroll_pending(self) -> None:
        self._scroll_to_bottom_pending = False

    def _scroll_history_to_bottom(self) -> None:
        if not self._scroll_to_bottom_pending:
            return
        bar = self.history_scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _delete_history_row(self, info: dict) -> None:
        if not any(row is info for row in self._history_rows):
            return
        if self._playing_info is info:
            self._reset_play_ui()
            try:
                self._player.setSource(QUrl())
            except Exception:
                pass
        self._history_rows = [row for row in self._history_rows if row is not info]
        row = info["row"]
        self._history_layout.removeWidget(row)
        row.deleteLater()
        _unlink_wav(info["wav"])
        if not self._history_rows:
            self.empty_label.setVisible(True)
            self.clear_btn.setEnabled(False)

    def _clear_history(self) -> None:
        self._reset_play_ui()
        try:
            self._player.setSource(QUrl())
        except Exception:
            pass
        for info in self._history_rows:
            row = info["row"]
            self._history_layout.removeWidget(row)
            row.deleteLater()
            _unlink_wav(info["wav"])
        self._history_rows.clear()
        self.empty_label.setVisible(True)
        self.clear_btn.setEnabled(False)
        self.status_label.setText("")

    # ------------------------------------------------------------------
    # 播放
    # ------------------------------------------------------------------

    def _toggle_play(self, info: dict) -> None:
        if (
            self._playing_info is info
            and self._player.playbackState()
            == QMediaPlayer.PlaybackState.PlayingState
        ):
            self._reset_play_ui()
            return

        self._reset_play_ui()
        self._playing_info = info
        info["button"].setText("■ 停止")
        try:
            self._player.setSource(QUrl.fromLocalFile(str(info["wav"])))
            self._player.play()
        except Exception as exc:  # noqa: BLE001
            self._on_player_error(QMediaPlayer.Error.ResourceError, str(exc))

    def _reset_play_ui(self) -> None:
        info = self._playing_info
        self._playing_info = None
        if (
            self._player.playbackState()
            != QMediaPlayer.PlaybackState.StoppedState
        ):
            self._player.stop()
        if info is not None:
            btn = info.get("button")
            if btn is not None:
                try:
                    btn.setText("▶ 播放")
                except RuntimeError:
                    pass

    def _on_media_status(self, status) -> None:
        if status in (
            QMediaPlayer.MediaStatus.EndOfMedia,
            QMediaPlayer.MediaStatus.InvalidMedia,
        ):
            self._reset_play_ui()

    def _on_player_error(self, err, message: str) -> None:
        self._reset_play_ui()
        self.status_label.setText(f"播放失败：{message}")

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _load_settings(self) -> None:
        root = get_str("tts_model_root", DEFAULT_MODEL_ROOT) or DEFAULT_MODEL_ROOT
        self.root_browser.path = root

        text = get_str("tts_text", "")
        if text:
            self.text_edit.setPlainText(text)

        self.stable_check.blockSignals(True)
        self.stable_check.setChecked(get_bool("tts_stable", True))
        self.stable_check.blockSignals(False)

        speed = get_float("tts_speed", 1.0)
        speed = max(0.5, min(2.0, speed))
        self.speed_slider.blockSignals(True)
        self.speed_slider.setValue(int(round(speed * 100)))
        self.speed_slider.blockSignals(False)
        self.speed_label.setText(f"{speed:.2f}x")

        self._scan_root()
