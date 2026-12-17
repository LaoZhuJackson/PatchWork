"""批量目标合成面板：读 X-AnyLabeling 标注(图+JSON) → 批量调云端 API 生成

与单张面板的区别：框来自 X-AnyLabeling 的 JSON（人类画框，质量更高）。
JSON 里可能混有「已存在的真实物体」和「待生成的框」→ 用「需要生成的标签」
多选清单指定生成哪些 label，未勾选的保持不动。
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QFormLayout, QHBoxLayout, QVBoxLayout, QListWidgetItem, QWidget,
)
from qfluentwidgets import (
    BodyLabel, CardWidget, CheckBox, ComboBox, InfoBar, InfoBarPosition,
    LineEdit, ListWidget, PasswordLineEdit, PlainTextEdit,
    PrimaryPushButton, ProgressBar, PushButton, SpinBox,
    StrongBodyLabel, SubtitleLabel,
)

from app.services.sensenova import DEFAULT_CLASSES, resolve_key
from app.services.sensenova_batch import (
    build_image_prompt, class_for_label, run_batch,
)
from app.services.sensenova_export import (
    DEFAULT_XAL_VERSION, export_xanylabeling, export_yolo,
)
from app.services.sensenova_import import (
    collect_labels, parse_xanylabeling_json, scan_batch_pairs,
)
from app.utils.config import (
    get_bool, get_int, get_str, set_bool, set_int, set_str,
)
from app.utils.disk import DiskSpaceError
from app.utils.logger import get_logger
from app.utils.message import error, info, warning, confirm
from app.utils.worker import Worker
from app.widgets.image_browser import ImageBrowser
from app.widgets.path_browser import PathBrowser

logger = get_logger(__name__)

GEN_COLOR = QColor(255, 80, 80)   # 需要生成的框（红）
KEEP_COLOR = QColor(150, 150, 150)  # 其他标注框（灰）


# ═══════════════════════════════════════════════════════════════════════
# 后台 Worker：批量生成
# ═══════════════════════════════════════════════════════════════════════

class BatchWorker(Worker):
    """批量循环调云端 API"""
    status = Signal(str)

    def __init__(self, pairs, generate_labels, classes, cfg, export_dir) -> None:
        super().__init__()
        self._cancel = False
        self.pairs = pairs
        self.generate_labels = generate_labels
        self.classes = classes
        self.cfg = cfg
        self.export_dir = export_dir

    def cancel(self) -> None:
        self._cancel = True

    def do_work(self):
        return run_batch(
            self.pairs, self.generate_labels, self.classes, self.cfg,
            self.export_dir,
            progress_cb=self._progress,
            cancel=lambda: self._cancel,
        )

    def _progress(self, done, total, stem, msg):
        pct = int(done / total * 100) if total else 0
        self.progress.emit(pct)
        self.status.emit(f"[{done}/{total}] {stem} — {msg}")


# ═══════════════════════════════════════════════════════════════════════
# 面板
# ═══════════════════════════════════════════════════════════════════════

class SenseNovaBatchPanel(QWidget):
    """批量目标合成（X-AnyLabeling 标注驱动）"""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("sensenova_batch_panel")

        self._pairs: list = []
        self._labels: list[str] = []       # 从 JSON 实际读取的标签（③勾选对象）
        self._classes: list[dict] = []     # 与单张面板共享 sensenova_classes_json（类别定义）
        self._worker: BatchWorker | None = None
        self._records: list[dict] = []     # 本次批量生成的记录（供导出）

        self._setup_ui()
        self._load_settings()

    # ── UI ──

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 24, 24, 24)

        layout.addWidget(SubtitleLabel("批量目标合成 (X-AnyLabeling 标注驱动)"))

        # ① 图片目录
        layout.addWidget(StrongBodyLabel("① X-AnyLabeling 标注目录（图片与 JSON 同目录同文件名）"))
        dir_card = CardWidget()
        dir_form = QFormLayout(dir_card)
        self.dir_browser = PathBrowser(
            label="", mode="dir",
            placeholder="选择 X-AnyLabeling 标注好的目录...",
            config_key="sensenova_batch_dir",
        )
        self.dir_browser.path_changed.connect(self._on_dir_changed)
        dir_form.addRow(BodyLabel("标注目录:"), self.dir_browser)
        layout.addWidget(dir_card)

        self.browser = ImageBrowser()
        self.browser.image_selected.connect(self._on_image_selected)
        layout.addWidget(self.browser, 1)

        # ② 类别编辑 + 生成标签选择（并排）
        mid_row = QHBoxLayout()
        mid_row.setSpacing(12)

        cls_card = CardWidget()
        cls_layout = QVBoxLayout(cls_card)
        cls_layout.addWidget(StrongBodyLabel("② 类别/标签（JSON 提取，共享单张面板的类别）"))
        cls_row = QHBoxLayout()
        cls_row.addWidget(BodyLabel("标签:"))
        self.class_combo = ComboBox()
        self.class_combo.setMinimumWidth(120)
        cls_row.addWidget(self.class_combo, 1)
        self.save_cls_btn = PrimaryPushButton("保存当前类别")
        self.save_cls_btn.setToolTip("名称与已有类别相同=修改；名称是新的=新增")
        self.save_cls_btn.clicked.connect(self._on_save_class)
        cls_row.addWidget(self.save_cls_btn)
        cls_layout.addLayout(cls_row)

        cls_form = QFormLayout()
        self.cls_id_spin = SpinBox()
        self.cls_id_spin.setRange(0, 9999)
        self.cls_name_edit = LineEdit()
        self.cls_prompt_edit = PlainTextEdit()
        self.cls_prompt_edit.setMinimumHeight(56)
        self.cls_prompt_edit.setPlaceholderText("该标签的生成提示词（如：在光伏面板上生成细长的裂缝）")
        self.cls_detector_edit = LineEdit()
        self.cls_ref_browser = PathBrowser(
            label="", mode="file",
            file_filter="Images (*.png *.jpg *.jpeg *.webp);;All Files (*)",
            placeholder="参考图（可选，缓解语义漂移）",
        )
        cls_form.addRow(BodyLabel("ID:"), self.cls_id_spin)
        cls_form.addRow(BodyLabel("名称:"), self.cls_name_edit)
        cls_form.addRow(BodyLabel("生成提示词:"), self.cls_prompt_edit)
        cls_form.addRow(BodyLabel("检测类别名:"), self.cls_detector_edit)
        cls_form.addRow(BodyLabel("参考图:"), self.cls_ref_browser)
        cls_layout.addLayout(cls_form)
        mid_row.addWidget(cls_card, 1)

        gen_card = CardWidget()
        gen_layout = QVBoxLayout(gen_card)
        gen_layout.addWidget(StrongBodyLabel("③ 需要生成的标签（勾选才画框+生成）"))
        self.gen_check = ListWidget()
        gen_layout.addWidget(self.gen_check, 1)
        gen_btns = QHBoxLayout()
        self.all_btn = PushButton("全选")
        self.all_btn.clicked.connect(lambda: self._set_check_all(True))
        gen_btns.addWidget(self.all_btn)
        self.none_btn = PushButton("全不选")
        self.none_btn.clicked.connect(lambda: self._set_check_all(False))
        gen_btns.addWidget(self.none_btn)
        gen_btns.addStretch()
        gen_layout.addLayout(gen_btns)
        mid_row.addWidget(gen_card, 1)

        layout.addLayout(mid_row)

        # ④ 批量生成
        layout.addWidget(StrongBodyLabel("④ 批量生成"))
        run_card = CardWidget()
        run_layout = QVBoxLayout(run_card)
        run_row = QHBoxLayout()
        self.start_btn = PrimaryPushButton("开始批量")
        self.start_btn.clicked.connect(self._on_start_batch)
        run_row.addWidget(self.start_btn)
        self.stop_btn = PushButton("停止")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop_batch)
        run_row.addWidget(self.stop_btn)
        self.run_status = BodyLabel("")
        run_row.addWidget(self.run_status, 1)
        run_layout.addLayout(run_row)
        self.prompt_preview = PlainTextEdit()
        self.prompt_preview.setReadOnly(True)
        self.prompt_preview.setMaximumHeight(110)
        self.prompt_preview.setPlaceholderText(
            "当前选中图的提示词预览（随勾选的生成标签/类别实时更新，即最终送入 API 的内容）")
        run_layout.addWidget(self.prompt_preview)
        layout.addWidget(run_card)
        self.progress = ProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        # ⑤ 导出
        layout.addWidget(StrongBodyLabel("⑤ 导出"))
        exp_card = CardWidget()
        exp_form = QFormLayout(exp_card)
        self.export_browser = PathBrowser(
            label="", mode="dir",
            placeholder="导出目录（结果图存 images/，JSON 与图并列）...",
            config_key="sensenova_batch_export_dir",
        )
        exp_form.addRow(BodyLabel("导出目录:"), self.export_browser)
        exp_row = QHBoxLayout()
        self.yolo_chk = CheckBox("YOLO label")
        self.yolo_chk.setChecked(True)
        exp_row.addWidget(self.yolo_chk)
        self.xal_chk = CheckBox("X-AnyLabeling JSON")
        self.xal_chk.setChecked(True)
        exp_row.addWidget(self.xal_chk)
        self.include_all_chk = CheckBox("同时导出原有未生成框")
        self.include_all_chk.setChecked(False)
        exp_row.addWidget(self.include_all_chk)
        exp_row.addWidget(BodyLabel("XAL 版本:"))
        self.version_edit = LineEdit()
        self.version_edit.setText(DEFAULT_XAL_VERSION)
        self.version_edit.setMaximumWidth(130)
        exp_row.addWidget(self.version_edit)
        exp_row.addStretch()
        self.export_btn = PrimaryPushButton("导出标注")
        self.export_btn.clicked.connect(self._on_export)
        exp_row.addWidget(self.export_btn)
        exp_form.addRow(BodyLabel("格式:"), exp_row)
        layout.addWidget(exp_card)

        # ⑥ 云端设置（与单张面板共享参数）
        set_card = CardWidget()
        set_form = QFormLayout(set_card)
        self.key_edit = PasswordLineEdit()
        self.key_edit.setPlaceholderText("sk-...")
        set_form.addRow(BodyLabel("API Key:"), self.key_edit)
        self.model_edit = LineEdit()
        self.model_edit.setText("sensenova-u1.5-lite")
        set_form.addRow(BodyLabel("模型:"), self.model_edit)
        self.keep_size_chk = CheckBox("保持输入输出分辨率一致")
        self.keep_size_chk.setChecked(True)
        set_form.addRow(BodyLabel("分辨率:"), self.keep_size_chk)
        self.delay_spin = SpinBox()
        self.delay_spin.setRange(0, 10)
        self.delay_spin.setValue(1)
        self.delay_spin.setSuffix(" 秒")
        set_form.addRow(BodyLabel("间隔:"), self.delay_spin)
        layout.addWidget(set_card)

        layout.addStretch()

    # ── 目录 → 扫描 ──

    def _on_dir_changed(self, _: str) -> None:
        path = self.dir_browser.path.strip()
        if not path or not Path(path).is_dir():
            return
        pairs = scan_batch_pairs(path)
        self._pairs = pairs
        self._labels = collect_labels(pairs)
        self.browser.set_images([img for img, _ in pairs])
        self._refresh_class_combo()
        self._refresh_gen_check()
        self._refresh_prompt_preview()
        if not pairs:
            self._labels = []
            self.browser.clear()
            InfoBar.warning(
                title="未找到配对",
                content="目录里没有「图 + 同名 .json」的配对。",
                orient=Qt.Orientation.Horizontal, isClosable=True,
                position=InfoBarPosition.TOP, duration=4000, parent=self)
            return
        # 提示：JSON 里出现、但没有任何类别(name/detector_class)能匹配的标签
        missing = [l for l in self._labels
                   if l and class_for_label(self._classes, l) is None]
        if missing:
            InfoBar.warning(
                title="标签未匹配到类别",
                content=f"以下标签在 JSON 中但②没有匹配的类别（用名称或检测类别名关联）："
                        f"{'、'.join(missing)}",
                orient=Qt.Orientation.Horizontal, isClosable=True,
                position=InfoBarPosition.TOP, duration=6000, parent=self)
        InfoBar.success(
            title="扫描完成",
            content=f"配对 {len(pairs)} 张图+JSON，标签 {len(self._labels)} 个。",
            orient=Qt.Orientation.Horizontal, isClosable=True,
            position=InfoBarPosition.TOP, duration=3000, parent=self)

    # ── 类别/标签 ──

    def _refresh_class_combo(self) -> None:
        """类别下拉 = 持久化类别配置（sensenova_classes_json）"""
        current = self.class_combo.currentText()
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for c in self._classes:
            self.class_combo.addItem(c.get("name", ""))
        if current:
            idx = self.class_combo.findText(current)
            if idx >= 0:
                self.class_combo.setCurrentIndex(idx)
        self.class_combo.blockSignals(False)
        self._load_class_into_form(self._current_class())

    def _current_class(self) -> dict | None:
        name = self.class_combo.currentText()
        for c in self._classes:
            if c.get("name") == name or c.get("detector_class") == name:
                return c
        return None

    def _load_class_into_form(self, cls: dict | None) -> None:
        """加载类别到表单；None=该标签尚未配置（新建）"""
        if cls is None:
            self.cls_name_edit.setText(self.class_combo.currentText())
            self.cls_prompt_edit.setPlainText("")
            self.cls_detector_edit.setText(self.class_combo.currentText())
            self.cls_id_spin.setValue(self._next_class_id())
            self.cls_ref_browser.path = ""
            return
        self.cls_id_spin.setValue(int(cls.get("id", 0)))
        self.cls_name_edit.setText(cls.get("name", ""))
        self.cls_prompt_edit.setPlainText(cls.get("prompt", cls.get("name", "")))
        self.cls_detector_edit.setText(cls.get("detector_class", ""))
        self.cls_ref_browser.path = cls.get("reference", "")

    def _next_class_id(self) -> int:
        ids = [int(c.get("id", 0)) for c in self._classes]
        return (max(ids) + 1) if ids else 0

    def _persist_classes(self) -> None:
        set_str("sensenova_classes_json",
                json.dumps(self._classes, ensure_ascii=False))

    def _on_label_selected(self, name: str) -> None:
        self._load_class_into_form(self._current_class())
        self._refresh_prompt_preview()

    def _on_save_class(self) -> None:
        name = self.cls_name_edit.text().strip()
        if not name:
            warning("名称不能为空", "请填写类别名称。", self)
            return
        prompt = self.cls_prompt_edit.toPlainText().strip() or name
        detector = self.cls_detector_edit.text().strip() or name
        reference = self.cls_ref_browser.path.strip()
        cls_id = self.cls_id_spin.value()
        for c in self._classes:
            if c.get("name") == name:
                c["id"] = cls_id
                c["prompt"] = prompt
                c["detector_class"] = detector
                c["reference"] = reference
                self._persist_classes()
                self._refresh_prompt_preview()
                info("已更新", f"类别「{name}」已更新。", self)
                return
        used = {int(c.get("id", 0)) for c in self._classes}
        if cls_id in used:
            cls_id = self._next_class_id()
        self._classes.append({
            "id": cls_id, "name": name,
            "prompt": prompt, "detector_class": detector,
            "reference": reference,
        })
        self._persist_classes()
        self._refresh_prompt_preview()
        info("已保存", f"新类别「{name}」已添加 (id={cls_id})。", self)

    # ── 生成标签多选 ──

    def _refresh_gen_check(self) -> None:
        """「需要生成的标签」= JSON 实际读取到的标签（勾选即对该标签的框下手）"""
        self.gen_check.clear()
        for lbl in self._labels:
            item = QListWidgetItem(lbl)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)  # 默认全选
            self.gen_check.addItem(item)

    def _set_check_all(self, checked: bool) -> None:
        for i in range(self.gen_check.count()):
            self.gen_check.item(i).setCheckState(
                Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self._refresh_prompt_preview()

    def _gen_labels_checked(self) -> list[str]:
        return [self.gen_check.item(i).text()
                for i in range(self.gen_check.count())
                if self.gen_check.item(i).checkState() == Qt.CheckState.Checked]

    def _refresh_prompt_preview(self) -> None:
        """预览当前选中图最终送入的提示词（与 run_batch 逻辑一致）"""
        path = self.browser.current_path
        if path is None:
            self.prompt_preview.setPlainText("")
            return
        jp = path.with_suffix(".json")
        if not jp.exists():
            self.prompt_preview.setPlainText("")
            return
        pixmap = self.browser.current_pixmap
        w, h = self._current_image_size(pixmap)
        prompt = build_image_prompt(jp, w, h, self._gen_labels_checked(), self._classes)
        self.prompt_preview.setPlainText(prompt)

    # ── 选图预览叠加 ──

    def _current_image_size(self, pixmap):
        if pixmap is None or pixmap.isNull():
            return (None, None)
        iw, ih = self.browser.image_size
        if iw > 0 and ih > 0:
            return (iw, ih)
        return (pixmap.width(), pixmap.height())

    def _on_image_selected(self, idx: int, path: Path) -> None:
        jp = path.with_suffix(".json")
        pixmap = self.browser.current_pixmap
        w, h = self._current_image_size(pixmap)
        anns = []
        if jp.exists():
            gen_labels = set(self._gen_labels_checked())
            for s in parse_xanylabeling_json(jp, w, h):
                x1, y1, x2, y2 = s["xyxy"]
                rect = QRectF(x1, y1, x2 - x1, y2 - y1)
                color = GEN_COLOR if s["label"] in gen_labels else KEEP_COLOR
                anns.append({"type": "bbox", "rect": rect,
                             "color": color, "label": s["label"]})
        self.browser.show_annotations(anns)
        self._refresh_prompt_preview()

    # ── 批量生成 ──

    def _on_start_batch(self) -> None:
        if not self._pairs:
            warning("未扫描", "请先在①选择标注目录。", self)
            return
        gen_labels = self._gen_labels_checked()
        if not gen_labels:
            warning("未选择生成标签", "请在③勾选至少一个需要生成的标签。", self)
            return
        api_key = self.key_edit.text().strip() or resolve_key()
        if not api_key:
            warning("缺少 API Key", "请在⑥填入 sk- 开头的 Key（或设置环境变量）。", self)
            return
        export_dir = self.export_browser.path.strip()
        if not export_dir:
            warning("未设置导出目录", "请在⑤先选择导出目录。", self)
            return
        if self._worker is not None and self._worker.isRunning():
            return

        cfg = {
            "api_key": api_key,
            "model": self.model_edit.text().strip() or "sensenova-u1.5-lite",
            "keep_size": self.keep_size_chk.isChecked(),
            "watermark": False,
            "prompt_extend": False,
            "timeout": 180,
            "delay": self.delay_spin.value(),
        }
        self._set_run_busy(True)
        self._worker = BatchWorker(
            list(self._pairs), gen_labels, list(self._classes),
            cfg, export_dir)
        self._worker.finished.connect(self._on_batch_done)
        self._worker.error.connect(self._on_batch_error)
        self._worker.progress.connect(self._on_batch_progress)
        self._worker.status.connect(self._on_batch_status)
        self._worker.start()

    def _on_stop_batch(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.run_status.setText("正在停止...")

    def _set_run_busy(self, busy: bool) -> None:
        self.start_btn.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)
        self.progress.setVisible(busy)
        if busy:
            self.progress.setValue(0)
            self._records = []

    def _on_batch_progress(self, pct: int) -> None:
        self.progress.setValue(pct)

    def _on_batch_status(self, text: str) -> None:
        self.run_status.setText(text)

    def _on_batch_done(self, result) -> None:
        stats, records = result
        self._records = records
        self._set_run_busy(False)
        fail = stats.get("failed", [])
        msg = (f"生成 {stats['generated']} | 无框跳过 {stats['skipped_no_box']} | "
               f"已存在跳过 {stats['skipped_exists']} | 失败 {len(fail)} | "
               f"用时 {stats['time_s']}s")
        if fail:
            msg += "\n失败: " + "; ".join(f"{s}->{str(e)[:60]}" for s, e in fail[:5])
        self.run_status.setText("批量完成")
        if fail:
            warning("批量完成（有失败）", msg, self)
        else:
            info("批量完成", msg, self)

    def _on_batch_error(self, err: str) -> None:
        self._set_run_busy(False)
        self.run_status.setText("批量失败")
        error("批量失败", err, self)

    # ── 导出 ──

    def _on_export(self) -> None:
        export_dir = self.export_browser.path.strip()
        if not export_dir:
            warning("未设置导出目录", "请在⑤先选择导出目录。", self)
            return
        if not self._records:
            warning("无生成记录", "请先「开始批量」生成。", self)
            return
        include_all = self.include_all_chk.isChecked()
        records = []
        for rec in self._records:
            r = dict(rec)
            r["boxes"] = rec["all_boxes"] if include_all else rec["boxes"]
            records.append(r)
        msgs = []
        try:
            if self.yolo_chk.isChecked():
                r = export_yolo(records, export_dir)
                msgs.append(f"YOLO: {r['labels']} label + data.yaml")
            if self.xal_chk.isChecked():
                version = self.version_edit.text().strip() or DEFAULT_XAL_VERSION
                r = export_xanylabeling(records, export_dir, version)
                msgs.append(f"X-AnyLabeling JSON: {r['json']} 个 (v{version})")
        except DiskSpaceError as exc:
            error("磁盘空间不足", str(exc), self)
            return
        except Exception as exc:
            logger.exception("导出失败")
            error("导出失败", str(exc), self)
            return
        if not msgs:
            warning("未选择格式", "请至少勾选一种导出格式。", self)
            return
        info("导出完成", "\n".join(msgs), self)

    # ── 持久化 ──

    def _save_settings(self) -> None:
        # 与单张面板共享的参数写回同一 key
        set_str("sensenova_api_key", self.key_edit.text().strip())
        set_str("sensenova_model", self.model_edit.text().strip())
        set_bool("sensenova_keep_size", self.keep_size_chk.isChecked())
        set_int("sensenova_batch_delay", self.delay_spin.value())
        set_bool("sensenova_export_yolo", self.yolo_chk.isChecked())
        set_bool("sensenova_export_xal", self.xal_chk.isChecked())
        set_str("sensenova_xal_version", self.version_edit.text().strip())

    def _load_settings(self) -> None:
        self.dir_browser.path = get_str("sensenova_batch_dir")
        self.export_browser.path = get_str("sensenova_batch_export_dir")
        self.key_edit.setText(get_str("sensenova_api_key"))
        self.model_edit.setText(get_str("sensenova_model", "sensenova-u1.5-lite"))
        self.keep_size_chk.setChecked(get_bool("sensenova_keep_size", True))
        self.delay_spin.setValue(get_int("sensenova_batch_delay", 1))
        self.yolo_chk.setChecked(get_bool("sensenova_export_yolo", True))
        self.xal_chk.setChecked(get_bool("sensenova_export_xal", True))
        self.version_edit.setText(get_str("sensenova_xal_version", DEFAULT_XAL_VERSION))

        # 共享类别配置
        classes_json = get_str("sensenova_classes_json")
        if classes_json:
            try:
                self._classes = json.loads(classes_json)
            except json.JSONDecodeError:
                self._classes = [dict(c) for c in DEFAULT_CLASSES]
        else:
            self._classes = [dict(c) for c in DEFAULT_CLASSES]

        # 改动即持久化
        self.key_edit.textChanged.connect(lambda: self._save_settings())
        self.model_edit.textChanged.connect(lambda: self._save_settings())
        self.keep_size_chk.toggled.connect(lambda: self._save_settings())
        self.delay_spin.valueChanged.connect(lambda _: self._save_settings())
        self.yolo_chk.toggled.connect(lambda: self._save_settings())
        self.xal_chk.toggled.connect(lambda: self._save_settings())
        self.version_edit.textChanged.connect(lambda: self._save_settings())

        self.class_combo.currentTextChanged.connect(self._on_label_selected)
        self.gen_check.itemChanged.connect(self._refresh_prompt_preview)

        # 目录已持久化则自动扫描
        if self.dir_browser.path.strip():
            self._on_dir_changed("")
