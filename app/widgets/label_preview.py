"""F4: Label 标注预览 / 编辑面板

支持三种标注格式：
  - YOLO：``<stem>.txt``（归一化 bbox / 分割多边形）
  - COCO：单个 JSON 中的 images / annotations / categories
  - 语义分割掩码：``<stem>.png`` 单通道图（像素值 = 类别 id），仅预览/筛选

编辑模式下可以：
  - 拖动已有目标框移动，拖动八个把手缩放
  - 在类别下拉框中切换选中目标的类别
  - 在空白处拖拽新建框
  - Delete / Backspace 删除选中目标
  - 点击「保存标注」回写原文件（覆盖前自动生成 .bak 备份）

筛选 / 搜索：
  - 类别筛选：图片列表只显示包含该类别的图片，当前图片也只显示该类别的框
    （其他类别的标注仍保留在文档中，保存时不会丢失）
  - 名称搜索：按图片名模糊匹配，多个关键词用空格分隔（子串或子序列匹配）
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CardWidget,
    CheckBox,
    ComboBox,
    PrimaryPushButton,
    PushButton,
    SearchLineEdit,
    StrongBodyLabel,
    SubtitleLabel,
)

from app.services.label_editor import (
    LabelDocument,
    load_coco_data,
    load_coco_document,
    load_yolo_class_names,
    load_yolo_document,
    scan_yolo_class_map,
)
from app.services.label_reader import IMAGE_EXTS
from app.services.mask_dataset import (
    find_mask_path,
    load_mask_class_names,
    render_mask_overlay,
    scan_mask_class_map,
)
from app.utils.config import get_int, get_str, set_int, set_str
from app.utils.logger import get_logger
from app.utils.message import confirm, error
from app.utils.worker import Worker
from app.widgets.image_browser import ImageBrowser
from app.widgets.path_browser import PathBrowser

logger = get_logger(__name__)

SEARCH_DEBOUNCE_MS = 250


class _MaskClassScanWorker(Worker):
    """后台扫描每张图片掩码包含哪些类别（首次按类别筛选时用）。"""

    def __init__(self, label_dir: Path, images: list[Path], parent=None) -> None:
        super().__init__(parent)
        self._label_dir = label_dir
        self._images = list(images)

    def do_work(self):
        return scan_mask_class_map(self._label_dir, self._images)


class LabelPreviewPanel(QWidget):
    """Label 标注预览 + 编辑面板"""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("label_preview_panel")

        # 当前图片的标注文档
        self._doc: LabelDocument | None = None
        # 当前图片中被筛选后实际显示的标注下标（映射到 doc.annotations）
        self._visible_indices: list[int] = []
        # 视图下标 / 文档下标
        self._selected_index: int = -1
        self._selected_doc_index: int = -1
        self._current_class_id: int = 0
        self._syncing_combo = False

        # 数据集级状态（用于筛选）
        self._all_images: list[Path] = []
        self._image_class_ids: dict[Path, set[int]] = {}
        self._dataset_class_names: dict[int, str] = {}
        self._dataset_class_ids: set[int] = set()
        self._filter_id: int | None = None
        self._syncing_filter = False
        # YOLO / 掩码 每图类别映射按需扫描（大数据集避免加载时就遍历所有标签文件）
        self._class_map: dict[str, set[int]] | None = None
        self._label_dir: Path | None = None
        # 掩码扫描后台线程与代数（切换数据集后丢弃旧结果）
        self._mask_scan_worker: _MaskClassScanWorker | None = None
        self._mask_scan_gen: int = 0
        self._mask_scan_worker_gen: int = -1
        # 当前图片掩码中出现的前景类别
        self._mask_present: set[int] = set()

        self._initializing = True
        self._setup_ui()
        self._load_settings()

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._stop_mask_scan)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 24, 24, 24)

        layout.addWidget(SubtitleLabel("Label 标注预览 / 编辑"))

        # ---- 路径设置 ----
        layout.addWidget(StrongBodyLabel("路径设置"))
        path_card = CardWidget()
        path_layout = QVBoxLayout(path_card)
        path_layout.setContentsMargins(12, 10, 12, 10)
        path_layout.setSpacing(8)

        fmt_row = QHBoxLayout()
        fmt_row.addWidget(BodyLabel("标注格式:"))
        self.format_combo = ComboBox()
        self.format_combo.addItems([
            "YOLO (.txt)", "COCO (.json)", "语义分割掩码 (.png)",
        ])
        self.format_combo.setMinimumWidth(180)
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        fmt_row.addWidget(self.format_combo)
        fmt_row.addStretch()
        path_layout.addLayout(fmt_row)

        self.img_browser = PathBrowser(
            label="", mode="dir",
            placeholder="选择图片所在的文件夹...",
            config_key="label_preview_img_dir",
        )
        self.img_browser.path_changed.connect(lambda _: self._reload())
        self._img_row = self._make_row("图片目录:", self.img_browser)
        path_layout.addLayout(self._img_row)

        self.lbl_browser = PathBrowser(
            label="", mode="dir",
            placeholder="选择标签所在的文件夹...",
            config_key="label_preview_lbl_dir",
        )
        self.lbl_browser.path_changed.connect(lambda _: self._reload())
        self._lbl_row = self._make_row("标签目录:", self.lbl_browser)
        path_layout.addLayout(self._lbl_row)

        self.coco_browser = PathBrowser(
            label="", mode="file",
            file_filter="COCO JSON (*.json);;All Files (*)",
            placeholder="选择 COCO 标注 JSON...",
            config_key="label_preview_coco_json",
        )
        self.coco_browser.path_changed.connect(lambda _: self._reload())
        self._coco_row = self._make_row("COCO 文件:", self.coco_browser)
        path_layout.addLayout(self._coco_row)

        self.info_label = BodyLabel("")
        self.info_label.setWordWrap(True)
        path_layout.addWidget(self.info_label)

        layout.addWidget(path_card)

        # ---- 编辑工具栏 ----
        layout.addWidget(StrongBodyLabel("编辑"))
        edit_card = CardWidget()
        edit_layout = QVBoxLayout(edit_card)
        edit_layout.setContentsMargins(12, 10, 12, 10)
        edit_layout.setSpacing(8)

        tool_row = QHBoxLayout()
        self.edit_check = CheckBox("编辑模式")
        self.edit_check.toggled.connect(self._on_edit_toggled)
        tool_row.addWidget(self.edit_check)

        tool_row.addSpacing(8)
        tool_row.addWidget(BodyLabel("类别:"))
        self.class_combo = ComboBox()
        self.class_combo.setMinimumWidth(200)
        self.class_combo.setEnabled(False)
        self.class_combo.setToolTip(
            "未选中框时作为新框类别；选中框时修改该框类别"
            "（筛选状态下改完会从当前筛选隐藏）"
        )
        self.class_combo.currentIndexChanged.connect(self._on_class_changed)
        tool_row.addWidget(self.class_combo)

        self.delete_btn = PushButton("删除选中")
        self.delete_btn.setEnabled(False)
        self.delete_btn.clicked.connect(self._on_delete_clicked)
        tool_row.addWidget(self.delete_btn)

        self.save_btn = PrimaryPushButton("保存标注")
        self.save_btn.setEnabled(False)
        self.save_btn.setToolTip("把当前图片的标注写回原文件（覆盖前生成 .bak 备份）")
        self.save_btn.clicked.connect(self._on_save_clicked)
        tool_row.addWidget(self.save_btn)

        tool_row.addStretch()
        edit_layout.addLayout(tool_row)

        self.edit_status = BodyLabel("")
        self.edit_status.setWordWrap(True)
        edit_layout.addWidget(self.edit_status)

        hint = BodyLabel(
            "提示：编辑模式下左键拖动目标框可移动，拖动边框八个把手可缩放；"
            "在空白处拖拽可新建框；Delete / Backspace 删除选中框；"
            "Ctrl+S 保存。类别筛选生效时，新框使用筛选类别；"
            "选中框可直接改类别，改后会从当前筛选中隐藏。"
        )
        hint.setWordWrap(True)
        edit_layout.addWidget(hint)

        layout.addWidget(edit_card)

        # ---- 筛选 / 搜索（紧贴图片列表，最大化横向空间） ----
        filter_card = CardWidget()
        filter_layout = QHBoxLayout(filter_card)
        filter_layout.setContentsMargins(12, 8, 12, 8)
        filter_layout.setSpacing(8)

        filter_layout.addWidget(BodyLabel("类别筛选:"))
        self.filter_combo = ComboBox()
        self.filter_combo.setMinimumWidth(180)
        self.filter_combo.addItem("全部类别", userData=None)
        self.filter_combo.setToolTip(
            "按类别筛选图片；筛选时当前图片只显示该类别的框，新框也使用该类别"
        )
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        filter_layout.addWidget(self.filter_combo)

        filter_layout.addSpacing(12)
        filter_layout.addWidget(BodyLabel("搜索:"))
        self.search_edit = SearchLineEdit()
        self.search_edit.setPlaceholderText(
            "按图片名模糊搜索，多个关键词用空格分隔"
        )
        self.search_edit.setToolTip(
            "所有关键词都需命中（子串或子序列）；例如 dji001 可匹配 DJI_0001.png"
        )
        self.search_edit.setMinimumWidth(220)
        self.search_edit.textChanged.connect(self._on_search_text_changed)
        filter_layout.addWidget(self.search_edit, 1)

        self.filter_count = BodyLabel("")
        self.filter_count.setMinimumWidth(120)
        self.filter_count.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        filter_layout.addWidget(self.filter_count)

        layout.addWidget(filter_card)

        # 搜索防抖：避免每敲一个字就重建缩略图列表
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(SEARCH_DEBOUNCE_MS)
        self._search_timer.timeout.connect(self._apply_filters)

        # ---- 图片浏览器 ----
        self.browser = ImageBrowser()
        self.browser.image_selected.connect(self._on_image_selected)
        viewer = self.browser.viewer
        viewer.annotation_selected.connect(self._on_annotation_selected)
        viewer.annotation_modified.connect(self._on_annotation_modified)
        viewer.rect_drawn.connect(self._on_rect_drawn)
        viewer.annotation_delete_requested.connect(self._on_delete_requested)
        layout.addWidget(self.browser, 1)

        # Ctrl+S 保存（Delete/Backspace 由 ImageBrowser 在持有焦点时转发给 viewer，
        # 避免抢走搜索框里的退格输入）
        self._save_shortcut = QShortcut(QKeySequence.StandardKey.Save, self)
        self._save_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._save_shortcut.activated.connect(self._on_save_clicked)

    @staticmethod
    def _make_row(text: str, widget: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        label = BodyLabel(text)
        label.setFixedWidth(80)
        row.addWidget(label)
        row.addWidget(widget, 1)
        return row

    @staticmethod
    def _set_row_visible(row: QHBoxLayout, visible: bool) -> None:
        for i in range(row.count()):
            item = row.itemAt(i)
            w = item.widget()
            if w is not None:
                w.setVisible(visible)

    # ------------------------------------------------------------------
    # 路径 / 数据集
    # ------------------------------------------------------------------

    def _format(self) -> str:
        idx = self.format_combo.currentIndex()
        if idx == 1:
            return "coco"
        if idx == 2:
            return "mask"
        return "yolo"

    @staticmethod
    def _valid_dir(value: str) -> Path | None:
        if not value:
            return None
        p = Path(value)
        return p if p.is_dir() else None

    @staticmethod
    def _valid_file(value: str) -> Path | None:
        if not value:
            return None
        p = Path(value)
        return p if p.is_file() else None

    def _update_format_rows(self) -> None:
        is_coco = self._format() == "coco"
        self._set_row_visible(self._lbl_row, not is_coco)
        self._set_row_visible(self._coco_row, is_coco)

    def _on_format_changed(self, index: int) -> None:
        if self._initializing:
            return
        set_str("label_preview_format", self._format())
        self._update_format_rows()
        self._reload()

    def _reload(self) -> None:
        """重新扫描数据集（切换目录 / 格式时调用）"""
        self._flush_pending_save()
        self._doc = None
        self._reset_view_state()
        self._mask_present = set()
        self._mask_scan_gen += 1  # 让仍在扫描的旧线程结果失效
        self._stop_mask_scan()
        self.browser.viewer.clear_editable_annotations()
        self.browser.viewer.set_mask_overlay(None)
        self.save_btn.setEnabled(False)

        img_dir = self._valid_dir(self.img_browser.path)
        if img_dir is None:
            self._all_images = []
            self._image_class_ids = {}
            self._dataset_class_names = {}
            self._dataset_class_ids = set()
            self._class_map = None
            self._label_dir = None
            self._reset_filters()
            self.filter_count.setText("显示 0 / 0 张")
            self.browser.clear()
            self.info_label.setText("请选择图片目录")
            self._set_edit_available(False)
            self._update_status()
            return

        if self._format() in ("yolo", "mask"):
            self._load_dataset(
                img_dir,
                self._valid_dir(self.lbl_browser.path),
                None,
            )
        else:
            self._load_dataset(
                img_dir,
                None,
                self._valid_file(self.coco_browser.path),
            )

    def _load_dataset(
        self,
        img_dir: Path,
        label_dir: Path | None,
        coco_path: Path | None,
    ) -> None:
        images = sorted(
            f for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS
        )
        self._all_images = images

        if not images:
            self._image_class_ids = {}
            self._dataset_class_names = {}
            self._dataset_class_ids = set()
            self._class_map = None
            self._label_dir = None
            self._doc = None
            self._reset_view_state()
            self._reset_filters()
            self.filter_count.setText("显示 0 / 0 张")
            self.info_label.setText("❌ 图片目录下未找到图片")
            self.browser.clear()
            self._set_edit_available(False)
            self._update_status()
            return

        fmt = self._format()
        names: dict[int, str] = {}
        ids: set[int] = set()
        image_map: dict[Path, set[int]] = {img: set() for img in images}

        if fmt == "mask":
            self._label_dir = label_dir
            self._class_map = None
            self._mask_present = set()
            names = load_mask_class_names(label_dir, img_dir)
            ids = set(names)
            for cid in ids:
                names.setdefault(cid, f"class_{cid}")
            if label_dir:
                paired = sum(
                    1 for img in images
                    if find_mask_path(label_dir, img) is not None
                )
                msg = (
                    f"共 {len(images)} 张图片，{paired} 张已配对"
                    "（语义分割掩码，仅预览/筛选，不支持编辑）"
                )
            else:
                msg = f"共 {len(images)} 张图片；请选择掩码目录后可预览"
            available = False
        elif fmt == "yolo":
            self._label_dir = label_dir
            self._class_map = None
            names = load_yolo_class_names(label_dir, img_dir)
            if label_dir:
                if names:
                    # 有 classes.txt 时先拿到类别列表；每图类别映射在首次筛选时扫描
                    ids = set(names)
                else:
                    # 没有类别文件，只能扫描标签内容来确定类别
                    self._class_map = scan_yolo_class_map(label_dir)
                    for img in images:
                        image_map[img] = set(
                            self._class_map.get(img.stem, set())
                        )
                    ids = {cid for s in image_map.values() for cid in s}
            for cid in ids:
                names.setdefault(cid, f"class_{cid}")

            if label_dir:
                paired = sum(
                    1 for img in images
                    if (label_dir / f"{img.stem}.txt").exists()
                )
                msg = f"共 {len(images)} 张图片，{paired} 张已配对"
            else:
                msg = f"共 {len(images)} 张图片；请选择标签目录后可编辑"
            available = label_dir is not None
        else:
            self._label_dir = None
            self._class_map = None
            available = coco_path is not None
            msg = f"共 {len(images)} 张图片"
            if coco_path:
                try:
                    data = load_coco_data(coco_path)
                    for cat in data.get("categories", []):
                        if not isinstance(cat, dict):
                            continue
                        try:
                            cid = int(cat.get("id"))
                        except (TypeError, ValueError):
                            continue
                        names[cid] = str(cat.get("name", f"class_{cid}"))

                    path_by_name = {img.name.lower(): img for img in images}
                    id_to_path: dict = {}
                    for im in data.get("images", []):
                        if not isinstance(im, dict):
                            continue
                        fn = im.get("file_name")
                        if not fn:
                            continue
                        p = path_by_name.get(
                            Path(str(fn).replace("\\", "/")).name.lower()
                        )
                        if p is not None and im.get("id") is not None:
                            id_to_path[im.get("id")] = p

                    for ann in data.get("annotations", []):
                        if not isinstance(ann, dict):
                            continue
                        p = id_to_path.get(ann.get("image_id"))
                        if p is None:
                            continue
                        try:
                            image_map[p].add(int(ann.get("category_id", 0)))
                        except (TypeError, ValueError):
                            continue

                    ids = set(names)
                    for cls_ids in image_map.values():
                        ids.update(cls_ids)
                    for cid in ids:
                        names.setdefault(cid, f"class_{cid}")
                    matched = sum(1 for img in images if image_map[img])
                    msg += f"，{matched} 张在 COCO 中已有标注"
                except Exception as exc:
                    logger.exception("读取 COCO JSON 失败")
                    error("COCO 读取失败", str(exc), self)
            else:
                msg += "；请选择 COCO JSON 文件后可编辑"

        self._dataset_class_names = names
        self._dataset_class_ids = ids
        self._image_class_ids = image_map

        self._reset_filters()
        self.filter_count.setText(f"显示 {len(images)} / {len(images)} 张")
        self.info_label.setText(msg)
        self._set_edit_available(available)
        self.browser.set_images(images, select_index=0)

    # ------------------------------------------------------------------
    # 筛选 / 搜索
    # ------------------------------------------------------------------

    def _reset_filters(self) -> None:
        """重置类别筛选和搜索框（切换数据集时调用）"""
        self._filter_id = None
        self.search_edit.blockSignals(True)
        self.search_edit.clear()
        self.search_edit.blockSignals(False)
        self._search_timer.stop()
        self._rebuild_filter_combo()

    def _rebuild_filter_combo(self, keep_filter: bool = False) -> None:
        keep = self._filter_id if keep_filter else None
        self._syncing_filter = True
        self.filter_combo.blockSignals(True)
        self.filter_combo.clear()
        self.filter_combo.addItem("全部类别", userData=None)
        for cid in sorted(self._dataset_class_ids):
            name = self._dataset_class_names.get(cid, f"class_{cid}")
            self.filter_combo.addItem(f"{name} [{cid}]", userData=int(cid))
        self.filter_combo.setCurrentIndex(0)
        self._filter_id = None
        if keep is not None:
            idx = self.filter_combo.findData(int(keep))
            if idx >= 0:
                self.filter_combo.setCurrentIndex(idx)
                self._filter_id = int(keep)
        self.filter_combo.blockSignals(False)
        self._syncing_filter = False

    def _on_filter_changed(self, index: int) -> None:
        if self._syncing_filter or index < 0:
            return
        data = self.filter_combo.itemData(index)
        self._filter_id = int(data) if data is not None else None
        if self._filter_id is not None:
            # 筛选期间新框统一使用筛选类别，避免新建后立即被过滤掉
            self._sync_combo_to_class(self._filter_id)
        self._update_edit_controls()
        self._apply_filters()

    def _on_search_text_changed(self, text: str) -> None:
        if text:
            self._search_timer.start()
        else:
            self._search_timer.stop()
            self._apply_filters()

    @staticmethod
    def _fuzzy_match(name: str, query: str) -> bool:
        """模糊匹配：所有关键词都需命中（子串或子序列）。"""
        haystack = name.lower()
        for token in query.lower().split():
            if token in haystack:
                continue
            it = iter(haystack)
            if not all(ch in it for ch in token):
                return False
        return True

    def _ensure_class_map(self) -> None:
        """YOLO 首次按类别筛选时才扫描标签文件，避免大目录加载卡顿。"""
        if self._format() == "mask":
            self._ensure_mask_class_map()
            return
        if self._format() != "yolo" or self._label_dir is None:
            return
        if self._class_map is None:
            self._class_map = scan_yolo_class_map(self._label_dir)
            self._image_class_ids = {
                img: set(self._class_map.get(img.stem, set()))
                for img in self._all_images
            }
            # 保留当前图片未保存的编辑结果
            self._update_current_class_map()
        elif not self._image_class_ids:
            self._image_class_ids = {
                img: set(self._class_map.get(img.stem, set()))
                for img in self._all_images
            }
            self._update_current_class_map()

    def _ensure_mask_class_map(self) -> None:
        """掩码模式首次按类别筛选时后台扫描每张掩码的类别（避免卡 UI）。"""
        if self._class_map is not None or self._label_dir is None:
            return
        worker = self._mask_scan_worker
        if worker is not None:
            if worker.isRunning():
                if self._mask_scan_worker_gen == self._mask_scan_gen:
                    return  # 当前数据集的扫描仍在进行
                worker.terminate()
                worker.wait()
            self._mask_scan_worker = None

        self._mask_scan_gen += 1
        gen = self._mask_scan_gen
        self._mask_scan_worker_gen = gen
        label_dir = self._label_dir
        worker = _MaskClassScanWorker(label_dir, self._all_images)
        worker.finished.connect(
            lambda result, g=gen, d=label_dir: self._on_mask_scan_finished(
                g, result, d
            )
        )
        worker.error.connect(
            lambda msg: logger.warning("扫描掩码类别失败: %s", msg)
        )
        self._mask_scan_worker = worker
        worker.start()

    def _stop_mask_scan(self) -> None:
        """退出前结束掩码扫描线程，避免 QThread 运行中被销毁导致崩溃。"""
        worker = self._mask_scan_worker
        self._mask_scan_worker = None
        if worker is not None and worker.isRunning():
            worker.terminate()
            worker.wait()

    def _on_mask_scan_finished(
        self,
        gen: int,
        result: dict[str, set[int]],
        label_dir: Path,
    ) -> None:
        if (
            gen != self._mask_scan_gen
            or self._format() != "mask"
            or self._label_dir != label_dir
        ):
            return  # 数据集已切换，丢弃旧结果
        self._class_map = result
        self._image_class_ids = {
            img: set(result.get(img.stem, set()))
            for img in self._all_images
        }
        # 掩码里出现的类别若不在类别表中，补上并刷新筛选下拉框
        extra: set[int] = set()
        for cls_ids in result.values():
            extra.update(cls_ids)
        extra -= self._dataset_class_ids
        if extra:
            for cid in extra:
                self._dataset_class_names.setdefault(cid, f"class_{cid}")
            self._dataset_class_ids.update(extra)
            self._rebuild_filter_combo(keep_filter=True)
        self._apply_filters()

    def _redraw_mask_overlay(self) -> None:
        """按当前图片和类别筛选重绘掩码叠加层。"""
        viewer = self.browser.viewer
        if self._format() != "mask":
            viewer.set_mask_overlay(None)
            return
        path = self.browser.current_path
        mask_path = (
            find_mask_path(self._label_dir, path)
            if path is not None and self._label_dir is not None
            else None
        )
        if mask_path is None:
            self._mask_present = set()
            viewer.set_mask_overlay(None)
            return
        try:
            image, present = render_mask_overlay(mask_path, self._filter_id)
        except Exception:  # noqa: BLE001
            logger.exception("读取掩码失败: %s", mask_path)
            self._mask_present = set()
            viewer.set_mask_overlay(None)
            return
        self._mask_present = present
        if image is None or image.isNull():
            viewer.set_mask_overlay(None)
            return
        w, h = self.browser.image_size
        viewer.set_mask_overlay(
            QPixmap.fromImage(image),
            logical_size=(w, h) if w > 0 and h > 0 else None,
        )

    def _apply_filters(self) -> None:
        total = len(self._all_images)
        query = self.search_edit.text().strip()
        if self._filter_id is not None:
            self._ensure_class_map()
            if (
                self._format() == "mask"
                and self._filter_id != 0
                and self._class_map is None
            ):
                # 掩码类别映射还在后台扫描
                self.filter_count.setText(
                    f"正在扫描掩码类别… 共 {total} 张"
                )
                return

        # 掩码背景(0)出现在所有图片中，不参与图片过滤
        bg_filter = self._format() == "mask" and self._filter_id == 0
        filtered: list[Path] = []
        if total:
            for img in self._all_images:
                if (
                    self._filter_id is not None
                    and not bg_filter
                    and self._filter_id not in self._image_class_ids.get(img, set())
                ):
                    continue
                if query and not self._fuzzy_match(img.name, query):
                    continue
                filtered.append(img)

        self.filter_count.setText(f"显示 {len(filtered)} / {total} 张")

        if total == 0:
            return

        current = self.browser.current_path

        if not filtered:
            if current is not None and self._doc is not None and self._doc.dirty:
                self._flush_pending_save()
            self._doc = None
            self._reset_view_state()
            self._mask_present = set()
            self.browser.clear()
            self._update_edit_controls()
            self._update_status("筛选后无匹配图片")
            return

        if current is not None and current in filtered:
            # 当前图仍在结果中：只更新缩略图列表，保留大图缩放和未保存修改
            idx = filtered.index(current)
            self.browser.update_image_list(filtered, idx)
            self._render_visible_annotations(
                select_doc_index=self._selected_doc_index
            )
            if self._format() == "mask":
                self._redraw_mask_overlay()
            self._update_status()
            return

        # 当前图被筛掉：像切换图片一样处理未保存修改
        if current is not None:
            self._flush_pending_save()
        self.browser.set_images(filtered, select_index=0)

    # ------------------------------------------------------------------
    # 图片 / 标注加载
    # ------------------------------------------------------------------

    def _on_image_selected(self, idx: int, path: Path) -> None:
        self._flush_pending_save()

        pixmap = self.browser.current_pixmap
        if pixmap is None or pixmap.isNull():
            return

        w, h = self.browser.image_size
        if w <= 0 or h <= 0:
            w, h = pixmap.width(), pixmap.height()
        doc: LabelDocument | None = None
        try:
            if self._format() == "yolo":
                lbl_dir = self._valid_dir(self.lbl_browser.path)
                if lbl_dir is not None:
                    label_path = lbl_dir / f"{path.stem}.txt"
                    doc = load_yolo_document(label_path, path, w, h, lbl_dir)
            elif self._format() == "coco":
                json_path = self._valid_file(self.coco_browser.path)
                if json_path is not None:
                    doc = load_coco_document(json_path, path, w, h)
            # mask 模式：没有几何标注文档，直接由 _redraw_mask_overlay 绘制
        except Exception as exc:
            logger.exception("加载标注失败: %s", path)
            error("标注加载失败", str(exc), self)
            doc = None

        self._doc = doc
        self._selected_index = -1
        self._selected_doc_index = -1

        if doc is not None:
            self._refresh_classes(doc)
            if self._filter_id is not None:
                self._sync_combo_to_class(self._filter_id)
        else:
            self._rebuild_class_combo(
                sorted(self._dataset_class_ids), self._dataset_class_names
            )

        self._render_visible_annotations()
        self._redraw_mask_overlay()
        self._update_edit_controls()
        self._update_status()

    def _set_edit_available(self, available: bool) -> None:
        self.edit_check.setEnabled(available)
        if not available and self.edit_check.isChecked():
            self.edit_check.setChecked(False)
        self._update_edit_controls()

    # ------------------------------------------------------------------
    # 可见标注渲染 / 下标映射
    # ------------------------------------------------------------------

    def _reset_view_state(self) -> None:
        self._visible_indices = []
        self._selected_index = -1
        self._selected_doc_index = -1

    def _render_visible_annotations(self, select_doc_index: int | None = None) -> None:
        """按当前类别筛选重建可编辑标注层（隐藏的标注仍在 doc 中）。"""
        doc = self._doc
        if doc is None:
            self._visible_indices = []
            annotations: list[dict] = []
        else:
            if self._filter_id is None:
                self._visible_indices = list(range(len(doc.annotations)))
            else:
                self._visible_indices = [
                    i for i, ann in enumerate(doc.annotations)
                    if int(ann["class_id"]) == self._filter_id
                ]
            annotations = [doc.annotations[i] for i in self._visible_indices]

        viewer = self.browser.viewer
        viewer.set_editable_annotations(annotations)
        viewer.set_edit_enabled(self.edit_check.isChecked())
        self._selected_index = -1
        self._selected_doc_index = -1

        if select_doc_index is not None and select_doc_index in self._visible_indices:
            view_index = self._visible_indices.index(select_doc_index)
            viewer.select_annotation(view_index)

        self._update_edit_controls()

    def _doc_index_for_view(self, view_index: int) -> int:
        if 0 <= view_index < len(self._visible_indices):
            return self._visible_indices[view_index]
        return -1

    def _view_index_for_doc(self, doc_index: int) -> int:
        try:
            return self._visible_indices.index(doc_index)
        except ValueError:
            return -1

    def _update_current_class_map(self) -> None:
        """编辑后同步内存中的图片-类别映射（不立即重新筛选列表）。"""
        doc = self._doc
        path = self.browser.current_path
        if doc is None or path is None:
            return
        self._image_class_ids[path] = {
            int(ann["class_id"]) for ann in doc.annotations
        }

    # ------------------------------------------------------------------
    # 类别
    # ------------------------------------------------------------------

    def _refresh_classes(self, doc: LabelDocument) -> None:
        ids = set(self._dataset_class_ids) | set(doc.class_names)
        ids.update(int(ann["class_id"]) for ann in doc.annotations)
        if not ids:
            ids.add(0)

        names = dict(self._dataset_class_names)
        names.update(doc.class_names)
        for cid in ids:
            names.setdefault(cid, f"class_{cid}")
        self._rebuild_class_combo(sorted(ids), names)

    def _rebuild_class_combo(self, ids: list[int], names: dict[int, str]) -> None:
        self._syncing_combo = True
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for cid in ids:
            self.class_combo.addItem(
                f"{names.get(cid, f'class_{cid}')} [{cid}]",
                userData=int(cid),
            )

        preferred = get_int(f"label_preview_class_{self._format()}", -1)
        idx = self.class_combo.findData(preferred)
        if idx < 0:
            idx = self.class_combo.findData(self._current_class_id)
        if idx < 0 and self.class_combo.count() > 0:
            idx = 0
        self.class_combo.setCurrentIndex(idx if idx >= 0 else -1)
        self._current_class_id = (
            int(self.class_combo.itemData(idx)) if idx >= 0 else 0
        )
        self.class_combo.blockSignals(False)
        self._syncing_combo = False
        self._update_edit_controls()

    def _sync_combo_to_class(self, class_id: int) -> None:
        idx = self.class_combo.findData(int(class_id))
        if idx < 0:
            return
        self._syncing_combo = True
        self.class_combo.blockSignals(True)
        self.class_combo.setCurrentIndex(idx)
        self.class_combo.blockSignals(False)
        self._syncing_combo = False
        self._current_class_id = int(class_id)

    def _on_class_changed(self, index: int) -> None:
        if self._syncing_combo or index < 0:
            return
        data = self.class_combo.itemData(index)
        if data is None:
            return
        class_id = int(data)

        doc = self._doc
        doc_index = self._selected_doc_index
        has_selection = (
            self.edit_check.isChecked()
            and doc is not None
            and 0 <= doc_index < len(doc.annotations)
        )

        # 筛选状态：下拉框只用于修改选中框的类别
        if self._filter_id is not None:
            if has_selection and int(doc.annotations[doc_index]["class_id"]) != class_id:
                doc.set_class(doc_index, class_id)
                ann = doc.annotations[doc_index]
                self._update_current_class_map()
                self._render_visible_annotations()
                self._sync_combo_to_class(self._filter_id)
                self._update_status(
                    f"已将 #{doc_index + 1} 改为「{ann['label']}」，"
                    "已从当前筛选隐藏"
                )
            else:
                # 没有选中框时恢复为筛选类别，避免误以为新框类别已改变
                self._sync_combo_to_class(self._filter_id)
                self._update_status()
            return

        # 未筛选：下拉框同时作为新框类别
        self._current_class_id = class_id
        set_int(f"label_preview_class_{self._format()}", class_id)

        if has_selection:
            ann = doc.annotations[doc_index]
            if int(ann["class_id"]) != class_id:
                doc.set_class(doc_index, class_id)
                self._update_current_class_map()
                view_index = self._view_index_for_doc(doc_index)
                if view_index >= 0:
                    self.browser.viewer.update_annotation_style(
                        view_index, ann["color"], ann["label"]
                    )
                self._update_status("已修改类别")
                return
        self._update_status()

    # ------------------------------------------------------------------
    # 编辑操作
    # ------------------------------------------------------------------

    def _on_edit_toggled(self, checked: bool) -> None:
        self.browser.viewer.set_edit_enabled(checked)
        self._selected_index = self.browser.viewer.selected_annotation
        self._selected_doc_index = self._doc_index_for_view(self._selected_index)
        self._update_edit_controls()
        self._update_status()

    def _on_rect_drawn(self, rect) -> None:
        doc = self._doc
        if doc is None or not self.edit_check.isChecked():
            return
        class_id = (
            self._filter_id
            if self._filter_id is not None
            else self._current_class_id
        )
        doc.add_bbox(rect, class_id)
        self._update_current_class_map()
        doc_index = len(doc.annotations) - 1

        # 新框类别在当前筛选下一定可见，直接追加单项；不要在这里整体重建
        # 标注层 —— 此时仍处于 viewer 的鼠标释放事件里。
        self._visible_indices.append(doc_index)
        self.browser.viewer.append_editable_annotation(
            doc.annotations[doc_index], select=True
        )
        self._update_status("已新增")

    def _on_annotation_selected(self, index: int) -> None:
        self._selected_index = index
        self._selected_doc_index = self._doc_index_for_view(index)
        doc = self._doc
        if doc is not None and 0 <= self._selected_doc_index < len(doc.annotations):
            ann = doc.annotations[self._selected_doc_index]
            self._sync_combo_to_class(int(ann["class_id"]))
        self._update_edit_controls()
        self._update_status()

    def _on_annotation_modified(self, index: int) -> None:
        if self._doc is not None:
            self._doc.dirty = True
        self._update_status("已修改")

    def _on_delete_requested(self, index: int = -1) -> None:
        if not self.edit_check.isChecked():
            return
        view_index = index if index >= 0 else self._selected_index
        self._delete_at(self._doc_index_for_view(view_index))

    def _on_delete_clicked(self) -> None:
        self._delete_at(self._selected_doc_index)

    def _delete_at(self, doc_index: int) -> None:
        doc = self._doc
        if doc is None or not (0 <= doc_index < len(doc.annotations)):
            return
        doc.remove(doc_index)
        self._update_current_class_map()
        self._reset_view_state()
        self._render_visible_annotations()
        self._update_status("已删除")

    # ------------------------------------------------------------------
    # 保存
    # ------------------------------------------------------------------

    def _on_save_clicked(self) -> None:
        self._save_current()

    def _save_current(self) -> bool:
        doc = self._doc
        if doc is None:
            return False
        try:
            doc.save()
        except Exception as exc:
            logger.exception("保存标注失败")
            error("保存失败", str(exc), self)
            return False
        self._update_status("✅ 已保存")
        return True

    def _flush_pending_save(self) -> None:
        """切换图片/目录前处理未保存修改。"""
        doc = self._doc
        self._doc = None
        self._reset_view_state()
        if doc is None or not doc.dirty:
            return
        if not confirm(
            "未保存的修改",
            "当前图片的标注有未保存修改，是否保存？",
            self,
        ):
            return
        try:
            doc.save()
        except Exception as exc:
            logger.exception("保存标注失败")
            error("保存失败", str(exc), self)

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------

    def _update_edit_controls(self) -> None:
        doc = self._doc
        editing = self.edit_check.isChecked()
        self.class_combo.setEnabled(
            editing
            and doc is not None
            and self.class_combo.count() > 0
        )
        self.save_btn.setEnabled(doc is not None)
        self.delete_btn.setEnabled(
            editing and doc is not None
            and 0 <= self._selected_doc_index < len(doc.annotations)
        )

    def _update_status(self, extra: str = "") -> None:
        parts: list[str] = []
        doc = self._doc
        if self._format() == "mask":
            if self.browser.current_path is None:
                parts.append("未加载掩码")
            elif self._mask_present:
                names = [
                    self._dataset_class_names.get(cid, f"class_{cid}")
                    for cid in sorted(self._mask_present)
                ]
                parts.append("掩码类别: " + ", ".join(names))
            else:
                parts.append("无掩码或掩码为空")
        elif doc is None:
            parts.append("未加载标注")
        else:
            if self._filter_id is None:
                text = f"{len(doc.annotations)} 个目标"
            else:
                visible = sum(
                    1 for ann in doc.annotations
                    if int(ann["class_id"]) == self._filter_id
                )
                text = f"可见 {visible} / 共 {len(doc.annotations)} 个目标"
            if doc.dirty:
                text += "（*未保存）"
            parts.append(text)
            if 0 <= self._selected_doc_index < len(doc.annotations):
                ann = doc.annotations[self._selected_doc_index]
                parts.append(
                    f"已选中 #{self._selected_doc_index + 1}「{ann['label']}」"
                )
        if self._filter_id is not None:
            name = self._dataset_class_names.get(
                self._filter_id, f"class_{self._filter_id}"
            )
            parts.append(f"仅显示「{name}」")
        if extra:
            parts.append(extra)
        self.edit_status.setText("  |  ".join(parts))

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _load_settings(self) -> None:
        self._initializing = True
        fmt = get_str("label_preview_format", "yolo")
        fmt_index = {"yolo": 0, "coco": 1, "mask": 2}.get(fmt, 0)
        self.format_combo.setCurrentIndex(fmt_index)
        self.img_browser.path = get_str("label_preview_img_dir")
        self.lbl_browser.path = get_str("label_preview_lbl_dir")
        self.coco_browser.path = get_str("label_preview_coco_json")
        self._current_class_id = get_int("label_preview_class_yolo", 0)
        self._initializing = False

        self._update_format_rows()
        self._reload()
