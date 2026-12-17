"""通用图片浏览器：缩略图列表 + ImageViewer + 圆形导航按钮"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QSize, Signal
from PySide6.QtGui import QImageReader, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.widgets.image_viewer import ImageViewer
from app.widgets.thumbnail_list import ThumbnailList

# 显示用解码上限：超过该边长的超大图按比例降采样解码后再显示，
# 场景坐标仍按原图尺寸建立。<= 该边长的图片完全走原路径，画质不变。
DISPLAY_MAX_DIM = 4096


def _load_display_image(path: Path) -> tuple[QPixmap, tuple[int, int]] | None:
    """读取用于显示的图片，返回 ``(pixmap, 原始尺寸)``。

    超大图（长边 > DISPLAY_MAX_DIM）用 QImageReader 直接降采样解码，
    避免整张 20k×20k 图解码进内存；带 90°/270° EXIF 旋转的图片回退
    到完整读取，保证方向与原逻辑一致。
    """
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and not size.isEmpty():
        orig_w, orig_h = size.width(), size.height()
        if max(orig_w, orig_h) > DISPLAY_MAX_DIM:
            try:
                trans = reader.transformation()
                value = getattr(trans, "value", trans)
                # Qt6 中 bit 0x4 表示 90°/270° 旋转（会交换宽高）
                dims_safe = (int(value) & 4) == 0
            except Exception:  # noqa: BLE001
                dims_safe = False
            if dims_safe:
                target = QSize(orig_w, orig_h).scaled(
                    DISPLAY_MAX_DIM,
                    DISPLAY_MAX_DIM,
                    Qt.AspectRatioMode.KeepAspectRatio,
                )
                if target.isValid() and not target.isEmpty():
                    reader.setScaledSize(target)
                    image = reader.read()
                    if not image.isNull():
                        pixmap = QPixmap.fromImage(image)
                        if not pixmap.isNull():
                            return pixmap, (orig_w, orig_h)

    pixmap = QPixmap(str(path))
    if pixmap.isNull():
        return None
    return pixmap, (pixmap.width(), pixmap.height())

NAV_BTN_STYLE = """
    QPushButton {
        background: rgba(0, 0, 0, 0.35);
        color: white;
        border: none;
        border-radius: 24px;
        font-size: 20px;
        min-width: 48px;
        max-width: 48px;
        min-height: 48px;
        max-height: 48px;
    }
    QPushButton:hover {
        background: rgba(0, 0, 0, 0.65);
    }
"""


class ImageBrowser(QWidget):
    """缩略图列表 + 图片预览 + 左右导航。

    用法:
        browser = ImageBrowser()
        browser.image_selected.connect(self._on_selected)
        layout.addWidget(browser)

        browser.set_images(paths)
        browser.current_path
        browser.show_annotations(anns)
    """

    # 用户选中了某张图片（缩略图点击 / 导航按钮）
    image_selected = Signal(int, Path)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

        self._current_index: int = -1
        self._current_pixmap: QPixmap | None = None
        # 当前图片的原始像素尺寸（pixmap 可能是为显示降采样后的版本）
        self._current_image_size: tuple[int, int] = (0, 0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # ---- 缩略图列表 ----
        self.thumb_list = ThumbnailList()
        self.thumb_list.image_clicked.connect(self._on_thumb_clicked)
        layout.addWidget(self.thumb_list)

        # ---- 预览区 + 导航按钮 ----
        preview_container = QWidget()
        preview_container.setMinimumHeight(300)
        container_layout = QHBoxLayout(preview_container)
        container_layout.setContentsMargins(0, 0, 0, 0)

        self.viewer = ImageViewer()
        container_layout.addWidget(self.viewer)

        self.prev_btn = QPushButton("◀")
        self.prev_btn.setToolTip("上一张")
        self.prev_btn.setStyleSheet(NAV_BTN_STYLE)
        self.prev_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prev_btn.setParent(self.viewer)
        self.prev_btn.clicked.connect(self.go_prev)

        self.next_btn = QPushButton("▶")
        self.next_btn.setToolTip("下一张")
        self.next_btn.setStyleSheet(NAV_BTN_STYLE)
        self.next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_btn.setParent(self.viewer)
        self.next_btn.clicked.connect(self.go_next)

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout.addWidget(preview_container, 1)

        # 点击 viewer 也让 ImageBrowser 获得焦点
        self.viewer.viewport().installEventFilter(self)

    # ---- 公共 API ----

    def set_images(self, paths: list[Path], select_index: int = 0) -> None:
        """加载图片列表，选中指定索引。路径为空则清空。"""
        self._current_index = -1
        self._current_pixmap = None
        self._current_image_size = (0, 0)

        if not paths:
            self.thumb_list.clear()
            self.viewer.set_image(None)
            self._update_nav_buttons()
            return

        self.thumb_list.set_images(paths)
        idx = max(0, min(select_index, len(paths) - 1))
        self._select(idx, emit=True)

    def update_image_list(self, paths: list[Path], select_index: int = 0) -> None:
        """只更新缩略图列表和当前索引，不重载大图、不发射 image_selected。

        用于筛选/搜索：调用方需保证当前显示的大图仍在 ``paths`` 中，
        并把它的新下标传入 ``select_index``，这样预览缩放不会被重置。
        """
        if not paths:
            self.clear()
            return
        idx = max(0, min(select_index, len(paths) - 1))
        self.thumb_list.set_images(paths)
        self._current_index = idx
        self.thumb_list.set_current_row(idx)
        self._update_nav_buttons()

    def clear(self) -> None:
        self.set_images([])

    def go_prev(self) -> None:
        if self._current_index > 0:
            self._select(self._current_index - 1, emit=True)

    def go_next(self) -> None:
        if self._current_index < self.thumb_list.count - 1:
            self._select(self._current_index + 1, emit=True)

    @property
    def current_index(self) -> int:
        return self._current_index

    @property
    def current_path(self) -> Path | None:
        return self.thumb_list.path_at(self._current_index)

    @property
    def current_pixmap(self) -> QPixmap | None:
        return self._current_pixmap

    @property
    def image_size(self) -> tuple[int, int]:
        """当前图片的原始 ``(width, height)``（不是显示 pixmap 的尺寸）。"""
        return self._current_image_size

    @property
    def count(self) -> int:
        return self.thumb_list.count

    def show_annotations(self, annotations: list[dict]) -> None:
        """替换叠加层"""
        self.viewer.clear_overlays()
        for ann in annotations:
            if ann["type"] == "bbox":
                self.viewer.add_bbox(ann["rect"], ann["color"], ann["label"])
            elif ann["type"] == "polygon":
                self.viewer.add_polygon(ann["points"], ann["color"], ann["label"])

    # ---- 内部 ----

    def _on_thumb_clicked(self, idx: int, path: Path) -> None:
        self._select(idx, emit=True)

    def _select(self, idx: int, *, emit: bool = False) -> None:
        """选中某张图，显示大图"""
        if idx < 0 or idx >= self.thumb_list.count:
            return

        path = self.thumb_list.path_at(idx)
        if path is None or not path.exists():
            return

        loaded = _load_display_image(path)
        if loaded is None:
            return
        pixmap, orig_size = loaded

        self._current_index = idx
        self._current_pixmap = pixmap
        self._current_image_size = orig_size
        self.thumb_list.set_current_row(idx)
        self.viewer.set_image(pixmap, logical_size=orig_size)
        self._update_nav_buttons()

        if emit:
            self.image_selected.emit(idx, path)

        self.setFocus()

    def _update_nav_buttons(self) -> None:
        total = self.thumb_list.count
        self.prev_btn.setEnabled(self._current_index > 0)
        self.next_btn.setEnabled(self._current_index < total - 1)

    def set_nav_enabled(self, enabled: bool) -> None:
        """推理中禁用列表和导航按钮"""
        self.prev_btn.setEnabled(enabled and self._current_index > 0)
        self.next_btn.setEnabled(enabled and self._current_index < self.thumb_list.count - 1)

    # ---- 按钮定位 ----

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_nav_buttons()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        from PySide6.QtCore import QTimer
        QTimer.singleShot(50, self._position_nav_buttons)

    def _position_nav_buttons(self) -> None:
        vw = self.viewer.width()
        vh = self.viewer.height()
        center_y = max(0, (vh - 48) // 2)
        self.prev_btn.move(12, center_y)
        self.next_btn.move(max(0, vw - 60), center_y)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Left:
            self.go_prev()
        elif event.key() == Qt.Key.Key_Right:
            self.go_next()
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            # 编辑模式下支持删除选中标注；非编辑模式 viewer 会忽略
            self.viewer.keyPressEvent(event)
        else:
            super().keyPressEvent(event)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == event.type().MouseButtonPress:
            self.setFocus()
        return super().eventFilter(obj, event)

