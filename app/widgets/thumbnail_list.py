"""通用缩略图列表组件：懒加载 + 水平滚轮

线程安全注意：
- ``QPixmap`` 只能在 GUI 线程使用，后台线程一律用 ``QImage``（QImage 可跨线程），
  回到主线程后再 ``QPixmap.fromImage()``。否则会偶发 access violation 硬崩溃。
- 运行中的 ``QThread`` 对象必须一直被引用（``_loader`` / ``_retired_loaders``），
  否则被 Python GC 回收时 QThread 析构会直接终止进程。

内存注意：只为可视区域附近的项生成缩略图，滚动离开后回收对应 QIcon，
大目录（数万张）下常驻缩略图数量保持常数级。
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QSize, Signal, QThread, QTimer
from PySide6.QtGui import QIcon, QImage, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import qconfig, Theme

THUMB_SIZE = QSize(100, 80)
BATCH_SIZE = 40
SCROLL_DEBOUNCE_MS = 150
# 可视区域两侧额外保留的缩略图数量（超出则回收 QIcon）
KEEP_BUFFER = 80


def _load_thumb_image(path: Path) -> QImage:
    """读取并缩放缩略图（可在任意线程调用，返回 QImage）。"""
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)

    # 尽量让解码器直接按目标尺寸读取，避免超大图完整解码
    size = reader.size()
    if size.isValid() and not size.isEmpty():
        target = size.scaled(
            THUMB_SIZE, Qt.AspectRatioMode.KeepAspectRatio
        )
        if target.isValid() and not target.isEmpty():
            reader.setScaledSize(target)

    image = reader.read()
    if image.isNull():
        # 某些格式不支持 scaled 读取，回退到完整解码
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        image = reader.read()
    if image.isNull():
        return QImage()

    if (
        image.width() > THUMB_SIZE.width()
        or image.height() > THUMB_SIZE.height()
    ):
        image = image.scaled(
            THUMB_SIZE,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    return image


def _make_icon(path: Path) -> QPixmap:
    """GUI 线程专用：读图并转成 QPixmap。"""
    image = _load_thumb_image(path)
    return QPixmap.fromImage(image) if not image.isNull() else QPixmap()


class _ThumbLoader(QThread):
    """后台线程：生成缩略图（只产出 QImage，不碰 QPixmap）"""

    batch_ready = Signal(int, list)  # generation, list[(index, QImage)]

    def __init__(
        self,
        generation: int,
        items: list[tuple[int, Path]],
    ) -> None:
        super().__init__()
        self._generation = generation
        # 线程持有独立副本，避免主线程修改列表时产生竞态
        self._items = list(items)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        results: list[tuple[int, QImage]] = []
        for i, path in self._items:
            if self._cancelled:
                break
            image = _load_thumb_image(path)
            if not image.isNull():
                results.append((i, image))
        if results and not self._cancelled:
            self.batch_ready.emit(self._generation, results)


class ThumbnailList(QWidget):
    """缩略图列表：防抖滚动 + 后台生成缩略图

    用法:
        thumbs = ThumbnailList()
        thumbs.image_clicked.connect(self._on_clicked)
        thumbs.set_images(image_paths)
    """

    image_clicked = Signal(int, Path)  # index, path

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._image_files: list[Path] = []
        # 当前已设置 QIcon 的索引
        self._loaded: set[int] = set()
        # 正在后台生成缩略图的索引
        self._pending: set[int] = set()
        # 当前 loader 携带的索引（用于回收加载失败的占位）
        self._loading_indices: set[int] = set()
        # 解码失败的索引（不重复后台重试）
        self._failed: set[int] = set()
        self._loader: _ThumbLoader | None = None
        # 已取消但仍在退出的线程：必须保活到 finished，不能提前丢引用
        self._retired_loaders: set[_ThumbLoader] = set()
        # 列表版本号：旧线程迟到的结果直接丢弃
        self._generation: int = 0

        # 防抖定时器
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.timeout.connect(self._start_load_batch)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._list = QListWidget()
        self._list.setFlow(QListWidget.Flow.LeftToRight)
        self._list.setViewMode(QListWidget.ViewMode.IconMode)
        self._list.setIconSize(THUMB_SIZE)
        self._list.setGridSize(QSize(THUMB_SIZE.width() + 12, THUMB_SIZE.height() + 30))
        self._list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self._list.setWrapping(False)
        self._list.setHorizontalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self._list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setFixedHeight(THUMB_SIZE.height() + 40)
        self._list.itemClicked.connect(self._on_item_clicked)
        self._list.horizontalScrollBar().valueChanged.connect(self._on_scrolled)
        self._list.wheelEvent = self._wheel_event

        layout.addWidget(self._list)

        # 主题感知的文字颜色
        self._update_list_style()
        qconfig.themeChanged.connect(self._update_list_style)

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._shutdown_loaders)

    # ---- 公共 API ----

    def set_images(self, paths: list[Path]) -> None:
        """设置图片列表（全量文件名秒显，缩略图按可视区域懒加载）"""
        self._generation += 1
        self._cancel_loader()
        self._image_files = list(paths)
        self._loaded.clear()
        self._pending.clear()
        self._loading_indices.clear()
        self._failed.clear()
        self._list.clear()

        for img in self._image_files:
            item = QListWidgetItem(img.name)
            item.setData(Qt.ItemDataRole.UserRole, str(img))
            item.setToolTip(img.name)
            self._list.addItem(item)

        # 首批缩略图也走后台（QImage），避免筛选/搜索时主线程同步解码大量图片
        self._start_load_batch()

    def clear(self) -> None:
        self._generation += 1
        self._cancel_loader()
        self._image_files.clear()
        self._loaded.clear()
        self._pending.clear()
        self._loading_indices.clear()
        self._failed.clear()
        self._list.clear()

    @property
    def count(self) -> int:
        return len(self._image_files)

    @property
    def current_index(self) -> int:
        return self._list.currentRow()

    def set_current_row(self, index: int) -> None:
        self._list.setCurrentRow(index)
        self._ensure_thumbnail(index)

    def path_at(self, index: int) -> Path | None:
        if 0 <= index < len(self._image_files):
            return self._image_files[index]
        return None

    # ---- 内部 ----

    def _update_list_style(self) -> None:
        """根据当前主题设置列表项颜色"""
        is_dark = qconfig.theme == Theme.DARK
        color = "#ffffff" if is_dark else "#000000"
        self._list.setStyleSheet(
            f"QListWidget {{ background: transparent; }}"
            f"QListWidget::item {{ color: {color}; }}"
        )

    def _cancel_loader(self) -> None:
        """取消当前批次；不阻塞 UI，线程退出前保持引用。"""
        self._debounce.stop()
        self._pending.clear()
        self._loading_indices.clear()
        loader = self._loader
        self._loader = None
        if loader is None:
            return
        loader.cancel()
        if loader.isRunning():
            self._retired_loaders.add(loader)
            loader.finished.connect(self._on_loader_finished)

    def _on_loader_finished(self) -> None:
        """线程退出后回收引用；若可视区仍有缺失缩略图则继续下一批"""
        loader = self.sender()
        if self._loader is loader:
            self._loader = None
            generation = getattr(loader, "_generation", -1)
            if (
                loader is not None
                and generation == self._generation
                and self._image_files
                and self._missing_in_visible()
            ):
                QTimer.singleShot(0, self._start_load_batch)
        self._retired_loaders.discard(loader)

    def _on_scrolled(self, value: int) -> None:
        """滚动时防抖，停止滚动 150ms 后才加载新进入视口的缩略图"""
        self._debounce.start(SCROLL_DEBOUNCE_MS)

    def _visible_range(self) -> tuple[int, int]:
        """根据水平滚动位置估算当前视口内的项索引范围（含少量预取）。"""
        n = len(self._image_files)
        if n == 0:
            return 0, -1
        cell_w = max(1, self._list.gridSize().width())
        viewport_w = max(1, self._list.viewport().width())
        x = self._list.horizontalScrollBar().value()
        margin = 2
        first = max(0, int(x // cell_w) - margin)
        last = min(n - 1, int((x + viewport_w) // cell_w) + margin)
        if last < first:
            return first, first - 1
        return first, last

    def _keep_range(self) -> tuple[int, int]:
        first, last = self._visible_range()
        n = len(self._image_files)
        if n == 0 or first > last:
            return 0, -1
        return max(0, first - KEEP_BUFFER), min(n - 1, last + KEEP_BUFFER)

    def _missing_in_visible(self) -> list[int]:
        first, last = self._visible_range()
        if first > last:
            return []
        missing: list[int] = []
        for idx in range(first, last + 1):
            if idx in self._loaded or idx in self._pending or idx in self._failed:
                continue
            item = self._list.item(idx)
            if item is None:
                continue
            if not item.icon().isNull():
                self._loaded.add(idx)
                continue
            missing.append(idx)
        return missing

    def _evict_far_thumbs(self) -> None:
        """回收远离可视区域（且非当前选中项）的缩略图，限制常驻内存。"""
        if not self._loaded:
            return
        keep_first, keep_last = self._keep_range()
        current = self._list.currentRow()
        stale = [
            i for i in self._loaded
            if i != current and not (keep_first <= i <= keep_last)
        ]
        for i in stale:
            item = self._list.item(i)
            if item is not None:
                item.setIcon(QIcon())
            self._loaded.discard(i)

    def _start_load_batch(self) -> None:
        """启动后台线程生成可视区域缺失的下一批缩略图"""
        if not self._image_files:
            return
        self._evict_far_thumbs()
        if self._loader is not None and self._loader.isRunning():
            return

        missing = self._missing_in_visible()
        if not missing:
            return
        chunk = missing[:BATCH_SIZE]
        items = [(i, self._image_files[i]) for i in chunk]
        self._pending.update(chunk)
        self._loading_indices = set(chunk)

        loader = _ThumbLoader(self._generation, items)
        loader.batch_ready.connect(self._on_batch_ready)
        loader.finished.connect(self._on_loader_finished)
        self._loader = loader
        loader.start()

    def _on_batch_ready(self, generation: int, results: list[tuple[int, QImage]]) -> None:
        """主线程：把后台生成的 QImage 转成 QPixmap 设到列表项"""
        if generation != self._generation:
            return
        attempted = self._loading_indices
        self._loading_indices = set()
        for i, image in results:
            self._pending.discard(i)
            item = self._list.item(i)
            if item is not None:
                item.setIcon(QPixmap.fromImage(image))
                self._loaded.add(i)
        # 解码失败的索引也移出 pending，并记录以免重复后台重试
        self._pending.difference_update(attempted)
        result_ids = {i for i, _ in results}
        self._failed.update(attempted - result_ids)
        self._evict_far_thumbs()
        # 当前批次完成后若可视区仍有缺失（视口变宽/快速滚动），继续加载下一批
        if self._missing_in_visible():
            QTimer.singleShot(0, self._start_load_batch)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        idx = self._list.row(item)
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        self._ensure_thumbnail(idx)
        self.image_clicked.emit(idx, path)

    def _ensure_thumbnail(self, idx: int) -> None:
        """确保指定行有缩略图（GUI 线程）"""
        if idx < 0 or idx >= len(self._image_files):
            return
        item = self._list.item(idx)
        if item is None or not item.icon().isNull():
            if item is not None:
                self._loaded.add(idx)
            return
        item.setIcon(_make_icon(self._image_files[idx]))
        self._loaded.add(idx)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._image_files and hasattr(self, "_debounce"):
            self._debounce.start(SCROLL_DEBOUNCE_MS)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._image_files and hasattr(self, "_debounce"):
            self._debounce.start(SCROLL_DEBOUNCE_MS)

    def _wheel_event(self, event) -> None:
        delta = event.angleDelta().y()
        bar = self._list.horizontalScrollBar()
        bar.setValue(bar.value() - delta)

    def _shutdown_loaders(self) -> None:
        """应用退出前等待后台线程结束，避免 QThread 析构时进程崩溃"""
        self._debounce.stop()
        loaders: list[_ThumbLoader] = []
        if self._loader is not None:
            loaders.append(self._loader)
        loaders.extend(self._retired_loaders)
        for loader in loaders:
            loader.cancel()
        for loader in loaders:
            if not loader.isRunning():
                continue
            if not loader.wait(3000):
                # 极端情况下解码卡在 native 代码里；退出阶段强制结束，
                # 总比 QThread 析构崩溃好。
                loader.terminate()
                loader.wait(1000)
        self._retired_loaders.clear()
        self._loader = None
