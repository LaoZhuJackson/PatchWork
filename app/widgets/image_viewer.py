"""通用图片查看器：QGraphicsView 封装，支持缩放、拖拽、叠加绘制"""
from __future__ import annotations

from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
    QWheelEvent,
    QMouseEvent,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

ZOOM_FACTOR = 1.15
HANDLE_PX = 8.0  # 缩放把手的屏幕尺寸（像素，不随缩放变化）

# 八个缩放手柄的方向 -> 鼠标指针
_HANDLE_CURSORS = {
    (-1, -1): Qt.CursorShape.SizeFDiagCursor,
    (1, 1): Qt.CursorShape.SizeFDiagCursor,
    (1, -1): Qt.CursorShape.SizeBDiagCursor,
    (-1, 1): Qt.CursorShape.SizeBDiagCursor,
    (0, -1): Qt.CursorShape.SizeVerCursor,
    (0, 1): Qt.CursorShape.SizeVerCursor,
    (-1, 0): Qt.CursorShape.SizeHorCursor,
    (1, 0): Qt.CursorShape.SizeHorCursor,
}


class _EditableAnnotationItem(QGraphicsItem):
    """可编辑的标注项（bbox / polygon）。

    - 左键拖动内部：整体移动（限制在图片范围内）
    - 左键拖动 bbox 的八个把手：缩放
    - 选中后鼠标指针会随把手方向变化
    - 松开时把新几何写回 ``annotation`` dict，并通知 ImageViewer
    """

    def __init__(self, index: int, annotation: dict, viewer: "ImageViewer") -> None:
        super().__init__()
        self._index = index
        self._ann = annotation
        self._viewer = viewer
        self._kind = annotation.get("type", "bbox")
        self._color = QColor(annotation.get("color", QColor("#FF6B6B")))
        self._label = str(annotation.get("label", ""))
        self._selected = False
        self._drag_mode: tuple[int, int] | str | None = None
        self._drag_start = QPointF()
        self._start_rect = QRectF()
        self._start_points: list[QPointF] = []
        self._changed_since_press = False

        if self._kind == "bbox":
            self._rect = QRectF(annotation.get("rect", QRectF()))
        else:
            self._points = [QPointF(p) for p in annotation.get("points", [])]
            self._polygon = QPolygonF(self._points)

        self.setZValue(10)
        self.setAcceptHoverEvents(True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    # ---- 几何 ----

    def _view_scale(self) -> float:
        return max(1e-6, abs(self._viewer.transform().m11()))

    def _px(self, value: float) -> float:
        """屏幕像素 -> 场景坐标，使把手/字号不随缩放变粗变大"""
        return value / self._view_scale()

    def _base_rect(self) -> QRectF:
        if self._kind == "bbox":
            return QRectF(self._rect).normalized()
        return self._polygon.boundingRect()

    def boundingRect(self) -> QRectF:
        base = self._base_rect()
        m = self._px(20)
        return base.adjusted(-m, -m - self._px(22), m, m)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        if self._kind == "bbox":
            path.addRect(self._rect.normalized())
        else:
            path.addPolygon(self._polygon)
        if self._selected:
            for hr in self._handle_rects():
                path.addRect(hr)
        return path

    def refresh_geometry(self) -> None:
        """缩放后把手尺寸变化，需要让 Qt 重新计算包围盒"""
        self.prepareGeometryChange()
        self.update()

    # ---- 绘制 ----

    def paint(self, painter: QPainter, option, widget=None) -> None:
        base = self._base_rect()
        color = self._color
        pen = QPen(color, 3.0 if self._selected else 2.0)
        pen.setCosmetic(True)
        painter.setPen(pen)
        if self._viewer.edit_enabled:
            fill = QColor(color)
            fill.setAlpha(45 if self._selected else 25)
            painter.setBrush(QBrush(fill))
        else:
            # 非编辑模式保持原来的透明预览效果
            painter.setBrush(Qt.BrushStyle.NoBrush)
        if self._kind == "bbox":
            painter.drawRect(self._rect.normalized())
        else:
            painter.drawPolygon(self._polygon)

        # 类别标签
        if self._label:
            font = QFont()
            font.setPixelSize(max(1, int(round(11 / self._view_scale()))))
            painter.setFont(font)
            fm = painter.fontMetrics()
            pad_x = self._px(5)
            pad_y = self._px(2)
            tw = fm.horizontalAdvance(self._label) + pad_x * 2
            th = fm.height() + pad_y * 2
            x = base.left()
            y = base.top() - th - self._px(2)
            if y < self._viewer.image_rect().top():
                y = base.top() + self._px(2)
            bg = QRectF(x, y, tw, th)
            painter.fillRect(bg, color)
            luminance = (
                0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
            )
            painter.setPen(QColor("#1A1A1A") if luminance > 150 else QColor("#FFFFFF"))
            painter.drawText(
                bg.adjusted(pad_x, 0, 0, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self._label,
            )

        # 缩放手柄（仅 bbox 且选中时）
        if self._selected and self._kind == "bbox":
            painter.setBrush(QBrush(QColor("#FFFFFF")))
            painter.setPen(QPen(color, 1.5))
            for hr in self._handle_rects():
                painter.drawRect(hr)

    # ---- 选中 ----

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        self.setZValue(11 if self._selected else 10)
        self.prepareGeometryChange()
        self.update()

    def set_style(self, color: QColor, label: str) -> None:
        self._color = QColor(color)
        self._label = str(label)
        self.update()

    def set_edit_enabled(self, enabled: bool) -> None:
        self.setAcceptedMouseButtons(
            Qt.MouseButton.LeftButton if enabled else Qt.MouseButton.NoButton
        )
        if not enabled:
            self.unsetCursor()

    def hide_for_reuse(self) -> None:
        """从当前显示中移除但保留 C++ 对象，供对象池复用。

        不能在缩放/悬停后立即销毁自定义 QGraphicsItem —— 场景可能仍有待处理的
        重绘/悬停事件，会访问已释放内存（access violation）。
        """
        self._selected = False
        self._drag_mode = None
        self._changed_since_press = False
        self.setZValue(10)
        self.setVisible(False)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.unsetCursor()

    def reset(self, index: int, annotation: dict) -> None:
        """复用对象池中的项，绑定到新的标注数据。"""
        self.prepareGeometryChange()
        self._index = index
        self._ann = annotation
        self._kind = annotation.get("type", "bbox")
        self._color = QColor(annotation.get("color", QColor("#FF6B6B")))
        self._label = str(annotation.get("label", ""))
        self._selected = False
        self._drag_mode = None
        self._changed_since_press = False
        if self._kind == "bbox":
            self._rect = QRectF(annotation.get("rect", QRectF()))
        else:
            self._points = [QPointF(p) for p in annotation.get("points", [])]
            self._polygon = QPolygonF(self._points)
        self.setZValue(10)
        self.setVisible(True)
        self.setAcceptedMouseButtons(
            Qt.MouseButton.LeftButton
            if self._viewer.edit_enabled
            else Qt.MouseButton.NoButton
        )
        self.update()

    # ---- 把手命中 ----

    def _handle_rects(self) -> list[QRectF]:
        if self._kind != "bbox":
            return []
        r = self._rect.normalized()
        hs = self._px(HANDLE_PX)
        half = hs / 2
        cx, cy = r.center().x(), r.center().y()
        xs = (r.left(), cx, r.right())
        ys = (r.top(), cy, r.bottom())
        rects: list[QRectF] = []
        for x in xs:
            for y in ys:
                if x == cx and y == cy:
                    continue
                rects.append(QRectF(x - half, y - half, hs, hs))
        return rects

    def _hit_handle(self, pos: QPointF) -> tuple[int, int] | None:
        if self._kind != "bbox":
            return None
        r = self._rect.normalized()
        tol = self._px(HANDLE_PX * 0.75)  # 略小于把手，留出拖动内部的区域
        cx, cy = r.center().x(), r.center().y()
        handles_x = ((r.left(), -1), (cx, 0), (r.right(), 1))
        handles_y = ((r.top(), -1), (cy, 0), (r.bottom(), 1))
        hx = next((k for x, k in handles_x if abs(pos.x() - x) <= tol), None)
        hy = next((k for y, k in handles_y if abs(pos.y() - y) <= tol), None)
        if hx is None or hy is None or (hx == 0 and hy == 0):
            return None
        return hx, hy

    # ---- 鼠标交互 ----

    def hoverMoveEvent(self, event) -> None:
        if not self._viewer.edit_enabled:
            self.unsetCursor()
            return
        if self._kind == "bbox":
            handle = self._hit_handle(event.pos())
            self.setCursor(
                _HANDLE_CURSORS.get(handle, Qt.CursorShape.SizeAllCursor)
            )
        else:
            self.setCursor(Qt.CursorShape.SizeAllCursor)

    def hoverLeaveEvent(self, event) -> None:
        self.unsetCursor()

    def mousePressEvent(self, event) -> None:
        if (
            not self._viewer.edit_enabled
            or event.button() != Qt.MouseButton.LeftButton
        ):
            event.ignore()
            return

        self._viewer.select_annotation(self._index)
        self._changed_since_press = False
        self._drag_start = QPointF(event.scenePos())
        handle = self._hit_handle(event.pos())
        if handle is not None:
            self._drag_mode = handle
        else:
            self._drag_mode = "move"
        self._start_rect = QRectF(self._rect.normalized())
        self._start_points = [QPointF(p) for p in self._points] if self._kind == "polygon" else []
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_mode is None:
            event.ignore()
            return

        bounds = self._viewer.image_rect()
        delta = event.scenePos() - self._drag_start
        self.prepareGeometryChange()

        if self._kind == "bbox":
            if self._drag_mode == "move":
                dx, dy = self._clamp_delta(self._start_rect, delta, bounds)
                self._rect = self._start_rect.translated(dx, dy)
            else:
                assert isinstance(self._drag_mode, tuple)
                self._rect = self._resize_rect(
                    self._start_rect, delta, self._drag_mode, bounds
                )
        else:
            dx, dy = self._clamp_delta(
                self._polygon_from_points(self._start_points).boundingRect(),
                delta, bounds,
            )
            self._points = [
                QPointF(p.x() + dx, p.y() + dy) for p in self._start_points
            ]
            self._polygon = QPolygonF(self._points)

        self._changed_since_press = True
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_mode is None:
            event.ignore()
            return
        self._drag_mode = None
        # 仅选中、没有拖动时不要写回，也不要标记为“已修改”
        if self._changed_since_press:
            self._write_back()
            self._viewer.notify_annotation_modified(self._index)
        event.accept()

    @staticmethod
    def _polygon_from_points(points: list[QPointF]) -> QPolygonF:
        return QPolygonF(points)

    @staticmethod
    def _clamp_delta(
        rect: QRectF, delta: QPointF, bounds: QRectF
    ) -> tuple[float, float]:
        """把整体平移量限制在图片范围内"""
        dx, dy = delta.x(), delta.y()
        if bounds.isEmpty():
            return dx, dy
        if rect.width() <= bounds.width():
            dx = max(bounds.left() - rect.left(), min(dx, bounds.right() - rect.right()))
        if rect.height() <= bounds.height():
            dy = max(bounds.top() - rect.top(), min(dy, bounds.bottom() - rect.bottom()))
        return dx, dy

    def _resize_rect(
        self,
        start: QRectF,
        delta: QPointF,
        handle: tuple[int, int],
        bounds: QRectF,
    ) -> QRectF:
        left, top, right, bottom = (
            start.left(), start.top(), start.right(), start.bottom()
        )
        hx, hy = handle
        min_size = 2.0
        if hx == -1:
            left = min(left + delta.x(), right - min_size)
        elif hx == 1:
            right = max(right + delta.x(), left + min_size)
        if hy == -1:
            top = min(top + delta.y(), bottom - min_size)
        elif hy == 1:
            bottom = max(bottom + delta.y(), top + min_size)

        if not bounds.isEmpty():
            left = max(bounds.left(), min(left, bounds.right() - min_size))
            right = min(bounds.right(), max(right, left + min_size))
            top = max(bounds.top(), min(top, bounds.bottom() - min_size))
            bottom = min(bounds.bottom(), max(bottom, top + min_size))
        return QRectF(left, top, right - left, bottom - top)

    def _write_back(self) -> None:
        """把交互后的几何写回 annotation dict，供文档保存"""
        if self._kind == "bbox":
            self._ann["rect"] = QRectF(self._rect.normalized())
        else:
            self._ann["points"] = [QPointF(p) for p in self._points]


class ImageViewer(QGraphicsView):
    """可缩放、拖拽的图片查看器，支持在图片上叠加框、多边形、文字

    交互模式:
      - "pan" (默认): 左键拖拽平移, 滚轮缩放
      - "pick": 左键发射 clicked 信号(场景坐标), 中键拖拽平移, 滚轮缩放
      - "draw": 左键拖拽画框, 松开发射 rect_drawn
      - "edit": 标注编辑。拖动已有框移动/缩放，空白处拖拽新建框，
                Delete 删除选中；中键拖拽平移, 滚轮缩放
    """

    clicked = Signal(QPointF)  # 点击信号（仅在 pick 模式下发射场景坐标）
    rect_drawn = Signal(QRectF)  # 拖拽画框完成信号（draw / edit 模式）
    doubleClicked = Signal(QPointF)  # 双击信号（仅在 pick 模式下发射场景坐标，供多边形闭合等使用）
    annotation_selected = Signal(int)        # 选中的标注下标，-1 表示取消选中
    annotation_modified = Signal(int)        # 标注几何被拖动/缩放修改
    annotation_delete_requested = Signal(int)  # 请求删除选中的标注

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        # 背景图 item
        self._pixmap_item = self._scene.addPixmap(QPixmap())
        # 语义分割掩码叠加层（位于底图之上、标注项/叠加层之下）
        self._mask_item = self._scene.addPixmap(QPixmap())
        self._mask_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

        # 交互设置
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        self.setDragMode(QGraphicsView.DragMode.NoDrag)

        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.setFrameShape(QGraphicsView.Shape.NoFrame)

        self.setBackgroundBrush(QBrush(Qt.BrushStyle.NoBrush))
        self.setStyleSheet("QGraphicsView { background: transparent; }")

        self._overlay_items: list = []
        self._is_dragging = False
        self._last_mouse_pos = QPointF()
        self._interaction_mode = "pan"  # "pan" | "pick" | "draw" | "edit"
        self._draw_start: QPointF | None = None
        self._draw_item = None

        # 可编辑标注
        self._editable_items: list[_EditableAnnotationItem] = []
        # 所有创建过的标注项（对象池）。切图时只隐藏复用，避免销毁后
        # 场景仍持有指针导致 access violation。
        self._item_pool: list[_EditableAnnotationItem] = []
        self._selected_annotation: int = -1
        self._edit_enabled: bool = False

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ---- 公共 API ----
    def set_image(
        self,
        pixmap: QPixmap | None,
        logical_size: tuple[int, int] | None = None,
    ) -> None:
        """设置图片并自适应窗口。

        ``logical_size`` 为原始图像尺寸（像素）。当 ``pixmap`` 是为显示
        降采样后的版本时，场景坐标系仍按原始尺寸建立，保证所有标注/点击
        坐标与真实图像像素一致。
        """
        self._clear_overlays()
        self.clear_editable_annotations()
        self._mask_item.setPixmap(QPixmap())
        self._mask_item.setTransform(QTransform())
        if pixmap is None or pixmap.isNull():
            self._pixmap_item.setTransform(QTransform())
            self._pixmap_item.setPixmap(QPixmap())
            self._scene.setSceneRect(QRectF())
            return
        self._pixmap_item.setPixmap(pixmap)
        if (
            logical_size is not None
            and logical_size[0] > 0
            and logical_size[1] > 0
            and (
                logical_size[0] != pixmap.width()
                or logical_size[1] != pixmap.height()
            )
        ):
            sx = logical_size[0] / pixmap.width()
            sy = logical_size[1] / pixmap.height()
            self._pixmap_item.setTransform(QTransform.fromScale(sx, sy))
            self._scene.setSceneRect(
                QRectF(0, 0, logical_size[0], logical_size[1])
            )
        else:
            self._pixmap_item.setTransform(QTransform())
            self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def set_mask_overlay(
        self,
        pixmap: QPixmap | None,
        logical_size: tuple[int, int] | None = None,
    ) -> None:
        """设置/清除语义分割掩码叠加层。

        掩码按原始图像坐标系对齐：``logical_size`` 为原图尺寸，掩码
        pixmap 尺寸不同时自动拉伸到同样大小。
        """
        if pixmap is None or pixmap.isNull():
            self._mask_item.setPixmap(QPixmap())
            self._mask_item.setTransform(QTransform())
            return
        self._mask_item.setPixmap(pixmap)
        if (
            logical_size is not None
            and logical_size[0] > 0
            and logical_size[1] > 0
            and (
                logical_size[0] != pixmap.width()
                or logical_size[1] != pixmap.height()
            )
        ):
            sx = logical_size[0] / pixmap.width()
            sy = logical_size[1] / pixmap.height()
            self._mask_item.setTransform(QTransform.fromScale(sx, sy))
        else:
            self._mask_item.setTransform(QTransform())

    def set_interaction_mode(self, mode: str) -> None:
        """设置交互模式: "pan" | "pick" | "draw" | "edit" """
        # 离开 draw/edit 时清理未完成的预览矩形
        if mode not in ("draw", "edit") and self._draw_item is not None:
            self._scene.removeItem(self._draw_item)
            self._draw_item = None
            self._draw_start = None
        self._interaction_mode = mode
        if mode in ("pick", "draw"):
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    # ---- 可编辑标注 API ----

    @property
    def edit_enabled(self) -> bool:
        return self._edit_enabled

    @property
    def selected_annotation(self) -> int:
        return self._selected_annotation

    def image_rect(self) -> QRectF:
        """图片在场景中的矩形（用于把编辑限制在图片范围内）"""
        return QRectF(self._scene.sceneRect())

    def set_edit_enabled(self, enabled: bool) -> None:
        """开关标注编辑。关闭时取消选中，标注只显示不可交互。"""
        self._edit_enabled = bool(enabled)
        self._interaction_mode = "edit" if self._edit_enabled else "pan"
        for item in self._editable_items:
            item.set_edit_enabled(self._edit_enabled)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        if not self._edit_enabled:
            self.select_annotation(-1)

    def _ensure_item(self, index: int, annotation: dict) -> _EditableAnnotationItem:
        """从对象池取/建一个标注项并绑定新数据（不销毁旧项）。"""
        if index < len(self._item_pool):
            item = self._item_pool[index]
            item.reset(index, annotation)
        else:
            item = _EditableAnnotationItem(index, annotation, self)
            item.set_edit_enabled(self._edit_enabled)
            self._scene.addItem(item)
            self._item_pool.append(item)
        return item

    def set_editable_annotations(self, annotations: list[dict]) -> None:
        """用一组 annotation dict 更新可编辑标注层（会清空选中）"""
        for item in self._editable_items:
            item.hide_for_reuse()
        self._editable_items = []
        self._selected_annotation = -1
        for idx, ann in enumerate(annotations):
            self._editable_items.append(self._ensure_item(idx, ann))

    def append_editable_annotation(self, annotation: dict, select: bool = False) -> int:
        """追加一个可编辑标注，返回下标"""
        idx = len(self._editable_items)
        item = self._ensure_item(idx, annotation)
        self._editable_items.append(item)
        if select:
            self.select_annotation(idx)
        return idx

    def clear_editable_annotations(self) -> None:
        """隐藏所有可编辑标注（对象保留在池中，切图时复用）。"""
        for item in self._editable_items:
            item.hide_for_reuse()
        self._editable_items = []
        self._selected_annotation = -1

    def select_annotation(self, index: int) -> None:
        if index < 0 or index >= len(self._editable_items):
            index = -1
        if index == self._selected_annotation:
            return
        if 0 <= self._selected_annotation < len(self._editable_items):
            self._editable_items[self._selected_annotation].set_selected(False)
        self._selected_annotation = index
        if index >= 0:
            self._editable_items[index].set_selected(True)
        self.annotation_selected.emit(index)

    def update_annotation_style(self, index: int, color: QColor, label: str) -> None:
        if 0 <= index < len(self._editable_items):
            self._editable_items[index].set_style(color, label)

    def notify_annotation_modified(self, index: int) -> None:
        """由可编辑标注项在拖动/缩放结束时调用"""
        self.annotation_modified.emit(index)

    def _clamp_scene_point(self, pos: QPointF) -> QPointF:
        rect = self.image_rect()
        if rect.isEmpty():
            return QPointF(pos)
        return QPointF(
            min(max(pos.x(), rect.left()), rect.right()),
            min(max(pos.y(), rect.top()), rect.bottom()),
        )

    def fit_to_window(self) -> None:
        """缩放至适应窗口"""
        rect = self._scene.sceneRect()
        if not rect.isEmpty():
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def show_original(self) -> None:
        """1:1 显示"""
        self.resetTransform()

    def clear_overlays(self) -> None:
        self._clear_overlays()

    def add_text(self, pos: QPointF, text: str, color: QColor = QColor("#FFFFFF"),
                 size: int = 12) -> None:
        """叠加纯文字（用于标注编号等）"""
        font = QFont()
        font.setPointSize(size)
        item = self._scene.addSimpleText(text, font)
        item.setBrush(QBrush(color))
        item.setPen(QPen(color))
        item.setPos(pos)
        item.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, False)
        self._overlay_items.append(item)

    def add_bbox(self, rect: QRectF, color: QColor = QColor("#FF6B6B"), label: str = "",
                 line_width: float = 2.0) -> None:
        """叠加一个矩形检测框"""
        pen = QPen(color, line_width)
        pen.setCosmetic(True)  # 线宽不随缩放变化
        item = self._scene.addRect(rect, pen)
        self._overlay_items.append(item)

        if label:
            font = QFont()
            font.setPointSize(10)
            text = self._scene.addSimpleText(label, font)
            text.setBrush(QBrush(color))
            text.setPen(QPen(color))
            text.setPos(rect.x(), rect.y() - 18)
            text.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, False)
            self._overlay_items.append(text)

    def add_polygon(self, points: list[QPointF], color: QColor = QColor("#4ECDC4"), label: str = "",
                    line_width: float = 2.0) -> None:
        """叠加一个多边形"""
        pen = QPen(color, line_width)
        pen.setCosmetic(True)
        poly = self._scene.addPolygon(points, pen)
        self._overlay_items.append(poly)

        if label and points:
            font = QFont()
            font.setPointSize(10)
            text = self._scene.addSimpleText(label, font)
            text.setBrush(QBrush(color))
            text.setPen(QPen(color))
            text.setPos(points[0])
            text.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, False)
            self._overlay_items.append(text)

    # ---- 内部方法 ----
    def _clear_overlays(self) -> None:
        for item in self._overlay_items:
            self._scene.removeItem(item)
        self._overlay_items.clear()

    # ---- 事件处理 ----
    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = ZOOM_FACTOR if event.angleDelta().y() > 0 else 1 / ZOOM_FACTOR
        self.scale(factor, factor)
        # 把手/字号按 1/scale 计算，缩放后需要刷新包围盒
        for item in self._editable_items:
            item.refresh_geometry()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._interaction_mode == "edit":
            if event.button() == Qt.MouseButton.LeftButton:
                item = self.itemAt(event.position().toPoint())
                if isinstance(item, _EditableAnnotationItem):
                    # 交给标注项处理：选中 / 移动 / 缩放
                    super().mousePressEvent(event)
                    return
                # 空白处：拖拽新建框
                scene_pos = self._clamp_scene_point(
                    self.mapToScene(event.position().toPoint())
                )
                self._draw_start = scene_pos
                pen = QPen(QColor(255, 0, 0), 2)
                pen.setCosmetic(True)
                self._draw_item = self._scene.addRect(
                    QRectF(scene_pos, scene_pos), pen)
                self._draw_item.setZValue(20)
                event.accept()
                return
            elif event.button() == Qt.MouseButton.MiddleButton:
                self._is_dragging = True
                self._last_mouse_pos = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        elif self._interaction_mode == "draw":
            if event.button() == Qt.MouseButton.LeftButton:
                self._draw_start = self.mapToScene(event.position().toPoint())
                pen = QPen(QColor(255, 0, 0), 2)
                pen.setCosmetic(True)
                self._draw_item = self._scene.addRect(
                    QRectF(self._draw_start, self._draw_start), pen)
                event.accept()
                return
            elif event.button() == Qt.MouseButton.MiddleButton:
                self._is_dragging = True
                self._last_mouse_pos = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        elif self._interaction_mode == "pick":
            if event.button() == Qt.MouseButton.LeftButton:
                scene_pos = self.mapToScene(event.position().toPoint())
                self.clicked.emit(scene_pos)
                event.accept()
                return
            elif event.button() == Qt.MouseButton.MiddleButton:
                self._is_dragging = True
                self._last_mouse_pos = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        else:
            if event.button() == Qt.MouseButton.LeftButton:
                self._is_dragging = True
                self._last_mouse_pos = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """pick 模式下双击发射 doubleClicked（多边形闭合用）。

        注意 Qt 的事件序列：双击会先发一次 mousePressEvent（已经 emit 过 clicked），
        再发 mouseDoubleClickEvent，且没有第二个 press。所以调用方会依次收到
        clicked(末点) → doubleClicked(同一位置)，正好是「落最后一个顶点 + 闭合」。
        """
        if self._interaction_mode == "pick" and event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._interaction_mode == "edit":
            if self._draw_start is not None and self._draw_item is not None:
                cur = self._clamp_scene_point(
                    self.mapToScene(event.position().toPoint())
                )
                self._draw_item.setRect(
                    QRectF(self._draw_start, cur).normalized())
                event.accept()
                return
            if self._is_dragging:
                delta = event.position() - self._last_mouse_pos
                self._last_mouse_pos = event.position()
                self.horizontalScrollBar().setValue(
                    self.horizontalScrollBar().value() - int(delta.x())
                )
                self.verticalScrollBar().setValue(
                    self.verticalScrollBar().value() - int(delta.y())
                )
                event.accept()
                return
            # 交给场景里的标注项处理移动/缩放
            super().mouseMoveEvent(event)
            return
        if self._interaction_mode == "draw" and self._draw_start is not None:
            cur = self.mapToScene(event.position().toPoint())
            self._draw_item.setRect(QRectF(self._draw_start, cur).normalized())
            event.accept()
            return
        if self._is_dragging:
            delta = event.position() - self._last_mouse_pos
            self._last_mouse_pos = event.position()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(delta.x())
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(delta.y())
            )
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._interaction_mode == "edit":
            if event.button() == Qt.MouseButton.LeftButton and self._draw_start is not None:
                cur = self._clamp_scene_point(
                    self.mapToScene(event.position().toPoint())
                )
                rect = QRectF(self._draw_start, cur).normalized()
                if self._draw_item is not None:
                    self._scene.removeItem(self._draw_item)
                    self._draw_item = None
                self._draw_start = None
                if rect.width() >= 3 and rect.height() >= 3:
                    self.rect_drawn.emit(rect)
                event.accept()
                return
            if event.button() == Qt.MouseButton.MiddleButton:
                self._is_dragging = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
                event.accept()
                return
            super().mouseReleaseEvent(event)
            return
        if self._interaction_mode == "draw":
            if event.button() == Qt.MouseButton.LeftButton and self._draw_start is not None:
                cur = self.mapToScene(event.position().toPoint())
                rect = QRectF(self._draw_start, cur).normalized()
                if self._draw_item is not None:
                    self._scene.removeItem(self._draw_item)
                    self._draw_item = None
                self._draw_start = None
                if rect.width() >= 3 and rect.height() >= 3:
                    self.rect_drawn.emit(rect)
                event.accept()
                return
            elif event.button() == Qt.MouseButton.MiddleButton:
                self._is_dragging = False
                self.setCursor(Qt.CursorShape.CrossCursor)
                event.accept()
                return
        elif self._interaction_mode == "pick":
            if event.button() == Qt.MouseButton.MiddleButton:
                self._is_dragging = False
                self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            if event.button() == Qt.MouseButton.LeftButton:
                self._is_dragging = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if self._interaction_mode == "edit":
            if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                if self._selected_annotation >= 0:
                    self.annotation_delete_requested.emit(self._selected_annotation)
                    event.accept()
                    return
            elif event.key() == Qt.Key.Key_Escape:
                if self._selected_annotation >= 0:
                    self.select_annotation(-1)
                    event.accept()
                    return
        super().keyPressEvent(event)
