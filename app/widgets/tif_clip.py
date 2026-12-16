"""TIF 裁剪面板：在正射影像上圈出地块 → 裁出该地块的 TIF（+ GeoJSON）

替代「QGIS 画多边形 → 存 shp → 按掩膜图层裁剪栅格」的手工链路：
一个界面里完成 打开影像 → 点顶点圈地块 → 双击闭合 → 命名 → 一键裁剪。

裁剪引擎由 service 决定（rasterio 优先，gdalwarp 兜底），面板只负责 UI 与坐标映射。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CardWidget,
    LineEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    StrongBodyLabel,
    SubtitleLabel,
)
from qfluentwidgets import FluentIcon as FIF

from app.services.tif_clip import (
    HAS_RASTERIO,
    ClipPolygon,
    RasterInfo,
    area_text,
    clip_polygons,
    engine_info,
    probe_raster,
    read_preview,
)
from app.utils.config import get_str, set_str
from app.utils.logger import get_logger
from app.utils.message import confirm, error, info, warning
from app.utils.worker import Worker
from app.widgets.image_viewer import ImageViewer
from app.widgets.path_browser import PathBrowser

logger = get_logger(__name__)

# 多边形配色（与 label_reader.CLASS_COLORS 风格一致）
POLY_COLORS = [
    QColor("#4ECDC4"), QColor("#FF6B6B"), QColor("#45B7D1"),
    QColor("#F7B731"), QColor("#A55EEA"), QColor("#26DE81"),
    QColor("#FD9644"), QColor("#EB3B5A"),
]

PREVIEW_MAX_SIZE = 1600  # 预览最长边（像素）
MARKER_HALF = 6          # 顶点小方块的半边长（预览坐标）


class ProbeWorker(Worker):
    """后台读取栅格元信息 + 生成预览图（大图可能要几秒）"""

    def __init__(self, tif_path: str) -> None:
        super().__init__()
        self.tif_path = tif_path

    def do_work(self) -> dict:
        info = probe_raster(self.tif_path)
        rgb, scale = read_preview(self.tif_path, PREVIEW_MAX_SIZE)
        return {"info": info, "rgb": rgb, "scale": scale}


class ClipWorker(Worker):
    """后台批量裁剪"""

    def __init__(self, raster_path: str, polys: list[ClipPolygon],
                 out_dir: str, gdalwarp_path: str) -> None:
        super().__init__()
        self.raster_path = raster_path
        self.polys = polys
        self.out_dir = out_dir
        self.gdalwarp_path = gdalwarp_path

    def do_work(self) -> dict:
        return clip_polygons(
            self.raster_path, self.polys, self.out_dir,
            gdalwarp_path=self.gdalwarp_path,
            progress_callback=lambda p: self.progress.emit(p),
        )


class TifClipPanel(QWidget):
    """TIF 按多边形裁剪面板"""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("tif_clip_panel")

        # 栅格状态
        self._info: RasterInfo | None = None
        self._scale: float = 1.0          # 原始宽 / 预览宽
        self._rgb: np.ndarray | None = None

        # 多边形：坐标一律存**原始栅格像素坐标**
        self._polys: list[dict] = []      # {"name": str, "points": [(x, y), ...]}
        self._current: list[tuple[float, float]] = []
        self._drawing = False

        self._probe_worker: ProbeWorker | None = None
        self._clip_worker: ClipWorker | None = None
        self._first_show_done = False

        self._setup_ui()
        self._load_settings()
        self._update_engine_label()
        self._refresh_list()

    # ══════════════════════════════════════════════
    # UI
    # ══════════════════════════════════════════════
    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 24, 24, 24)

        layout.addWidget(SubtitleLabel("TIF 裁剪（按多边形）"))

        # ---- 输入 ----
        layout.addWidget(StrongBodyLabel("输入影像"))
        in_card = CardWidget()
        in_form = QFormLayout(in_card)

        self.input_browser = PathBrowser(
            label="", mode="file",
            file_filter="GeoTIFF (*.tif *.tiff *.gtif);;All Files (*)",
            placeholder="选择要裁剪的正射影像 / GeoTIFF...",
            config_key="tifclip_input",
            dialog_title="选择 TIF",
        )
        self.input_browser.path_changed.connect(self._on_input_changed)
        in_form.addRow(BodyLabel("影像:"), self.input_browser)
        layout.addWidget(in_card)

        self.info_label = BodyLabel("尚未载入影像")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.engine_label = BodyLabel("")
        layout.addWidget(self.engine_label)

        # 仅在缺 rasterio 时才需要手工指定 gdalwarp
        self.gdal_card = CardWidget()
        gdal_form = QFormLayout(self.gdal_card)
        self.gdalwarp_browser = PathBrowser(
            label="", mode="file",
            file_filter="gdalwarp (gdalwarp.exe);;All Files (*)",
            placeholder="留空则自动在 PATH / QGIS 安装目录里找",
            config_key="tifclip_gdalwarp",
            dialog_title="选择 gdalwarp.exe",
        )
        self.gdalwarp_browser.path_changed.connect(lambda _: self._update_engine_label())
        gdal_form.addRow(BodyLabel("gdalwarp:"), self.gdalwarp_browser)
        layout.addWidget(self.gdal_card)
        self.gdal_card.setVisible(not HAS_RASTERIO)

        # ---- 预览 ----
        layout.addWidget(StrongBodyLabel("预览（左键落顶点，双击闭合）"))
        preview_card = CardWidget()
        preview_layout = QVBoxLayout(preview_card)
        self.viewer = ImageViewer()
        self.viewer.setMinimumHeight(420)
        self.viewer.clicked.connect(self._on_viewer_clicked)
        self.viewer.doubleClicked.connect(self._on_viewer_double_clicked)
        preview_layout.addWidget(self.viewer)
        layout.addWidget(preview_card)

        # ---- 绘制工具 ----
        tool_row = QHBoxLayout()
        self.draw_btn = PushButton("开始绘制")
        self.draw_btn.setCheckable(True)
        self.draw_btn.clicked.connect(self._on_draw_toggled)
        tool_row.addWidget(self.draw_btn)

        self.undo_btn = PushButton("撤销上一点")
        self.undo_btn.clicked.connect(self._on_undo_point)
        tool_row.addWidget(self.undo_btn)

        self.close_btn = PushButton("闭合当前")
        self.close_btn.clicked.connect(self._on_finish_current)
        tool_row.addWidget(self.close_btn)

        self.clear_btn = PushButton("清空全部")
        self.clear_btn.clicked.connect(self._on_clear_all)
        tool_row.addWidget(self.clear_btn)
        tool_row.addStretch()
        layout.addLayout(tool_row)

        # ---- 地块列表 ----
        layout.addWidget(StrongBodyLabel("地块列表"))
        list_card = CardWidget()
        list_layout = QVBoxLayout(list_card)

        self.poly_list = QListWidget()
        self.poly_list.setMinimumHeight(120)
        self.poly_list.itemSelectionChanged.connect(self._on_selection_changed)
        list_layout.addWidget(self.poly_list)

        rename_row = QHBoxLayout()
        rename_row.addWidget(BodyLabel("名称:"))
        self.name_edit = LineEdit()
        self.name_edit.setPlaceholderText("地块名（如 field6），留空自动编号")
        rename_row.addWidget(self.name_edit, 1)

        self.rename_btn = PushButton("重命名选中")
        self.rename_btn.clicked.connect(self._on_rename)
        rename_row.addWidget(self.rename_btn)

        self.delete_btn = PushButton("删除选中")
        self.delete_btn.clicked.connect(self._on_delete_selected)
        rename_row.addWidget(self.delete_btn)

        list_layout.addLayout(rename_row)
        layout.addWidget(list_card)

        # ---- 输出 ----
        layout.addWidget(StrongBodyLabel("输出"))
        out_card = CardWidget()
        out_form = QFormLayout(out_card)
        self.output_browser = PathBrowser(
            label="", mode="dir",
            placeholder="裁剪结果输出目录...",
            config_key="tifclip_output",
            dialog_title="选择输出目录",
        )
        out_form.addRow(BodyLabel("输出目录:"), self.output_browser)

        naming_hint = BodyLabel("每个地块输出 <名称>.tif + <名称>.geojson")
        out_form.addRow(BodyLabel("命名:"), naming_hint)
        layout.addWidget(out_card)

        # ---- 操作 ----
        btn_row = QHBoxLayout()
        self.status_label = BodyLabel("")
        btn_row.addWidget(self.status_label, 1)

        self.clip_btn = PrimaryPushButton("裁剪")
        self.clip_btn.clicked.connect(self._on_clip)
        btn_row.addWidget(self.clip_btn)
        layout.addLayout(btn_row)

        self.progress = ProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        layout.addStretch()

    # ══════════════════════════════════════════════
    # 载入影像
    # ══════════════════════════════════════════════
    def _on_input_changed(self, path: str) -> None:
        if not path:
            return
        self._reset_polys()

        # ⚠️ 必须先停掉上一个载入线程再换引用：直接覆盖 self._probe_worker 会让
        #    仍在运行的 QThread 被 GC 回收 → 进程硬崩溃（大图预览要好几秒，用户
        #    等不及换图就必然踩到）。同 model_infer / icafusion_infer 的处理方式。
        if self._probe_worker is not None and self._probe_worker.isRunning():
            self._probe_worker.terminate()
            self._probe_worker.wait(3000)

        self.info_label.setText("正在读取影像…")
        self.draw_btn.setEnabled(False)
        self.clip_btn.setEnabled(False)

        self._probe_worker = ProbeWorker(path)
        self._probe_worker.finished.connect(self._on_probe_done)
        self._probe_worker.error.connect(self._on_probe_error)
        self._probe_worker.start()

    def _on_probe_done(self, data: dict) -> None:
        self._info = data["info"]
        self._rgb = data["rgb"]
        self._scale = data["scale"]

        self.info_label.setText(f"{Path(self._info.path).name} — {self._info.summary()}")

        h, w = self._rgb.shape[:2]
        # QImage 直接包 numpy 缓冲不会拷贝，这里 .copy() 让它自持数据
        qimg = QImage(self._rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.viewer.set_image(QPixmap.fromImage(qimg))

        if not self._info.has_crs:
            self.info_label.setText(
                self.info_label.text() + "　（无地理坐标，将按像素坐标裁剪）")

        self._set_drawing(False)
        self.draw_btn.setEnabled(True)
        self.clip_btn.setEnabled(True)
        self.status_label.setText(f"就绪 · 预览缩放比 {self._scale:.2f}×")

    def _on_probe_error(self, err: str) -> None:
        self.info_label.setText("影像载入失败")
        self.draw_btn.setEnabled(False)
        self.clip_btn.setEnabled(False)
        error("载入失败", err, self)

    # ══════════════════════════════════════════════
    # 绘制
    # ══════════════════════════════════════════════
    def _on_draw_toggled(self, checked: bool) -> None:
        if checked and self._info is None:
            warning("未载入影像", "请先选择一张 TIF。", self)
            self.draw_btn.setChecked(False)
            return
        self._set_drawing(checked)

    def _set_drawing(self, on: bool) -> None:
        self._drawing = on
        self.draw_btn.setChecked(on)
        self.draw_btn.setText("结束绘制" if on else "开始绘制")
        self.viewer.set_interaction_mode("pick" if on else "pan")
        if not on and self._current:
            # 退出绘制时丢弃未闭合的折线，避免误留
            self._current = []
            self._refresh_overlays()

    def _scene_to_pixel(self, scene_pos: QPointF) -> tuple[float, float]:
        """预览场景坐标 → 原始栅格像素坐标（与 irvis_annotator 同一套映射约定）"""
        return scene_pos.x() * self._scale, scene_pos.y() * self._scale

    def _pixel_to_scene(self, pt: tuple[float, float]) -> QPointF:
        return QPointF(pt[0] / self._scale, pt[1] / self._scale)

    def _on_viewer_clicked(self, scene_pos: QPointF) -> None:
        if not self._drawing or self._info is None:
            return
        self._current.append(self._scene_to_pixel(scene_pos))
        self._refresh_overlays()
        self.status_label.setText(f"当前多边形：{len(self._current)} 个顶点（双击闭合）")

    def _on_viewer_double_clicked(self, scene_pos: QPointF) -> None:
        # Qt 的事件序列：双击前的那次 press 已经 emit 过 clicked（末点已落下），
        # 这里只管闭合。
        if self._drawing and len(self._current) >= 3:
            self._on_finish_current()

    def _on_undo_point(self) -> None:
        if not self._current:
            return
        self._current.pop()
        self._refresh_overlays()
        self.status_label.setText(f"当前多边形：{len(self._current)} 个顶点")

    def _on_finish_current(self) -> None:
        if self._info is None:
            return
        if len(self._current) < 3:
            warning("顶点不足", "一个多边形至少需要 3 个顶点。", self)
            return

        name = self._next_name()
        self._polys.append({"name": name, "points": list(self._current)})
        self._current = []
        self._refresh_overlays()
        self._refresh_list()

        # 选中新加的那条，并把默认名填进输入框
        self.poly_list.setCurrentRow(len(self._polys) - 1)
        self.status_label.setText(
            f"已添加地块「{name}」·{area_text(self._info, self._polys[-1]['points'])}")

    def _next_name(self) -> str:
        """默认名：优先用输入框，其次 field1/field2…，重名自动加后缀。"""
        base = self.name_edit.text().strip()
        if not base:
            base = f"field{len(self._polys) + 1}"
        base = _safe_name(base)

        existing = {p["name"] for p in self._polys}
        if base not in existing:
            return base
        i = 2
        while f"{base}_{i}" in existing:
            i += 1
        return f"{base}_{i}"

    def _on_rename(self) -> None:
        row = self.poly_list.currentRow()
        if row < 0 or row >= len(self._polys):
            warning("未选中", "请先在列表里选中一个地块。", self)
            return
        new = _safe_name(self.name_edit.text().strip())
        if not new:
            warning("名称为空", "请输入新的地块名。", self)
            return
        if any(p["name"] == new for i, p in enumerate(self._polys) if i != row):
            warning("名称重复", f"「{new}」已被其它地块占用。", self)
            return
        self._polys[row]["name"] = new
        self._refresh_list()
        self._refresh_overlays()
        self.poly_list.setCurrentRow(row)

    def _on_delete_selected(self) -> None:
        row = self.poly_list.currentRow()
        if row < 0 or row >= len(self._polys):
            return
        name = self._polys[row]["name"]
        self._polys.pop(row)
        self._refresh_list()
        self._refresh_overlays()
        self.status_label.setText(f"已删除「{name}」")

    def _on_clear_all(self) -> None:
        if not self._polys and not self._current:
            return
        self._reset_polys()
        self.status_label.setText("已清空所有多边形")

    def _reset_polys(self) -> None:
        self._polys = []
        self._current = []
        self._refresh_list()
        self._refresh_overlays()

    def _on_selection_changed(self) -> None:
        row = self.poly_list.currentRow()
        if 0 <= row < len(self._polys):
            self.name_edit.setText(self._polys[row]["name"])

    # ---- 叠加层重绘（清空重绘策略，同 irvis_annotator）----
    def _refresh_overlays(self) -> None:
        viewer = self.viewer
        viewer.clear_overlays()

        for i, poly in enumerate(self._polys):
            color = POLY_COLORS[i % len(POLY_COLORS)]
            pts = [self._pixel_to_scene(p) for p in poly["points"]]
            viewer.add_polygon(pts, color, poly["name"], line_width=2.0)
            for p in pts:
                self._draw_marker(p, color)

        if self._current:
            pts = [self._pixel_to_scene(p) for p in self._current]
            if len(pts) >= 2:
                viewer.add_polygon(pts, QColor("#FFFFFF"), "", line_width=2.0)
            for p in pts:
                self._draw_marker(p, QColor("#FFFFFF"))

    def _draw_marker(self, pt: QPointF, color: QColor) -> None:
        """顶点小方块。ImageViewer 没有 marker API，用 4 点多边形凑。"""
        s = MARKER_HALF
        self.viewer.add_polygon(
            [QPointF(pt.x() - s, pt.y() - s), QPointF(pt.x() + s, pt.y() - s),
             QPointF(pt.x() + s, pt.y() + s), QPointF(pt.x() - s, pt.y() + s)],
            color, "", line_width=1.5,
        )

    def _refresh_list(self) -> None:
        self.poly_list.clear()
        for i, poly in enumerate(self._polys):
            area = area_text(self._info, poly["points"]) if self._info else "—"
            item = QListWidgetItem(
                f"{poly['name']}　·　{len(poly['points'])} 顶点　·　{area}")
            item.setForeground(POLY_COLORS[i % len(POLY_COLORS)])
            self.poly_list.addItem(item)

    # ══════════════════════════════════════════════
    # 裁剪
    # ══════════════════════════════════════════════
    def _on_clip(self) -> None:
        if self._info is None:
            warning("未载入影像", "请先选择一张 TIF。", self)
            return
        if not self._polys:
            warning("没有地块", "请先圈出至少一个地块。", self)
            return

        out_dir = self.output_browser.path.strip()
        if not out_dir:
            warning("未设置输出目录", "请选择裁剪结果的输出目录。", self)
            return

        out_path = Path(out_dir)
        existing = [p["name"] for p in self._polys
                    if (out_path / f"{p['name']}.tif").exists()]
        if existing:
            if not confirm(
                "文件已存在",
                "以下输出会覆盖已有文件：\n" + "、".join(existing) + "\n\n继续？",
                self,
            ):
                return

        if self._clip_worker is not None and self._clip_worker.isRunning():
            warning("正在裁剪", "上一次裁剪还没结束，请稍候。", self)
            return

        self.clip_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.status_label.setText(f"正在裁剪 {len(self._polys)} 个地块…")

        polys = [ClipPolygon(name=p["name"], points_px=list(p["points"]))
                 for p in self._polys]
        self._clip_worker = ClipWorker(
            str(self._info.path), polys, out_dir,
            self.gdalwarp_browser.path.strip(),
        )
        self._clip_worker.finished.connect(self._on_clip_done)
        self._clip_worker.error.connect(self._on_clip_error)
        self._clip_worker.progress.connect(self.progress.setValue)
        self._clip_worker.start()

    def _on_clip_done(self, result: dict) -> None:
        self.clip_btn.setEnabled(True)
        self.progress.setVisible(False)

        msg = f"成功 {result['success']}/{result['total']}"
        if result["failed"]:
            detail = "\n".join(f"· {n}：{e}" for n, e in result["failed"][:10])
            msg += f"\n\n失败 {len(result['failed'])} 个：\n{detail}"
        self.status_label.setText(msg.split("\n")[0])
        info("裁剪完成", msg, self)

    def _on_clip_error(self, err: str) -> None:
        self.clip_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.status_label.setText("裁剪失败")
        error("裁剪失败", err, self)

    # ══════════════════════════════════════════════
    # 其他
    # ══════════════════════════════════════════════
    def _update_engine_label(self) -> None:
        gw = self.gdalwarp_browser.path.strip() if hasattr(self, "gdalwarp_browser") else ""
        eng = engine_info(gw)
        if eng["engine"] == "none":
            self.engine_label.setText(
                "⚠️ 未找到裁剪引擎 —— 请 pip install rasterio，或指定 gdalwarp.exe 路径")
        else:
            self.engine_label.setText(f"裁剪引擎：{eng['engine']} · {eng['detail']}")

    def _load_settings(self) -> None:
        self.input_browser.path = get_str("tifclip_input")
        self.output_browser.path = get_str("tifclip_output")
        self.gdalwarp_browser.path = get_str("tifclip_gdalwarp")

    def showEvent(self, event) -> None:
        """首次显示时才载入上次的影像。

        不在 __init__ 里载入有两个原因：本面板是 eager 构造（启动即建），
        启动时读一张 450MB 的正射图会拖慢整个程序启动；而且上次的路径可能已经
        不存在了。延到首访再读，并只读一次。
        """
        super().showEvent(event)
        if self._first_show_done:
            return
        self._first_show_done = True
        path = self.input_browser.path
        if path and Path(path).is_file() and self._info is None:
            self._on_input_changed(path)


def _safe_name(name: str) -> str:
    """文件名安全化：去掉 Windows 非法字符与前后的点/空格。"""
    for ch in '\\/:*?"<>|':
        name = name.replace(ch, "_")
    return name.strip().strip(".")
