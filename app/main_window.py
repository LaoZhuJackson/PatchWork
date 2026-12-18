"""主窗口：FluentWindow 侧边栏导航 + 页面切换（所有页面包在 ScrollArea 中）"""
from __future__ import annotations

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from qfluentwidgets import (
    FluentWindow, NavigationItemPosition, setTheme, Theme,
    ScrollArea, SplashScreen,
)
from qfluentwidgets import FluentIcon as FIF

from app.utils.config import get_str, set_str

from pathlib import Path
import importlib

_ICON_PATH = (
    Path(__file__).resolve().parent.parent / "resources" / "icon.svg"
)

# 面板模块路径：全部改为按需 import，避免启动时把 torch/ultralytics/sahi/cv2 等
# 重依赖一起拉进来（LazyPage 只管“构造”，这里管“导入”）。
_PANEL_SPECS: dict[str, tuple[str, str]] = {
    "home": ("app.widgets.home_panel", "HomePanel"),
    "callback_dump": ("app.widgets.callback_dump", "CallbackDumpPanel"),
    "presentation": ("app.widgets.presentation", "PresentationPanel"),
    "json_manager": ("app.widgets.json_manager", "JsonManagerPanel"),
    "dataset_split": ("app.widgets.dataset_split", "DatasetSplitPanel"),
    "gpu_monitor": ("app.widgets.gpu_monitor", "GPUMonitorPanel"),
    "video_extract": ("app.widgets.video_extract", "VideoExtractPanel"),
    "ndjson_convert": ("app.widgets.ndjson_convert", "NDJSONConvertPanel"),
    "commons_collect": ("app.widgets.commons_collect", "CommonsCollectPanel"),
    "export_onnx": ("app.widgets.export_onnx", "ExportONNXPanel"),
    "label_preview": ("app.widgets.label_preview", "LabelPreviewPanel"),
    "xanylabeling": ("app.widgets.xanylabeling", "XAnyLabelingPanel"),
    "tif_clip": ("app.widgets.tif_clip", "TifClipPanel"),
    "image_synthesis": ("app.widgets.image_synthesis", "ImageSynthesisPanel"),
    "model_infer": ("app.widgets.model_infer", "ModelInferPanel"),
    "benchmark": ("app.widgets.benchmark", "BenchmarkPanel"),
    "open_vocab_detect": ("app.widgets.open_vocab_detect", "OpenVocabDetectPanel"),
    "framediff_dataset": ("app.widgets.framediff_dataset", "FrameDiffDatasetPanel"),
    "irvis_annotator": ("app.widgets.irvis_annotator", "IRVISAnnotatorPanel"),
    "icafusion_infer": ("app.widgets.icafusion_infer", "ICAFusionInferPanel"),
    "icafusion_prepare": ("app.widgets.icafusion_prepare", "ICAFusionPreparePanel"),
    "sahi_infer": ("app.widgets.sahi_infer", "SahiInferPanel"),
    "pseudo_thermal": ("app.widgets.pseudo_thermal", "PseudoThermalPanel"),
    "sensenova_synth": ("app.widgets.sensenova_synth", "SenseNovaSynthPanel"),
    "sensenova_batch": ("app.widgets.sensenova_batch", "SenseNovaBatchPanel"),
    "tts_preview": ("app.widgets.tts_preview", "TtsPreviewPanel"),
}


def _panel_class(name: str):
    """按需导入并返回面板类。"""
    module_name, class_name = _PANEL_SPECS[name]
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


class LazyPage(QWidget):
    """占位页：首次显示时才构造真实面板，避免启动时全量加载模型/扫描目录。

    用法：LazyPage(lambda: ModelInferPanel(), "model_infer")
    """

    def __init__(self, factory, name: str = "") -> None:
        super().__init__()
        self.setObjectName(name)
        self._factory = factory
        self._body: QWidget | None = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if self._body is None:
            self._build()

    def _build(self) -> None:
        panel = self._factory()
        scroll = ScrollArea()
        scroll.setObjectName(self.objectName())
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            "QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        scroll.viewport().setStyleSheet("background: transparent;")
        self._body = scroll
        self._layout.addWidget(scroll)
        self._body.show()


class MainWindow(FluentWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PatchWork")

        # 显式覆盖最小尺寸，防止导航栏/面板的 minimumSizeHint 撑大窗口
        self.setMinimumSize(900, 700)

        self.setWindowIcon(QIcon(QPixmap(str(_ICON_PATH))))

        self.splashScreen = SplashScreen(self.windowIcon(), self)
        self.splashScreen.setIconSize(QSize(96, 96))

        screen = QApplication.primaryScreen()
        if screen:
            rect = screen.availableGeometry()
            self.move(
                rect.x() + (rect.width() - self.width()) // 2,
                rect.y() + (rect.height() - self.height()) // 2,
            )
        self.show()
        QApplication.processEvents()

        self.navigationInterface.setReturnButtonVisible(False)
        self.navigationInterface.setExpandWidth(160)

        # 首页 + 轻量页立即构造；含模型/重任务/扫描目录的面板首访才构造（LazyPage 懒加载）
        eager = [
            "home",
            "callback_dump",
            "presentation",
            "json_manager",
            "gpu_monitor",
            "video_extract",
            "ndjson_convert",
            "export_onnx",
            "xanylabeling",
        ]
        lazy = [
            "dataset_split",
            "label_preview",
            "tif_clip",
            "image_synthesis",
            "model_infer",
            "benchmark",
            "open_vocab_detect",
            "framediff_dataset",
            "irvis_annotator",
            "icafusion_infer",
            "icafusion_prepare",
            "sahi_infer",
            "pseudo_thermal",
            "sensenova_synth",
            "sensenova_batch",
            "tts_preview",
            "commons_collect",
        ]

        self._placeholder: dict[str, QWidget] = {}
        for name in eager:
            self._placeholder[name] = _panel_class(name)()
        for name in lazy:
            self._placeholder[name] = LazyPage(
                lambda n=name: _panel_class(n)(), name
            )

        for name, widget in self._placeholder.items():
            widget.setObjectName(name)

        # 立即构造的面板包进 ScrollArea（与原来一致）；LazyPage 内部自管 ScrollArea
        for name in eager:
            widget = self._placeholder[name]
            scroll = ScrollArea()
            scroll.setObjectName(name)
            scroll.setWidgetResizable(True)
            scroll.setWidget(widget)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            scroll.setStyleSheet(
                "QScrollArea { background: transparent; border: none; }"
                "QScrollArea > QWidget > QWidget { background: transparent; }"
            )
            scroll.viewport().setStyleSheet("background: transparent;")
            self._placeholder[name] = scroll

        self._register_navigation()

        # 隐藏导航栏滚动条（保留滚轮滚动能力）
        self.navigationInterface.panel.scrollArea.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        # 加载完毕，关闭splash
        self.splashScreen.finish()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self, 'splashScreen') and self.splashScreen.isVisible():
            self.splashScreen.resize(self.size())

    def _register_navigation(self) -> None:
        """注册导航项和子页面"""

        self.addSubInterface(
            self._placeholder["home"],
            FIF.HOME, "首页",
            position=NavigationItemPosition.TOP,
        )
        # ----- 导航栏（可滚动区） -----
        self.addSubInterface(
            self._placeholder["callback_dump"],
            FIF.GLOBE,
            "回调捕获",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["presentation"],
            FIF.PROJECTOR,
            "PPT 汇报",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["pseudo_thermal"],
            FIF.CALORIES, "伪热红外增强",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["irvis_annotator"],
            FIF.PIN, "IR-VIS 标注",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["image_synthesis"],
            FIF.TRANSPARENT, "目标合成器",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["ndjson_convert"],
            FIF.CODE, "NDJSON转换",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["commons_collect"],
            FIF.DOWNLOAD, "图像采集",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["video_extract"],
            FIF.MEDIA, "视频抽帧",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["framediff_dataset"],
            FIF.VIDEO, "帧差数据集",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["json_manager"],
            FIF.FOLDER, "JSON 管理",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["dataset_split"],
            FIF.APPLICATION, "数据集划分",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["gpu_monitor"],
            FIF.IOT, "GPU监控",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["open_vocab_detect"],
            FIF.TAG, "开放词汇检测",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["model_infer"],
            FIF.PHOTO, "模型推理",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["icafusion_infer"],
            FIF.ALBUM, "ICAFusion 推理",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["icafusion_prepare"],
            FIF.TILES, "ICAFusion 数据准备",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["sahi_infer"],
            FIF.ZOOM, "SAHI 推理",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["benchmark"],
            FIF.ALBUM, "推理对比",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["export_onnx"],
            FIF.SAVE_AS, "导出ONNX",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["label_preview"],
            FIF.TILES, "Label预览",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["xanylabeling"],
            FIF.LINK, "X-AnyLabeling",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["sensenova_synth"],
            FIF.EDIT, "AI 目标合成",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["sensenova_batch"],
            FIF.PLAY, "批量目标合成",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["tif_clip"],
            FIF.CUT, "TIF 裁剪",
            position=NavigationItemPosition.SCROLL,
        )
        self.addSubInterface(
            self._placeholder["tts_preview"],
            FIF.MICROPHONE, "TTS 试听",
            position=NavigationItemPosition.SCROLL,
        )

        # ----- 导航栏下半区（工具入口） -----
        # 主题切换按钮（不切换页面，仅触发回调）
        self.navigationInterface.addItem(
            routeKey="theme_toggle",
            icon=FIF.CONSTRACT,
            text="切换主题",
            onClick=self._toggle_theme,
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
        )

    def _toggle_theme(self) -> None:
        """切换浅色/深色主题"""
        current = get_str("app_theme", "light")
        new = "dark" if current == "light" else "light"
        set_str("app_theme", new)
        setTheme(Theme.DARK if new == "dark" else Theme.LIGHT)
