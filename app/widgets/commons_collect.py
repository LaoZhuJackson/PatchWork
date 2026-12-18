"""Wikimedia Commons 图片采集面板（通用版）

根据可配置的检索关键词 / 分类 / 过滤正则，从 Wikimedia Commons 检索图片，
抓取直链、尺寸与许可元数据，并可下载到本地目录。支持搜索缓存断点续跑、
A/B 线索分级、目标数量截断、SHA-256 去重，以及后台线程与随时停止。
"""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFormLayout,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    PlainTextEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    SpinBox,
    StrongBodyLabel,
    SubtitleLabel,
)

from app.services.commons_ai_config import (
    build_ai_prompt,
    parse_ai_config,
)
from app.services.commons_collector import (
    PRESET_CATEGORIES,
    PRESET_EXCLUDE,
    PRESET_QUERIES,
    PRESET_REQUIRED,
    PRESET_TIER_A,
    PRESET_TIER_B,
    CollectorConfig,
    collect,
    validate_config,
)
from app.utils.config import get_bool, get_int, get_str, set_bool, set_int, set_str
from app.utils.logger import get_logger
from app.utils.message import error, info
from app.utils.worker import Worker
from app.widgets.path_browser import PathBrowser

logger = get_logger(__name__)


class CollectWorker(Worker):
    """后台执行 Commons 采集，支持取消。"""

    status = Signal(str)
    log = Signal(str)

    def __init__(self, config: CollectorConfig) -> None:
        super().__init__()
        self._config = config
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def do_work(self) -> dict:
        return collect(
            self._config,
            progress_callback=lambda p: self.progress.emit(p),
            status_callback=lambda s: self.status.emit(s),
            log_callback=lambda s: self.log.emit(s),
            cancel_check=self._cancel_event.is_set,
        )


class CommonsCollectPanel(QWidget):
    """Wikimedia Commons 图片采集面板"""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("commons_collect_panel")
        self._worker: CollectWorker | None = None
        self._current_prompt: str = ""

        self._setup_ui()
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

        layout.addWidget(SubtitleLabel("图片采集"))
        tip = CaptionLabel(
            "从 Wikimedia Commons 按关键词/分类检索并下载图片，自动导出直链清单、"
            "元数据 CSV（含作者、许可）与去重记录。无需账号或 API Key。"
        )
        tip.setWordWrap(True)
        layout.addWidget(tip)

        # ---- ① AI 辅助生成检索条件 ----
        layout.addWidget(StrongBodyLabel("① AI 生成检索条件（推荐）"))
        ai_card = CardWidget()
        ai_layout = QVBoxLayout(ai_card)
        ai_layout.setSpacing(8)
        ai_layout.setContentsMargins(12, 10, 12, 10)

        ai_guide = CaptionLabel(
            "用法：① 在下方输入想收集的图片类别，下面会自动生成可直接发送的完整提示词；"
            "② 点「复制提示词」发给任意大模型；"
            "③ 把 AI 的整段回复粘贴到「AI 回复」框；"
            "④ 点「识别并填入」，关键词、分类、必须包含、排除与线索正则会自动填好，"
            "之后仍可在下面手动微调。"
        )
        ai_guide.setWordWrap(True)
        ai_layout.addWidget(ai_guide)

        cat_row = QHBoxLayout()
        cat_row.addWidget(BodyLabel("图片类别:"))
        self.category_edit = LineEdit()
        self.category_edit.setPlaceholderText(
            "输入你想收集的图片类别，例如：风机航拍图片、桥梁裂缝特写、太阳能板航拍..."
        )
        self.category_edit.textChanged.connect(self._on_category_changed)
        cat_row.addWidget(self.category_edit, 1)
        ai_layout.addLayout(cat_row)

        self.prompt_edit = PlainTextEdit()
        self.prompt_edit.setReadOnly(True)
        self.prompt_edit.setPlaceholderText(
            "在上方输入图片类别后，这里会自动生成可直接发送给 AI 的完整提示词..."
        )
        self.prompt_edit.setMinimumHeight(140)
        self.prompt_edit.setToolTip("根据上方类别自动生成的提示词，可直接复制发送给 AI")
        ai_layout.addWidget(self.prompt_edit)

        copy_row = QHBoxLayout()
        self.copy_prompt_btn = PrimaryPushButton("复制提示词")
        self.copy_prompt_btn.setToolTip("把提示词复制到剪贴板，发给任意大模型")
        self.copy_prompt_btn.setEnabled(False)
        self.copy_prompt_btn.clicked.connect(self._on_copy_prompt)
        copy_row.addWidget(self.copy_prompt_btn)
        copy_row.addStretch()
        ai_layout.addLayout(copy_row)

        self.ai_reply_edit = PlainTextEdit()
        self.ai_reply_edit.setPlaceholderText(
            "把 AI 的整段回复粘贴到这里（应包含 ```json 代码块）..."
        )
        self.ai_reply_edit.setMinimumHeight(100)
        ai_layout.addWidget(self.ai_reply_edit)

        parse_row = QHBoxLayout()
        self.parse_btn = PrimaryPushButton("识别并填入")
        self.parse_btn.setToolTip("按约定格式解析 AI 回复并自动填入检索条件")
        self.parse_btn.clicked.connect(self._on_parse_ai)
        parse_row.addWidget(self.parse_btn)
        self.ai_status = BodyLabel("")
        self.ai_status.setWordWrap(True)
        parse_row.addWidget(self.ai_status, 1)
        ai_layout.addLayout(parse_row)

        layout.addWidget(ai_card)

        # ---- ② 输出与检索条件 ----
        layout.addWidget(StrongBodyLabel("② 检索条件（识别后自动填入，也可手动修改）"))
        cond_card = CardWidget()
        cond_form = QFormLayout(cond_card)
        cond_form.setSpacing(8)

        self.out_browser = PathBrowser(
            label="", mode="dir",
            placeholder="选择输出根目录（图片存入其 images/ 子目录；直接选 images 目录也可）...",
            config_key="commons_collect_out_dir",
        )
        cond_form.addRow(BodyLabel("输出根目录:"), self.out_browser)

        self.queries_edit = PlainTextEdit()
        self.queries_edit.setPlaceholderText(
            "每行一个检索关键词，例如：\n"
            '"wind turbine" drone\n'
            "风力发电 无人机"
        )
        self.queries_edit.setMinimumHeight(110)
        cond_form.addRow(BodyLabel("检索关键词:"), self.queries_edit)

        self.categories_edit = PlainTextEdit()
        self.categories_edit.setPlaceholderText(
            "每行一个 Commons 分类（可选），例如：\n"
            "Category:Aerial photographs of wind turbines"
        )
        self.categories_edit.setMinimumHeight(70)
        cond_form.addRow(BodyLabel("分类:"), self.categories_edit)

        self.required_edit = LineEdit()
        self.required_edit.setPlaceholderText(
            "正则表达式，标题/描述/分类必须命中（留空=不限制）"
        )
        cond_form.addRow(BodyLabel("必须包含:"), self.required_edit)

        self.exclude_edit = LineEdit()
        self.exclude_edit.setPlaceholderText(
            "正则表达式，命中即排除，如 satellite|logo|diagram"
        )
        cond_form.addRow(BodyLabel("排除:"), self.exclude_edit)

        self.tier_a_edit = LineEdit()
        self.tier_a_edit.setPlaceholderText(
            "A 类优先线索正则，如 drone|uav|dji（留空则不分级）"
        )
        cond_form.addRow(BodyLabel("A 类线索:"), self.tier_a_edit)

        self.tier_b_edit = LineEdit()
        self.tier_b_edit.setPlaceholderText(
            "B 类次选线索正则，如 aerial|overhead（两项都空=全部保留）"
        )
        cond_form.addRow(BodyLabel("B 类线索:"), self.tier_b_edit)

        preset_row = QHBoxLayout()
        self.preset_btn = PushButton("填入风机航拍示例")
        self.preset_btn.setToolTip(
            "填入原风机采集脚本的关键词、分类与正则规则（可再自由修改）"
        )
        self.preset_btn.clicked.connect(self._on_preset)
        preset_row.addWidget(self.preset_btn)
        preset_row.addStretch()
        cond_form.addRow(BodyLabel("示例:"), preset_row)
        layout.addWidget(cond_card)

        # ---- 图片来源（Provider） ----
        layout.addWidget(StrongBodyLabel("图片来源（Provider）"))
        provider_card = CardWidget()
        provider_form = QFormLayout(provider_card)
        provider_form.setSpacing(8)

        provider_row = QHBoxLayout()
        self.commons_chk = CheckBox("Wikimedia Commons")
        self.commons_chk.setChecked(True)
        self.commons_chk.setToolTip("分类递归 + CirrusSearch 检索，无需 Key")
        self.openverse_chk = CheckBox("Openverse（多来源 CC 图库）")
        self.openverse_chk.setChecked(True)
        self.openverse_chk.setToolTip(
            "聚合 Flickr、博物馆等 CC 图片；无需 Key，匿名限速约 20 次/分钟；"
            "与 Commons 同时勾选时自动排除 wikimedia 重复来源"
        )
        self.flickr_chk = CheckBox("Flickr（需 API Key）")
        self.flickr_chk.setToolTip(
            "需要免费 Flickr API Key；没有 Key 时请保持 Openverse 勾选，"
            "Openverse 已包含 Flickr 图片（可在下方 Openverse 来源填 flickr 专门获取）"
        )
        provider_row.addWidget(self.commons_chk)
        provider_row.addWidget(self.openverse_chk)
        provider_row.addWidget(self.flickr_chk)
        provider_row.addStretch()
        provider_form.addRow(BodyLabel("启用来源:"), provider_row)

        self.openverse_source_edit = LineEdit()
        self.openverse_source_edit.setPlaceholderText(
            "可选：留空=Openverse 全部来源；填 flickr 可专门收集 Flickr 图（无需 Flickr Key）"
        )
        self.openverse_source_edit.setToolTip(
            "Openverse 的 source 过滤：如 flickr、wikimedia、stocksnap 等；"
            "留空则检索全部来源"
        )
        provider_form.addRow(
            BodyLabel("Openverse 来源:"), self.openverse_source_edit,
        )

        self.flickr_key_edit = LineEdit()
        self.flickr_key_edit.setPlaceholderText(
            "Flickr 免费 API Key（仅勾选 Flickr 时需要）"
        )
        provider_form.addRow(BodyLabel("Flickr Key:"), self.flickr_key_edit)

        self.flickr_license_edit = LineEdit()
        self.flickr_license_edit.setText("4,5,9,10")
        self.flickr_license_edit.setPlaceholderText(
            "Flickr 许可 ID，逗号分隔；留空=不限制（4=CC BY, 5=CC BY-SA, "
            "9=CC0, 10=PDM, 0=保留所有权利）"
        )
        self.flickr_license_edit.setToolTip(
            "4=CC BY, 5=CC BY-SA, 9=CC0, 10=Public Domain Mark；"
            "0=All Rights Reserved；留空不限制许可"
        )
        provider_form.addRow(
            BodyLabel("Flickr 许可:"), self.flickr_license_edit,
        )

        provider_hint = CaptionLabel(
            "Commons 与 Openverse 可同时勾选，结果合并后按 URL/内容去重，"
            "metadata.csv 的 source 列会标明每条记录来源。"
            "Openverse 需要普通关键词查询（忽略分类）；Flickr 会自动跳过 "
            "deepcategory/incategory 等 Commons 专用语法。"
        )
        provider_hint.setWordWrap(True)
        provider_form.addRow(provider_hint)
        layout.addWidget(provider_card)

        # ---- 采集参数 ----
        layout.addWidget(StrongBodyLabel("采集参数"))
        param_card = CardWidget()
        param_form = QFormLayout(param_card)
        param_form.setSpacing(8)

        self.target_spin = SpinBox()
        self.target_spin.setRange(1, 100000)
        self.target_spin.setValue(1000)
        param_form.addRow(BodyLabel("目标数量:"), self.target_spin)

        self.per_query_spin = SpinBox()
        self.per_query_spin.setRange(1, 10000)
        self.per_query_spin.setSingleStep(100)
        self.per_query_spin.setValue(500)
        self.per_query_spin.setToolTip(
            "每个检索表达式最多读取的结果数（CirrusSearch 最多约 10000）"
        )
        param_form.addRow(BodyLabel("每词最大结果:"), self.per_query_spin)

        self.subcat_depth_spin = SpinBox()
        self.subcat_depth_spin.setRange(0, 4)
        self.subcat_depth_spin.setValue(1)
        self.subcat_depth_spin.setToolTip(
            "递归遍历 Commons 分类子分类的层数；0 = 只取当前分类直接包含的文件"
        )
        param_form.addRow(BodyLabel("子分类深度:"), self.subcat_depth_spin)

        self.max_categories_spin = SpinBox()
        self.max_categories_spin.setRange(1, 2000)
        self.max_categories_spin.setSingleStep(10)
        self.max_categories_spin.setValue(200)
        self.max_categories_spin.setToolTip(
            "单次运行最多遍历的分类节点数（含子分类），防止超大分类树耗时过长"
        )
        param_form.addRow(BodyLabel("最多分类数:"), self.max_categories_spin)

        self.min_width_spin = SpinBox()
        self.min_width_spin.setRange(0, 16384)
        self.min_width_spin.setSingleStep(128)
        self.min_width_spin.setValue(0)
        self.min_width_spin.setToolTip("只保留宽度不小于该值的图片；0 = 不限")
        param_form.addRow(BodyLabel("最小宽度:"), self.min_width_spin)

        self.min_height_spin = SpinBox()
        self.min_height_spin.setRange(0, 16384)
        self.min_height_spin.setSingleStep(128)
        self.min_height_spin.setValue(0)
        self.min_height_spin.setToolTip("只保留高度不小于该值的图片；0 = 不限")
        param_form.addRow(BodyLabel("最小高度:"), self.min_height_spin)

        self.max_edge_spin = SpinBox()
        self.max_edge_spin.setRange(0, 8192)
        self.max_edge_spin.setSingleStep(256)
        self.max_edge_spin.setValue(2048)
        self.max_edge_spin.setToolTip("下载缩放图最长边；0 = 原始分辨率")
        param_form.addRow(BodyLabel("最大边长:"), self.max_edge_spin)

        self.workers_spin = SpinBox()
        self.workers_spin.setRange(1, 2)
        self.workers_spin.setValue(2)
        self.workers_spin.setToolTip("图片下载并发数（遵守 Wikimedia 限制，最多 2）")
        param_form.addRow(BodyLabel("下载并发:"), self.workers_spin)

        self.contact_edit = LineEdit()
        self.contact_edit.setPlaceholderText(
            "可选：真实邮箱或个人主页 URL；留空则保守限速（约 7.2 秒/请求）"
        )
        param_form.addRow(BodyLabel("联系方式:"), self.contact_edit)

        opt_row = QHBoxLayout()
        self.download_chk = CheckBox("立即下载图片")
        self.download_chk.setChecked(True)
        self.drone_only_chk = CheckBox("仅保留 A 类线索")
        self.drone_only_chk.setToolTip("需填写 A 类线索正则；过滤掉 B 类条目")
        self.refresh_chk = CheckBox("忽略搜索缓存重新检索")
        opt_row.addWidget(self.download_chk)
        opt_row.addWidget(self.drone_only_chk)
        opt_row.addWidget(self.refresh_chk)
        opt_row.addStretch()
        param_form.addRow(BodyLabel("选项:"), opt_row)
        layout.addWidget(param_card)

        # ---- 执行 ----
        btn_row = QHBoxLayout()
        self.start_btn = PrimaryPushButton("开始采集")
        self.start_btn.clicked.connect(self._on_start)
        self.stop_btn = PushButton("停止")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.stop_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.progress = ProgressBar()
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.status_label = BodyLabel("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.log_edit = PlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMinimumHeight(200)
        self.log_edit.setPlaceholderText("采集日志会显示在这里...")
        layout.addWidget(self.log_edit)

        hint = CaptionLabel(
            "输出：输出根目录/images/ 图片（可选 .../images 目录，自动写入该目录；"
            "已有图片会按内容 SHA-256 自动跳过重复）。同目录输出 image_links.txt、"
            "metadata.csv（含作者/许可/尺寸/SHA1）、collection_summary.txt、"
            "download_success.csv 断点续跑记录、duplicates_sha256.csv。"
            "检索自动追加 CirrusSearch 的 filetype:bitmap 与最小宽高过滤，"
            "并递归遍历设置深度的子分类。"
            "Commons 每张图片许可不同，训练使用前请人工核对并遵守许可。"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

    def _input_widgets(self) -> list[QWidget]:
        return [
            self.out_browser,
            self.category_edit,
            self.ai_reply_edit,
            self.parse_btn,
            self.queries_edit,
            self.categories_edit,
            self.required_edit,
            self.exclude_edit,
            self.tier_a_edit,
            self.tier_b_edit,
            self.preset_btn,
            self.commons_chk,
            self.openverse_chk,
            self.flickr_chk,
            self.openverse_source_edit,
            self.flickr_key_edit,
            self.flickr_license_edit,
            self.target_spin,
            self.per_query_spin,
            self.subcat_depth_spin,
            self.max_categories_spin,
            self.min_width_spin,
            self.min_height_spin,
            self.max_edge_spin,
            self.workers_spin,
            self.contact_edit,
            self.download_chk,
            self.drone_only_chk,
            self.refresh_chk,
        ]

    def _set_inputs_enabled(self, enabled: bool) -> None:
        for w in self._input_widgets():
            w.setEnabled(enabled)

    # ------------------------------------------------------------------
    # 动作
    # ------------------------------------------------------------------
    def _on_category_changed(self, text: str) -> None:
        self._current_prompt = build_ai_prompt(text)
        self.prompt_edit.setPlainText(self._current_prompt)
        self.copy_prompt_btn.setEnabled(bool(self._current_prompt))

    def _on_copy_prompt(self) -> None:
        if not self._current_prompt:
            InfoBar.warning(
                title="请先输入图片类别",
                content="在上方「图片类别」中填写要收集的内容后，提示词会自动生成。",
                orient=Qt.Orientation.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=3000,
                parent=self,
            )
            return
        QApplication.clipboard().setText(self._current_prompt)
        InfoBar.success(
            title="已复制提示词",
            content="直接粘贴发给任意大模型即可。",
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=3000,
            parent=self,
        )

    def _on_parse_ai(self) -> None:
        try:
            cfg = parse_ai_config(self.ai_reply_edit.toPlainText())
        except ValueError as exc:
            self.ai_status.setText(f"❌ {str(exc).splitlines()[0]}")
            logger.debug("解析 AI 回复失败: %s", exc)
            error("识别失败", str(exc), self)
            return

        self.queries_edit.setPlainText("\n".join(cfg["queries"]))
        self.categories_edit.setPlainText("\n".join(cfg["categories"]))
        self.required_edit.setText(cfg["required"])
        self.exclude_edit.setText(cfg["exclude"])
        self.tier_a_edit.setText(cfg["tier_a"])
        self.tier_b_edit.setText(cfg["tier_b"])
        self._save_settings()
        summary = (
            f"✅ 已识别：{len(cfg['queries'])} 个关键词、"
            f"{len(cfg['categories'])} 个分类"
        )
        self.ai_status.setText(summary)
        InfoBar.success(
            title="识别并填入成功",
            content=summary,
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=3000,
            parent=self,
        )

    def _on_preset(self) -> None:
        self.queries_edit.setPlainText("\n".join(PRESET_QUERIES))
        self.categories_edit.setPlainText("\n".join(PRESET_CATEGORIES))
        self.required_edit.setText(PRESET_REQUIRED)
        self.exclude_edit.setText(PRESET_EXCLUDE)
        self.tier_a_edit.setText(PRESET_TIER_A)
        self.tier_b_edit.setText(PRESET_TIER_B)

    def _build_config(self) -> CollectorConfig:
        providers: list[str] = []
        if self.commons_chk.isChecked():
            providers.append("commons")
        if self.openverse_chk.isChecked():
            providers.append("openverse")
        if self.flickr_chk.isChecked():
            providers.append("flickr")
        return CollectorConfig(
            out_dir=Path(self.out_browser.path.strip()),
            queries=[
                line.strip()
                for line in self.queries_edit.toPlainText().splitlines()
                if line.strip()
            ],
            categories=[
                line.strip()
                for line in self.categories_edit.toPlainText().splitlines()
                if line.strip()
            ],
            required_pattern=self.required_edit.text().strip(),
            exclude_pattern=self.exclude_edit.text().strip(),
            tier_a_pattern=self.tier_a_edit.text().strip(),
            tier_b_pattern=self.tier_b_edit.text().strip(),
            target=self.target_spin.value(),
            per_query=self.per_query_spin.value(),
            max_edge=self.max_edge_spin.value(),
            workers=self.workers_spin.value(),
            contact=self.contact_edit.text().strip(),
            drone_only=self.drone_only_chk.isChecked(),
            refresh_search=self.refresh_chk.isChecked(),
            download=self.download_chk.isChecked(),
            subcat_depth=self.subcat_depth_spin.value(),
            max_categories=self.max_categories_spin.value(),
            min_width=self.min_width_spin.value(),
            min_height=self.min_height_spin.value(),
            providers=providers,
            flickr_api_key=self.flickr_key_edit.text().strip(),
            flickr_license=self.flickr_license_edit.text().strip(),
            openverse_source=self.openverse_source_edit.text().strip(),
        )

    def _on_start(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if not self.out_browser.path.strip():
            error("错误", "请选择输出目录", self)
            return
        config = self._build_config()
        try:
            validate_config(config)
        except ValueError as exc:
            error("参数错误", str(exc), self)
            return
        try:
            config.out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            error("错误", f"无法创建输出目录:\n{exc}", self)
            return

        self._save_settings()
        self.log_edit.clear()
        self.progress.setValue(0)
        self.status_label.setText("准备开始...")
        self._set_inputs_enabled(False)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

        self._worker = CollectWorker(config)
        self._worker.progress.connect(self.progress.setValue)
        self._worker.status.connect(self.status_label.setText)
        self._worker.log.connect(self._append_log)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_stop(self) -> None:
        worker = self._worker
        if worker is None or not worker.isRunning():
            return
        worker.cancel()
        self.stop_btn.setEnabled(False)
        self.status_label.setText("正在停止，等待当前请求结束...")
        self._append_log("已请求停止；已下载文件与缓存会保留，下次可用相同输出目录续跑。")

    def _append_log(self, text: str) -> None:
        self.log_edit.appendPlainText(text)

    def _on_finished(self, result: dict) -> None:
        self._set_inputs_enabled(True)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if not isinstance(result, dict):
            return
        if result.get("cancelled"):
            self.status_label.setText("⏹ 已停止（缓存与已下载文件已保留）")
            self._append_log("采集已停止。")
            return
        self.progress.setValue(100)
        self.status_label.setText("✅ 采集完成")
        if result.get("candidates", 0) and result.get("links"):
            skipped_existing = result.get("existing_skipped", 0)
            download_text = (
                f"\n本次新增下载: {result.get('downloaded', 0)} 张"
                f"\n已有内容跳过: {skipped_existing} 张"
                f"\n下载失败: {result.get('failed', 0)} 张"
                f"\n内容重复: {result.get('duplicates', 0)} 张"
                if self.download_chk.isChecked()
                else ""
            )
            failed_batches = result.get("metadata_failed_batches", 0)
            if failed_batches:
                download_text += (
                    f"\n\n⚠ 有 {failed_batches} 个元数据批次失败，"
                    "候选不完整；重新运行相同配置可自动补拿。"
                )
            info(
                "采集完成",
                f"候选图片: {result.get('candidates', 0)} 张"
                f"\n候选页面: {result.get('pages_seen', 0)} 个"
                f"{download_text}\n\n输出目录:\n{result.get('out_dir', '')}"
                f"\n图片目录:\n{result.get('images_dir', '')}",
                self,
            )

    def _on_error(self, message: str) -> None:
        self._set_inputs_enabled(True)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("❌ 采集失败")
        logger.error("Commons 采集失败: %s", message)
        error("采集失败", message, self)

    # ------------------------------------------------------------------
    # 生命周期 / 持久化
    # ------------------------------------------------------------------
    def _shutdown_worker(self) -> None:
        worker = self._worker
        if worker is not None and worker.isRunning():
            worker.cancel()
            worker.terminate()
            worker.wait()

    def _load_settings(self) -> None:
        self.out_browser.path = get_str("commons_collect_out_dir")
        self.category_edit.setText(get_str("commons_collect_ai_category"))
        self._on_category_changed(self.category_edit.text())
        self.queries_edit.setPlainText(get_str("commons_collect_queries"))
        self.categories_edit.setPlainText(get_str("commons_collect_categories"))
        self.required_edit.setText(get_str("commons_collect_required"))
        self.exclude_edit.setText(get_str("commons_collect_exclude"))
        self.tier_a_edit.setText(get_str("commons_collect_tier_a"))
        self.tier_b_edit.setText(get_str("commons_collect_tier_b"))
        self.target_spin.setValue(
            max(1, get_int("commons_collect_target", 1000))
        )
        self.per_query_spin.setValue(
            max(1, min(10000, get_int("commons_collect_per_query", 500)))
        )
        self.subcat_depth_spin.setValue(
            max(0, min(4, get_int("commons_collect_subcat_depth", 1)))
        )
        self.max_categories_spin.setValue(
            max(1, min(2000, get_int("commons_collect_max_categories", 200)))
        )
        self.min_width_spin.setValue(
            max(0, min(16384, get_int("commons_collect_min_width", 0)))
        )
        self.min_height_spin.setValue(
            max(0, min(16384, get_int("commons_collect_min_height", 0)))
        )
        self.max_edge_spin.setValue(
            max(0, min(8192, get_int("commons_collect_max_edge", 2048)))
        )
        self.workers_spin.setValue(
            max(1, min(2, get_int("commons_collect_workers", 2)))
        )
        self.contact_edit.setText(get_str("commons_collect_contact"))
        self.commons_chk.setChecked(
            get_bool("commons_collect_provider_commons", True)
        )
        self.openverse_chk.setChecked(
            get_bool("commons_collect_provider_openverse", True)
        )
        self.flickr_chk.setChecked(
            get_bool("commons_collect_provider_flickr", False)
        )
        self.openverse_source_edit.setText(
            get_str("commons_collect_openverse_source")
        )
        self.flickr_key_edit.setText(get_str("commons_collect_flickr_key"))
        flickr_license = get_str("commons_collect_flickr_license")
        self.flickr_license_edit.setText(
            flickr_license if flickr_license != "" else "4,5,9,10"
        )
        self.download_chk.setChecked(
            get_bool("commons_collect_download", True)
        )
        self.drone_only_chk.setChecked(
            get_bool("commons_collect_drone_only", False)
        )
        self.refresh_chk.setChecked(False)

    def _save_settings(self) -> None:
        set_str("commons_collect_ai_category", self.category_edit.text().strip())
        set_str("commons_collect_queries", self.queries_edit.toPlainText())
        set_str("commons_collect_categories", self.categories_edit.toPlainText())
        set_str("commons_collect_required", self.required_edit.text().strip())
        set_str("commons_collect_exclude", self.exclude_edit.text().strip())
        set_str("commons_collect_tier_a", self.tier_a_edit.text().strip())
        set_str("commons_collect_tier_b", self.tier_b_edit.text().strip())
        set_int("commons_collect_target", self.target_spin.value())
        set_int("commons_collect_per_query", self.per_query_spin.value())
        set_int("commons_collect_subcat_depth", self.subcat_depth_spin.value())
        set_int("commons_collect_max_categories", self.max_categories_spin.value())
        set_int("commons_collect_min_width", self.min_width_spin.value())
        set_int("commons_collect_min_height", self.min_height_spin.value())
        set_int("commons_collect_max_edge", self.max_edge_spin.value())
        set_int("commons_collect_workers", self.workers_spin.value())
        set_str("commons_collect_contact", self.contact_edit.text().strip())
        set_bool("commons_collect_provider_commons", self.commons_chk.isChecked())
        set_bool("commons_collect_provider_openverse", self.openverse_chk.isChecked())
        set_bool("commons_collect_provider_flickr", self.flickr_chk.isChecked())
        set_str(
            "commons_collect_openverse_source",
            self.openverse_source_edit.text().strip(),
        )
        set_str("commons_collect_flickr_key", self.flickr_key_edit.text().strip())
        set_str(
            "commons_collect_flickr_license",
            self.flickr_license_edit.text().strip(),
        )
        set_bool("commons_collect_download", self.download_chk.isChecked())
        set_bool("commons_collect_drone_only", self.drone_only_chk.isChecked())
