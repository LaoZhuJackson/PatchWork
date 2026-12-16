
from pathlib import Path

from PySide6.QtCore import (
    Qt,
    QObject,
    QThread,
    Signal
)

from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QFileDialog,
    QGroupBox,
    QFormLayout,
    QSpinBox,
    QComboBox,
    QCheckBox,
    QMessageBox
)

from app.services.geo_tiff_service import (
    tiff_to_image,
    mask_to_geo
)

class GeoWorker(QObject):
    """后台执行地理图像处理任务。"""

    finished = Signal(object)
    error = Signal(str)

    def __init__(self, func, kwargs):
        super().__init__()

        self.func = func
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.func(**self.kwargs)
            self.finished.emit(result)

        except Exception as e:
            self.error.emit(str(e))

class GeoTiffPanel(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setObjectName("geoTiffPanel")

        self.thread = None
        self.worker = None

        self.init_ui()

    def init_ui(self):

        root = QVBoxLayout(self)

        root.setContentsMargins(
            24, 24, 24, 24
        )

        root.setSpacing(16)

        title = QLabel(
            "GeoTIFF 地理分割工具"
        )

        title.setStyleSheet(
            "font-size: 22px; font-weight: bold;"
        )

        root.addWidget(title)

        description = QLabel(
            "第一步：将 GeoTIFF 转换为 SAM 输入图像\n"
            "第二步：将 SAM 分割结果映射回地理坐标"
        )

        root.addWidget(description)

        self.create_step1(root)
        self.create_step2(root)

        self.status_label = QLabel("就绪")

        root.addWidget(self.status_label)

        root.addStretch()

    # ==================================================
    # 通用文件选择组件
    # ==================================================

    def create_path_row(
        self,
        file_filter="All Files (*)",
        directory=False
    ):

        container = QWidget()

        layout = QHBoxLayout(container)

        layout.setContentsMargins(
            0, 0, 0, 0
        )

        edit = QLineEdit()

        button = QPushButton("浏览")

        def browse():

            if directory:

                path = QFileDialog.getExistingDirectory(
                    self,
                    "选择目录"
                )

            else:

                path, _ = QFileDialog.getOpenFileName(
                    self,
                    "选择文件",
                    "",
                    file_filter
                )

            if path:
                edit.setText(path)

        button.clicked.connect(browse)

        layout.addWidget(edit)
        layout.addWidget(button)

        return container, edit

    # ==================================================
    # 第一步界面
    # ==================================================

    def create_step1(self, root):

        group = QGroupBox(
            "第一步：GeoTIFF → SAM 输入图像"
        )

        form = QFormLayout(group)

        # TIFF 输入
        row, self.tif_edit = self.create_path_row(
            "TIFF (*.tif *.tiff)"
        )

        form.addRow(
            "原始 TIFF：",
            row
        )

        # 输出目录
        row, self.step1_output = self.create_path_row(
            directory=True
        )

        form.addRow(
            "输出目录：",
            row
        )

        # RGB 波段
        bands_widget = QWidget()

        bands_layout = QHBoxLayout(
            bands_widget
        )

        bands_layout.setContentsMargins(
            0, 0, 0, 0
        )

        self.r_band = QSpinBox()
        self.g_band = QSpinBox()
        self.b_band = QSpinBox()

        for spin in (
            self.r_band,
            self.g_band,
            self.b_band
        ):
            spin.setRange(1, 100)

        self.r_band.setValue(1)
        self.g_band.setValue(2)
        self.b_band.setValue(3)

        bands_layout.addWidget(
            QLabel("R")
        )

        bands_layout.addWidget(
            self.r_band
        )

        bands_layout.addWidget(
            QLabel("G")
        )

        bands_layout.addWidget(
            self.g_band
        )

        bands_layout.addWidget(
            QLabel("B")
        )

        bands_layout.addWidget(
            self.b_band
        )

        form.addRow(
            "RGB 波段：",
            bands_widget
        )

        # 最大尺寸
        self.max_size = QSpinBox()

        self.max_size.setRange(
            0,
            100000
        )

        self.max_size.setValue(0)

        self.max_size.setSpecialValueText(
            "原始尺寸"
        )

        form.addRow(
            "最大边长：",
            self.max_size
        )

        # 输出格式
        self.image_format = QComboBox()

        self.image_format.addItems([
            "png",
            "jpg"
        ])

        form.addRow(
            "输出格式：",
            self.image_format
        )

        # 执行按钮
        self.convert_button = QPushButton(
            "开始转换"
        )

        self.convert_button.clicked.connect(
            self.run_step1
        )

        form.addRow(
            self.convert_button
        )

        root.addWidget(group)

    # ==================================================
    # 第二步界面
    # ==================================================

    def create_step2(self, root):

        group = QGroupBox(
            "第二步：SAM Mask → 地理坐标"
        )

        form = QFormLayout(group)

        # SAM Mask
        row, self.mask_edit = self.create_path_row(
            "Mask (*.png *.tif *.tiff)"
        )

        form.addRow(
            "SAM Mask：",
            row
        )

        # 地理映射文件
        row, self.metadata_edit = self.create_path_row(
            "JSON (*.json)"
        )

        form.addRow(
            "地理映射文件：",
            row
        )

        # 输出目录
        row, self.step2_output = self.create_path_row(
            directory=True
        )

        form.addRow(
            "输出目录：",
            row
        )

        # Mask 前景值
        self.foreground = QComboBox()

        self.foreground.addItems([
            "255",
            "1"
        ])

        form.addRow(
            "目标像素值：",
            self.foreground
        )

        # 是否输出 GeoJSON
        self.export_geojson = QCheckBox(
            "同时导出 GeoJSON 多边形"
        )

        self.export_geojson.setChecked(True)

        form.addRow(
            self.export_geojson
        )

        # 是否恢复原始尺寸
        self.restore_size = QCheckBox(
            "恢复到原始 TIFF 尺寸"
        )

        form.addRow(
            self.restore_size
        )

        # 执行按钮
        self.map_button = QPushButton(
            "恢复地理坐标"
        )

        self.map_button.clicked.connect(
            self.run_step2
        )

        form.addRow(
            self.map_button
        )

        root.addWidget(group)

    # ==================================================
    # 后台线程
    # ==================================================

    def run_task(
        self,
        func,
        kwargs,
        callback
    ):

        if self.thread is not None:
            return

        self.convert_button.setEnabled(False)
        self.map_button.setEnabled(False)

        self.status_label.setText(
            "正在处理，请稍候..."
        )

        self.thread = QThread(self)

        self.worker = GeoWorker(
            func,
            kwargs
        )

        self.worker.moveToThread(
            self.thread
        )

        self.thread.started.connect(
            self.worker.run
        )

        self.worker.finished.connect(
            callback
        )

        self.worker.error.connect(
            self.on_error
        )

        self.worker.finished.connect(
            self.thread.quit
        )

        self.worker.error.connect(
            self.thread.quit
        )

        self.thread.finished.connect(
            self.worker.deleteLater
        )

        self.thread.finished.connect(
            self.thread.deleteLater
        )

        self.thread.finished.connect(
            self.on_thread_finished
        )

        self.thread.start()

    def on_thread_finished(self):

        self.thread = None
        self.worker = None

        self.convert_button.setEnabled(True)
        self.map_button.setEnabled(True)

    def on_error(self, message):

        self.status_label.setText(
            "处理失败"
        )

        QMessageBox.critical(
            self,
            "错误",
            message
        )

    # ==================================================
    # 执行第一步
    # ==================================================

    def run_step1(self):

        tif_path = self.tif_edit.text().strip()

        output_dir = (
            self.step1_output.text().strip()
        )

        if not tif_path or not output_dir:

            QMessageBox.warning(
                self,
                "提示",
                "请选择 TIFF 和输出目录"
            )

            return

        max_size = self.max_size.value()

        if max_size == 0:
            max_size = None

        kwargs = {
            "tif_path": tif_path,

            "output_dir": output_dir,

            "bands": (
                self.r_band.value(),
                self.g_band.value(),
                self.b_band.value()
            ),

            "max_size": max_size,

            "image_format": (
                self.image_format.currentText()
            )
        }

        self.run_task(
            tiff_to_image,
            kwargs,
            self.on_step1_finished
        )

    def on_step1_finished(self, result):

        image_path = result["image_path"]

        metadata_path = result[
            "metadata_path"
        ]

        # 自动填入第二步的映射文件
        self.metadata_edit.setText(
            metadata_path
        )

        self.step2_output.setText(
            str(
                Path(image_path).parent
            )
        )

        self.status_label.setText(
            "图像转换完成"
        )

        QMessageBox.information(
            self,
            "转换完成",

            "SAM 输入图像：\n"
            f"{image_path}\n\n"

            "地理映射文件：\n"
            f"{metadata_path}"
        )

    # ==================================================
    # 执行第二步
    # ==================================================

    def run_step2(self):

        mask_path = (
            self.mask_edit.text().strip()
        )

        metadata_path = (
            self.metadata_edit.text().strip()
        )

        output_dir = (
            self.step2_output.text().strip()
        )

        if not all([
            mask_path,
            metadata_path,
            output_dir
        ]):

            QMessageBox.warning(
                self,
                "提示",
                "请选择 Mask、映射文件和输出目录"
            )

            return

        kwargs = {
            "mask_path": mask_path,

            "metadata_path": metadata_path,

            "output_dir": output_dir,

            "foreground_value": int(
                self.foreground.currentText()
            ),

            "export_geojson": (
                self.export_geojson.isChecked()
            ),

            "restore_original_size": (
                self.restore_size.isChecked()
            )
        }

        self.run_task(
            mask_to_geo,
            kwargs,
            self.on_step2_finished
        )

    def on_step2_finished(self, result):

        self.status_label.setText(
            "地理坐标映射完成"
        )

        message = (
            "GeoTIFF：\n"
            f"{result['geotiff_path']}"
        )

        if result["geojson_path"]:

            message += (
                "\n\nGeoJSON：\n"
                f"{result['geojson_path']}"
            )

        QMessageBox.information(
            self,
            "处理完成",
            message
        )