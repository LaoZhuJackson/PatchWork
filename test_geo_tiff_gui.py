
import sys

from PySide6.QtWidgets import QApplication

from app.widgets.geo_tiff_panel import GeoTiffPanel

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = GeoTiffPanel()

    window.resize(900, 800)

    window.show()

    sys.exit(app.exec())