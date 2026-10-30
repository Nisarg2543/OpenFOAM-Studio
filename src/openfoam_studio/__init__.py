"""OpenFOAM Studio package entry point."""

import sys
from PySide6.QtWidgets import QApplication
from openfoam_studio.views.main_window import MainWindow


def main():
    """Launch OpenFOAM Studio application."""
    app = QApplication(sys.argv)
    app.setApplicationName("OpenFOAM Studio")
    app.setOrganizationName("SimStudio")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
