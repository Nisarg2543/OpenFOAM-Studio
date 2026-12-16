"""OpenFOAM Studio package entry point (Desktop GUI + Headless CLI)."""

import sys

__version__ = "3.0.0"

_CLI_FLAGS = {
    "--headless",
    "--version",
    "--list-benchmarks",
    "--verify-all",
    "--benchmark",
    "--project",
    "-h",
    "--help",
}


def main() -> None:
    """Dispatch to zero-display Headless CLI when CLI flags are passed, else launch Desktop GUI."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    if any(arg in _CLI_FLAGS or arg.startswith(("--benchmark=", "--project=")) for arg in sys.argv[1:]):
        from openfoam_studio.cli import run_cli
        sys.exit(run_cli(sys.argv[1:], version=__version__))

    from PySide6.QtWidgets import QApplication
    from openfoam_studio.views.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("OpenFOAM Studio")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("SimStudio")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
