"""Real-time residual plotting widget using PyQtGraph."""

from typing import Dict, List
import pyqtgraph as pg
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel
from PySide6.QtGui import QFont

from openfoam_studio.core.log_parser import ResidualPoint


class ResidualPlotWidget(QWidget):
    """High-performance real-time chart displaying solver convergence residuals."""

    # Color palette for field residuals
    COLORS = {
        "Ux": "#29B6F6",         # Light blue
        "Uy": "#AB47BC",         # Purple
        "Uz": "#26A69A",         # Teal
        "p": "#EF5350",          # Red
        "p_rgh": "#EF5350",      # Red (hydrostatic-adjusted pressure)
        "k": "#FFA726",          # Orange
        "omega": "#66BB6A",      # Green
        "epsilon": "#D4E157",    # Yellow-green
        "T": "#FFCA28",          # Amber Gold (Thermal)
        "h": "#FF7043",          # Deep Orange (Enthalpy)
        "e": "#EC407A",          # Pink/Magenta (Internal Energy)
        "alpha.water": "#00E5FF" # Cyan (VOF Phase Fraction)
    }

    def __init__(self, parent: QWidget = None):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # Title / status banner
        self.header_label = QLabel("Convergence Residuals (Log Scale)")
        self.header_label.setStyleSheet("color: #CCC; font-weight: bold; font-size: 11px;")
        layout.addWidget(self.header_label)

        # PyQtGraph PlotWidget configured with dark theme & logarithmic y-axis
        pg.setConfigOption("background", "#1E1E24")
        pg.setConfigOption("foreground", "#D4D4D4")
        pg.setConfigOptions(antialias=True)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLogMode(x=False, y=True)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setLabel("bottom", "Iteration / Time Step")
        self.plot_widget.setLabel("left", "Residual")
        self.plot_widget.addLegend(offset=(10, 10))

        layout.addWidget(self.plot_widget)

        # Plot curves cache
        self.curves: Dict[str, pg.PlotDataItem] = {}
        self.x_data: List[float] = []
        self.y_data: Dict[str, List[float]] = {}

    def add_residual_point(self, point: ResidualPoint):
        """Append a new data point and update the curves."""
        self.x_data.append(point.time)

        for field_name, val in point.residuals.items():
            if field_name not in self.curves:
                pen_color = self.COLORS.get(field_name, "#FFFFFF")
                pen = pg.mkPen(color=pen_color, width=2)
                curve = self.plot_widget.plot(name=field_name, pen=pen)
                self.curves[field_name] = curve
                self.y_data[field_name] = []

            # PyQtGraph log mode requires positive values
            clamped_val = max(val, 1e-12)
            self.y_data[field_name].append(clamped_val)

        # Update curve data
        for field_name, curve in self.curves.items():
            if field_name in self.y_data:
                y_vals = self.y_data[field_name]
                x_vals = self.x_data[:len(y_vals)]
                curve.setData(x_vals, y_vals)

    def clear(self):
        """Reset plot for a new simulation run."""
        self.plot_widget.clear()
        self.plot_widget.addLegend(offset=(10, 10))
        self.curves.clear()
        self.x_data.clear()
        self.y_data.clear()
