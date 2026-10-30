"""Real-time aerodynamic force coefficients plotting widget using PyQtGraph."""

from typing import List, Optional
import pyqtgraph as pg
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel
from openfoam_studio.core.log_parser import ForcePoint


class ForcePlotWidget(QWidget):
    """Real-time chart monitoring Drag (Cd) and Lift (Cl) coefficients as the CFD solver iterates."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.header_label = QLabel("Aerodynamic Coefficients: Drag (Cd) & Lift (Cl)")
        self.header_label.setStyleSheet("color: #CCC; font-weight: bold; font-size: 11px;")
        layout.addWidget(self.header_label)

        pg.setConfigOption("background", "#1E1E24")
        pg.setConfigOption("foreground", "#D4D4D4")
        pg.setConfigOptions(antialias=True)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setLabel("bottom", "Iteration / Time Step")
        self.plot_widget.setLabel("left", "Coefficient")
        self.plot_widget.addLegend(offset=(10, 10))

        layout.addWidget(self.plot_widget)

        # Plot curves
        self.pen_cd = pg.mkPen(color="#FFA726", width=2.5)  # Orange for Drag
        self.pen_cl = pg.mkPen(color="#29B6F6", width=2.5)  # Cyan for Lift

        self.curve_cd = self.plot_widget.plot(name="Cd (Drag)", pen=self.pen_cd)
        self.curve_cl = self.plot_widget.plot(name="Cl (Lift)", pen=self.pen_cl)

        self.time_history: List[float] = []
        self.cd_history: List[float] = []
        self.cl_history: List[float] = []

    def add_force_point(self, point: ForcePoint):
        """Append a new force coefficient data point and update the curves."""
        self.time_history.append(point.time)
        self.cd_history.append(point.cd)
        self.cl_history.append(point.cl)

        self.curve_cd.setData(self.time_history, self.cd_history)
        self.curve_cl.setData(self.time_history, self.cl_history)

        # Update header with latest values
        self.header_label.setText(
            f"Aerodynamic Coefficients — Current: Cd = {point.cd:.4f} | Cl = {point.cl:.4f}"
        )

    def clear(self):
        """Reset plot for a new simulation run."""
        self.time_history.clear()
        self.cd_history.clear()
        self.cl_history.clear()
        self.curve_cd.setData([], [])
        self.curve_cl.setData([], [])
        self.header_label.setText("Aerodynamic Coefficients: Drag (Cd) & Lift (Cl)")
