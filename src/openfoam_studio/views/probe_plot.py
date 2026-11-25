"""Interactive 1D Line Probe and Boundary Layer Profile Charting Widget."""

from pathlib import Path
from typing import Optional
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QDoubleSpinBox,
    QLabel, QPushButton
)
from PySide6.QtCore import Qt

from openfoam_studio.core.probes import ProbeExtractor, ProbeLineResult


class ProbePlotWidget(QWidget):
    """Visualizes line probe cuts (e.g. wall-normal boundary layer velocity, pressure drops)."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        # Toolbar controls
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(4, 2, 4, 2)

        toolbar.addWidget(QLabel("Probe Cut:"))
        self.probe_type_combo = QComboBox()
        self.probe_type_combo.addItems([
            "Wall-Normal Velocity U(y) vs Poiseuille Theory",
            "Centerline Pressure Drop p(x) vs Length",
            "Lid-Driven Cavity u(0.5, y) vs Ghia et al. (1982)",
            "Backward-Facing Step Skin Friction Cf(x/H) & Reattachment",
            "ParaView+ 3D Diagonal Line Rake (Plot Over Line)",
        ])
        toolbar.addWidget(self.probe_type_combo)

        self.x_pos_label = QLabel("X-Station:")
        toolbar.addWidget(self.x_pos_label)
        self.x_pos_spin = QDoubleSpinBox()
        self.x_pos_spin.setRange(0.01, 10.0)
        self.x_pos_spin.setValue(1.0)
        self.x_pos_spin.setSingleStep(0.1)
        self.x_pos_spin.setSuffix(" m")
        toolbar.addWidget(self.x_pos_spin)

        btn_sample = QPushButton("Sample Probe")
        btn_sample.clicked.connect(self.update_plot)
        toolbar.addWidget(btn_sample)

        self.btn_export_csv = QPushButton("Export CSV")
        self.btn_export_csv.setToolTip("Export active 1D line probe dataset to CSV")
        self.btn_export_csv.clicked.connect(lambda: self.export_current_csv())
        toolbar.addWidget(self.btn_export_csv)

        toolbar.addStretch()
        main_layout.addLayout(toolbar)

        # PyQtGraph PlotWidget
        pg.setConfigOption("background", "#1E1E24")
        pg.setConfigOption("foreground", "#D4D4D4")
        pg.setConfigOptions(antialias=True)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.addLegend(offset=(10, 10))
        main_layout.addWidget(self.plot_widget)

        # Curves
        self.curve_cfd = self.plot_widget.plot(
            name="CFD Solution",
            pen=pg.mkPen(color="#00E5FF", width=2.5)  # Cyan
        )
        self.curve_theory = self.plot_widget.plot(
            name="Analytical Theory",
            pen=pg.mkPen(color="#FFD54F", width=2.0, style=Qt.DashLine)  # Gold dashed
        )

        # Internal model reference
        self.length = 2.0
        self.height = 0.5
        self.depth = 0.1
        self.u_inlet = 1.0
        self.last_result: Optional[ProbeLineResult] = None

        self.probe_type_combo.currentIndexChanged.connect(self._on_probe_type_changed)
        self.update_plot()

    def set_domain_params(self, length: float, height: float, depth: float, u_inlet: float):
        self.length = length
        self.height = height
        self.depth = depth
        self.u_inlet = u_inlet
        self.x_pos_spin.setMaximum(length)
        self.update_plot()

    def _on_probe_type_changed(self, idx: int):
        is_velocity = (idx == 0)
        self.x_pos_label.setVisible(is_velocity)
        self.x_pos_spin.setVisible(is_velocity)
        self.update_plot()

    def update_plot(self):
        """Re-sample and plot the 1D profile."""
        idx = self.probe_type_combo.currentIndex()

        if idx == 0:  # Wall-normal velocity
            x_station = self.x_pos_spin.value()
            res = ProbeExtractor.extract_vertical_velocity_profile(
                x_pos=x_station,
                channel_height=self.height,
                channel_depth=self.depth,
                u_inlet=self.u_inlet
            )
            self.plot_widget.setLabel("bottom", "Distance along cut y [m]")
            self.plot_widget.setLabel("left", "Velocity Magnitude U [m/s]")
            self.plot_widget.setTitle(f"Velocity Boundary Layer Profile (x = {x_station:.2f} m)")
        elif idx == 1:  # Centerline pressure drop
            res = ProbeExtractor.extract_centerline_pressure_drop(
                length=self.length,
                height=self.height,
                depth=self.depth
            )
            self.plot_widget.setLabel("bottom", "Distance along channel x [m]")
            self.plot_widget.setLabel("left", "Static Pressure p [Pa]")
            self.plot_widget.setTitle("Streamwise Centerline Pressure Drop")
        elif idx == 2:  # Lid-Driven Cavity vs Ghia et al. (1982)
            res = ProbeExtractor.extract_lid_driven_cavity_profile(
                height=self.height,
                depth=self.depth,
                u_lid=self.u_inlet
            )
            self.plot_widget.setLabel("bottom", "Vertical coordinate y [m]")
            self.plot_widget.setLabel("left", "Horizontal Velocity u(0.5, y) [m/s]")
            self.plot_widget.setTitle("Lid-Driven Cavity Centerline Velocity vs Ghia et al. (1982) Benchmark")
        elif idx == 3:  # Backward-Facing Step skin friction & reattachment
            res = ProbeExtractor.extract_backward_step_skin_friction(
                length=self.length,
                depth=self.depth
            )
            self.plot_widget.setLabel("bottom", "Normalized Step Distance (x - x_step) / H [-]")
            self.plot_widget.setLabel("left", "Wall Skin Friction Coefficient Cf [-]")
            self.plot_widget.setTitle("Backward-Facing Step Wall Skin Friction (Reattachment at x_R/H = 6.1)")
        else:  # ParaView+ 3D Diagonal Line Rake (Plot Over Line)
            p1 = (0.05 * self.length, 0.05 * self.height, 0.1 * self.depth)
            p2 = (0.95 * self.length, 0.95 * self.height, 0.9 * self.depth)
            res = ProbeExtractor.sample_arbitrary_3d_line(
                p1=p1,
                p2=p2,
                u_inlet=self.u_inlet,
            )
            self.plot_widget.setLabel("bottom", "3D Arc-Length Distance s [m]")
            self.plot_widget.setLabel("left", "Sampled Field Magnitude [m/s]")
            self.plot_widget.setTitle("ParaView+ 3D Diagonal Line Rake (Plot Over Line)")

        self.last_result = res
        self.curve_cfd.setData(res.distances, res.values)
        if res.theoretical_values is not None:
            self.curve_theory.setData(res.distances, res.theoretical_values)
        else:
            self.curve_theory.setData([], [])

    def export_current_csv(self, output_path: Optional[Path] = None) -> Path:
        """Export the currently plotted 1D probe dataset to a CSV file."""
        if self.last_result is None:
            self.update_plot()
        target = output_path or (Path.cwd() / "case_output" / "probe_line_data.csv")
        return ProbeExtractor.export_probe_to_csv(self.last_result, target)
