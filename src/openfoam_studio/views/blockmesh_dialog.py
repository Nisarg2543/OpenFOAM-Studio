"""Interactive blockMesh Studio Dialog with Real-Time 3D Grid Preview."""

from typing import Optional
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QSpinBox,
    QDoubleSpinBox, QLabel, QPushButton, QGroupBox, QDialogButtonBox
)
from PySide6.QtCore import Qt, Signal
from pyvistaqt import QtInteractor

from openfoam_studio.core.blockmesh_studio import BlockMeshStudio, BlockMeshGrading
from openfoam_studio.models.case_model import CaseModel


class BlockMeshStudioDialog(QDialog):
    """Interactive visual tuner for blockMesh resolution and non-uniform cell grading."""

    grading_applied = Signal()

    def __init__(self, model: CaseModel, parent: Optional[QDialog] = None):
        super().__init__(parent)
        self.setWindowTitle("Interactive blockMesh Studio — Visual Cell Grading")
        self.resize(950, 620)
        self.model = model

        main_layout = QHBoxLayout(self)

        # Left Column: Controls
        left_panel = QVBoxLayout()
        left_panel.setContentsMargins(6, 6, 6, 6)

        header = QLabel("Structured Grid & Cell Grading")
        header.setStyleSheet("font-weight: bold; font-size: 13px; color: #FFF; padding-bottom: 4px;")
        left_panel.addWidget(header)

        # 1. Cell Count Controls
        box_cells = QGroupBox("Grid Discretization (Cell Count)")
        form_cells = QFormLayout(box_cells)

        self.spin_nx = QSpinBox()
        self.spin_nx.setRange(2, 500)
        self.spin_nx.setValue(model.geometry.mesh_cells_x)
        self.spin_nx.valueChanged.connect(self._update_preview)
        form_cells.addRow("X Cells (Streamwise):", self.spin_nx)

        self.spin_ny = QSpinBox()
        self.spin_ny.setRange(2, 500)
        self.spin_ny.setValue(model.geometry.mesh_cells_y)
        self.spin_ny.valueChanged.connect(self._update_preview)
        form_cells.addRow("Y Cells (Wall-Normal):", self.spin_ny)

        self.spin_nz = QSpinBox()
        self.spin_nz.setRange(1, 100)
        self.spin_nz.setValue(model.geometry.mesh_cells_z)
        self.spin_nz.valueChanged.connect(self._update_preview)
        form_cells.addRow("Z Cells (Spanwise):", self.spin_nz)

        left_panel.addWidget(box_cells)

        # 2. Grading Ratio Controls (simpleGrading)
        box_grading = QGroupBox("Cell Expansion Grading (End / Start Ratio)")
        form_grading = QFormLayout(box_grading)

        self.spin_gx = QDoubleSpinBox()
        self.spin_gx.setRange(0.01, 100.0)
        self.spin_gx.setSingleStep(0.1)
        self.spin_gx.setValue(model.geometry.grading_x)
        self.spin_gx.valueChanged.connect(self._update_preview)
        form_grading.addRow("X Grading (Rx):", self.spin_gx)

        self.spin_gy = QDoubleSpinBox()
        self.spin_gy.setRange(0.01, 100.0)
        self.spin_gy.setSingleStep(0.1)
        self.spin_gy.setValue(model.geometry.grading_y)
        self.spin_gy.valueChanged.connect(self._update_preview)
        form_grading.addRow("Y Grading (Ry):", self.spin_gy)

        self.spin_gz = QDoubleSpinBox()
        self.spin_gz.setRange(0.01, 100.0)
        self.spin_gz.setSingleStep(0.1)
        self.spin_gz.setValue(model.geometry.grading_z)
        self.spin_gz.valueChanged.connect(self._update_preview)
        form_grading.addRow("Z Grading (Rz):", self.spin_gz)

        left_panel.addWidget(box_grading)

        # Quick preset buttons for common grading
        box_presets = QGroupBox("Grading Presets")
        form_presets = QHBoxLayout(box_presets)

        btn_uniform = QPushButton("Uniform (1:1)")
        btn_uniform.clicked.connect(lambda: self._set_grading(1.0, 1.0, 1.0))
        form_presets.addWidget(btn_uniform)

        btn_wall = QPushButton("Cluster at Wall (Ry=5)")
        btn_wall.clicked.connect(lambda: self._set_grading(1.0, 5.0, 1.0))
        form_presets.addWidget(btn_wall)

        left_panel.addWidget(box_presets)

        left_panel.addStretch()

        # Dialog Buttons
        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.accepted.connect(self._on_accept)
        btn_box.rejected.connect(self.reject)
        left_panel.addWidget(btn_box)

        main_layout.addLayout(left_panel, stretch=1)

        # Right Column: Live 3D Viewport
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#18181C", top="#282830")
        self.plotter.show_axes()
        main_layout.addWidget(self.plotter.interactor, stretch=2)

        self._update_preview()

    def _set_grading(self, gx: float, gy: float, gz: float):
        self.spin_gx.setValue(gx)
        self.spin_gy.setValue(gy)
        self.spin_gz.setValue(gz)
        self._update_preview()

    def _update_preview(self):
        """Recompute structured grid and re-render in 3D."""
        grading = BlockMeshGrading(
            grading_x=self.spin_gx.value(),
            grading_y=self.spin_gy.value(),
            grading_z=self.spin_gz.value()
        )
        grid = BlockMeshStudio.generate_preview_grid(
            length=self.model.geometry.length,
            height=self.model.geometry.height,
            depth=self.model.geometry.depth,
            cells_x=self.spin_nx.value(),
            cells_y=self.spin_ny.value(),
            cells_z=self.spin_nz.value(),
            grading=grading
        )

        self.plotter.clear()
        self.plotter.add_mesh(grid, color="#29B6F6", style="wireframe", line_width=1.5)
        self.plotter.add_mesh(grid.outline(), color="white", line_width=2)
        self.plotter.reset_camera()
        self.plotter.render()

    def _on_accept(self):
        """Save settings back to the active CaseModel."""
        geom = self.model.geometry
        geom.mesh_cells_x = self.spin_nx.value()
        geom.mesh_cells_y = self.spin_ny.value()
        geom.mesh_cells_z = self.spin_nz.value()
        geom.grading_x = self.spin_gx.value()
        geom.grading_y = self.spin_gy.value()
        geom.grading_z = self.spin_gz.value()
        self.grading_applied.emit()
        self.accept()
