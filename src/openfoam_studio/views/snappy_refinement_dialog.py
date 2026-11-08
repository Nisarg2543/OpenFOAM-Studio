"""Interactive 3D Wake Refinement Box Assistant for snappyHexMesh."""

from typing import Optional
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QSpinBox,
    QDoubleSpinBox, QCheckBox, QLabel, QGroupBox, QDialogButtonBox
)
from PySide6.QtCore import Signal

from openfoam_studio.models.case_model import CaseModel
from openfoam_studio.core.mesh_builder import MeshBuilder


class SnappyRefinementDialog(QDialog):
    """Visual editor for 3D wake refinement boxes in snappyHexMesh."""

    refinement_applied = Signal()

    def __init__(self, model: CaseModel, parent: Optional[QDialog] = None):
        super().__init__(parent)
        self.setWindowTitle("snappyHexMesh — 3D Wake Refinement Box Assistant")
        self.resize(960, 620)
        self.model = model

        main_layout = QHBoxLayout(self)

        # Left Panel: Controls
        left_panel = QVBoxLayout()
        left_panel.setContentsMargins(6, 6, 6, 6)

        header = QLabel("Wake & Feature Refinement Region")
        header.setStyleSheet("font-weight: bold; font-size: 13px; color: #FFF; padding-bottom: 4px;")
        left_panel.addWidget(header)

        rbox = model.geometry.refinement_box

        self.chk_enabled = QCheckBox("Enable 3D Wake Refinement Box")
        self.chk_enabled.setChecked(rbox.enabled)
        self.chk_enabled.stateChanged.connect(self._update_preview)
        left_panel.addWidget(self.chk_enabled)

        # Min Bounding Corner
        box_min = QGroupBox("Minimum Corner (Xmin, Ymin, Zmin)")
        form_min = QFormLayout(box_min)

        self.spin_xmin = QDoubleSpinBox()
        self.spin_xmin.setRange(-50.0, 50.0)
        self.spin_xmin.setSingleStep(0.05)
        self.spin_xmin.setValue(rbox.min_pt[0])
        self.spin_xmin.setSuffix(" m")
        self.spin_xmin.valueChanged.connect(self._update_preview)
        form_min.addRow("X min:", self.spin_xmin)

        self.spin_ymin = QDoubleSpinBox()
        self.spin_ymin.setRange(-50.0, 50.0)
        self.spin_ymin.setSingleStep(0.05)
        self.spin_ymin.setValue(rbox.min_pt[1])
        self.spin_ymin.setSuffix(" m")
        self.spin_ymin.valueChanged.connect(self._update_preview)
        form_min.addRow("Y min:", self.spin_ymin)

        self.spin_zmin = QDoubleSpinBox()
        self.spin_zmin.setRange(-50.0, 50.0)
        self.spin_zmin.setSingleStep(0.05)
        self.spin_zmin.setValue(rbox.min_pt[2])
        self.spin_zmin.setSuffix(" m")
        self.spin_zmin.valueChanged.connect(self._update_preview)
        form_min.addRow("Z min:", self.spin_zmin)

        left_panel.addWidget(box_min)

        # Max Bounding Corner
        box_max = QGroupBox("Maximum Corner (Xmax, Ymax, Zmax)")
        form_max = QFormLayout(box_max)

        self.spin_xmax = QDoubleSpinBox()
        self.spin_xmax.setRange(-50.0, 50.0)
        self.spin_xmax.setSingleStep(0.05)
        self.spin_xmax.setValue(rbox.max_pt[0])
        self.spin_xmax.setSuffix(" m")
        self.spin_xmax.valueChanged.connect(self._update_preview)
        form_max.addRow("X max:", self.spin_xmax)

        self.spin_ymax = QDoubleSpinBox()
        self.spin_ymax.setRange(-50.0, 50.0)
        self.spin_ymax.setSingleStep(0.05)
        self.spin_ymax.setValue(rbox.max_pt[1])
        self.spin_ymax.setSuffix(" m")
        self.spin_ymax.valueChanged.connect(self._update_preview)
        form_max.addRow("Y max:", self.spin_ymax)

        self.spin_zmax = QDoubleSpinBox()
        self.spin_zmax.setRange(-50.0, 50.0)
        self.spin_zmax.setSingleStep(0.05)
        self.spin_zmax.setValue(rbox.max_pt[2])
        self.spin_zmax.setSuffix(" m")
        self.spin_zmax.valueChanged.connect(self._update_preview)
        form_max.addRow("Z max:", self.spin_zmax)

        left_panel.addWidget(box_max)

        # Refinement Level
        box_lvl = QGroupBox("Octree Subdivision Level")
        form_lvl = QFormLayout(box_lvl)

        self.spin_level = QSpinBox()
        self.spin_level.setRange(1, 5)
        self.spin_level.setValue(rbox.refinement_level)
        self.spin_level.setSuffix(" (2^L cell split)")
        form_lvl.addRow("Refinement Level:", self.spin_level)

        left_panel.addWidget(box_lvl)
        left_panel.addStretch()

        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.accepted.connect(self._on_accept)
        btn_box.rejected.connect(self.reject)
        left_panel.addWidget(btn_box)

        main_layout.addLayout(left_panel, stretch=1)

        # Right Column: 3D Preview
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#18181C", top="#282830")
        self.plotter.show_axes()
        main_layout.addWidget(self.plotter.interactor, stretch=2)

        self._update_preview()

    def _update_preview(self):
        """Render the domain geometry alongside the translucent 3D wake refinement box."""
        self.plotter.clear()
        domain, patches = MeshBuilder.build_channel_with_obstacle(self.model.geometry)

        # Render domain outline and obstacle
        self.plotter.add_mesh(domain.outline(), color="white", line_width=2)
        if "obstacle" in patches:
            self.plotter.add_mesh(patches["obstacle"], color="#FFD54F", opacity=0.9)

        if self.chk_enabled.isChecked():
            xmin = min(self.spin_xmin.value(), self.spin_xmax.value() - 0.01)
            xmax = max(self.spin_xmax.value(), xmin + 0.01)
            ymin = min(self.spin_ymin.value(), self.spin_ymax.value() - 0.01)
            ymax = max(self.spin_ymax.value(), ymin + 0.01)
            zmin = min(self.spin_zmin.value(), self.spin_zmax.value() - 0.01)
            zmax = max(self.spin_zmax.value(), zmin + 0.01)

            ref_box_mesh = pv.Box(bounds=(xmin, xmax, ymin, ymax, zmin, zmax))
            self.plotter.add_mesh(
                ref_box_mesh,
                color="#00E676",
                opacity=0.30,
                show_edges=True,
                edge_color="#00E676",
                line_width=2.5
            )

        self.plotter.reset_camera()
        self.plotter.render()

    def _on_accept(self):
        rbox = self.model.geometry.refinement_box
        rbox.enabled = self.chk_enabled.isChecked()
        rbox.min_pt = (self.spin_xmin.value(), self.spin_ymin.value(), self.spin_zmin.value())
        rbox.max_pt = (self.spin_xmax.value(), self.spin_ymax.value(), self.spin_zmax.value())
        rbox.refinement_level = self.spin_level.value()
        self.refinement_applied.emit()
        self.accept()
