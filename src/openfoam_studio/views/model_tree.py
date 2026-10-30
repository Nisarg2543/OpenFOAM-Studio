"""COMSOL-style Model Tree Widget for OpenFOAM Case Management."""

from typing import Optional
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QTreeWidget, QTreeWidgetItem, QLabel, QHeaderView
)
from PySide6.QtCore import Signal, Qt
from PySide6.QtGui import QIcon, QColor, QBrush

from openfoam_studio.models.case_model import CaseModel


class ModelTreeWidget(QWidget):
    """Hierarchical COMSOL-style tree view of the CFD simulation case."""

    # Emitted when an entity is selected: (category, key)
    node_selected = Signal(str, str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)

        header = QLabel("Model Builder")
        header.setStyleSheet("font-weight: bold; color: #EEE; padding: 4px; font-size: 12px;")
        layout.addWidget(header)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setStyleSheet("""
            QTreeWidget {
                background-color: #1E1E24;
                color: #D4D4D4;
                border: 1px solid #33333C;
                font-size: 12px;
            }
            QTreeWidget::item:selected {
                background-color: #094771;
                color: #FFF;
            }
            QTreeWidget::item:hover {
                background-color: #2A2D34;
            }
        """)
        self.tree.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self.tree)

        self.boundary_items = {}

    def populate_from_model(self, model: CaseModel):
        """Construct the hierarchical tree based on the active CaseModel."""
        self.tree.clear()
        self.boundary_items.clear()

        # Root: Case Name
        root = QTreeWidgetItem(self.tree, ["📁 " + model.case_name])
        root.setData(0, Qt.UserRole, ("case", "root"))
        root.setExpanded(True)

        # 1. Geometry
        geom_node = QTreeWidgetItem(root, ["📐 Geometry & Domain"])
        geom_node.setData(0, Qt.UserRole, ("geometry", "domain"))
        geom_dim = QTreeWidgetItem(geom_node, [f"Channel ({model.geometry.length}m × {model.geometry.height}m)"])
        geom_dim.setData(0, Qt.UserRole, ("geometry", "domain"))
        geom_obs = QTreeWidgetItem(geom_node, [f"Obstacle (r = {model.geometry.obstacle_radius}m)"])
        geom_obs.setData(0, Qt.UserRole, ("geometry", "obstacle"))
        geom_node.setExpanded(True)

        # 2. Mesh
        mesh_node = QTreeWidgetItem(root, ["🕸️ Mesh Configuration"])
        mesh_node.setData(0, Qt.UserRole, ("mesh", "config"))
        mesh_res = QTreeWidgetItem(mesh_node, [f"Hex Cells: {model.geometry.mesh_cells_x}×{model.geometry.mesh_cells_y}×{model.geometry.mesh_cells_z}"])
        mesh_res.setData(0, Qt.UserRole, ("mesh", "config"))

        # 3. Fluid Properties
        fluid_node = QTreeWidgetItem(root, [f"💧 Fluid ({model.fluid.name})"])
        fluid_node.setData(0, Qt.UserRole, ("fluid", "properties"))

        # 4. Turbulence Model
        turb_node = QTreeWidgetItem(root, [f"🌪️ Turbulence ({model.turbulence_model.value})"])
        turb_node.setData(0, Qt.UserRole, ("turbulence", "model"))

        # 5. Boundary Conditions (Folder)
        bcs_folder = QTreeWidgetItem(root, ["🏷️ Boundary Conditions"])
        bcs_folder.setData(0, Qt.UserRole, ("boundaries", "folder"))
        bcs_folder.setExpanded(True)

        badge_colors = {
            "inlet": "#00E5FF",
            "outlet": "#FF5252",
            "topWall": "#90A4AE",
            "bottomWall": "#90A4AE",
            "obstacle": "#FFD54F",
            "frontAndBack": "#78909C"
        }

        for patch_name, bc in model.boundaries.items():
            color_dot = "●"
            item = QTreeWidgetItem(bcs_folder, [f"{color_dot} {patch_name} ({bc.btype.value})"])
            item.setData(0, Qt.UserRole, ("boundary", patch_name))
            
            # Subtle colored marker text
            hex_color = badge_colors.get(patch_name, "#D4D4D4")
            item.setForeground(0, QBrush(QColor(hex_color)))
            
            self.boundary_items[patch_name] = item

        # 6. Solver Settings
        solver_node = QTreeWidgetItem(root, [f"⚙️ Study ({model.solver_settings.solver.value})"])
        solver_node.setData(0, Qt.UserRole, ("solver", "settings"))

        # 7. Post-Processing & Results
        results_node = QTreeWidgetItem(root, ["📊 Results"])
        results_node.setData(0, Qt.UserRole, ("results", "overview"))
        res_u = QTreeWidgetItem(results_node, ["Velocity Contours (U)"])
        res_u.setData(0, Qt.UserRole, ("results", "velocity"))
        res_p = QTreeWidgetItem(results_node, ["Pressure Contours (p)"])
        res_p.setData(0, Qt.UserRole, ("results", "pressure"))
        res_stream = QTreeWidgetItem(results_node, ["Streamlines"])
        res_stream.setData(0, Qt.UserRole, ("results", "streamlines"))
        results_node.setExpanded(True)

    def select_boundary_item(self, patch_name: str):
        """Programmatically highlight a boundary patch in the tree."""
        if patch_name in self.boundary_items:
            item = self.boundary_items[patch_name]
            self.tree.setCurrentItem(item)
            self._on_item_clicked(item, 0)

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int):
        data = item.data(0, Qt.UserRole)
        if data:
            category, key = data
            self.node_selected.emit(category, key)
