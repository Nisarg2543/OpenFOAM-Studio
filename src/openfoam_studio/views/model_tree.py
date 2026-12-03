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
        g = model.geometry
        geom_node = QTreeWidgetItem(root, [f"📐 Geometry ({g.domain_type})"])
        geom_node.setData(0, Qt.UserRole, ("geometry", "domain"))
        geom_dim = QTreeWidgetItem(geom_node, [f"Domain ({g.length:.2f}m × {g.height:.2f}m × {g.depth:.2f}m)"])
        geom_dim.setData(0, Qt.UserRole, ("geometry", "domain"))
        if g.domain_type in ("naca_airfoil", "cavitating_hydrofoil", "dynamic_pitching_foil"):
            feat_label = f"Foil (c={g.airfoil_chord:.2f}m, α={g.airfoil_aoa_deg:.1f}°)"
        elif g.domain_type == "ahmed_body":
            feat_label = f"Ahmed Body (slant={g.ahmed_slant_deg:.1f}°)"
        elif g.domain_type == "backward_facing_step":
            feat_label = f"Step (H={g.step_height:.2f}m)"
        elif g.domain_type in ("venturi_nozzle", "non_newtonian_stenosis"):
            feat_label = f"Throat Ratio (β={g.throat_ratio:.2f})"
        elif g.domain_type == "heatsink_cooling":
            feat_label = f"Cooling Fins ({g.num_fins} fins)"
        elif g.domain_type == "supersonic_wedge":
            feat_label = f"Wedge Ramp (θ={g.wedge_angle_deg:.1f}°)"
        elif g.obstacle_radius > 0:
            feat_label = f"Obstacle (r={g.obstacle_radius:.3f}m)"
        else:
            feat_label = "Internal Duct / Cavity"
        geom_obs = QTreeWidgetItem(geom_node, [feat_label])
        geom_obs.setData(0, Qt.UserRole, ("geometry", "domain"))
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

        # 4b. Multiphysics & Sub-Models (Folder)
        mp_folder = QTreeWidgetItem(root, ["⚡ Multiphysics & Sub-Models"])
        mp_folder.setData(0, Qt.UserRole, ("multiphysics", "overview"))
        mp_catalog = [
            ("multiphase", "VOF Multiphase (interFoam)", model.solver_settings.solver.value == "interFoam"),
            ("porous_media", "Porous Media (Darcy-Forchheimer)", model.porous_media.enabled),
            ("mrf_rotation", "MRF Rotating Impeller", model.mrf_rotation.enabled),
            ("lagrangian_cloud", "Lagrangian Particle Cloud", model.lagrangian_cloud.enabled),
            ("cavitation", "Schnerr-Sauer Cavitation", model.cavitation.enabled),
            ("acoustics", "Curle Aeroacoustics", model.acoustics.enabled),
            ("dynamic_mesh", "Dynamic Oscillating Mesh", model.dynamic_mesh.enabled),
            ("combustion", "Premixed Flameholder Combustion", model.combustion.enabled),
            ("mhd", "MHD Hartmann Liquid Metal", model.mhd.enabled),
            ("radiation", "P1 Thermal Radiation", model.radiation.enabled),
            ("non_newtonian", "Bird-Carreau Non-Newtonian", model.non_newtonian.enabled),
            ("actuator_disk", "Wind Turbine Actuator Disk", model.actuator_disk.enabled),
            ("cht_multiregion", "Multi-Region CHT Solid", model.cht_multiregion.enabled),
            ("fsi", "FSI Elastic Cantilever Flap", model.fsi.enabled),
            ("species_transport", "Passive Scalar Plume (0/s)", model.species_transport.enabled),
            ("overset_mesh", "Overset Chimera Mesh", model.overset_mesh.enabled),
        ]
        for mp_key, mp_label, is_active in mp_catalog:
            status_tag = "[ON] " if is_active else ""
            mp_item = QTreeWidgetItem(mp_folder, [f"{status_tag}{mp_label}"])
            mp_item.setData(0, Qt.UserRole, ("multiphysics", mp_key))
            if is_active:
                mp_item.setForeground(0, QBrush(QColor("#00E676")))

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
        for res_label, res_key in [
            ("Velocity Contours (U)", "velocity"),
            ("Pressure Contours (p)", "pressure"),
            ("3D Streamlines", "streamlines"),
            ("Vortex Cores (Q-Criterion)", "q_criterion"),
            ("Surface Oil-Flow & Skin Friction", "oil_flow"),
            ("Adjoint Shape Sensitivity (dJ/dn)", "adjoint"),
            ("POD Coherent Mode 1", "pod_mode"),
        ]:
            r_item = QTreeWidgetItem(results_node, [res_label])
            r_item.setData(0, Qt.UserRole, ("results", res_key))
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
