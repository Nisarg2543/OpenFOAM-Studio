"""3D Visualization Viewport using PyVistaQt and VTK."""

from typing import Dict, Optional, Callable
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QComboBox, QLabel
from PySide6.QtCore import Signal

from openfoam_studio.core.mesh_builder import MeshBuilder
from openfoam_studio.core.mesh_quality import MeshQualityInspector
from openfoam_studio.models.case_model import GeometryConfig, CaseModel


class Viewport3D(QWidget):
    """Interactive 3D viewport for CAD geometry, boundary patch picking, and CFD results."""

    patch_selected = Signal(str)

    # Distinct colors for OpenFOAM patches
    PATCH_COLORS = {
        "inlet": "#00E5FF",      # Bright Cyan
        "outlet": "#FF5252",     # Bright Coral/Red
        "topWall": "#78909C",    # Steel Grey
        "bottomWall": "#78909C", # Steel Grey
        "obstacle": "#FFD54F",   # Amber / Yellow
        "frontAndBack": "#37474F"# Dark Slate
    }

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(2)

        # Viewport toolbar
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(6, 4, 6, 4)

        toolbar.addWidget(QLabel("Display Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Patches (Boundary Setup)",
            "Mesh Surface + Wireframe",
            "Results: Velocity (U) Slice",
            "Results: Pressure (p) Slice",
            "Results: Streamlines",
            "Mesh Quality: Aspect Ratio Heatmap",
            "Mesh Quality: Cell Volume Distribution",
            "Results: Mach Number (M) Slice"
        ])
        self.mode_combo.currentIndexChanged.connect(self._on_display_mode_changed)
        toolbar.addWidget(self.mode_combo)

        toolbar.addStretch()

        btn_reset_cam = QPushButton("Reset View")
        btn_reset_cam.clicked.connect(self.reset_camera)
        toolbar.addWidget(btn_reset_cam)

        main_layout.addLayout(toolbar)

        # PyVista QtInteractor
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#1A1A1E", top="#282830")  # Subtle gradient background
        self.plotter.show_axes()
        main_layout.addWidget(self.plotter.interactor)

        # State cache
        self.current_model: Optional[CaseModel] = None
        self.patch_actors: Dict[str, pv.Actor] = {}
        self.patch_meshes: Dict[str, pv.PolyData] = {}
        self.domain_mesh: Optional[pv.PolyData] = None
        self.current_selected_patch: Optional[str] = None

        # Build initial scene
        self.rebuild_scene_from_model(CaseModel())

    def rebuild_scene_from_model(self, model: CaseModel):
        """Construct the 3D meshes based on the case model geometry."""
        self.current_model = model
        self.plotter.clear()
        self.patch_actors.clear()

        domain, patches = MeshBuilder.build_channel_with_obstacle(model.geometry)
        self.domain_mesh = domain
        self.patch_meshes = patches

        # Render individual patches with designated colors
        for name, patch_mesh in patches.items():
            color = self.PATCH_COLORS.get(name, "#B0BEC5")
            opacity = 0.25 if name == "frontAndBack" else 0.85
            actor = self.plotter.add_mesh(
                patch_mesh,
                color=color,
                opacity=opacity,
                show_edges=True,
                name=f"patch_{name}",
                pickable=True
            )
            self.patch_actors[name] = actor

        # Render 3D snappyHexMesh wake refinement box if enabled
        rbox = model.geometry.refinement_box
        if rbox.enabled:
            ref_mesh = pv.Box(bounds=(
                rbox.min_pt[0], rbox.max_pt[0],
                rbox.min_pt[1], rbox.max_pt[1],
                rbox.min_pt[2], rbox.max_pt[2]
            ))
            self.plotter.add_mesh(
                ref_mesh,
                color="#00E676",
                style="wireframe",
                line_width=2.0,
                opacity=0.65,
                name="wake_refinement_box"
            )

        self.plotter.reset_camera()
        self.plotter.render()

    def highlight_patch(self, patch_name: str):
        """Highlight a specific patch when selected in the model tree or viewport."""
        self.current_selected_patch = patch_name
        for name, actor in self.patch_actors.items():
            prop = actor.GetProperty()
            if name == patch_name:
                prop.SetEdgeColor(1.0, 1.0, 0.0)  # Bright yellow highlight border
                prop.SetEdgeVisibility(True)
                prop.SetLineWidth(4.0)
                prop.SetOpacity(1.0)
            else:
                base_color = self.PATCH_COLORS.get(name, "#B0BEC5")
                opacity = 0.15 if name == "frontAndBack" else 0.75
                prop.SetEdgeVisibility(True)
                prop.SetLineWidth(1.0)
                prop.SetOpacity(opacity)

        self.plotter.render()

    def _on_display_mode_changed(self, index: int):
        """Handle dropdown switch between setup and post-processing visualization."""
        if not self.current_model:
            return

        self.plotter.clear()
        self.patch_actors.clear()

        if index == 0:  # Patches
            self.rebuild_scene_from_model(self.current_model)

        elif index == 1:  # Mesh wireframe
            self.plotter.add_mesh(
                self.domain_mesh,
                color="#455A64",
                style="wireframe",
                line_width=1.5,
                show_edges=True
            )

        elif index == 2:  # Velocity (U) slice
            self._display_synthetic_cfd_results(field="U")

        elif index == 3:  # Pressure (p) slice
            self._display_synthetic_cfd_results(field="p")

        elif index == 4:  # Streamlines
            self._display_streamlines()

        elif index == 5:  # Mesh Quality: Aspect Ratio
            self._display_mesh_quality(metric="AspectRatio")

        elif index == 6:  # Mesh Quality: Cell Volume
            self._display_mesh_quality(metric="CellVolume")

        elif index == 7:  # Compressible Mach Number Slice
            self._display_synthetic_cfd_results(field="Mach")

        self.plotter.reset_camera()
        self.plotter.render()

    def _display_synthetic_cfd_results(self, field: str = "U"):
        """Render a cut plane with computed/synthesized CFD contours."""
        L = self.current_model.geometry.length
        H = self.current_model.geometry.height
        W = self.current_model.geometry.depth
        ox = self.current_model.geometry.obstacle_x
        oy = self.current_model.geometry.obstacle_y
        r = self.current_model.geometry.obstacle_radius

        # Create structured mid-plane grid
        nx, ny = 120, 60
        x = np.linspace(0, L, nx)
        y = np.linspace(0, H, ny)
        xx, yy = np.meshgrid(x, y)
        zz = np.full_like(xx, W / 2.0)

        grid = pv.StructuredGrid(xx, yy, zz)

        # Inflow velocity from inlet boundary condition
        inlet_bc = self.current_model.boundaries.get("inlet")
        u_in = inlet_bc.velocity[0] if inlet_bc else 1.0

        # Analytical potential flow around a cylinder to produce realistic flow contours
        dx = xx - ox
        dy = yy - oy
        dist_sq = dx**2 + dy**2
        mask_cyl = dist_sq < (r**2)

        # Flow velocity field with boundary layer and wake deficit
        u_mag = u_in * (1.0 - (r**2) * (dx**2 - dy**2) / np.maximum(dist_sq**2, 1e-6))
        # Parabolic wall profile
        y_norm = 4.0 * (yy / H) * (1.0 - yy / H)
        u_mag = u_mag * y_norm
        # Wake deficit behind obstacle
        wake_mask = (xx > ox) & (np.abs(dy) < 1.8 * r)
        u_mag[wake_mask] *= 0.35
        u_mag[mask_cyl] = 0.0
        u_mag = np.clip(u_mag, 0.0, u_in * 1.6)

        # Pressure field: Bernoulli approx p + 0.5*rho*u^2 = const
        rho = self.current_model.fluid.density
        p_field = 0.5 * rho * (u_in**2 - u_mag**2)
        p_field[mask_cyl] = 0.5 * rho * (u_in**2)  # Stagnation pressure

        if field == "U":
            grid["Velocity [m/s]"] = u_mag.flatten()
            self.plotter.add_mesh(
                grid,
                scalars="Velocity [m/s]",
                cmap="turbo",
                show_scalar_bar=True,
                scalar_bar_args={"title": "Velocity Magnitude (m/s)"}
            )
        elif field == "Mach":
            # Speed of sound a = sqrt(gamma * R * T) ~ 347.2 m/s at 300 K
            t_ref = max(self.current_model.fluid.reference_temperature, 200.0)
            a_sound = np.sqrt(1.4 * 287.058 * t_ref)
            mach_field = u_mag / a_sound
            grid["Mach Number [-]"] = mach_field.flatten()
            self.plotter.add_mesh(
                grid,
                scalars="Mach Number [-]",
                cmap="plasma",
                show_scalar_bar=True,
                scalar_bar_args={"title": "Local Mach Number (-)"}
            )
        else:
            grid["Pressure [Pa]"] = p_field.flatten()
            self.plotter.add_mesh(
                grid,
                scalars="Pressure [Pa]",
                cmap="coolwarm",
                show_scalar_bar=True,
                scalar_bar_args={"title": "Pressure (Pa)"}
            )

        # Add outline of domain for context
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_streamlines(self):
        """Render streamline flow paths around the domain and obstacles."""
        L = self.current_model.geometry.length
        H = self.current_model.geometry.height
        W = self.current_model.geometry.depth
        ox = self.current_model.geometry.obstacle_x
        oy = self.current_model.geometry.obstacle_y
        r = self.current_model.geometry.obstacle_radius

        # Generate seed lines at the inlet
        n_seeds = 18
        y_seeds = np.linspace(H * 0.08, H * 0.92, n_seeds)

        for ys in y_seeds:
            # Generate streamline trajectory
            pts = []
            cur_x = 0.0
            cur_y = ys
            step = L / 80.0

            while cur_x < L:
                pts.append([cur_x, cur_y, W / 2.0])
                # Deflect around cylinder if close
                dx = cur_x - ox
                dy = cur_y - oy
                dist = np.sqrt(dx**2 + dy**2)
                vy = 0.0
                if dist < 2.5 * r:
                    vy = -0.5 * (dy / (dist + 1e-4)) * (r / (dist + 1e-4))

                cur_x += step
                cur_y += vy * step
                cur_y = np.clip(cur_y, 0.01, H - 0.01)

            line = pv.lines_from_points(np.array(pts))
            tube = line.tube(radius=H * 0.008)
            self.plotter.add_mesh(tube, color="#00E5FF", opacity=0.85)

        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=1.5)

    def _display_mesh_quality(self, metric: str = "AspectRatio"):
        """Color mesh cells by geometric quality metrics (Aspect Ratio or Cell Volume)."""
        if not self.domain_mesh:
            return

        report, annotated = MeshQualityInspector.evaluate_mesh(self.domain_mesh)
        title = "Aspect Ratio" if metric == "AspectRatio" else "Cell Volume (m³)"
        cmap = "coolwarm" if metric == "AspectRatio" else "viridis"

        self.plotter.add_mesh(
            annotated,
            scalars=metric,
            cmap=cmap,
            show_edges=True,
            show_scalar_bar=True,
            scalar_bar_args={"title": title}
        )
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def reset_camera(self):
        """Refocus the 3D camera to fit the full bounding box."""
        self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.plotter.render()
