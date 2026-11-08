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
        "leftWall": "#FF7043",   # Warm Orange (Hot Wall / Left Cavity Wall)
        "rightWall": "#42A5F5",  # Cool Blue (Cold Wall / Right Cavity Wall)
        "stepWall": "#AB47BC",   # Purple (Backward Step Face)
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
            "Results: Mach Number (M) Slice",
            "Results: Temperature (T) Slice",
            "Results: VOF Phase Fraction (alpha.water)"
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

        elif index == 8:  # Temperature (T) Slice
            self._display_synthetic_cfd_results(field="T")

        elif index == 9:  # VOF Phase Fraction (alpha.water)
            self._display_synthetic_cfd_results(field="alpha")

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

        # Domain-specific physics field synthesis
        dom_type = self.current_model.geometry.domain_type
        rho = self.current_model.fluid.density
        inlet_bc = self.current_model.boundaries.get("inlet") or self.current_model.boundaries.get("topWall")
        u_in = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.0, 0.1)

        # Default temperature & VOF fields
        t_field = np.full_like(xx, self.current_model.fluid.reference_temperature)
        alpha_field = np.zeros_like(xx)

        if dom_type == "square_cavity":
            # Benchmark 1: 2D Lid-Driven Cavity primary vortex + top moving lid shear layer
            xn = xx / max(L, 1e-4)
            yn = yy / max(H, 1e-4)
            u_x = u_in * (yn**4 * np.sin(np.pi * xn) - 0.35 * np.sin(np.pi * xn) * np.sin(2.0 * np.pi * yn) * (1.0 - yn))
            u_y = -u_in * 0.45 * np.cos(np.pi * xn) * np.sin(np.pi * yn)
            u_mag = np.sqrt(u_x**2 + u_y**2)
            p_field = 0.5 * rho * (u_in**2) * (xn - 0.5) * yn
        elif dom_type == "poiseuille_channel":
            # Benchmark 2 (Laminar Poiseuille) or Benchmark 7 (Supersonic Wedge)
            if self.current_model.solver_settings.solver.value == "rhoSimpleFoam":
                # Benchmark 7: Supersonic Mach 2.0 oblique shock wave (beta = 39.3 deg from x = 0.3 m)
                shock_line_y = np.maximum(0.0, (xx - 0.3) * np.tan(np.radians(39.31)))
                post_shock = yy < shock_line_y
                u_mag = np.where(post_shock, u_in * (1.64 / 2.0), u_in)
                p_field = np.where(post_shock, 101325.0 * 1.707, 101325.0)
                t_field = np.where(post_shock, 288.15 * 1.249, 288.15)
            else:
                yn = yy / max(H, 1e-4)
                u_mag = 6.0 * u_in * yn * (1.0 - yn)
                nu = self.current_model.fluid.kinematic_viscosity
                dp_dx = (12.0 * rho * nu * u_in) / (max(H, 1e-4) ** 2)
                p_field = dp_dx * (L - xx)
        elif dom_type == "backward_facing_step":
            # Benchmark 4: Turbulent Backward-Facing Step with corner recirculation (x_R = x_step + 6.1*h_step)
            sx = self.current_model.geometry.step_x
            sh = self.current_model.geometry.step_height
            step_solid = (xx < sx) & (yy < sh)
            reattach_x = sx + 6.1 * sh
            recirc_zone = (xx >= sx) & (xx <= reattach_x) & (yy < sh * (1.0 - (xx - sx) / max(reattach_x - sx, 1e-4)))
            y_eff = np.where(xx < sx, (yy - sh) / max(H - sh, 1e-4), yy / max(H, 1e-4))
            y_eff = np.clip(y_eff, 0.0, 1.0)
            u_mag = u_in * 4.0 * y_eff * (1.0 - y_eff)
            u_mag[recirc_zone] *= 0.22
            u_mag[step_solid] = 0.0
            p_field = 0.5 * rho * (u_in**2) * 0.25 * np.tanh((xx - sx) / max(2.0 * sh, 1e-4))
            p_field[step_solid] = 0.0
        elif dom_type == "buoyant_cavity":
            # Benchmark 5: Differentially Heated Cavity (Hot leftWall 305 K, Cold rightWall 295 K)
            xn = xx / max(L, 1e-4)
            yn = yy / max(H, 1e-4)
            t_field = 305.0 - 10.0 * xn + 1.8 * np.sin(np.pi * xn) * np.cos(np.pi * yn)
            u_mag = 0.15 * np.sin(np.pi * xn) * np.sin(np.pi * yn) * (1.0 + 0.5 * np.cos(2.0 * np.pi * xn))
            p_field = -rho * 9.81 * yy
        elif dom_type == "dam_break_cavity":
            # Benchmark 6: Multiphase VOF Dam Break water column surge
            xn = xx / max(L, 1e-4)
            yn = yy / max(H, 1e-4)
            water_interface = 0.55 * np.exp(-2.2 * xn)
            alpha_field = np.clip((water_interface - yn) * 12.0 + 0.5, 0.0, 1.0)
            u_mag = alpha_field * 1.4 * np.sin(np.pi * xn) * (1.0 - yn)
            p_field = alpha_field * 1000.0 * 9.81 * np.maximum(0.0, water_interface * H - yy)
        else:
            # Benchmark 3: Flow around a circular cylinder
            dx = xx - ox
            dy = yy - oy
            dist_sq = dx**2 + dy**2
            mask_cyl = dist_sq < (r**2)
            u_mag = u_in * (1.0 - (r**2) * (dx**2 - dy**2) / np.maximum(dist_sq**2, 1e-6))
            y_norm = 4.0 * (yy / H) * (1.0 - yy / H)
            u_mag = u_mag * y_norm
            wake_mask = (xx > ox) & (np.abs(dy) < 1.8 * r)
            u_mag[wake_mask] *= 0.35
            u_mag[mask_cyl] = 0.0
            u_mag = np.clip(u_mag, 0.0, u_in * 1.6)
            p_field = 0.5 * rho * (u_in**2 - u_mag**2)
            p_field[mask_cyl] = 0.5 * rho * (u_in**2)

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
            t_ref = np.maximum(t_field, 200.0)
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
        elif field == "T":
            grid["Temperature [K]"] = t_field.flatten()
            self.plotter.add_mesh(
                grid,
                scalars="Temperature [K]",
                cmap="inferno",
                show_scalar_bar=True,
                scalar_bar_args={"title": "Temperature (K)"}
            )
        elif field == "alpha":
            grid["alpha.water [-]"] = alpha_field.flatten()
            self.plotter.add_mesh(
                grid,
                scalars="alpha.water [-]",
                cmap="Blues",
                clim=[0.0, 1.0],
                show_scalar_bar=True,
                scalar_bar_args={"title": "Water Volume Fraction alpha.water (-)"}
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
