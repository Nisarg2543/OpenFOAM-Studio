"""Built-In ParaView-Class 3D Visualization & Post-Processing Studio using PyVistaQt and VTK."""

from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QComboBox,
    QLabel, QSlider, QCheckBox, QFileDialog, QLineEdit
)
from PySide6.QtCore import Qt, Signal, QTimer

from openfoam_studio.core.mesh_builder import MeshBuilder
from openfoam_studio.core.mesh_quality import MeshQualityInspector
from openfoam_studio.core.post_processor import PostProcessingEngine
from openfoam_studio.core.field_calculator import FieldExpressionCalculator
from openfoam_studio.core.adjoint_optimizer import AdjointSensitivityEngine
from openfoam_studio.core.rom_pod_dmd import ReducedOrderModelEngine
from openfoam_studio.core.foam_field_reader import OpenFOAMFieldReader
from openfoam_studio.core.amr_estimator import AdaptiveMeshRefinementEngine
from openfoam_studio.models.case_model import CaseModel


class Viewport3D(QWidget):
    """All-in-one 3D CAD, mesh, and ParaView-class CFD post-processing viewport."""

    patch_selected = Signal(str)

    # Distinct colors for OpenFOAM patches
    PATCH_COLORS = {
        "inlet": "#00E5FF",       # Bright Cyan
        "inletBranch": "#00E676", # Bright Green (Secondary Mixer Branch)
        "outlet": "#FF5252",      # Bright Coral/Red
        "leftWall": "#FF7043",    # Warm Orange (Hot Wall / Left Cavity Wall)
        "rightWall": "#42A5F5",   # Cool Blue (Cold Wall / Right Cavity Wall)
        "stepWall": "#AB47BC",    # Purple (Backward Step Face)
        "topWall": "#78909C",     # Steel Grey
        "bottomWall": "#78909C",  # Steel Grey
        "obstacle": "#FFD54F",    # Amber / Gold (Cylinder, Airfoil, Ahmed Body, Fins)
        "frontAndBack": "#37474F" # Dark Slate
    }

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(2)

        # Row 1: Primary ParaView Filter & Field Toolbar
        toolbar_top = QHBoxLayout()
        toolbar_top.setContentsMargins(6, 4, 6, 2)
        toolbar_top.setSpacing(6)

        toolbar_top.addWidget(QLabel("Filter / Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Patches (Boundary Setup)",
            "Mesh Surface + Wireframe",
            "Slice: Velocity (U)",
            "Slice: Pressure (p)",
            "3D Streamlines (Velocity Colored)",
            "Mesh Quality: Aspect Ratio Heatmap",
            "Mesh Quality: Cell Volume Distribution",
            "Slice: Mach Number (M)",
            "Slice: Temperature (T)",
            "Slice: VOF Phase Fraction (alpha.water)",
            "ParaView Clip Volume (3D Cut)",
            "ParaView 3D Iso-Surface Contours",
            "ParaView 3D Velocity Vector Glyphs",
            "Slice: Vorticity / Shear Magnitude",
            "ParaView+ 3D Vortex Cores (Q-Criterion)",
            "ParaView+ Total Pressure (p0) Slice",
            "ParaView+ Pressure Coefficient (Cp) Slice",
            "ParaView+ 3D Threshold Volume (High-Speed Core)",
            "ParaView+ 3D Warp By Scalar (Elevation Surface)",
            "ParaView+ 3D Helicity & Swirl Ribbons (U . curl U)",
            "ParaView+ 3D Wall Shear Stress (tau_w) Surface",
            "ParaView+ Eddy Viscosity Ratio (nut / nu) Slice",
            "ParaView+ Composite Multi-Filter (Slice + Streamlines + Q-Cores)",
            "ParaView+ Surface Oil-Flow & Skin-Friction Streaklines",
            "ParaView+ Custom Field Expression Slice",
            "ParaView+ 3D Adjoint Shape Sensitivity Map (dJ/dn)",
            "ParaView+ 3D Coherent POD Mode 1 Iso-Structures",
            "ParaView+ 3D Adaptive Mesh Refinement (AMR) Sensor",
        ])
        self.mode_combo.currentIndexChanged.connect(self._on_display_mode_changed)
        toolbar_top.addWidget(self.mode_combo)

        toolbar_top.addWidget(QLabel("Plane:"))
        self.axis_combo = QComboBox()
        self.axis_combo.addItems(["Z-Plane", "X-Plane", "Y-Plane"])
        self.axis_combo.currentIndexChanged.connect(self._refresh_active_filter)
        toolbar_top.addWidget(self.axis_combo)

        self.slider_label = QLabel("Pos (50%):")
        toolbar_top.addWidget(self.slider_label)
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setRange(5, 95)
        self.slice_slider.setValue(50)
        self.slice_slider.setFixedWidth(110)
        self.slice_slider.setToolTip("Scrub slice plane position, 3D clip plane, or iso-surface value")
        self.slice_slider.valueChanged.connect(self._on_slider_changed)
        toolbar_top.addWidget(self.slice_slider)

        toolbar_top.addWidget(QLabel("Colormap:"))
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(["Auto", "turbo", "viridis", "plasma", "coolwarm", "inferno", "Blues"])
        self.cmap_combo.currentIndexChanged.connect(self._refresh_active_filter)
        toolbar_top.addWidget(self.cmap_combo)

        self.chk_edges = QCheckBox("Edges")
        self.chk_edges.setChecked(False)
        self.chk_edges.toggled.connect(self._refresh_active_filter)
        toolbar_top.addWidget(self.chk_edges)

        self.source_badge = QLabel("Preview Fields")
        self.source_badge.setStyleSheet("color: #90A4AE; font-size: 11px; padding: 0 6px;")
        self.source_badge.setToolTip("Indicates whether 3D filters are showing Analytical Preview or Solved OpenFOAM Time Directories")
        toolbar_top.addWidget(self.source_badge)

        toolbar_top.addStretch()

        # Camera Preset Buttons & ParaView Export Controls
        for cam_label, cam_fn in [
            ("Iso", self.view_isometric),
            ("XY", self.view_xy),
            ("XZ", self.view_xz),
            ("YZ", self.view_yz),
            ("Reset", self.reset_camera),
        ]:
            btn = QPushButton(cam_label)
            btn.setFixedWidth(44 if cam_label != "Reset" else 52)
            btn.clicked.connect(cam_fn)
            toolbar_top.addWidget(btn)

        self.btn_screenshot = QPushButton("PNG")
        self.btn_screenshot.setFixedWidth(44)
        self.btn_screenshot.setToolTip("Save high-resolution viewport screenshot (.png)")
        self.btn_screenshot.clicked.connect(self.export_screenshot_dialog)
        toolbar_top.addWidget(self.btn_screenshot)

        self.btn_export_vtk = QPushButton("VTK")
        self.btn_export_vtk.setFixedWidth(44)
        self.btn_export_vtk.setToolTip("Export 3D volumetric solution grid to VTK (.vtk)")
        self.btn_export_vtk.clicked.connect(self.export_vtk_dialog)
        toolbar_top.addWidget(self.btn_export_vtk)

        main_layout.addLayout(toolbar_top)

        # ParaView+ Transient Time-Series Animation Bar
        anim_bar = QHBoxLayout()
        anim_bar.setContentsMargins(4, 0, 4, 2)
        anim_bar.setSpacing(6)
        anim_bar.addWidget(QLabel("Time Series:"))

        self.btn_time_reset = QPushButton("⏮")
        self.btn_time_reset.setFixedWidth(30)
        self.btn_time_reset.setToolTip("Reset transient playback to t* = 0.00")
        self.btn_time_reset.clicked.connect(lambda: self.time_slider.setValue(0))
        anim_bar.addWidget(self.btn_time_reset)

        self.btn_time_play = QPushButton("▶ Play")
        self.btn_time_play.setFixedWidth(68)
        self.btn_time_play.setToolTip("Play / Pause ParaView+ transient flow animation")
        self.btn_time_play.clicked.connect(self.toggle_time_animation)
        anim_bar.addWidget(self.btn_time_play)

        self.btn_time_step = QPushButton("⏭")
        self.btn_time_step.setFixedWidth(30)
        self.btn_time_step.setToolTip("Advance transient step (+5%)")
        self.btn_time_step.clicked.connect(self._step_time_animation)
        anim_bar.addWidget(self.btn_time_step)

        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 100)
        self.time_slider.setValue(0)
        self.time_slider.setToolTip("Scrub dimensionless transient simulation time t* (0.00 - 1.00)")
        self.time_slider.valueChanged.connect(self._on_time_slider_changed)
        anim_bar.addWidget(self.time_slider)

        self.time_label = QLabel("t* = 0.00")
        self.time_label.setFixedWidth(64)
        anim_bar.addWidget(self.time_label)

        anim_bar.addWidget(QLabel("  Pick Patch:"))
        self.pick_patch_combo = QComboBox()
        self.pick_patch_combo.setMinimumWidth(135)
        self.pick_patch_combo.setToolTip("Select and highlight any 3D boundary patch to edit its boundary conditions")
        self.pick_patch_combo.currentIndexChanged.connect(self._on_pick_patch_combo_changed)
        anim_bar.addWidget(self.pick_patch_combo)

        anim_bar.addWidget(QLabel("  Overlays:"))
        self.chk_overlay_streamlines = QCheckBox("+Streamlines")
        self.chk_overlay_streamlines.setToolTip("Overlay 3D velocity streamlines on top of active filter")
        self.chk_overlay_streamlines.toggled.connect(self._refresh_active_filter)
        anim_bar.addWidget(self.chk_overlay_streamlines)

        self.chk_overlay_vectors = QCheckBox("+Vectors")
        self.chk_overlay_vectors.setToolTip("Overlay 3D velocity vector arrows on top of active filter")
        self.chk_overlay_vectors.toggled.connect(self._refresh_active_filter)
        anim_bar.addWidget(self.chk_overlay_vectors)

        self.chk_overlay_vortices = QCheckBox("+Q-Cores")
        self.chk_overlay_vortices.setToolTip("Overlay 3D Q-Criterion vortex core iso-surfaces on top of active filter")
        self.chk_overlay_vortices.toggled.connect(self._refresh_active_filter)
        anim_bar.addWidget(self.chk_overlay_vortices)

        anim_bar.addWidget(QLabel("  Expr:"))
        self.expr_edit = QLineEdit("0.5 * rho * U**2 + p")
        self.expr_edit.setMinimumWidth(155)
        self.expr_edit.setToolTip("Custom ParaView+ field formula over U, p, p0, Cp, T, Vorticity, Q, tau_w, rho, nu, x, y, z")
        self.expr_edit.returnPressed.connect(self._on_eval_custom_expr_clicked)
        anim_bar.addWidget(self.expr_edit)

        self.btn_eval_expr = QPushButton("Eval")
        self.btn_eval_expr.setFixedWidth(44)
        self.btn_eval_expr.clicked.connect(self._on_eval_custom_expr_clicked)
        anim_bar.addWidget(self.btn_eval_expr)

        main_layout.addLayout(anim_bar)

        self.time_phase: float = 0.0
        self.anim_timer = QTimer(self)
        self.anim_timer.setInterval(120)
        self.anim_timer.timeout.connect(self._step_time_animation)

        # PyVista QtInteractor
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#1A1A1E", top="#282830")
        self.plotter.show_axes()
        main_layout.addWidget(self.plotter.interactor)

        # State cache
        self.current_model: Optional[CaseModel] = None
        self.solved_case_dir: Optional[Path] = None
        self.active_field_source: str = "Analytical Preview"
        self.patch_actors: Dict[str, pv.Actor] = {}
        self.patch_meshes: Dict[str, pv.PolyData] = {}
        self.domain_mesh: Optional[pv.PolyData] = None
        self.volume_grid: Optional[pv.StructuredGrid] = None
        self.current_selected_patch: Optional[str] = None

        # Build initial scene
        self.rebuild_scene_from_model(CaseModel())

    def _resolve_colormap(self, default_cmap: str) -> str:
        """Return user-selected colormap or field-specific default."""
        choice = self.cmap_combo.currentText()
        return default_cmap if choice == "Auto" else choice

    def _on_slider_changed(self, value: int):
        """Update slice/clip/iso-surface position when slider is scrubbed."""
        self.slider_label.setText(f"Pos ({value}%):")
        if self.mode_combo.currentIndex() >= 2:
            self._refresh_active_filter()

    def toggle_time_animation(self):
        """Start or pause ParaView+ transient flow playback."""
        if self.anim_timer.isActive():
            self.anim_timer.stop()
            self.btn_time_play.setText("▶ Play")
        else:
            if self.mode_combo.currentIndex() < 2:
                self.mode_combo.setCurrentIndex(2)
            self.anim_timer.start()
            self.btn_time_play.setText("⏸ Pause")

    def _step_time_animation(self):
        """Advance transient time slider by 5% and wrap around."""
        nxt = (self.time_slider.value() + 5) % 105
        self.time_slider.setValue(nxt)

    def _on_time_slider_changed(self, value: int):
        """Update transient phase and re-evaluate 3D volumetric fields."""
        self.time_phase = value / 100.0
        self.time_label.setText(f"t* = {self.time_phase:.2f}")
        self.volume_grid = None
        if self.mode_combo.currentIndex() >= 2:
            self._refresh_active_filter()

    def _refresh_active_filter(self):
        """Re-render current display mode without resetting user camera orientation."""
        idx = self.mode_combo.currentIndex()
        if idx >= 2:
            self._on_display_mode_changed(idx, preserve_camera=True)

    def set_solved_case_directory(self, case_dir: Optional[Path]):
        """Bind a solved OpenFOAM case directory so 3D filters render real time-step fields."""
        self.solved_case_dir = Path(case_dir) if case_dir else None
        self.volume_grid = None
        if self.solved_case_dir and OpenFOAMFieldReader.list_nonzero_solved_times(self.solved_case_dir):
            self.time_slider.blockSignals(True)
            self.time_slider.setValue(100)
            self.time_slider.blockSignals(False)
            self.time_phase = 1.0
            self.time_label.setText("t* = 1.00")
            self._build_3d_solution_volume()
        else:
            self.active_field_source = "Analytical Preview"
            self.source_badge.setStyleSheet("color: #90A4AE; font-size: 11px; padding: 0 6px;")
            self.source_badge.setText("Preview Fields")
        if self.mode_combo.currentIndex() >= 2:
            self._refresh_active_filter()

    def rebuild_scene_from_model(self, model: CaseModel):
        """Construct the 3D meshes and volumetric solution cache for the case model."""
        self.current_model = model
        self.solved_case_dir = None
        self.active_field_source = "Analytical Preview"
        if hasattr(self, "source_badge"):
            self.source_badge.setStyleSheet("color: #90A4AE; font-size: 11px; padding: 0 6px;")
            self.source_badge.setText("Preview Fields")
        self.volume_grid = None
        self.plotter.clear()
        self.patch_actors.clear()

        domain, patches = MeshBuilder.build_channel_with_obstacle(model.geometry)
        self.domain_mesh = domain
        self.patch_meshes = patches

        if hasattr(self, "pick_patch_combo"):
            self.pick_patch_combo.blockSignals(True)
            self.pick_patch_combo.clear()
            self.pick_patch_combo.addItem("(All Patches)", "")
            for p_name in patches.keys():
                self.pick_patch_combo.addItem(p_name, p_name)
            self.pick_patch_combo.blockSignals(False)

        # If currently viewing a post-processing mode, refresh that mode on the new geometry
        if self.mode_combo.currentIndex() > 0:
            self._on_display_mode_changed(self.mode_combo.currentIndex())
            return

        # Render individual patches with designated colors
        for name, patch_mesh in patches.items():
            color = self.PATCH_COLORS.get(name, "#B0BEC5")
            if name == "frontAndBack":
                opacity = 0.08
            elif name in ("obstacle", "stepWall", "inletBranch"):
                opacity = 1.0
            else:
                opacity = 0.35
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

        self._render_cellzone_overlay(model)

        self.plotter.reset_camera()
        self.plotter.render()

    def _render_cellzone_overlay(self, model: CaseModel):
        """Render translucent 3D wireframe overlay for active topoSet cellZones (porous, MRF, actuator disk)."""
        g = model.geometry
        if model.porous_media.enabled or g.domain_type == "porous_plug_channel":
            z_box = pv.Box(bounds=(
                model.porous_media.porosity_x_start, model.porous_media.porosity_x_end,
                0.0, g.height, 0.0, g.depth
            ))
            self.plotter.add_mesh(z_box, color="#FF9100", style="wireframe", line_width=2.2, opacity=0.75, name="cellzone_porous")
        elif model.mrf_rotation.enabled or g.domain_type == "rotating_mrf_mixer":
            z_cyl = pv.Cylinder(
                center=(0.5 * g.length, 0.5 * g.height, 0.5 * g.depth),
                direction=(0, 0, 1),
                radius=model.mrf_rotation.rotor_radius,
                height=g.depth,
                resolution=32,
            )
            self.plotter.add_mesh(z_cyl, color="#E040FB", style="wireframe", line_width=2.2, opacity=0.75, name="cellzone_mrf")

    def _on_pick_patch_combo_changed(self, idx: int):
        """Highlight selected boundary patch in 3D and emit patch_selected signal."""
        p_name = self.pick_patch_combo.itemData(idx)
        if p_name:
            if self.mode_combo.currentIndex() != 0:
                self.mode_combo.setCurrentIndex(0)
            self.highlight_patch(p_name)
            self.patch_selected.emit(p_name)

    def highlight_patch(self, patch_name: str):
        """Highlight a specific patch when selected in the model tree or viewport."""
        self.current_selected_patch = patch_name
        for name, actor in self.patch_actors.items():
            prop = actor.GetProperty()
            if name == patch_name:
                prop.SetEdgeColor(1.0, 1.0, 0.0)
                prop.SetEdgeVisibility(True)
                prop.SetLineWidth(4.0)
                prop.SetOpacity(1.0)
            else:
                opacity = 0.15 if name == "frontAndBack" else 0.75
                prop.SetEdgeVisibility(True)
                prop.SetLineWidth(1.0)
                prop.SetOpacity(opacity)

        self.plotter.render()

    def _on_display_mode_changed(self, index: int, preserve_camera: bool = False):
        """Switch between CAD/Boundary setup and ParaView post-processing filters."""
        if not self.current_model:
            return

        self.plotter.clear()
        self.patch_actors.clear()

        if index == 0:  # Patches
            for name, patch_mesh in self.patch_meshes.items():
                color = self.PATCH_COLORS.get(name, "#B0BEC5")
                if name == "frontAndBack":
                    opacity = 0.08
                elif name in ("obstacle", "stepWall", "inletBranch"):
                    opacity = 1.0
                else:
                    opacity = 0.35
                actor = self.plotter.add_mesh(
                    patch_mesh,
                    color=color,
                    opacity=opacity,
                    show_edges=True,
                    name=f"patch_{name}",
                    pickable=True
                )
                self.patch_actors[name] = actor
            rbox = self.current_model.geometry.refinement_box
            if rbox.enabled:
                ref_mesh = pv.Box(bounds=(
                    rbox.min_pt[0], rbox.max_pt[0],
                    rbox.min_pt[1], rbox.max_pt[1],
                    rbox.min_pt[2], rbox.max_pt[2]
                ))
                self.plotter.add_mesh(
                    ref_mesh, color="#00E676", style="wireframe",
                    line_width=2.0, opacity=0.65, name="wake_refinement_box"
                )

        elif index == 1:  # Mesh wireframe
            self.plotter.add_mesh(
                self.domain_mesh,
                color="#4FC3F7",
                style="wireframe",
                line_width=1.5,
                show_edges=True
            )
            if "obstacle" in self.patch_meshes:
                self.plotter.add_mesh(
                    self.patch_meshes["obstacle"],
                    color="#FFD54F",
                    show_edges=True,
                    opacity=0.95
                )

        elif index == 2:  # Slice: Velocity (U)
            self._display_synthetic_cfd_results(field="U")

        elif index == 3:  # Slice: Pressure (p)
            self._display_synthetic_cfd_results(field="p")

        elif index == 4:  # 3D Streamlines
            self._display_streamlines()

        elif index == 5:  # Mesh Quality: Aspect Ratio
            self._display_mesh_quality(metric="AspectRatio")

        elif index == 6:  # Mesh Quality: Cell Volume
            self._display_mesh_quality(metric="CellVolume")

        elif index == 7:  # Slice: Mach Number (M)
            self._display_synthetic_cfd_results(field="Mach")

        elif index == 8:  # Slice: Temperature (T)
            self._display_synthetic_cfd_results(field="T")

        elif index == 9:  # Slice: VOF Phase Fraction (alpha.water)
            self._display_synthetic_cfd_results(field="alpha")

        elif index == 10:  # ParaView Clip Volume (3D Cut)
            self._display_paraview_clip_volume()

        elif index == 11:  # ParaView 3D Iso-Surface Contours
            self._display_paraview_isosurfaces()

        elif index == 12:  # ParaView 3D Velocity Vector Glyphs
            self._display_paraview_vector_glyphs()

        elif index == 13:  # Slice: Vorticity / Shear Magnitude
            self._display_synthetic_cfd_results(field="Vorticity")

        elif index == 14:  # ParaView+ 3D Vortex Cores (Q-Criterion)
            self._display_paraview_q_criterion()

        elif index == 15:  # ParaView+ Total Pressure (p0) Slice
            self._display_synthetic_cfd_results(field="p0")

        elif index == 16:  # ParaView+ Pressure Coefficient (Cp) Slice
            self._display_synthetic_cfd_results(field="Cp")

        elif index == 17:  # ParaView+ 3D Threshold Volume (High-Speed Core)
            self._display_paraview_threshold_volume()

        elif index == 18:  # ParaView+ 3D Warp By Scalar (Elevation Surface)
            self._display_paraview_warp_by_scalar()

        elif index == 19:  # ParaView+ 3D Helicity & Swirl Ribbons (U . curl U)
            self._display_paraview_helicity_ribbons()

        elif index == 20:  # ParaView+ 3D Wall Shear Stress (tau_w) Surface
            self._display_paraview_wall_shear_surface()

        elif index == 21:  # ParaView+ Eddy Viscosity Ratio (nut / nu) Slice
            self._display_synthetic_cfd_results(field="nut_ratio")

        elif index == 22:  # ParaView+ Composite Multi-Filter (Slice + Streamlines + Q-Cores)
            self._display_synthetic_cfd_results(field="p")
            self._display_streamlines()
            self._display_paraview_q_criterion()

        elif index == 23:  # ParaView+ Surface Oil-Flow & Skin-Friction Streaklines
            self._display_paraview_oil_flow_streaklines()

        elif index == 24:  # ParaView+ Custom Field Expression Slice
            self._display_custom_expression_slice()

        elif index == 25:  # ParaView+ 3D Adjoint Shape Sensitivity Map (dJ/dn)
            self._display_adjoint_sensitivity_surface()

        elif index == 26:  # ParaView+ 3D Coherent POD Mode 1 Iso-Structures
            self._display_pod_coherent_mode()

        elif index == 27:  # ParaView+ 3D Adaptive Mesh Refinement (AMR) Sensor
            self._display_amr_sensor()

        if index >= 2 and index != 22:
            if hasattr(self, "chk_overlay_streamlines") and self.chk_overlay_streamlines.isChecked() and index != 4:
                self._display_streamlines()
            if hasattr(self, "chk_overlay_vectors") and self.chk_overlay_vectors.isChecked() and index != 12:
                self._display_paraview_vector_glyphs()
            if hasattr(self, "chk_overlay_vortices") and self.chk_overlay_vortices.isChecked() and index != 14:
                self._display_paraview_q_criterion()

        if not preserve_camera:
            self.plotter.reset_camera()
        self.plotter.render()

    def _build_3d_solution_volume(self) -> pv.StructuredGrid:
        """Load real solved OpenFOAM time-step fields if available, otherwise synthesize preview volume."""
        if self.volume_grid is not None:
            return self.volume_grid

        if self.solved_case_dir is not None and self.current_model is not None:
            loaded = OpenFOAMFieldReader.reconstruct_structured_volume(
                self.solved_case_dir, self.current_model, self.time_phase
            )
            if loaded is not None:
                grid, t_sel = loaded
                self.active_field_source = f"Solved OpenFOAM Fields (t={t_sel})"
                self.source_badge.setStyleSheet("color: #00E676; font-weight: bold; font-size: 11px; padding: 0 6px;")
                self.source_badge.setText(f"✓ Solved Fields (t={t_sel})")
                self.volume_grid = grid
                return grid

        g = self.current_model.geometry
        L = max(g.length, 0.1)
        H = max(g.height, 0.05)
        W = max(g.depth, 0.02)
        ox = g.obstacle_x
        oy = g.obstacle_y
        r = max(g.obstacle_radius, 0.01)

        nx, ny, nz = 72, 36, 9
        x = np.linspace(0.0, L, nx)
        y = np.linspace(0.0, H, ny)
        z = np.linspace(0.0, W, nz)
        xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")

        dom_type = g.domain_type
        rho = self.current_model.fluid.density
        inlet_bc = self.current_model.boundaries.get("inlet") or self.current_model.boundaries.get("topWall")
        u_in = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.0, 0.1)

        u_x = np.zeros_like(xx)
        u_y = np.zeros_like(xx)
        u_z = np.zeros_like(xx)
        t_field = np.full_like(xx, self.current_model.fluid.reference_temperature)
        alpha_field = np.zeros_like(xx)
        p_field = np.zeros_like(xx)

        xn = xx / L
        yn = yy / H
        zn = zz / W

        if dom_type == "square_cavity":
            # Benchmark 1: 2D Lid-Driven Cavity vortex
            u_x = u_in * (yn**4 * np.sin(np.pi * xn) - 0.35 * np.sin(np.pi * xn) * np.sin(2.0 * np.pi * yn) * (1.0 - yn))
            u_y = -u_in * 0.45 * np.cos(np.pi * xn) * np.sin(np.pi * yn)
            p_field = 0.5 * rho * (u_in**2) * (xn - 0.5) * yn

        elif dom_type in ("poiseuille_channel", "supersonic_wedge"):
            if dom_type == "supersonic_wedge" or self.current_model.solver_settings.solver.value == "rhoSimpleFoam":
                # Benchmark 7: Supersonic Mach 2.0 oblique shock over compression ramp
                theta_rad = np.radians(max(g.wedge_angle_deg, 2.0))
                x_ramp = 0.25 * L
                ramp_y = np.where(xx >= x_ramp, (xx - x_ramp) * np.tan(theta_rad), 0.0)
                shock_y = np.maximum(0.0, (xx - x_ramp) * np.tan(np.radians(39.31)))
                post_shock = yy < shock_y
                u_x = np.where(post_shock, u_in * (1.64 / 2.0) * np.cos(theta_rad), u_in)
                u_y = np.where(post_shock, u_in * (1.64 / 2.0) * np.sin(theta_rad), 0.0)
                p_field = np.where(post_shock, 101325.0 * 1.707, 101325.0)
                t_field = np.where(post_shock, 288.15 * 1.249, 288.15)
                solid_ramp = yy < ramp_y
                u_x[solid_ramp] = 0.0
                u_y[solid_ramp] = 0.0
            else:
                # Benchmark 2: Exact planar Poiseuille parabolic profile
                u_x = 6.0 * u_in * yn * (1.0 - yn)
                nu = self.current_model.fluid.kinematic_viscosity
                dp_dx = (12.0 * rho * nu * u_in) / (H ** 2)
                p_field = dp_dx * (L - xx)

        elif dom_type == "backward_facing_step":
            # Benchmark 4: Backward-facing step recirculation zone
            sx = g.step_x
            sh = g.step_height
            step_solid = (xx < sx) & (yy < sh)
            reattach_x = sx + 6.1 * sh
            recirc_zone = (xx >= sx) & (xx <= reattach_x) & (yy < sh * (1.0 - (xx - sx) / max(reattach_x - sx, 1e-4)))
            y_eff = np.where(xx < sx, (yy - sh) / max(H - sh, 1e-4), yy / H)
            y_eff = np.clip(y_eff, 0.0, 1.0)
            u_x = u_in * 4.0 * y_eff * (1.0 - y_eff)
            u_x[recirc_zone] = -0.22 * u_in * np.sin(np.pi * (yy[recirc_zone] / max(sh, 1e-4)))
            u_y[recirc_zone] = -0.08 * u_in * np.cos(np.pi * ((xx[recirc_zone] - sx) / max(reattach_x - sx, 1e-4)))
            u_x[step_solid] = 0.0
            u_y[step_solid] = 0.0
            p_field = 0.5 * rho * (u_in**2) * 0.25 * np.tanh((xx - sx) / max(2.0 * sh, 1e-4))

        elif dom_type == "buoyant_cavity":
            # Benchmark 5: Differentially heated natural convection cavity
            t_field = 305.0 - 10.0 * xn + 1.8 * np.sin(np.pi * xn) * np.cos(np.pi * yn)
            u_x = 0.14 * np.sin(np.pi * xn) * np.cos(np.pi * yn)
            u_y = 0.14 * np.cos(np.pi * xn) * np.sin(np.pi * yn)
            p_field = -rho * 9.81 * yy

        elif dom_type == "dam_break_cavity":
            # Benchmark 6: Multiphase VOF dam break collapse (animated with self.time_phase)
            surge_rate = 1.2 + 2.4 * self.time_phase
            water_interface = (0.65 - 0.30 * self.time_phase) * np.exp(-surge_rate * np.maximum(0.0, xn - 0.15 * self.time_phase))
            alpha_field = np.clip((water_interface - yn) * 12.0 + 0.5, 0.0, 1.0)
            u_x = alpha_field * 1.4 * np.sin(np.pi * xn) * (1.0 - yn)
            u_y = -alpha_field * 0.45 * np.cos(0.5 * np.pi * xn) * yn
            p_field = alpha_field * 1000.0 * 9.81 * np.maximum(0.0, water_interface * H - yy)

        elif dom_type == "naca_airfoil":
            # Benchmark 8: NACA 0012 airfoil suction peak & circulation
            chord = max(g.airfoil_chord, 0.15)
            aoa = np.radians(g.airfoil_aoa_deg)
            dx = xx - (ox + 0.35 * chord)
            dy = yy - oy
            dist_sq = dx**2 + (2.5 * dy)**2 + 1e-4
            mask_wing = (xx >= ox) & (xx <= ox + chord) & (np.abs(dy) < 0.06 * chord)
            camber_boost = 1.0 + 0.42 * np.sin(aoa + 0.08) * np.exp(-dist_sq / (0.18 * chord**2)) * np.sign(dy)
            u_x = u_in * camber_boost * (1.0 - 0.12 * np.exp(-dist_sq / (0.04 * chord**2)))
            u_y = u_in * 0.18 * np.sin(aoa) * np.exp(-dist_sq / (0.15 * chord**2)) * (-dx / chord)
            u_x[mask_wing] = 0.0
            u_y[mask_wing] = 0.0
            p_field = 0.5 * rho * (u_in**2 - (u_x**2 + u_y**2))

        elif dom_type == "ahmed_body":
            # Benchmark 9: 3D Ahmed body slant wake & C-pillar longitudinal vortices
            l_b = 0.26 * L
            h_b = 0.28 * H
            x0 = min(max(ox, 0.15 * L), 0.4 * L)
            y0 = 0.08 * H
            mask_body = (xx >= x0) & (xx <= x0 + l_b) & (yy >= y0) & (yy <= y0 + h_b) & (np.abs(zz - 0.5 * W) <= 0.3 * W)
            wake_zone = (xx > x0 + l_b) & (xx < x0 + 2.4 * l_b) & (yy < y0 + 1.1 * h_b)
            u_x = u_in * (1.0 + 0.25 * np.exp(-((xx - (x0 + 0.5 * l_b))**2 + (yy - (y0 + h_b))**2) / (0.08 * L**2)))
            u_x[wake_zone] *= 0.32
            u_y[wake_zone] = -0.15 * u_in * ((yy[wake_zone] - y0) / max(h_b, 1e-4))
            u_z[wake_zone] = 0.12 * u_in * np.sin(2.0 * np.pi * zn[wake_zone])
            u_x[mask_body] = 0.0
            u_y[mask_body] = 0.0
            u_z[mask_body] = 0.0
            p_field = 0.5 * rho * (u_in**2 - (u_x**2 + u_y**2 + u_z**2))

        elif dom_type == "venturi_nozzle":
            # Benchmark 10: Converging-diverging Venturi nozzle throat acceleration
            beta = np.clip(g.throat_ratio, 0.25, 0.85)
            area_profile = 1.0 - (1.0 - beta) * np.exp(-((xx - 0.5 * L) / (0.18 * L)) ** 2)
            y_wall_bot = 0.5 * H * (1.0 - area_profile)
            y_wall_top = H - y_wall_bot
            in_nozzle = (yy >= y_wall_bot) & (yy <= y_wall_top)
            yn_local = np.clip((yy - y_wall_bot) / np.maximum(y_wall_top - y_wall_bot, 1e-4), 0.0, 1.0)
            u_x = (u_in / area_profile) * 4.0 * yn_local * (1.0 - yn_local)
            u_x[~in_nozzle] = 0.0
            p_field = 0.5 * rho * (u_in**2 - u_x**2)

        elif dom_type == "t_junction_mixer":
            # Benchmark 11: 3D T-junction pipe thermal & momentum mixer
            bw = g.branch_width
            x_branch = 0.45 * L
            in_jet = (xx >= x_branch - 0.5 * bw) & (xx <= x_branch + 0.5 * bw)
            plume = (xx >= x_branch - 0.5 * bw) & (yy > 0.35 * H * np.exp(-(xx - x_branch) / (0.5 * L)))
            u_x = u_in * 4.0 * yn * (1.0 - yn)
            u_y = np.where(in_jet, -0.75 * u_in * yn, 0.0)
            u_x = np.where(xx > x_branch, 1.35 * u_x, u_x)
            t_field = 300.0 + 40.0 * np.exp(-((yy - 0.65 * H) ** 2) / (0.08 * H**2)) * (1.0 / (1.0 + np.exp(-10.0 * (xn - 0.42))))
            p_field = 0.5 * rho * (u_in**2) * (1.0 - xn)

        elif dom_type == "heatsink_cooling":
            # Benchmark 12: Multi-fin electronics heat sink thermal plume
            u_x = u_in * 4.0 * yn * (1.0 - yn)
            fin_zone = (xx >= 0.25 * L) & (xx <= 0.72 * L) & (yy <= 0.55 * H)
            u_x[fin_zone] *= 0.68
            u_y[fin_zone] = 0.12 * u_in * (1.0 - yn[fin_zone])
            t_field = 295.0 + 55.0 * np.exp(-yy / (0.32 * H)) * (1.0 / (1.0 + np.exp(-12.0 * (xn - 0.22))))
            p_field = 0.5 * rho * (u_in**2) * (1.0 - xn)

        elif dom_type == "porous_plug_channel":
            # Benchmark 13: Darcy-Forchheimer porous catalyst bed uniformization & steep pressure drop
            x_p1 = 0.30 * L
            x_p2 = 0.65 * L
            in_porous = (xx >= x_p1) & (xx <= x_p2)
            u_parab = u_in * 6.0 * yn * (1.0 - yn)
            u_plug = u_in * (1.0 - 0.15 * (2.0 * yn - 1.0) ** 6)
            u_x = np.where(in_porous, u_plug, u_parab)
            # Steep Darcy-Forchheimer linear pressure drop inside catalyst bed
            ramp = np.clip((xx - x_p1) / max(x_p2 - x_p1, 1e-4), 0.0, 1.0)
            p_field = 1200.0 * (1.0 - ramp) + 50.0 * (1.0 - xn)

        elif dom_type == "rotating_mrf_mixer":
            # Benchmark 14: MRF 4-blade rotating impeller vessel (Rankine solid-body + free vortex)
            cx, cy = 0.5 * L, 0.5 * H
            rx = xx - cx
            ry = yy - cy
            rad = np.sqrt(rx**2 + ry**2) + 1e-5
            r_imp = 0.24 * min(L, H)
            omega_rads = self.current_model.mrf_rotation.rpm * 2.0 * np.pi / 60.0
            v_theta = np.where(
                rad <= r_imp,
                omega_rads * rad,
                (omega_rads * (r_imp ** 2) / rad) * np.exp(-(rad - r_imp) / (0.35 * L))
            )
            u_x = -v_theta * (ry / rad)
            u_y = v_theta * (rx / rad)
            p_field = 0.5 * rho * (v_theta ** 2)

        elif dom_type == "cyclone_swirl_separator":
            # Benchmark 15: 3D Cyclone swirl separator Rankine vortex + axial reversal
            cy, cz = 0.5 * H, 0.5 * W
            ry = yy - cy
            rz = zz - cz
            r_swirl = np.sqrt(ry**2 + rz**2) + 1e-5
            r_core = 0.16 * H
            v_swirl = u_in * 1.35 * (r_swirl / r_core) / (1.0 + (r_swirl / r_core) ** 2)
            u_x = u_in * (0.85 - 1.4 * np.exp(-((r_swirl / r_core) ** 2)))
            u_y = -v_swirl * (rz / r_swirl)
            u_z = v_swirl * (ry / r_swirl)
            p_field = 0.5 * rho * (v_swirl ** 2) - 0.35 * rho * (u_in ** 2) * np.exp(-((r_swirl / r_core) ** 2))

        elif dom_type == "double_pipe_exchanger":
            # Benchmark 16: Concentric shell-and-tube counter-flow heat exchanger thermal boundary layer
            cy, cz = 0.5 * H, 0.5 * W
            r_rad = np.sqrt((yy - cy)**2 + (zz - cz)**2)
            r_tube = 0.18 * H
            in_tube = (xx >= 0.06 * L) & (xx <= 0.94 * L) & (r_rad <= r_tube)
            u_x = u_in * (1.25 - 0.5 * np.exp(-((r_rad - r_tube) / (0.12 * H)) ** 2)) * (4.0 * yn * (1.0 - yn))
            u_x[in_tube] = 0.0
            t_field = 290.0 + 75.0 * np.exp(-np.maximum(0.0, r_rad - r_tube) / (0.14 * H)) * (0.35 + 0.65 * xn)
            t_field[in_tube] = 365.0
            p_field = 0.5 * rho * (u_in**2) * (1.0 - xn)

        elif dom_type == "lagrangian_particle_channel":
            # Benchmark 17: Discrete-phase Lagrangian particle impactor baffle diversion & wake
            in_baffle = (xx >= 0.48 * L) & (xx <= 0.54 * L) & (yy >= 0.18 * H) & (yy <= 0.82 * H)
            dy_c = yy - 0.5 * H
            deflect = np.exp(-((xx - 0.50 * L) / (0.15 * L)) ** 2)
            u_x = u_in * (1.0 + 0.65 * deflect * (np.abs(dy_c) / (0.5 * H))) * (4.0 * yn * (1.0 - yn))
            u_y = u_in * 0.55 * deflect * np.sign(dy_c) * (1.0 - (2.0 * dy_c / H) ** 2)
            u_x[in_baffle] = 0.0
            u_y[in_baffle] = 0.0
            p_field = 0.5 * rho * (u_in**2 - (u_x**2 + u_y**2))

        elif dom_type in ("cavitating_hydrofoil", "dynamic_pitching_foil"):
            # Benchmark 18 & 20: Cavitating hydrofoil or dynamic-mesh pitching foil with unsteady wake
            chord = max(g.airfoil_chord, 0.2)
            aoa = np.radians(g.airfoil_aoa_deg)
            dx = xx - (ox + 0.30 * chord)
            dy = yy - oy
            dist_sq = dx**2 + (2.5 * dy)**2 + 1e-4
            mask_foil = (xx >= ox) & (xx <= ox + chord) & (np.abs(dy) < 0.06 * chord)
            suction_boost = 1.0 + 0.62 * np.sin(aoa + 0.1) * np.exp(-dist_sq / (0.15 * chord**2)) * np.sign(dy)
            u_x = u_in * suction_boost
            u_y = u_in * 0.22 * np.sin(aoa) * np.exp(-dist_sq / (0.12 * chord**2)) * (-dx / chord)
            if dom_type == "dynamic_pitching_foil":
                wake_osc = (xx > ox + chord) & (np.abs(dy) < 0.28 * H)
                u_y[wake_osc] += 0.32 * u_in * np.sin(5.0 * np.pi * (xx[wake_osc] - ox) / L)
                u_z[wake_osc] = 0.14 * u_in * np.cos(2.0 * np.pi * zn[wake_osc])
            u_x[mask_foil] = 0.0
            u_y[mask_foil] = 0.0
            p_inf = 55000.0 if dom_type == "cavitating_hydrofoil" else 0.0
            p_v = self.current_model.cavitation.vapor_pressure_pv
            p_raw = p_inf + 0.5 * rho * (u_in**2 - (u_x**2 + u_y**2))
            if dom_type == "cavitating_hydrofoil":
                p_field = np.maximum(p_raw, p_v)
                alpha_field = np.clip((p_raw - p_v) / max(0.35 * (p_inf - p_v), 1.0), 0.0, 1.0)
            else:
                p_field = p_raw

        elif dom_type == "acoustic_prism_channel":
            # Benchmark 19: Aeroacoustic dipole sound waves & vortex street behind bluff square prism
            dx = xx - ox
            dy = yy - oy
            r_rad = np.sqrt(dx**2 + dy**2) + 1e-4
            mask_prism = (np.abs(dx) <= r) & (np.abs(dy) <= r)
            u_x = u_in * (1.0 - 0.55 * np.exp(-(dx / (3.5 * r))**2 - (dy / (1.4 * r))**2) * (xx >= ox))
            u_y = 0.35 * u_in * np.sin(6.0 * np.pi * (xx - ox) / L) * np.exp(-(dy / (2.0 * r))**2) * (xx >= ox)
            u_x[mask_prism] = 0.0
            u_y[mask_prism] = 0.0
            # Dipole acoustic wave pattern: cos(theta) * sin(k * r_rad) / sqrt(r_rad)
            sin_theta = dy / r_rad
            dipole_ac = 85.0 * sin_theta * np.sin(10.0 * np.pi * r_rad / L) / np.sqrt(r_rad / r + 0.5)
            p_field = 0.5 * rho * (u_in**2 - (u_x**2 + u_y**2)) + dipole_ac

        elif dom_type == "flameholder_combustor":
            # Benchmark 21: Premixed CH4-air bluff-body flameholder with V-plume adiabatic flame zone
            dx = xx - ox
            dy = np.abs(yy - oy)
            mask_holder = (dx >= -r) & (dx <= r) & (dy <= r * (dx + r) / max(2.0 * r, 1e-4))
            flame_spread = r + 0.24 * np.maximum(0.0, dx)
            in_plume = (dx > 0.0) & (dy <= flame_spread)
            progress_c = np.where(in_plume, np.exp(-((dy / np.maximum(flame_spread, 1e-4)) ** 2)), 0.0)
            t_field = 300.0 + 1850.0 * progress_c
            # Thermal expansion accelerates burnt gas in the combustion plume
            u_x = u_in * (1.0 + 1.15 * progress_c) * (4.0 * yn * (1.0 - yn))
            u_y = u_in * 0.18 * progress_c * np.sign(yy - oy)
            u_x[mask_holder] = 0.0
            u_y[mask_holder] = 0.0
            t_field[mask_holder] = 2150.0
            p_field = 0.5 * rho * (u_in**2) * (1.0 - xn - 0.35 * progress_c)

        elif dom_type == "mhd_hartmann_channel":
            # Benchmark 22: MHD Hartmann flattened core velocity profile u(y)/U = Ha/(Ha-tanh(Ha))*(1 - cosh(Ha*y/a)/cosh(Ha))
            ha_eff = 12.0  # Scaled for smooth 3D grid resolution
            y_norm = 2.0 * yn - 1.0
            u_x = u_in * (ha_eff / (ha_eff - np.tanh(ha_eff))) * (1.0 - np.cosh(ha_eff * y_norm) / np.cosh(ha_eff))
            p_field = 2500.0 * (1.0 - xn)

        elif dom_type == "radiative_furnace_enclosure":
            # Benchmark 23: High-temperature 1200 K -> 400 K P1 radiative furnace enclosure
            t_field = 1200.0 - 800.0 * (xn ** 0.78) + 35.0 * np.sin(np.pi * xn) * np.cos(np.pi * yn)
            u_x = 0.85 * np.sin(np.pi * xn) * np.cos(np.pi * yn)
            u_y = 0.85 * np.cos(np.pi * xn) * np.sin(np.pi * yn)
            p_field = -rho * 9.81 * yy

        elif dom_type == "non_newtonian_stenosis":
            # Benchmark 24: Non-Newtonian Bird-Carreau arterial stenosis throat jet
            beta = max(g.throat_ratio, 0.25)
            area_profile = 1.0 - (1.0 - beta) * np.exp(-((xn - 0.5) / 0.16) ** 2)
            y_center = np.abs(2.0 * yn - 1.0) / np.maximum(area_profile, 0.15)
            inside = y_center <= 1.0
            # Blunted power-law / Carreau profile (n = 0.22 -> exponent (n+1)/n ~ 5.5)
            u_x = np.where(inside, (u_in / np.maximum(area_profile, 0.15)) * 1.22 * (1.0 - (np.minimum(y_center, 1.0) ** 4.5)), 0.0)
            p_field = 0.5 * rho * (u_in**2 - u_x**2)

        elif dom_type == "delaval_rocket_nozzle":
            # Benchmark 25: Supersonic De Laval Rocket Nozzle (M = 0.35 -> 1.0 at throat -> 2.20 at exit)
            beta = max(g.throat_ratio, 0.25)
            area_profile = 1.0 - (1.0 - beta) * np.exp(-((xn - 0.5) / 0.18) ** 2)
            y_center = np.abs(2.0 * yn - 1.0) / np.maximum(area_profile, 0.15)
            inside = y_center <= 1.0
            m_local = 0.35 + 1.85 * (1.0 / (1.0 + np.exp(-9.0 * (xn - 0.5))))
            t_local = 300.0 / (1.0 + 0.2 * (m_local ** 2))
            a_local = np.sqrt(1.4 * 287.058 * t_local)
            u_x = np.where(inside, m_local * a_local, 0.0)
            t_field = np.where(inside, t_local, 300.0)
            p_field = 500000.0 * ((1.0 + 0.2 * (m_local ** 2)) ** -3.5)

        elif dom_type == "wind_turbine_actuator":
            # Benchmark 26: Wind Turbine Actuator Disk Wake (Betz momentum deficit U_wake = U_inf*(1-2a))
            x_disk = 0.35 * L
            cy, cz = 0.52 * H, 0.5 * W
            r_rotor = min(0.24 * H, 0.45 * W)
            r_rad = np.sqrt((yy - cy) ** 2 + (zz - cz) ** 2)
            dx_w = np.maximum(0.0, xx - x_disk)
            wake_r = r_rotor * (1.0 + 0.18 * (dx_w / max(r_rotor, 0.05)))
            in_wake = (xx >= x_disk) & (r_rad <= wake_r)
            deficit = 0.667 * np.exp(-0.25 * dx_w / max(L, 0.1)) * np.exp(-((r_rad / np.maximum(wake_r, 1e-4)) ** 2))
            u_x = u_in * np.where(in_wake, 1.0 - deficit, 1.0)
            u_y = np.where(in_wake, 0.08 * u_in * np.sin(2.0 * np.pi * (dx_w / L - self.time_phase)), 0.0)
            p_field = np.where(xx < x_disk, 0.25 * rho * (u_in**2), -0.35 * rho * (u_in**2) * np.exp(-dx_w / (0.3 * L)))

        elif dom_type == "cht_cold_plate":
            # Benchmark 27: Multi-Region Conjugate Heat Transfer Aluminum Cold Plate
            in_plate = (xx >= 0.15 * L) & (xx <= 0.85 * L) & (yy <= 0.14 * H)
            u_x = u_in * 4.0 * yn * (1.0 - yn)
            u_x[in_plate] = 0.0
            t_field = 295.0 + 125.0 * np.exp(-np.maximum(0.0, yy - 0.14 * H) / (0.18 * H)) * (1.0 / (1.0 + np.exp(-10.0 * (xn - 0.15))))
            t_field[in_plate] = 421.8 - 1.8 * (yy[in_plate] / max(0.14 * H, 1e-4))
            p_field = 0.5 * rho * (u_in**2) * (1.0 - xn)

        elif dom_type == "fsi_cantilever_channel":
            # Benchmark 28: Fluid-Structure Interaction elastic cantilever flap wake & deflection
            in_flap = (xx >= 0.35 * L) & (xx <= 0.375 * L) & (yy <= 0.50 * H)
            over_flap = (xx >= 0.35 * L) & (yy > 0.50 * H)
            wake_flap = (xx > 0.375 * L) & (yy <= 0.52 * H)
            u_x = u_in * 4.0 * yn * (1.0 - yn)
            u_x[over_flap] *= 1.55
            u_x[wake_flap] = -0.25 * u_in * np.exp(-(xx[wake_flap] - 0.375 * L) / (0.35 * L))
            u_y[wake_flap] = 0.18 * u_in * np.sin(4.0 * np.pi * (xx[wake_flap] / L - self.time_phase))
            u_x[in_flap] = 0.0
            p_field = np.where(xx < 0.35 * L, 0.5 * rho * (u_in**2), -0.3 * rho * (u_in**2) * np.exp(-(xx - 0.35 * L) / (0.3 * L)))

        elif dom_type == "species_plume_channel":
            # Benchmark 29: Gaussian passive scalar pollutant dispersion plume from stack
            x_s, y_s = 0.22 * L, 0.36 * H
            dx_s = np.maximum(xx - x_s, 1e-3)
            sigma_p = 0.04 * H + 0.14 * H * np.sqrt(dx_s / L)
            plume_c = np.where(xx >= x_s, np.exp(-((yy - y_s) ** 2) / (2.0 * sigma_p ** 2)), 0.0)
            alpha_field = np.clip(plume_c, 0.0, 1.0)
            u_x = u_in * (yn ** 0.22)
            p_field = 0.5 * rho * (u_in**2) * (1.0 - xn)

        elif dom_type == "overset_settling_column":
            # Benchmark 30: Overset Chimera mesh hydrodynamic wake around settling cylinder
            y_pos = (0.72 - 0.40 * self.time_phase) * H
            dx_c = xx - 0.5 * L
            dy_c = yy - y_pos
            dist_sq = dx_c**2 + dy_c**2
            r_b = max(r, 0.04)
            in_body = dist_sq <= (r_b ** 2)
            u_y = -0.85 * np.exp(-dist_sq / (6.0 * r_b ** 2))
            u_x = 0.35 * (dx_c / (r_b + 1e-4)) * (dy_c / (r_b + 1e-4)) * np.exp(-dist_sq / (3.0 * r_b ** 2))
            u_x[in_body] = 0.0
            u_y[in_body] = -1.10
            p_field = rho * 9.81 * (H - yy)

        else:
            # Benchmark 3: Flow around circular cylinder (animated von Karman wake with self.time_phase)
            dx = xx - ox
            dy = yy - oy
            dist_sq = dx**2 + dy**2
            mask_cyl = dist_sq < (r**2)
            u_x = u_in * (1.0 - (r**2) * (dx**2 - dy**2) / np.maximum(dist_sq**2, 1e-6)) * (4.0 * yn * (1.0 - yn))
            u_y = -u_in * (2.0 * (r**2) * dx * dy / np.maximum(dist_sq**2, 1e-6))
            wake_mask = (xx > ox) & (np.abs(dy) < 1.8 * r)
            u_x[wake_mask] *= 0.35
            u_y[wake_mask] += 0.25 * u_in * np.sin(4.0 * np.pi * (xx[wake_mask] - ox) / L - 2.0 * np.pi * self.time_phase)
            u_x[mask_cyl] = 0.0
            u_y[mask_cyl] = 0.0
            u_x = np.clip(u_x, -0.4 * u_in, 1.65 * u_in)
            p_field = 0.5 * rho * (u_in**2 - (u_x**2 + u_y**2))
            p_field[mask_cyl] = 0.5 * rho * (u_in**2)

        u_mag = np.sqrt(u_x**2 + u_y**2 + u_z**2)
        # Compute 3D curl(U) = (omega_x, omega_y, omega_z) and Helicity H = U . curl(U)
        duz_dy = np.gradient(u_z, y, axis=1)
        duy_dz = np.gradient(u_y, z, axis=2)
        dux_dz = np.gradient(u_x, z, axis=2)
        duz_dx = np.gradient(u_z, x, axis=0)
        duy_dx = np.gradient(u_y, x, axis=0)
        dux_dy = np.gradient(u_x, y, axis=1)
        omega_x = duz_dy - duy_dz
        omega_y = dux_dz - duz_dx
        omega_z = duy_dx - dux_dy
        vort_mag = np.sqrt(omega_x**2 + omega_y**2 + omega_z**2)
        helicity_field = u_x * omega_x + u_y * omega_y + u_z * omega_z + 0.15 * u_x * omega_z

        a_sound = np.sqrt(1.4 * 287.058 * np.maximum(t_field, 200.0))
        mach_field = u_mag / a_sound

        grid = pv.StructuredGrid(xx, yy, zz)
        # VTK Fortran-order flattening for StructuredGrid point arrays
        u_vec = np.column_stack([
            u_x.ravel(order="F"),
            u_y.ravel(order="F"),
            u_z.ravel(order="F"),
        ])
        grid["U_vec"] = u_vec
        grid["Velocity [m/s]"] = u_mag.ravel(order="F")
        grid["Pressure [Pa]"] = p_field.ravel(order="F")
        grid["Vorticity [1/s]"] = vort_mag.ravel(order="F")
        grid["Helicity [m/s^2]"] = helicity_field.ravel(order="F")
        grid["Temperature [K]"] = t_field.ravel(order="F")
        grid["Mach Number [-]"] = mach_field.ravel(order="F")
        grid["alpha.water [-]"] = alpha_field.ravel(order="F")

        PostProcessingEngine.enrich_volume_with_derived_fields(grid, self.current_model)
        self.volume_grid = grid
        return grid

    def _get_cut_origin_and_normal(self):
        """Compute cut plane origin and normal vector from axis_combo and slice_slider."""
        g = self.current_model.geometry
        frac = self.slice_slider.value() / 100.0
        axis_text = self.axis_combo.currentText()
        if axis_text == "X-Plane":
            normal = (1.0, 0.0, 0.0)
            origin = (g.length * frac, g.height * 0.5, g.depth * 0.5)
        elif axis_text == "Y-Plane":
            normal = (0.0, 1.0, 0.0)
            origin = (g.length * 0.5, g.height * frac, g.depth * 0.5)
        else:
            normal = (0.0, 0.0, 1.0)
            origin = (g.length * 0.5, g.height * 0.5, g.depth * frac)
        return origin, normal

    def _display_synthetic_cfd_results(self, field: str = "U"):
        """Render an interactive ParaView-style orthogonal slice plane through the 3D volume."""
        vol = self._build_3d_solution_volume()
        origin, normal = self._get_cut_origin_and_normal()
        sliced = vol.slice(normal=normal, origin=origin)

        field_map = {
            "U": ("Velocity [m/s]", "turbo", "Velocity Magnitude (m/s)"),
            "p": ("Pressure [Pa]", "coolwarm", "Static Pressure (Pa)"),
            "Mach": ("Mach Number [-]", "plasma", "Local Mach Number (-)"),
            "T": ("Temperature [K]", "inferno", "Temperature (K)"),
            "alpha": ("alpha.water [-]", "Blues", "Water Volume Fraction alpha.water (-)"),
            "Vorticity": ("Vorticity [1/s]", "viridis", "Spanwise Vorticity Magnitude (1/s)"),
            "p0": ("Total Pressure p0 [Pa]", "plasma", "Stagnation / Total Pressure p0 (Pa)"),
            "Cp": ("Pressure Coefficient Cp [-]", "coolwarm", "Pressure Coefficient Cp (-)"),
            "nut_ratio": ("Eddy Viscosity Ratio nut/nu [-]", "inferno", "Turbulent Eddy Viscosity Ratio nut/nu (-)"),
        }
        scalar_name, default_cmap, bar_title = field_map.get(field, field_map["U"])
        cmap = self._resolve_colormap(default_cmap)

        kwargs = dict(
            scalars=scalar_name,
            cmap=cmap,
            show_edges=self.chk_edges.isChecked(),
            show_scalar_bar=True,
            scalar_bar_args={"title": bar_title},
        )
        if field == "alpha":
            kwargs["clim"] = [0.0, 1.0]

        self.plotter.add_mesh(sliced, **kwargs)
        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#CFD8DC", opacity=0.65, show_edges=False)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_paraview_clip_volume(self):
        """Render a ParaView-style 3D clipped volume exposing internal flow structure."""
        vol = self._build_3d_solution_volume()
        origin, normal = self._get_cut_origin_and_normal()
        clipped = vol.clip(normal=normal, origin=origin, invert=False)
        cmap = self._resolve_colormap("turbo")
        self.plotter.add_mesh(
            clipped,
            scalars="Velocity [m/s]",
            cmap=cmap,
            show_edges=self.chk_edges.isChecked(),
            opacity=0.95,
            show_scalar_bar=True,
            scalar_bar_args={"title": "3D Clipped Volume: Velocity (m/s)"},
        )
        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#FFD54F", opacity=0.85)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_paraview_isosurfaces(self):
        """Render ParaView-style 3D iso-surface contour shells controlled by the position slider."""
        vol = self._build_3d_solution_volume()
        vmin, vmax = vol.get_data_range("Velocity [m/s]")
        frac = self.slice_slider.value() / 100.0
        iso_center = vmin + frac * max(vmax - vmin, 1e-4)
        iso_levels = np.linspace(max(vmin + 0.08 * (vmax - vmin), 1e-4), max(iso_center, vmin + 0.15 * (vmax - vmin)), 5)
        contours = vol.contour(isosurfaces=iso_levels, scalars="Velocity [m/s]")
        cmap = self._resolve_colormap("plasma")
        if contours.n_points > 0:
            self.plotter.add_mesh(
                contours,
                scalars="Velocity [m/s]",
                cmap=cmap,
                opacity=0.82,
                show_edges=self.chk_edges.isChecked(),
                show_scalar_bar=True,
                scalar_bar_args={"title": "Iso-Surface Velocity Contours (m/s)"},
            )
        else:
            self._display_synthetic_cfd_results(field="U")
            return
        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#FFD54F", opacity=0.9)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_paraview_q_criterion(self):
        """Render ParaView+ 3D Q-Criterion vortex core iso-surfaces colored by local velocity."""
        vol = self._build_3d_solution_volume()
        qmin, qmax = vol.get_data_range("Q-Criterion [1/s^2]")
        frac = self.slice_slider.value() / 100.0
        q_thresh = max(qmin + frac * 0.65 * max(qmax - qmin, 1e-4), 1e-4)
        levels = np.linspace(q_thresh * 0.4, max(q_thresh, 1e-3), 4)
        vortex_cores = vol.contour(isosurfaces=levels, scalars="Q-Criterion [1/s^2]")
        cmap = self._resolve_colormap("turbo")
        if vortex_cores.n_points > 0:
            self.plotter.add_mesh(
                vortex_cores,
                scalars="Velocity [m/s]",
                cmap=cmap,
                opacity=0.86,
                show_edges=self.chk_edges.isChecked(),
                show_scalar_bar=True,
                scalar_bar_args={"title": "Q-Criterion Vortex Cores: Velocity (m/s)"},
            )
        else:
            self._display_synthetic_cfd_results(field="Vorticity")
            return
        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#FFD54F", opacity=0.92)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_paraview_threshold_volume(self):
        """Render ParaView+ 3D Threshold Volume isolating cells above the slider velocity threshold."""
        vol = self._build_3d_solution_volume()
        vmin, vmax = vol.get_data_range("Velocity [m/s]")
        frac = self.slice_slider.value() / 100.0
        v_thresh = vmin + frac * 0.85 * max(vmax - vmin, 1e-4)
        thresh_vol = vol.threshold(value=v_thresh, scalars="Velocity [m/s]")
        cmap = self._resolve_colormap("turbo")
        if thresh_vol.n_cells > 0:
            self.plotter.add_mesh(
                thresh_vol,
                scalars="Velocity [m/s]",
                cmap=cmap,
                opacity=0.88,
                show_edges=self.chk_edges.isChecked(),
                show_scalar_bar=True,
                scalar_bar_args={"title": f"3D Threshold Volume (|U| >= {v_thresh:.2f} m/s)"},
            )
        else:
            self._display_synthetic_cfd_results(field="U")
            return
        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#FFD54F", opacity=0.9)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_paraview_warp_by_scalar(self):
        """Render ParaView+ 3D Warp By Scalar filter displacing the mid-plane slice by velocity magnitude."""
        vol = self._build_3d_solution_volume()
        origin, normal = self._get_cut_origin_and_normal()
        sliced = vol.slice(normal=normal, origin=origin)
        vmax = max(float(np.max(vol["Velocity [m/s]"])), 1e-3)
        frac = self.slice_slider.value() / 100.0
        warp_factor = (self.current_model.geometry.depth * (0.4 + 1.2 * frac)) / vmax
        warped = sliced.warp_by_scalar(scalars="Velocity [m/s]", factor=warp_factor)
        cmap = self._resolve_colormap("turbo")
        self.plotter.add_mesh(
            warped,
            scalars="Velocity [m/s]",
            cmap=cmap,
            show_edges=self.chk_edges.isChecked(),
            show_scalar_bar=True,
            scalar_bar_args={"title": "3D Warped Velocity Relief Surface (m/s)"},
        )
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_paraview_helicity_ribbons(self):
        """Render ParaView+ 3D Helicity Density (H = U . curl U) slice & helical stream ribbons."""
        vol = self._build_3d_solution_volume()
        origin, normal = self._get_cut_origin_and_normal()
        sliced = vol.slice(normal=normal, origin=origin)
        cmap = self._resolve_colormap("coolwarm")
        self.plotter.add_mesh(
            sliced,
            scalars="Helicity [m/s^2]",
            cmap=cmap,
            opacity=0.80,
            show_edges=self.chk_edges.isChecked(),
            show_scalar_bar=True,
            scalar_bar_args={"title": "3D Helicity Density H = U . curl(U) (m/s^2)"},
        )
        g = self.current_model.geometry
        L, H, W = g.length, g.height, g.depth
        for ys in np.linspace(H * 0.2, H * 0.8, 7):
            pts = np.column_stack([
                np.linspace(0.05 * L, 0.95 * L, 50),
                ys + 0.04 * H * np.sin(np.linspace(0.0, 4.0 * np.pi, 50)),
                np.full(50, 0.5 * W),
            ])
            ribbon = pv.lines_from_points(pts).sample(vol).ribbon(width=H * 0.018)
            self.plotter.add_mesh(
                ribbon,
                scalars="Helicity [m/s^2]",
                cmap=cmap,
                show_scalar_bar=False,
                opacity=0.92,
            )
        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#FFD54F", opacity=0.9)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_paraview_wall_shear_surface(self):
        """Render ParaView+ 3D Wall Shear Stress (tau_w) mapped onto wet boundary surfaces."""
        vol = self._build_3d_solution_volume()
        cmap = self._resolve_colormap("inferno")
        for p_name, p_mesh in self.patch_meshes.items():
            if p_name in ("frontAndBack", "inlet", "outlet"):
                continue
            sampled = p_mesh.sample(vol)
            self.plotter.add_mesh(
                sampled,
                scalars="Wall Shear Stress tau_w [Pa]",
                cmap=cmap,
                opacity=0.92,
                show_edges=self.chk_edges.isChecked(),
                show_scalar_bar=(p_name in ("bottomWall", "obstacle")),
                scalar_bar_args={"title": "3D Wall Shear Stress tau_w (Pa)"},
            )
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_paraview_vector_glyphs(self):
        """Render ParaView-style 3D velocity vector arrows (glyph filter) across the flow domain."""
        vol = self._build_3d_solution_volume()
        origin, normal = self._get_cut_origin_and_normal()
        sliced = vol.slice(normal=normal, origin=origin)
        # Subsample points so arrows are clean and legible
        stride = max(1, sliced.n_points // 140)
        pts_sub = sliced.extract_points(np.arange(0, sliced.n_points, stride))
        vmax = max(float(np.max(vol["Velocity [m/s]"])), 1e-3)
        scale_factor = (self.current_model.geometry.length * 0.085) / vmax
        glyphs = pts_sub.glyph(orient="U_vec", scale="Velocity [m/s]", factor=scale_factor)
        cmap = self._resolve_colormap("turbo")
        self.plotter.add_mesh(
            glyphs,
            scalars="Velocity [m/s]",
            cmap=cmap,
            show_scalar_bar=True,
            scalar_bar_args={"title": "3D Velocity Vector Glyphs (m/s)"},
        )
        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#FFD54F", opacity=0.85)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_streamlines(self):
        """Render velocity-colored 3D streamline tubes traced through the flow domain."""
        vol = self._build_3d_solution_volume()
        g = self.current_model.geometry
        L, H, W = g.length, g.height, g.depth

        n_seeds = 18
        y_seeds = np.linspace(H * 0.08, H * 0.92, n_seeds)
        cmap = self._resolve_colormap("turbo")

        for ys in y_seeds:
            pts = []
            cur_x = 0.02 * L
            cur_y = ys
            step = L / 80.0
            while cur_x < L:
                pts.append([cur_x, cur_y, W * 0.5])
                dx = cur_x - g.obstacle_x
                dy = cur_y - g.obstacle_y
                dist = np.sqrt(dx**2 + dy**2)
                vy = 0.0
                if g.obstacle_radius > 0 and dist < 2.5 * g.obstacle_radius:
                    vy = -0.5 * (dy / (dist + 1e-4)) * (g.obstacle_radius / (dist + 1e-4))
                cur_x += step
                cur_y = float(np.clip(cur_y + vy * step, 0.02 * H, 0.98 * H))

            line = pv.lines_from_points(np.array(pts))
            sampled = line.sample(vol)
            tube = sampled.tube(radius=H * 0.008)
            self.plotter.add_mesh(
                tube,
                scalars="Velocity [m/s]",
                cmap=cmap,
                show_scalar_bar=False,
                opacity=0.92,
            )

        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#FFD54F", opacity=0.9)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=1.5)

    def _display_paraview_oil_flow_streaklines(self):
        """Render wind-tunnel surface oil-flow streaklines & skin-friction tau_w over wetted walls and obstacles."""
        if not self.current_model or not self.domain_mesh:
            return
        vol = self._build_3d_solution_volume()
        PostProcessingEngine.enrich_volume_with_derived_fields(vol, self.current_model)
        cmap = self._resolve_colormap("inferno")

        # Color solid wall & obstacle patches by Wall Shear Stress tau_w [Pa]
        shown_bar = False
        for p_key in ("obstacle", "bottomWall", "stepWall"):
            if p_key in self.patch_meshes:
                surf = self.patch_meshes[p_key].sample(vol)
                self.plotter.add_mesh(
                    surf,
                    scalars="Wall Shear Stress tau_w [Pa]",
                    cmap=cmap,
                    show_scalar_bar=not shown_bar,
                    scalar_bar_args={"title": "Surface Skin Friction tau_w [Pa]"},
                    opacity=0.96,
                )
                shown_bar = True

        # Trace near-wall oil-film streaklines across the spanwise z-extent and obstacle wake
        g = self.current_model.geometry
        L, H, W = max(g.length, 0.1), max(g.height, 0.05), max(g.depth, 0.02)
        z_seeds = np.linspace(0.12 * W, 0.88 * W, 9)
        y_oil = min(0.04 * H + (g.step_height if g.domain_type == "backward_facing_step" else 0.0), 0.45 * H)
        for zs in z_seeds:
            pts = []
            cur_x = 0.03 * L
            cur_z = float(zs)
            step = L / 70.0
            while cur_x < 0.98 * L:
                pts.append([cur_x, y_oil, cur_z])
                dx = cur_x - g.obstacle_x
                dz = cur_z - 0.5 * W
                dist = float(np.hypot(dx, dz)) + 1e-4
                vz = 0.25 * (dz / dist) * (max(g.obstacle_radius, 0.02) / dist) if dist < 3.0 * max(g.obstacle_radius, 0.04) else 0.0
                cur_x += step
                cur_z = float(np.clip(cur_z + vz * step, 0.04 * W, 0.96 * W))
            streak = pv.lines_from_points(np.array(pts)).sample(vol)
            self.plotter.add_mesh(streak, color="#00E5FF", line_width=2.2, opacity=0.9)

        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=1.5)

    def _on_eval_custom_expr_clicked(self):
        if self.mode_combo.currentIndex() != 24:
            self.mode_combo.setCurrentIndex(24)
        else:
            self._refresh_active_filter()

    def _display_custom_expression_slice(self):
        """Evaluate user expression via AST sandbox and render orthogonal 3D slice."""
        if not self.current_model or not self.domain_mesh:
            return
        vol = self._build_3d_solution_volume()
        expr = self.expr_edit.text().strip() or "0.5 * rho * U**2 + p"
        try:
            FieldExpressionCalculator.evaluate_on_grid(vol, self.current_model, expr, "Custom Expression")
        except ValueError:
            FieldExpressionCalculator.evaluate_on_grid(vol, self.current_model, "0.5 * rho * U**2 + p", "Custom Expression")
            expr = "0.5 * rho * U**2 + p"

        origin, normal = self._get_cut_origin_and_normal()
        sliced = vol.slice(normal=normal, origin=origin)
        cmap = self._resolve_colormap("viridis")
        self.plotter.add_mesh(
            sliced,
            scalars="Custom Expression",
            cmap=cmap,
            show_edges=self.chk_edges.isChecked(),
            show_scalar_bar=True,
            scalar_bar_args={"title": f"Expr: {expr[:28]}"},
        )
        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#CFD8DC", opacity=0.65)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_adjoint_sensitivity_surface(self):
        """Render 3D Continuous Adjoint boundary normal sensitivity dJ/dn [Pa/m] + dead-zone iso-contours."""
        if not self.current_model or not self.domain_mesh:
            return
        vol = self._build_3d_solution_volume()
        AdjointSensitivityEngine.enrich_grid_with_adjoint_fields(vol, self.current_model)
        cmap = self._resolve_colormap("coolwarm")

        shown_bar = False
        for p_key in ("obstacle", "stepWall", "bottomWall", "topWall"):
            if p_key in self.patch_meshes:
                surf = self.patch_meshes[p_key].sample(vol)
                self.plotter.add_mesh(
                    surf,
                    scalars=AdjointSensitivityEngine.ARRAY_SHAPE_SENS,
                    cmap=cmap,
                    show_scalar_bar=not shown_bar,
                    scalar_bar_args={"title": "Adjoint Shape Sensitivity dJ/dn [Pa/m]"},
                    opacity=0.95 if p_key in ("obstacle", "stepWall") else 0.55,
                )
                shown_bar = True

        # Add mid-plane topological sensitivity slice for full-domain visibility
        origin, normal = self._get_cut_origin_and_normal()
        sliced = vol.slice(normal=normal, origin=origin)
        self.plotter.add_mesh(
            sliced,
            scalars=AdjointSensitivityEngine.ARRAY_TOPO_SENS,
            cmap="plasma",
            opacity=0.45,
            show_scalar_bar=False,
        )
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_pod_coherent_mode(self):
        """Render 3D Proper Orthogonal Decomposition (POD) Mode 1 coherent wavepackets."""
        if not self.current_model or not self.domain_mesh:
            return
        vol = self._build_3d_solution_volume()
        ReducedOrderModelEngine.run_pod_dmd_analysis(vol, self.current_model, n_snapshots=24, truncation_rank=4)
        cmap = self._resolve_colormap("coolwarm")

        origin, normal = self._get_cut_origin_and_normal()
        sliced = vol.slice(normal=normal, origin=origin)
        self.plotter.add_mesh(
            sliced,
            scalars=ReducedOrderModelEngine.ARRAY_POD_MODE_1,
            cmap=cmap,
            clim=[-1.0, 1.0],
            opacity=0.62,
            show_scalar_bar=True,
            scalar_bar_args={"title": "POD Spatial Mode 1 [-1, +1]"},
        )

        iso = vol.contour(isosurfaces=[-0.55, 0.55], scalars=ReducedOrderModelEngine.ARRAY_POD_MODE_1)
        if iso.n_points > 0:
            self.plotter.add_mesh(
                iso,
                scalars=ReducedOrderModelEngine.ARRAY_POD_MODE_1,
                cmap=cmap,
                clim=[-1.0, 1.0],
                opacity=0.88,
                show_scalar_bar=False,
            )
        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#FFD54F", opacity=0.90)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_amr_sensor(self):
        """Render 3D Adaptive Mesh Refinement (AMR) Hessian gradient indicator eta in [0, 1]."""
        if not self.current_model or not self.domain_mesh:
            return
        vol = self._build_3d_solution_volume()
        AdaptiveMeshRefinementEngine.compute_amr_sensor(vol, self.current_model)
        cmap = self._resolve_colormap("inferno")

        origin, normal = self._get_cut_origin_and_normal()
        sliced = vol.slice(normal=normal, origin=origin)
        self.plotter.add_mesh(
            sliced,
            scalars=AdaptiveMeshRefinementEngine.ARRAY_AMR_SENSOR,
            cmap=cmap,
            clim=[0.0, 1.0],
            show_edges=True,
            show_scalar_bar=True,
            scalar_bar_args={"title": "AMR Gradient Sensor eta [0-1]"},
        )

        ref_shell = vol.contour(isosurfaces=[0.38], scalars=AdaptiveMeshRefinementEngine.ARRAY_AMR_SENSOR)
        if ref_shell.n_points > 0:
            self.plotter.add_mesh(ref_shell, color="#00E5FF", style="wireframe", line_width=1.8, opacity=0.8)
        if "obstacle" in self.patch_meshes:
            self.plotter.add_mesh(self.patch_meshes["obstacle"], color="#FFD54F", opacity=0.9)
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def _display_mesh_quality(self, metric: str = "AspectRatio"):
        """Color mesh cells by geometric quality metrics (Aspect Ratio or Cell Volume)."""
        if not self.domain_mesh:
            return

        _, annotated = MeshQualityInspector.evaluate_mesh(self.domain_mesh)
        title = "Aspect Ratio" if metric == "AspectRatio" else "Cell Volume (m³)"
        default_cmap = "coolwarm" if metric == "AspectRatio" else "viridis"
        cmap = self._resolve_colormap(default_cmap)

        self.plotter.add_mesh(
            annotated,
            scalars=metric,
            cmap=cmap,
            show_edges=True,
            show_scalar_bar=True,
            scalar_bar_args={"title": title}
        )
        self.plotter.add_mesh(self.domain_mesh.outline(), color="white", line_width=2)

    def view_isometric(self):
        """Set 3D camera to isometric view."""
        self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.plotter.render()

    def view_xy(self):
        """Set camera to XY front plane."""
        self.plotter.view_xy()
        self.plotter.reset_camera()
        self.plotter.render()

    def view_xz(self):
        """Set camera to XZ top/bottom plane."""
        self.plotter.view_xz()
        self.plotter.reset_camera()
        self.plotter.render()

    def view_yz(self):
        """Set camera to YZ side plane."""
        self.plotter.view_yz()
        self.plotter.reset_camera()
        self.plotter.render()

    def reset_camera(self):
        """Refocus the 3D camera to fit the full bounding box."""
        self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.plotter.render()

    def save_screenshot(self, filepath: Path) -> Path:
        """Render and save a PNG screenshot of the 3D viewport."""
        filepath = Path(filepath)
        self.plotter.screenshot(str(filepath))
        return filepath

    def export_vtk_volume(self, filepath: Path) -> Path:
        """Export the full 3D volumetric solution dataset to a VTK file (.vtk)."""
        filepath = Path(filepath)
        vol = self._build_3d_solution_volume()
        vol.save(str(filepath))
        return filepath

    def export_screenshot_dialog(self):
        """Prompt user to save a PNG screenshot of the current 3D view."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Save 3D Viewport Screenshot", "openfoam_studio_view.png", "PNG Images (*.png)"
        )
        if path:
            self.save_screenshot(Path(path))

    def export_vtk_dialog(self):
        """Prompt user to export the 3D volumetric solution grid to VTK."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export 3D Solution Volume to VTK", "openfoam_studio_volume.vtk", "VTK Files (*.vtk)"
        )
        if path:
            self.export_vtk_volume(Path(path))
