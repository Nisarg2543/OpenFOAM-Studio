"""Context-sensitive Property Settings Panel with Engineering Unit Support."""

from typing import Optional
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLineEdit, QComboBox,
    QDoubleSpinBox, QSpinBox, QLabel, QGroupBox, QScrollArea, QPushButton, QCheckBox
)
from PySide6.QtCore import Signal

from openfoam_studio.models.case_model import (
    CaseModel, BoundaryCondition, BoundaryType, TurbulenceModelType, SolverType
)
from openfoam_studio.core.units import Units, UnitCategory
from openfoam_studio.core.commands import (
    CommandStack, ModifyBoundaryCommand, ModifyFluidCommand, ModifyAttributeCommand
)
from openfoam_studio.core.benchmarks import BenchmarkSuite
from openfoam_studio.core.materials import MaterialLibrary


class PropertyPanel(QWidget):
    """Dynamic inspector panel that shows settings for the selected tree node or patch."""

    model_modified = Signal()

    def __init__(self, parent: Optional[QWidget] = None, command_stack: Optional[CommandStack] = None):
        super().__init__(parent)
        self.current_model: Optional[CaseModel] = None
        self.command_stack = command_stack or CommandStack()
        self.active_category: str = "none"
        self.active_key: str = "none"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        # Title bar
        self.title_label = QLabel("Settings")
        self.title_label.setStyleSheet("font-weight: bold; font-size: 13px; color: #FFF; padding-bottom: 4px;")
        layout.addWidget(self.title_label)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        self.container = QWidget()
        self.container_layout = QVBoxLayout(self.container)
        self.container_layout.setContentsMargins(0, 0, 0, 0)

        self.scroll.setWidget(self.container)
        layout.addWidget(self.scroll)

    def set_model(self, model: CaseModel):
        self.current_model = model

    def show_node_properties(self, category: str, key: str):
        """Re-render the property panel for the selected node."""
        self.active_category = category
        self.active_key = key

        while self.container_layout.count():
            item = self.container_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

        if not self.current_model:
            return

        if category == "boundary":
            self._build_boundary_panel(key)
        elif category == "fluid":
            self._build_fluid_panel()
        elif category == "turbulence":
            self._build_turbulence_panel()
        elif category == "geometry":
            self._build_geometry_panel()
        elif category == "mesh":
            self._build_mesh_panel()
        elif category == "multiphysics":
            self._build_multiphysics_panel(key)
        elif category == "solver":
            self._build_solver_panel()
        else:
            self.title_label.setText("Case Overview")
            lbl = QLabel(f"Project: {self.current_model.case_name}\nStatus: Ready to mesh & solve.")
            lbl.setStyleSheet("color: #AAA;")
            self.container_layout.addWidget(lbl)
            self.container_layout.addStretch()

    def _apply_attr(self, target_obj, attr_name: str, value, label: str = ""):
        """Apply a reversible property edit through CommandStack and emit model_modified."""
        if getattr(target_obj, attr_name) == value:
            return
        cmd = ModifyAttributeCommand(target_obj, attr_name, value, label or f"Set {attr_name}")
        self.command_stack.execute(cmd)
        self.model_modified.emit()

    def _build_boundary_panel(self, patch_name: str):
        bc = self.current_model.boundaries.get(patch_name)
        if not bc:
            return

        self.title_label.setText(f"Boundary: {patch_name}")
        box = QGroupBox("Patch Parameters")
        form = QFormLayout(box)

        # Type selector
        type_combo = QComboBox()
        for btype in BoundaryType:
            type_combo.addItem(btype.value, btype)
        type_combo.setCurrentText(bc.btype.value)

        def on_type_changed(idx):
            self._apply_attr(bc, "btype", type_combo.currentData(), f"Set {patch_name} Type")
            self._build_boundary_panel(patch_name)
        type_combo.currentIndexChanged.connect(on_type_changed)
        form.addRow("Type:", type_combo)

        # Thermal temperature control (Kelvin) for isothermalWall & velocityInlet
        if bc.btype in [BoundaryType.ISOTHERMAL_WALL, BoundaryType.VELOCITY_INLET, BoundaryType.PRESSURE_OUTLET]:
            t_spin = QDoubleSpinBox()
            t_spin.setRange(50.0, 4000.0)
            t_spin.setSingleStep(5.0)
            t_spin.setValue(bc.temperature)
            t_spin.setSuffix(" K")
            t_spin.valueChanged.connect(lambda v: self._apply_attr(bc, "temperature", float(v), f"Set {patch_name} T"))
            form.addRow("Temperature (T):", t_spin)

        # Velocity controls with Unit Converter dropdown
        if bc.btype in [BoundaryType.VELOCITY_INLET, BoundaryType.PRESSURE_OUTLET, BoundaryType.MOVING_WALL]:
            for axis_idx, axis_name in enumerate(["Ux", "Uy"]):
                row = QHBoxLayout()
                spin = QDoubleSpinBox()
                spin.setRange(-2000.0, 2000.0)
                spin.setValue(bc.velocity[axis_idx])

                u_unit = QComboBox()
                u_unit.addItems(Units.available_units(UnitCategory.VELOCITY))

                def make_u_handler(a_idx=axis_idx, sp=spin, unit_cb=u_unit):
                    def on_val_change():
                        si_val = Units.to_si(sp.value(), unit_cb.currentText(), UnitCategory.VELOCITY)
                        self._update_velocity(bc, a_idx, si_val)
                    return on_val_change

                handler = make_u_handler()
                spin.valueChanged.connect(handler)
                u_unit.currentIndexChanged.connect(handler)

                row.addWidget(spin)
                row.addWidget(u_unit)
                form.addRow(f"Velocity {axis_name}:", row)

        # Pressure controls with Unit Converter dropdown
        if bc.btype == BoundaryType.PRESSURE_OUTLET:
            row_p = QHBoxLayout()
            p_spin = QDoubleSpinBox()
            p_spin.setRange(-1e8, 1e8)
            p_spin.setValue(bc.pressure)

            p_unit = QComboBox()
            p_unit.addItems(Units.available_units(UnitCategory.PRESSURE))

            def on_p_change():
                si_p = Units.to_si(p_spin.value(), p_unit.currentText(), UnitCategory.PRESSURE)
                bc.pressure = si_p
                self.model_modified.emit()

            p_spin.valueChanged.connect(on_p_change)
            p_unit.currentIndexChanged.connect(on_p_change)

            row_p.addWidget(p_spin)
            row_p.addWidget(p_unit)
            form.addRow("Pressure (p):", row_p)

        # Turbulence inlet specs
        if bc.btype == BoundaryType.VELOCITY_INLET:
            turb_box = QGroupBox("Inlet Turbulence")
            turb_form = QFormLayout(turb_box)

            ti_spin = QDoubleSpinBox()
            ti_spin.setRange(0.001, 0.50)
            ti_spin.setSingleStep(0.01)
            ti_spin.setValue(bc.turbulent_intensity)
            ti_spin.setSuffix(" (5%)")
            ti_spin.valueChanged.connect(lambda v: setattr(bc, "turbulent_intensity", v))
            turb_form.addRow("Intensity (I):", ti_spin)

            tl_spin = QDoubleSpinBox()
            tl_spin.setRange(0.0001, 10.0)
            tl_spin.setValue(bc.turbulent_length_scale)
            tl_spin.setSuffix(" m")
            tl_spin.valueChanged.connect(lambda v: setattr(bc, "turbulent_length_scale", v))
            turb_form.addRow("Length scale (L):", tl_spin)

            self.container_layout.addWidget(turb_box)

        self.container_layout.addWidget(box)
        self.container_layout.addStretch()

    def _update_velocity(self, bc: BoundaryCondition, index: int, val: float):
        vel = list(bc.velocity)
        vel[index] = val
        new_vel = (vel[0], vel[1], vel[2])
        self._apply_attr(bc, "velocity", new_vel, f"Set {bc.name} Velocity")

    def _build_fluid_panel(self):
        self.title_label.setText("Fluid & Material Properties")
        fluid = self.current_model.fluid

        # Phase 10: Searchable Engineering Material & Fluid Library (28 Media)
        lib_box = QGroupBox("Engineering Material & Fluid Library (28 Media)")
        lib_layout = QVBoxLayout(lib_box)

        filter_row = QHBoxLayout()
        self.mat_cat_combo = QComboBox()
        self.mat_cat_combo.addItems(["All", "Gas", "Liquid", "Liquid Metal", "Biofluid", "Solid"])
        filter_row.addWidget(self.mat_cat_combo)

        self.mat_search_edit = QLineEdit()
        self.mat_search_edit.setPlaceholderText("Search (e.g. GaInSn, Blood, H2, Copper)...")
        filter_row.addWidget(self.mat_search_edit)
        lib_layout.addLayout(filter_row)

        self.material_combo = QComboBox()
        lib_layout.addWidget(self.material_combo)

        def refresh_material_choices():
            q = self.mat_search_edit.text()
            cat = self.mat_cat_combo.currentText()
            matches = MaterialLibrary.search(query=q, category=cat)
            self.material_combo.clear()
            for spec in matches:
                self.material_combo.addItem(f"[{spec.category}] {spec.name}", spec.key)

        self.mat_search_edit.textChanged.connect(lambda _: refresh_material_choices())
        self.mat_cat_combo.currentIndexChanged.connect(lambda _: refresh_material_choices())
        refresh_material_choices()

        self.btn_apply_material = QPushButton("Apply Selected Material to Study")
        self.btn_apply_material.clicked.connect(self._apply_selected_material)
        lib_layout.addWidget(self.btn_apply_material)
        self.container_layout.addWidget(lib_box)

        box = QGroupBox(f"Active Fluid Medium: {fluid.name}")
        form = QFormLayout(box)

        nu_spin = QDoubleSpinBox()
        nu_spin.setDecimals(8)
        nu_spin.setRange(1e-8, 1.0)
        nu_spin.setValue(fluid.kinematic_viscosity)
        nu_spin.setSuffix(" m²/s")
        nu_spin.valueChanged.connect(lambda v: self._apply_attr(fluid, "kinematic_viscosity", float(v), "Set Viscosity nu"))
        form.addRow("Kinematic Viscosity (ν):", nu_spin)

        rho_spin = QDoubleSpinBox()
        rho_spin.setRange(0.01, 20000.0)
        rho_spin.setValue(fluid.density)
        rho_spin.setSuffix(" kg/m³")
        rho_spin.valueChanged.connect(lambda v: self._apply_attr(fluid, "density", float(v), "Set Density rho"))
        form.addRow("Density (ρ):", rho_spin)

        pr_spin = QDoubleSpinBox()
        pr_spin.setDecimals(4)
        pr_spin.setRange(0.001, 20000.0)
        pr_spin.setValue(fluid.prandtl_number)
        pr_spin.valueChanged.connect(lambda v: self._apply_attr(fluid, "prandtl_number", float(v), "Set Prandtl Pr"))
        form.addRow("Prandtl Number (Pr):", pr_spin)

        self.container_layout.addWidget(box)
        self.container_layout.addStretch()

    def _apply_selected_material(self):
        if not self.current_model or not hasattr(self, "material_combo"):
            return
        mat_key = self.material_combo.currentData()
        if not mat_key:
            return
        MaterialLibrary.apply_to_model(self.current_model, mat_key)
        self.model_modified.emit()
        self.show_node_properties("fluid", "properties")

    def _build_turbulence_panel(self):
        self.title_label.setText("Turbulence Model")
        box = QGroupBox("Model Selection")
        form = QFormLayout(box)

        combo = QComboBox()
        for model in TurbulenceModelType:
            combo.addItem(model.value, model)
        combo.setCurrentText(self.current_model.turbulence_model.value)

        def on_turb_change(idx):
            self._apply_attr(self.current_model, "turbulence_model", combo.currentData(), "Set Turbulence Model")
        combo.currentIndexChanged.connect(on_turb_change)

        form.addRow("Model Type:", combo)
        self.container_layout.addWidget(box)
        self.container_layout.addStretch()

    def _build_geometry_panel(self):
        self.title_label.setText("Domain Geometry")
        geom = self.current_model.geometry

        topo_box = QGroupBox("Parametric Domain Topology")
        topo_form = QFormLayout(topo_box)

        domain_types = [
            ("channel_with_obstacle", "External Bluff Body: Cylinder Crossflow"),
            ("naca_airfoil", "Aerospace: NACA 0012 Wing / Airfoil"),
            ("ahmed_body", "Automotive: 3D Ahmed Ground Vehicle Body"),
            ("backward_facing_step", "Internal Separated: Backward-Facing Step (pitzDaily)"),
            ("venturi_nozzle", "Propulsion / Fluidics: Converging-Diverging Venturi Nozzle"),
            ("t_junction_mixer", "Chemical / Process: 3D T-Junction Pipe Mixer"),
            ("heatsink_cooling", "Electronics Thermal: Finned Heat Sink Channel"),
            ("supersonic_wedge", "Compressible Gas Dynamics: Supersonic Compression Wedge"),
            ("square_cavity", "Fundamental CFD: 2D/3D Lid-Driven Cavity"),
            ("poiseuille_channel", "Internal Duct: Planar Poiseuille Channel"),
            ("buoyant_cavity", "Natural Convection: Differentially Heated Cavity"),
            ("dam_break_cavity", "Multiphase VOF: Free-Surface Dam Break"),
            ("porous_plug_channel", "Porous Media (fvOptions): Catalytic Converter / Packed Bed"),
            ("rotating_mrf_mixer", "Turbomachinery (MRF): 4-Blade Rotating Impeller Vessel"),
            ("cyclone_swirl_separator", "Industrial Separation: 3D Cyclone Swirl Separator"),
            ("double_pipe_exchanger", "Thermal Engineering: Shell & Tube Counter-Flow Heat Exchanger"),
            ("lagrangian_particle_channel", "Discrete Phase (DPM): Lagrangian Particle Impactor Channel"),
            ("cavitating_hydrofoil", "Marine & Hydraulics: Cavitating Hydrofoil (Schnerr-Sauer)"),
            ("acoustic_prism_channel", "Aeroacoustics (Curle): Dipole Vortex-Shedding Sound"),
            ("dynamic_pitching_foil", "Dynamic Mesh (6-DoF/AMI): Oscillating Pitching Wing"),
            ("flameholder_combustor", "Reacting Combustion: Premixed Bluff-Body Flameholder"),
            ("mhd_hartmann_channel", "Magnetohydrodynamics (MHD): Hartmann Liquid-Metal Duct"),
            ("radiative_furnace_enclosure", "Thermal Radiation (P1): High-Temp Furnace Enclosure"),
            ("non_newtonian_stenosis", "Biofluid / Rheology: Non-Newtonian Arterial Stenosis (Bird-Carreau)"),
            ("delaval_rocket_nozzle", "Rocket Propulsion: Supersonic De Laval Nozzle (M=2.2)"),
            ("wind_turbine_actuator", "Renewable Energy: Wind Turbine Actuator Disk (Betz Limit)"),
            ("cht_cold_plate", "Multi-Region CHT: Fluid-Solid Aluminum Cold Plate"),
            ("fsi_cantilever_channel", "Fluid-Structure Interaction (FSI): Elastic Cantilever Flap"),
            ("species_plume_channel", "Environmental CFD: Passive Scalar Dispersion Plume (0/s)"),
            ("overset_settling_column", "Overset / Chimera Mesh: Hydrodynamic Settling Cylinder"),
        ]

        dtype_combo = QComboBox()
        current_idx = 0
        for i, (dtype_key, dtype_label) in enumerate(domain_types):
            dtype_combo.addItem(dtype_label, dtype_key)
            if dtype_key == geom.domain_type:
                current_idx = i
        dtype_combo.setCurrentIndex(current_idx)

        def on_dtype_changed(idx):
            new_dtype = dtype_combo.currentData()
            BenchmarkSuite.apply_domain_preset(self.current_model, new_dtype)
            self.model_modified.emit()
            self.show_node_properties("geometry", "domain")

        dtype_combo.currentIndexChanged.connect(on_dtype_changed)
        topo_form.addRow("Geometry Preset:", dtype_combo)
        self.container_layout.addWidget(topo_box)

        box = QGroupBox("Bounding Box & Parametric Dimensions")
        form = QFormLayout(box)

        l_spin = QDoubleSpinBox()
        l_spin.setRange(0.1, 100.0)
        l_spin.setSingleStep(0.1)
        l_spin.setValue(geom.length)
        l_spin.setSuffix(" m")
        l_spin.valueChanged.connect(lambda v: self._update_geom("length", v))
        form.addRow("Domain Length (X):", l_spin)

        h_spin = QDoubleSpinBox()
        h_spin.setRange(0.05, 50.0)
        h_spin.setSingleStep(0.05)
        h_spin.setValue(geom.height)
        h_spin.setSuffix(" m")
        h_spin.valueChanged.connect(lambda v: self._update_geom("height", v))
        form.addRow("Domain Height (Y):", h_spin)

        d_spin = QDoubleSpinBox()
        d_spin.setRange(0.01, 20.0)
        d_spin.setSingleStep(0.02)
        d_spin.setValue(geom.depth)
        d_spin.setSuffix(" m")
        d_spin.valueChanged.connect(lambda v: self._update_geom("depth", v))
        form.addRow("Domain Depth (Z):", d_spin)

        if geom.domain_type in ("channel_with_obstacle", "acoustic_prism_channel", "flameholder_combustor"):
            r_spin = QDoubleSpinBox()
            r_spin.setRange(0.0, 10.0)
            r_spin.setSingleStep(0.01)
            r_spin.setValue(geom.obstacle_radius)
            r_spin.setSuffix(" m")
            r_spin.valueChanged.connect(lambda v: self._update_geom("obstacle_radius", v))
            form.addRow("Obstacle Half-Width / Radius:", r_spin)
        elif geom.domain_type in ("naca_airfoil", "cavitating_hydrofoil", "dynamic_pitching_foil"):
            c_spin = QDoubleSpinBox()
            c_spin.setRange(0.05, 5.0)
            c_spin.setSingleStep(0.05)
            c_spin.setValue(geom.airfoil_chord)
            c_spin.setSuffix(" m")
            c_spin.valueChanged.connect(lambda v: self._update_geom("airfoil_chord", v))
            form.addRow("Foil Chord (c):", c_spin)

            aoa_spin = QDoubleSpinBox()
            aoa_spin.setRange(-25.0, 25.0)
            aoa_spin.setSingleStep(1.0)
            aoa_spin.setValue(geom.airfoil_aoa_deg)
            aoa_spin.setSuffix(" deg")
            aoa_spin.valueChanged.connect(lambda v: self._update_geom("airfoil_aoa_deg", v))
            form.addRow("Angle of Attack (α):", aoa_spin)
        elif geom.domain_type == "ahmed_body":
            sl_spin = QDoubleSpinBox()
            sl_spin.setRange(5.0, 40.0)
            sl_spin.setSingleStep(2.5)
            sl_spin.setValue(geom.ahmed_slant_deg)
            sl_spin.setSuffix(" deg")
            sl_spin.valueChanged.connect(lambda v: self._update_geom("ahmed_slant_deg", v))
            form.addRow("Rear Slant Angle (φ):", sl_spin)
        elif geom.domain_type == "backward_facing_step":
            sh_spin = QDoubleSpinBox()
            sh_spin.setRange(0.02, 2.0)
            sh_spin.setSingleStep(0.02)
            sh_spin.setValue(geom.step_height)
            sh_spin.setSuffix(" m")
            sh_spin.valueChanged.connect(lambda v: self._update_geom("step_height", v))
            form.addRow("Step Height (H):", sh_spin)
        elif geom.domain_type in ("venturi_nozzle", "non_newtonian_stenosis", "delaval_rocket_nozzle"):
            tr_spin = QDoubleSpinBox()
            tr_spin.setRange(0.20, 0.90)
            tr_spin.setSingleStep(0.05)
            tr_spin.setValue(geom.throat_ratio)
            tr_spin.valueChanged.connect(lambda v: self._update_geom("throat_ratio", v))
            form.addRow("Throat / Stenosis Area Ratio:", tr_spin)
        elif geom.domain_type == "t_junction_mixer":
            bw_spin = QDoubleSpinBox()
            bw_spin.setRange(0.04, 1.0)
            bw_spin.setSingleStep(0.02)
            bw_spin.setValue(geom.branch_width)
            bw_spin.setSuffix(" m")
            bw_spin.valueChanged.connect(lambda v: self._update_geom("branch_width", v))
            form.addRow("Branch Pipe Diameter:", bw_spin)
        elif geom.domain_type == "heatsink_cooling":
            nf_spin = QSpinBox()
            nf_spin.setRange(2, 10)
            nf_spin.setValue(geom.num_fins)
            nf_spin.valueChanged.connect(lambda v: self._update_geom("num_fins", v))
            form.addRow("Number of Cooling Fins:", nf_spin)
        elif geom.domain_type == "supersonic_wedge":
            wa_spin = QDoubleSpinBox()
            wa_spin.setRange(2.0, 25.0)
            wa_spin.setSingleStep(1.0)
            wa_spin.setValue(geom.wedge_angle_deg)
            wa_spin.setSuffix(" deg")
            wa_spin.valueChanged.connect(lambda v: self._update_geom("wedge_angle_deg", v))
            form.addRow("Compression Ramp Angle (θ):", wa_spin)

        self.container_layout.addWidget(box)

        # Phase 7: 3D Multi-Body CSG Scene Composer
        csg_box = QGroupBox("3D Multi-Body CSG Scene Composer")
        csg_layout = QVBoxLayout(csg_box)
        count_lbl = QLabel(f"Custom 3D Bodies in Domain: {len(geom.custom_bodies)}")
        count_lbl.setStyleSheet("color: #00E5FF; font-weight: bold;")
        csg_layout.addWidget(count_lbl)

        row1 = QHBoxLayout()
        for shape_key, btn_label in [
            ("cylinder", "+ Cylinder"),
            ("box", "+ Box Baffle"),
            ("sphere", "+ Sphere"),
            ("cone", "+ Cone"),
        ]:
            btn_add = QPushButton(btn_label)
            btn_add.clicked.connect(lambda checked=False, sk=shape_key: self._add_csg_body(sk))
            row1.addWidget(btn_add)
        csg_layout.addLayout(row1)

        if geom.custom_bodies:
            btn_clear = QPushButton("Clear Custom Bodies")
            btn_clear.clicked.connect(self._clear_csg_bodies)
            csg_layout.addWidget(btn_clear)

        self.container_layout.addWidget(csg_box)
        self.container_layout.addStretch()

    def _add_csg_body(self, shape: str):
        if not self.current_model:
            return
        self.current_model.add_custom_csg_body(shape)
        self.model_modified.emit()
        self.show_node_properties("geometry", "domain")

    def _clear_csg_bodies(self):
        if not self.current_model:
            return
        self.current_model.clear_custom_csg_bodies()
        self.model_modified.emit()
        self.show_node_properties("geometry", "domain")

    def _update_geom(self, field: str, value: float):
        self._apply_attr(self.current_model.geometry, field, value, f"Edit Geometry {field}")

    def _build_mesh_panel(self):
        """Docked Mesh Configuration, Grading, Prism Boundary Layers & Wake Refinement Studio."""
        self.title_label.setText("Mesh & Refinement Studio")
        geom = self.current_model.geometry
        bl = geom.boundary_layers
        rbox = geom.refinement_box

        # 1. Structured blockMesh Resolution & Grading
        bm_box = QGroupBox("Structured blockMesh Resolution & Grading")
        bm_form = QFormLayout(bm_box)
        for attr, lbl, lo, hi in [
            ("mesh_cells_x", "Cells X (Nx):", 4, 800),
            ("mesh_cells_y", "Cells Y (Ny):", 4, 800),
            ("mesh_cells_z", "Cells Z (Nz):", 1, 400),
        ]:
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(getattr(geom, attr)))
            sp.valueChanged.connect(lambda v, a=attr: self._apply_attr(geom, a, int(v), f"Set {a}"))
            bm_form.addRow(lbl, sp)

        for attr, lbl in [
            ("grading_x", "Expansion Grading Rx:"),
            ("grading_y", "Expansion Grading Ry:"),
            ("grading_z", "Expansion Grading Rz:"),
        ]:
            dsp = QDoubleSpinBox()
            dsp.setRange(0.05, 50.0)
            dsp.setSingleStep(0.1)
            dsp.setValue(float(getattr(geom, attr)))
            dsp.valueChanged.connect(lambda v, a=attr: self._apply_attr(geom, a, float(v), f"Set {a}"))
            bm_form.addRow(lbl, dsp)
        self.container_layout.addWidget(bm_box)

        # 2. Viscous Boundary Layer Inflation (y+)
        bl_box = QGroupBox("Viscous Prism Layers (y+ Inflation)")
        bl_form = QFormLayout(bl_box)
        chk_bl = QCheckBox("Enable Boundary Layer Inflation")
        chk_bl.setChecked(bl.enabled)
        chk_bl.toggled.connect(lambda v: self._apply_attr(bl, "enabled", bool(v), "Toggle Prism Layers"))
        bl_form.addRow(chk_bl)

        yp_sp = QDoubleSpinBox()
        yp_sp.setRange(0.1, 300.0)
        yp_sp.setValue(bl.target_yplus)
        yp_sp.valueChanged.connect(lambda v: self._apply_attr(bl, "target_yplus", float(v), "Set Target y+"))
        bl_form.addRow("Target y+:", yp_sp)

        nl_sp = QSpinBox()
        nl_sp.setRange(1, 25)
        nl_sp.setValue(bl.num_layers)
        nl_sp.valueChanged.connect(lambda v: self._apply_attr(bl, "num_layers", int(v), "Set Layer Count"))
        bl_form.addRow("Prism Layers:", nl_sp)
        self.container_layout.addWidget(bl_box)

        # 3. snappyHexMesh 3D Wake Refinement Box
        ref_box = QGroupBox("snappyHexMesh 3D Wake Refinement Box")
        ref_form = QFormLayout(ref_box)
        chk_ref = QCheckBox("Enable Wake Refinement Region")
        chk_ref.setChecked(rbox.enabled)
        chk_ref.toggled.connect(lambda v: self._apply_attr(rbox, "enabled", bool(v), "Toggle Wake Refinement"))
        ref_form.addRow(chk_ref)

        lvl_sp = QSpinBox()
        lvl_sp.setRange(1, 6)
        lvl_sp.setValue(rbox.refinement_level)
        lvl_sp.valueChanged.connect(lambda v: self._apply_attr(rbox, "refinement_level", int(v), "Set Refinement Level"))
        ref_form.addRow("Refinement Level:", lvl_sp)

        xmax_sp = QDoubleSpinBox()
        xmax_sp.setRange(0.05, 100.0)
        xmax_sp.setValue(rbox.max_pt[0])
        xmax_sp.setSuffix(" m")
        xmax_sp.valueChanged.connect(
            lambda v: self._apply_attr(rbox, "max_pt", (float(v), rbox.max_pt[1], rbox.max_pt[2]), "Set Wake Box Xmax")
        )
        ref_form.addRow("Wake Box Xmax:", xmax_sp)

        self.container_layout.addWidget(ref_box)
        self.container_layout.addStretch()

    def _build_multiphysics_panel(self, sub_key: str):
        """Docked Multiphysics Sub-Model Inspector covering all 16 OpenFOAM physics extensions."""
        import dataclasses
        m = self.current_model
        sub_names = [
            ("multiphase", "VOF Multiphase (interFoam)"),
            ("porous_media", "Porous Media (Darcy-Forchheimer)"),
            ("mrf_rotation", "MRF Rotating Impeller"),
            ("lagrangian_cloud", "Lagrangian Particle Cloud"),
            ("cavitation", "Schnerr-Sauer Cavitation"),
            ("acoustics", "Curle Aeroacoustics"),
            ("dynamic_mesh", "Dynamic Oscillating Mesh"),
            ("combustion", "Premixed Flameholder Combustion"),
            ("mhd", "MHD Hartmann Liquid Metal"),
            ("radiation", "P1 Thermal Radiation"),
            ("non_newtonian", "Bird-Carreau Non-Newtonian"),
            ("actuator_disk", "Wind Turbine Actuator Disk"),
            ("cht_multiregion", "Multi-Region CHT Solid"),
            ("fsi", "FSI Elastic Cantilever Flap"),
            ("species_transport", "Passive Scalar Plume (0/s)"),
            ("overset_mesh", "Overset Chimera Mesh"),
        ]
        active_sub = sub_key if any(k == sub_key for k, _ in sub_names) else "porous_media"
        self.title_label.setText("Multiphysics Sub-Models")

        sel_box = QGroupBox("Select Multiphysics Module")
        sel_layout = QFormLayout(sel_box)
        mp_combo = QComboBox()
        cur_idx = 0
        for idx, (k, lbl) in enumerate(sub_names):
            mp_combo.addItem(lbl, k)
            if k == active_sub:
                cur_idx = idx
        mp_combo.setCurrentIndex(cur_idx)
        mp_combo.currentIndexChanged.connect(
            lambda _: self.show_node_properties("multiphysics", mp_combo.currentData())
        )
        sel_layout.addRow("Sub-Model:", mp_combo)
        self.container_layout.addWidget(sel_box)

        sub_obj = getattr(m, active_sub)
        param_box = QGroupBox(f"Parameters: {active_sub}")
        p_form = QFormLayout(param_box)

        for f in dataclasses.fields(sub_obj):
            val = getattr(sub_obj, f.name)
            if isinstance(val, bool):
                chk = QCheckBox("Enabled")
                chk.setChecked(val)
                chk.toggled.connect(
                    lambda v, fn=f.name: self._apply_attr(sub_obj, fn, bool(v), f"Toggle {active_sub}.{fn}")
                )
                p_form.addRow(f"{f.name}:", chk)
            elif isinstance(val, int):
                isp = QSpinBox()
                isp.setRange(0, 10_000_000)
                isp.setValue(val)
                isp.valueChanged.connect(
                    lambda v, fn=f.name: self._apply_attr(sub_obj, fn, int(v), f"Set {active_sub}.{fn}")
                )
                p_form.addRow(f"{f.name}:", isp)
            elif isinstance(val, float):
                dsp = QDoubleSpinBox()
                dsp.setDecimals(6)
                dsp.setRange(-1e12, 1e15)
                dsp.setValue(val)
                dsp.valueChanged.connect(
                    lambda v, fn=f.name: self._apply_attr(sub_obj, fn, float(v), f"Set {active_sub}.{fn}")
                )
                p_form.addRow(f"{f.name}:", dsp)
            elif isinstance(val, str):
                le = QLineEdit(val)
                le.editingFinished.connect(
                    lambda editor=le, fn=f.name: self._apply_attr(sub_obj, fn, editor.text(), f"Set {active_sub}.{fn}")
                )
                p_form.addRow(f"{f.name}:", le)

        self.container_layout.addWidget(param_box)
        self.container_layout.addStretch()

    def _build_solver_panel(self):
        self.title_label.setText("Study & Solvers")
        box = QGroupBox("OpenFOAM Solver Settings")
        form = QFormLayout(box)

        sol = self.current_model.solver_settings

        solver_combo = QComboBox()
        for s in SolverType:
            solver_combo.addItem(s.value, s)
        solver_combo.setCurrentText(sol.solver.value)
        solver_combo.currentIndexChanged.connect(
            lambda idx: self._apply_attr(sol, "solver", solver_combo.currentData(), "Set Solver")
        )
        form.addRow("Solver:", solver_combo)

        iter_spin = QSpinBox()
        iter_spin.setRange(10, 100000)
        iter_spin.setValue(int(sol.end_time))
        iter_spin.valueChanged.connect(lambda v: self._apply_attr(sol, "end_time", float(v), "Set End Time"))
        form.addRow("Iterations / End Time:", iter_spin)

        tol_spin = QDoubleSpinBox()
        tol_spin.setDecimals(6)
        tol_spin.setRange(1e-8, 0.1)
        tol_spin.setValue(sol.convergence_tolerance_p)
        tol_spin.valueChanged.connect(lambda v: self._apply_attr(sol, "convergence_tolerance_p", float(v), "Set Tolerance p"))
        form.addRow("Convergence Tol (p):", tol_spin)

        # Parallel Decomposition (MPI)
        import os
        max_cores = os.cpu_count() or 16
        cores_spin = QSpinBox()
        cores_spin.setRange(1, max_cores)
        cores_spin.setValue(sol.num_processors)
        cores_spin.setSuffix(f" Cores (Max {max_cores})")
        cores_spin.valueChanged.connect(lambda v: self._apply_attr(sol, "num_processors", int(v), "Set MPI Cores"))
        form.addRow("Parallel MPI Processors:", cores_spin)

        self.container_layout.addWidget(box)
        self.container_layout.addStretch()
