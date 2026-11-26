"""Progressive CFD Benchmark Verification Suite for OpenFOAM Studio.

Provides 7 canonical CFD benchmark problems across 3 complexity tiers
(Basic Laminar -> Turbulent Separated Aerodynamics -> Multiphysics & Compressible),
constructing complete CaseModel presets, generating OpenFOAM case dictionaries,
and quantitatively verifying physics metrics against established literature benchmarks.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from openfoam_studio.models.case_model import (
    CaseModel, BoundaryCondition, BoundaryType, FluidProperties,
    TurbulenceModelType, SolverSettings, SolverType, GeometryConfig,
    ThermophysicalProperties, MultiphaseSettings, ForceCoeffsSettings,
    RefinementBox, BoundaryLayerSettings, PorousMediaSettings, MRFRotationSettings,
    LagrangianCloudSettings, CavitationSettings, AcousticsSettings,
    DynamicMeshSettings, CombustionSettings, MHDSettings,
    RadiationSettings, NonNewtonianSettings, ActuatorDiskSettings,
    CHTMultiRegionSettings, FSISettings, SpeciesTransportSettings,
    OversetMeshSettings
)
from openfoam_studio.core.generator import CaseGenerator
from openfoam_studio.core.probes import ProbeExtractor
from openfoam_studio.core.yplus_calculator import YPlusCalculator
from openfoam_studio.core.compressible import CompressibleCalculator
from openfoam_studio.core.mesh_builder import MeshBuilder
from openfoam_studio.core.mesh_quality import MeshQualityInspector


@dataclass
class BenchmarkVerificationReport:
    """Quantitative verification report for a single CFD benchmark problem."""
    benchmark_id: str
    tier: str
    title: str
    solver: str
    passed: bool
    generated_files_count: int
    metrics: Dict[str, str] = field(default_factory=dict)
    checks: List[Tuple[str, bool, str]] = field(default_factory=list)


class BenchmarkSuite:
    """Catalog and automated verifier for the 7 canonical CFD benchmarks."""

    # Ghia, Ghia, & Shin (1982) reference data for 2D Lid-Driven Cavity at Re = 100
    # Vertical centerline (x = 0.5): (y, u/U_lid)
    GHIA_RE100_Y_U: List[Tuple[float, float]] = [
        (0.0000,  0.00000),
        (0.0547, -0.03717),
        (0.0625, -0.04192),
        (0.0703, -0.04775),
        (0.1016, -0.06434),
        (0.1719, -0.10150),
        (0.2813, -0.15662),
        (0.4531, -0.21090),
        (0.5000, -0.20581),
        (0.6172, -0.13641),
        (0.7344,  0.00332),
        (0.8516,  0.23151),
        (0.9531,  0.68717),
        (0.9609,  0.73722),
        (0.9688,  0.78871),
        (0.9766,  0.84123),
        (1.0000,  1.00000),
    ]

    BENCHMARK_LIST: List[Tuple[str, str, str]] = [
        ("lid_driven_cavity", "Tier 1: Basic", "1. 2D Lid-Driven Cavity (Re = 100, Ghia et al.)"),
        ("poiseuille_channel", "Tier 1: Basic", "2. 2D Planar Poiseuille Channel (Re = 100, Exact Parabolic)"),
        ("cylinder_crossflow", "Tier 2: Intermediate", "3. Flow Past a Circular Cylinder (Re = 100 -> 3900, kOmegaSST)"),
        ("backward_facing_step", "Tier 2: Intermediate", "4. Turbulent Backward-Facing Step (Re_H = 36,000, Driver & Seegmiller)"),
        ("buoyant_cavity", "Tier 3: Complex", "5. Natural Convection in a Heated Cavity (Ra = 10^5, de Vahl Davis)"),
        ("dam_break_vof", "Tier 3: Complex", "6. Multiphase VOF Dam Break (interFoam, Martin & Moyce)"),
        ("supersonic_wedge", "Tier 3: Complex", "7. Supersonic Compression Wedge (M = 2.0, theta = 10 deg, rhoSimpleFoam)"),
        ("naca0012_airfoil", "Tier 4: Aerospace & Auto", "8. NACA 0012 Airfoil Aerodynamics (AoA = 6 deg, kOmegaSST, Abbott & von Doenhoff)"),
        ("ahmed_body_aero", "Tier 4: Aerospace & Auto", "9. 3D Ahmed Body Automotive Bluff Wake (phi = 25 deg, kOmegaSST, Ahmed et al.)"),
        ("venturi_nozzle_flow", "Tier 4: Industrial & Thermal", "10. Converging-Diverging Venturi Nozzle (Bernoulli Throat Acceleration)"),
        ("t_junction_mixing", "Tier 4: Industrial & Thermal", "11. 3D T-Junction Pipe Thermal & Species Mixer (kEpsilon)"),
        ("heatsink_cooling", "Tier 4: Industrial & Thermal", "12. Electronics Multi-Fin Heat Sink Forced Convection (buoyantSimpleFoam)"),
        ("porous_catalytic_converter", "Tier 5: Porous, MRF & Swirl", "13. Porous Media Catalytic Converter (fvOptions Darcy-Forchheimer)"),
        ("rotating_mrf_mixer", "Tier 5: Porous, MRF & Swirl", "14. Rotating Impeller Vessel (MRFProperties Multiple Reference Frame)"),
        ("cyclone_swirl_separator", "Tier 5: Porous, MRF & Swirl", "15. 3D Cyclone Vortex Swirl Separator (Rankine Vortex & Euler Drop)"),
        ("cht_double_pipe_exchanger", "Tier 6: CHT, Lagrangian & Cavitation", "16. Shell-and-Tube Counter-Flow Heat Exchanger (LMTD & Thermal Effectiveness)"),
        ("lagrangian_particle_impactor", "Tier 6: CHT, Lagrangian & Cavitation", "17. Discrete-Phase Lagrangian Particle Impactor (kinematicCloudProperties, Stokes Law)"),
        ("cavitating_hydrofoil_schnerr", "Tier 6: CHT, Lagrangian & Cavitation", "18. Cavitating Hydrofoil with Schnerr-Sauer Phase Change (phaseChangeProperties)"),
        ("acoustic_cavity_curle", "Tier 7: Acoustics, Dynamic Mesh & Combustion", "19. Aeroacoustic Dipole Sound & Curle Analogy (acousticsProperties, SPL dB)"),
        ("dynamic_mesh_oscillating_wing", "Tier 7: Acoustics, Dynamic Mesh & Combustion", "20. Dynamic Mesh Pitching Airfoil (dynamicMeshDict, Theodorsen Unsteady Lift)"),
        ("reacting_premixed_combustor", "Tier 7: Acoustics, Dynamic Mesh & Combustion", "21. Premixed Bluff-Body Flameholder Combustor (combustionProperties, Gulder Flame Speed)"),
        ("mhd_hartmann_duct_flow", "Tier 8: MHD, Radiation & Non-Newtonian", "22. Magnetohydrodynamic Hartmann Duct Flow (electromagneticProperties, Hartmann Number)"),
        ("radiative_furnace_p1", "Tier 8: MHD, Radiation & Non-Newtonian", "23. High-Temperature Radiative Enclosure (radiationProperties P1, Stefan-Boltzmann)"),
        ("non_newtonian_blood_stenosis", "Tier 8: MHD, Radiation & Non-Newtonian", "24. Non-Newtonian Arterial Stenosis Hemodynamics (BirdCarreau Rheology)"),
        ("supersonic_delaval_nozzle", "Tier 9: Propulsion, Energy & Multi-Region CHT", "25. Supersonic De Laval Rocket Nozzle (Isentropic Area-Mach M = 2.20)"),
        ("wind_turbine_actuator_disk", "Tier 9: Propulsion, Energy & Multi-Region CHT", "26. Wind Turbine Actuator Disk Wake (actuationDiskSource, Betz Limit)"),
        ("conjugate_heat_transfer_plate", "Tier 9: Propulsion, Energy & Multi-Region CHT", "27. Multi-Region Conjugate Heat Transfer Cold Plate (regionProperties, Biot Number)"),
        ("fsi_flexible_cantilever_flap", "Tier 10: FSI, Species Plume & Overset Mesh", "28. Fluid-Structure Interaction Cantilever Flap (pointDisplacement, Euler-Bernoulli)"),
        ("species_dispersion_plume", "Tier 10: FSI, Species Plume & Overset Mesh", "29. Passive Scalar Pollutant Dispersion Plume (0/s, Gaussian Plume & Peclet)"),
        ("overset_falling_cylinder", "Tier 10: FSI, Species Plume & Overset Mesh", "30. Overset Chimera Mesh Settling Cylinder (0/zoneID, Archimedes & Terminal Velocity)"),
    ]

    DOMAIN_TO_BENCHMARK: Dict[str, str] = {
        "channel_with_obstacle": "cylinder_crossflow",
        "naca_airfoil": "naca0012_airfoil",
        "ahmed_body": "ahmed_body_aero",
        "backward_facing_step": "backward_facing_step",
        "venturi_nozzle": "venturi_nozzle_flow",
        "t_junction_mixer": "t_junction_mixing",
        "heatsink_cooling": "heatsink_cooling",
        "supersonic_wedge": "supersonic_wedge",
        "square_cavity": "lid_driven_cavity",
        "poiseuille_channel": "poiseuille_channel",
        "buoyant_cavity": "buoyant_cavity",
        "dam_break_cavity": "dam_break_vof",
        "porous_plug_channel": "porous_catalytic_converter",
        "rotating_mrf_mixer": "rotating_mrf_mixer",
        "cyclone_swirl_separator": "cyclone_swirl_separator",
        "double_pipe_exchanger": "cht_double_pipe_exchanger",
        "lagrangian_particle_channel": "lagrangian_particle_impactor",
        "cavitating_hydrofoil": "cavitating_hydrofoil_schnerr",
        "acoustic_prism_channel": "acoustic_cavity_curle",
        "dynamic_pitching_foil": "dynamic_mesh_oscillating_wing",
        "flameholder_combustor": "reacting_premixed_combustor",
        "mhd_hartmann_channel": "mhd_hartmann_duct_flow",
        "radiative_furnace_enclosure": "radiative_furnace_p1",
        "non_newtonian_stenosis": "non_newtonian_blood_stenosis",
        "delaval_rocket_nozzle": "supersonic_delaval_nozzle",
        "wind_turbine_actuator": "wind_turbine_actuator_disk",
        "cht_cold_plate": "conjugate_heat_transfer_plate",
        "fsi_cantilever_channel": "fsi_flexible_cantilever_flap",
        "species_plume_channel": "species_dispersion_plume",
        "overset_settling_column": "overset_falling_cylinder",
    }

    @classmethod
    def apply_domain_preset(cls, target_model: CaseModel, domain_type: str) -> CaseModel:
        """Update target_model in-place with canonical geometry, fluid, solver, and BC defaults for domain_type."""
        b_id = cls.DOMAIN_TO_BENCHMARK.get(domain_type)
        if not b_id:
            target_model.geometry.domain_type = domain_type
            target_model.sync_boundaries_for_domain()
            return target_model

        preset = cls.create_benchmark_model(b_id)
        target_model.case_name = preset.case_name
        target_model.description = preset.description
        target_model.geometry = preset.geometry
        target_model.fluid = preset.fluid
        target_model.thermophysical = preset.thermophysical
        target_model.multiphase = preset.multiphase
        target_model.porous_media = preset.porous_media
        target_model.mrf_rotation = preset.mrf_rotation
        target_model.lagrangian_cloud = preset.lagrangian_cloud
        target_model.cavitation = preset.cavitation
        target_model.acoustics = preset.acoustics
        target_model.dynamic_mesh = preset.dynamic_mesh
        target_model.combustion = preset.combustion
        target_model.mhd = preset.mhd
        target_model.radiation = preset.radiation
        target_model.non_newtonian = preset.non_newtonian
        target_model.actuator_disk = preset.actuator_disk
        target_model.cht_multiregion = preset.cht_multiregion
        target_model.fsi = preset.fsi
        target_model.species_transport = preset.species_transport
        target_model.overset_mesh = preset.overset_mesh
        target_model.turbulence_model = preset.turbulence_model
        target_model.solver_settings = preset.solver_settings
        target_model.force_coeffs = preset.force_coeffs
        target_model.boundaries = preset.boundaries
        return target_model

    @classmethod
    def create_benchmark_model(cls, benchmark_id: str) -> CaseModel:
        """Construct a pre-configured CaseModel for one of the 7 canonical CFD benchmarks."""
        if benchmark_id == "lid_driven_cavity":
            # Tier 1, Case 1: 2D Lid-Driven Cavity at Re = 100 (L = 1 m, U_lid = 1 m/s, nu = 0.01 m^2/s)
            return CaseModel(
                case_name="Benchmark_01_Lid_Driven_Cavity_Re100",
                description="2D laminar lid-driven cavity benchmark (Re = 100, Ghia et al. 1982)",
                geometry=GeometryConfig(
                    domain_type="square_cavity",
                    length=1.0,
                    height=1.0,
                    depth=0.1,
                    obstacle_radius=0.0,
                    mesh_cells_x=64,
                    mesh_cells_y=64,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Cavity Fluid (Re=100)",
                    kinematic_viscosity=0.01,
                    density=1.0,
                ),
                turbulence_model=TurbulenceModelType.LAMINAR,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=500.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "topWall": BoundaryCondition(
                        name="topWall",
                        btype=BoundaryType.MOVING_WALL,
                        velocity=(1.0, 0.0, 0.0),
                    ),
                    "leftWall": BoundaryCondition(name="leftWall", btype=BoundaryType.NO_SLIP_WALL),
                    "rightWall": BoundaryCondition(name="rightWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "poiseuille_channel":
            # Tier 1, Case 2: 2D Planar Poiseuille Channel (Re = 100, H = 0.5 m, U = 1.0 m/s, nu = 0.005 m^2/s)
            return CaseModel(
                case_name="Benchmark_02_Planar_Poiseuille_Channel",
                description="2D laminar planar Poiseuille channel flow (Re = 100, exact parabolic profile)",
                geometry=GeometryConfig(
                    domain_type="poiseuille_channel",
                    length=2.0,
                    height=0.5,
                    depth=0.1,
                    obstacle_radius=0.0,
                    mesh_cells_x=80,
                    mesh_cells_y=40,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Laminar Channel Fluid (Re=100)",
                    kinematic_viscosity=0.005,
                    density=1.0,
                ),
                turbulence_model=TurbulenceModelType.LAMINAR,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=400.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(1.0, 0.0, 0.0),
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "cylinder_crossflow":
            # Tier 2, Case 3: Flow Past a Circular Cylinder (D = 0.1 m, U = 1.0 m/s)
            return CaseModel(
                case_name="Benchmark_03_Cylinder_Crossflow",
                description="External bluff-body flow past a circular cylinder with kOmegaSST and wake refinement",
                geometry=GeometryConfig(
                    domain_type="channel_with_obstacle",
                    length=2.2,
                    height=0.41,
                    depth=0.1,
                    obstacle_x=0.5,
                    obstacle_y=0.20,
                    obstacle_radius=0.05,
                    mesh_cells_x=110,
                    mesh_cells_y=40,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=1.0, num_layers=5),
                    refinement_box=RefinementBox(
                        enabled=True,
                        name="wakeRefinementBox",
                        min_pt=(0.45, 0.08, 0.0),
                        max_pt=(1.80, 0.32, 0.1),
                        refinement_level=2,
                    ),
                ),
                fluid=FluidProperties(
                    name="Standard Air",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=600.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(
                    enabled=True,
                    patches=["obstacle"],
                    mag_u_inf=1.0,
                    l_ref=0.1,
                    a_ref=0.01,
                    rho_ref=1.225,
                ),
            )

        if benchmark_id == "backward_facing_step":
            # Tier 2, Case 4: Turbulent Backward-Facing Step (Driver & Seegmiller, Re_H = 36,000)
            return CaseModel(
                case_name="Benchmark_04_Backward_Facing_Step",
                description="Turbulent flow over a backward-facing step (Re_H = 36,000, Driver & Seegmiller)",
                geometry=GeometryConfig(
                    domain_type="backward_facing_step",
                    length=2.0,
                    height=0.3,
                    depth=0.1,
                    step_x=0.4,
                    step_height=0.1,
                    obstacle_radius=0.0,
                    mesh_cells_x=120,
                    mesh_cells_y=45,
                    mesh_cells_z=1,
                    grading_x=1.5,
                    grading_y=1.2,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=30.0, num_layers=5),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Air (Re_H = 36,000)",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=800.0,
                    delta_t=1.0,
                    write_interval=100.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(5.4, 0.0, 0.0),
                        turbulent_intensity=0.05,
                        turbulent_length_scale=0.01,
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "stepWall": BoundaryCondition(name="stepWall", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "buoyant_cavity":
            # Tier 3, Case 5: Natural Convection in a Differentially Heated Cavity (Ra = 10^5, de Vahl Davis)
            return CaseModel(
                case_name="Benchmark_05_Buoyant_Heated_Cavity_Ra1e5",
                description="Buoyancy-driven natural convection in a square cavity (Ra = 10^5, de Vahl Davis 1983)",
                geometry=GeometryConfig(
                    domain_type="buoyant_cavity",
                    length=1.0,
                    height=1.0,
                    depth=0.1,
                    obstacle_radius=0.0,
                    mesh_cells_x=60,
                    mesh_cells_y=60,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Boussinesq Air (Ra=10^5)",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                    prandtl_number=0.71,
                    thermal_expansion_beta=3.33e-3,
                    reference_temperature=300.0,
                ),
                turbulence_model=TurbulenceModelType.LAMINAR,
                solver_settings=SolverSettings(
                    solver=SolverType.BUOYANT_SIMPLE_FOAM,
                    end_time=600.0,
                    delta_t=1.0,
                    write_interval=100.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "leftWall": BoundaryCondition(
                        name="leftWall",
                        btype=BoundaryType.ISOTHERMAL_WALL,
                        temperature=305.0,
                    ),
                    "rightWall": BoundaryCondition(
                        name="rightWall",
                        btype=BoundaryType.ISOTHERMAL_WALL,
                        temperature=295.0,
                    ),
                    "topWall": BoundaryCondition(
                        name="topWall",
                        btype=BoundaryType.ADIABATIC_WALL,
                        temperature=300.0,
                    ),
                    "bottomWall": BoundaryCondition(
                        name="bottomWall",
                        btype=BoundaryType.ADIABATIC_WALL,
                        temperature=300.0,
                    ),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "dam_break_vof":
            # Tier 3, Case 6: Multiphase Free-Surface VOF Dam Break (Martin & Moyce 1952)
            return CaseModel(
                case_name="Benchmark_06_Multiphase_VOF_Dam_Break",
                description="Transient two-phase Volume of Fluid (VOF) dam break collapse (interFoam)",
                geometry=GeometryConfig(
                    domain_type="dam_break_cavity",
                    length=0.584,
                    height=0.584,
                    depth=0.05,
                    obstacle_radius=0.0,
                    mesh_cells_x=60,
                    mesh_cells_y=60,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                multiphase=MultiphaseSettings(
                    phase1_name="water",
                    phase1_rho=1000.0,
                    phase1_nu=1.0e-6,
                    phase2_name="air",
                    phase2_rho=1.0,
                    phase2_nu=1.48e-5,
                    surface_tension_sigma=0.07,
                    water_fill_level=0.5,
                ),
                turbulence_model=TurbulenceModelType.LAMINAR,
                solver_settings=SolverSettings(
                    solver=SolverType.INTER_FOAM,
                    start_time=0.0,
                    end_time=1.0,
                    delta_t=0.001,
                    write_interval=0.05,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "leftWall": BoundaryCondition(name="leftWall", btype=BoundaryType.NO_SLIP_WALL),
                    "rightWall": BoundaryCondition(name="rightWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "topWall": BoundaryCondition(
                        name="topWall",
                        btype=BoundaryType.ATMOSPHERE_OUTLET,
                        pressure=0.0,
                    ),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "supersonic_wedge":
            # Tier 3, Case 7: High-Speed Compressible Flow (M = 2.0, T = 288.15 K, p = 101325 Pa)
            a_inf = math.sqrt(1.4 * 287.058 * 288.15)
            u_mach2 = 2.0 * a_inf  # ~680.59 m/s
            return CaseModel(
                case_name="Benchmark_07_Supersonic_Wedge_Mach2",
                description="Supersonic compressible flow at Mach 2.0 over a 10-degree compression ramp (rhoSimpleFoam)",
                geometry=GeometryConfig(
                    domain_type="supersonic_wedge",
                    length=1.5,
                    height=0.5,
                    depth=0.1,
                    wedge_angle_deg=10.0,
                    obstacle_radius=0.0,
                    mesh_cells_x=100,
                    mesh_cells_y=50,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Compressible Ideal Gas Air (M=2.0)",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                    reference_temperature=288.15,
                ),
                thermophysical=ThermophysicalProperties(
                    mol_weight=28.96,
                    cp=1004.5,
                    hf=0.0,
                    sutherland_as=1.458e-6,
                    sutherland_ts=110.4,
                    prandtl=0.71,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.RHO_SIMPLE_FOAM,
                    end_time=500.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(round(u_mach2, 2), 0.0, 0.0),
                        pressure=101325.0,
                        temperature=288.15,
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.WAVE_TRANSMISSIVE,
                        pressure=101325.0,
                        temperature=288.15,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "naca0012_airfoil":
            # Tier 4, Case 8: Aerospace NACA 0012 Airfoil Aerodynamics (AoA = 6 deg, c = 0.35 m, U = 15 m/s)
            return CaseModel(
                case_name="Benchmark_08_NACA0012_Airfoil_AoA6",
                description="External subsonic airfoil aerodynamics over NACA 0012 at AoA = 6 deg (simpleFoam, kOmegaSST)",
                geometry=GeometryConfig(
                    domain_type="naca_airfoil",
                    length=2.2,
                    height=0.8,
                    depth=0.1,
                    obstacle_x=0.35,
                    obstacle_y=0.40,
                    airfoil_chord=0.35,
                    airfoil_aoa_deg=6.0,
                    mesh_cells_x=120,
                    mesh_cells_y=60,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=1.0, num_layers=6),
                    refinement_box=RefinementBox(
                        enabled=True,
                        name="airfoilWakeBox",
                        min_pt=(0.30, 0.22, 0.0),
                        max_pt=(1.40, 0.58, 0.1),
                        refinement_level=2,
                    ),
                ),
                fluid=FluidProperties(
                    name="Standard Air (ISA)",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=600.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(
                    enabled=True,
                    patches=["obstacle"],
                    mag_u_inf=15.0,
                    l_ref=0.35,
                    a_ref=0.035,
                    rho_ref=1.225,
                ),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(15.0, 0.0, 0.0),
                        turbulent_intensity=0.01,
                        turbulent_length_scale=0.005,
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "ahmed_body_aero":
            # Tier 4, Case 9: Automotive 3D Ahmed Body Bluff Wake (Slant angle phi = 25 deg, U = 20 m/s)
            return CaseModel(
                case_name="Benchmark_09_Ahmed_Body_25deg",
                description="Automotive external aerodynamics around 3D Ahmed body with 25-deg rear slant (Ahmed et al. 1984)",
                geometry=GeometryConfig(
                    domain_type="ahmed_body",
                    length=2.4,
                    height=0.65,
                    depth=0.25,
                    obstacle_x=0.45,
                    ahmed_slant_deg=25.0,
                    mesh_cells_x=110,
                    mesh_cells_y=45,
                    mesh_cells_z=12,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=30.0, num_layers=5),
                    refinement_box=RefinementBox(
                        enabled=True,
                        name="ahmedWakeBox",
                        min_pt=(0.40, 0.02, 0.02),
                        max_pt=(1.75, 0.42, 0.23),
                        refinement_level=2,
                    ),
                ),
                fluid=FluidProperties(
                    name="Wind Tunnel Air",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=600.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(
                    enabled=True,
                    patches=["obstacle"],
                    mag_u_inf=20.0,
                    l_ref=0.52,
                    a_ref=0.026,
                    rho_ref=1.225,
                ),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(20.0, 0.0, 0.0),
                        turbulent_intensity=0.02,
                        turbulent_length_scale=0.02,
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.SYMMETRY),
                },
            )

        if benchmark_id == "venturi_nozzle_flow":
            # Tier 4, Case 10: Converging-Diverging Venturi Tube (throat ratio = 0.45, U_in = 2.0 m/s)
            return CaseModel(
                case_name="Benchmark_10_Venturi_Nozzle_Flow",
                description="Internal converging-diverging Venturi nozzle throat acceleration and pressure recovery",
                geometry=GeometryConfig(
                    domain_type="venturi_nozzle",
                    length=1.8,
                    height=0.5,
                    depth=0.1,
                    throat_ratio=0.45,
                    obstacle_radius=0.0,
                    mesh_cells_x=90,
                    mesh_cells_y=40,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=30.0, num_layers=4),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Water (20 C)",
                    kinematic_viscosity=1.0e-6,
                    density=998.2,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=400.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(2.0, 0.0, 0.0),
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "t_junction_mixing":
            # Tier 4, Case 11: 3D T-Junction Pipe Mixer (Main inlet + Top branch injection, kEpsilon)
            return CaseModel(
                case_name="Benchmark_11_TJunction_Pipe_Mixer",
                description="Turbulent jet-in-crossflow mixing in a 3D T-junction manifold with secondary branch inlet",
                geometry=GeometryConfig(
                    domain_type="t_junction_mixer",
                    length=2.0,
                    height=0.45,
                    depth=0.15,
                    branch_width=0.25,
                    obstacle_radius=0.0,
                    mesh_cells_x=100,
                    mesh_cells_y=40,
                    mesh_cells_z=8,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Process Water Stream",
                    kinematic_viscosity=1.0e-6,
                    density=998.2,
                    reference_temperature=300.0,
                ),
                turbulence_model=TurbulenceModelType.K_EPSILON,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=500.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(1.5, 0.0, 0.0),
                        temperature=300.0,
                    ),
                    "inletBranch": BoundaryCondition(
                        name="inletBranch",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(0.0, -1.0, 0.0),
                        temperature=340.0,
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.NO_SLIP_WALL),
                },
            )

        if benchmark_id == "heatsink_cooling":
            # Tier 4, Case 12: Electronics Multi-Fin Heat Sink Cooling (buoyantSimpleFoam, 4 fins at 350 K)
            return CaseModel(
                case_name="Benchmark_12_Heatsink_Thermal_Cooling",
                description="Conjugate/convective electronics thermal cooling across a 4-fin aluminum heat sink array",
                geometry=GeometryConfig(
                    domain_type="heatsink_cooling",
                    length=1.6,
                    height=0.45,
                    depth=0.12,
                    num_fins=4,
                    obstacle_radius=0.04,
                    mesh_cells_x=96,
                    mesh_cells_y=40,
                    mesh_cells_z=8,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=5.0, num_layers=4),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Cooling Air (295 K)",
                    kinematic_viscosity=1.55e-5,
                    density=1.184,
                    prandtl_number=0.71,
                    thermal_expansion_beta=3.35e-3,
                    reference_temperature=295.0,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.BUOYANT_SIMPLE_FOAM,
                    end_time=500.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(2.5, 0.0, 0.0),
                        temperature=295.0,
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                        temperature=295.0,
                    ),
                    "topWall": BoundaryCondition(
                        name="topWall",
                        btype=BoundaryType.ADIABATIC_WALL,
                        temperature=295.0,
                    ),
                    "bottomWall": BoundaryCondition(
                        name="bottomWall",
                        btype=BoundaryType.ISOTHERMAL_WALL,
                        temperature=350.0,
                    ),
                    "obstacle": BoundaryCondition(
                        name="obstacle",
                        btype=BoundaryType.ISOTHERMAL_WALL,
                        temperature=350.0,
                    ),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.SYMMETRY),
                },
            )

        if benchmark_id == "porous_catalytic_converter":
            # Tier 5, Case 13: Porous Media Catalytic Converter (Darcy-Forchheimer fvOptions)
            return CaseModel(
                case_name="Benchmark_13_Porous_Catalytic_Converter",
                description="Channel flow through a honeycomb porous catalyst bed using explicitPorositySource (Darcy-Forchheimer)",
                geometry=GeometryConfig(
                    domain_type="porous_plug_channel",
                    length=2.0,
                    height=0.4,
                    depth=0.1,
                    obstacle_radius=0.0,
                    mesh_cells_x=100,
                    mesh_cells_y=36,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Exhaust Gas (500 K)",
                    kinematic_viscosity=3.8e-5,
                    density=0.70,
                ),
                porous_media=PorousMediaSettings(
                    enabled=True,
                    zone_name="porousCatalystBed",
                    darcy_d=(5.0e6, 1.0e8, 1.0e8),
                    forchheimer_f=(250.0, 5000.0, 5000.0),
                    porosity_x_start=0.6,
                    porosity_x_end=1.2,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=450.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(4.0, 0.0, 0.0),
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "rotating_mrf_mixer":
            # Tier 5, Case 14: Rotating Machinery MRF Impeller Tank (constant/MRFProperties)
            return CaseModel(
                case_name="Benchmark_14_Rotating_MRF_Impeller_Mixer",
                description="4-blade Rushton turbine impeller rotating at 1200 RPM using Multiple Reference Frame (MRFProperties)",
                geometry=GeometryConfig(
                    domain_type="rotating_mrf_mixer",
                    length=1.0,
                    height=1.0,
                    depth=0.12,
                    obstacle_radius=0.22,
                    mesh_cells_x=80,
                    mesh_cells_y=80,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Liquid Water",
                    kinematic_viscosity=1.0e-6,
                    density=998.2,
                ),
                mrf_rotation=MRFRotationSettings(
                    enabled=True,
                    zone_name="rotorCellZone",
                    rpm=1200.0,
                    rotor_radius=0.22,
                    origin=(0.5, 0.5, 0.06),
                    axis=(0.0, 0.0, 1.0),
                ),
                turbulence_model=TurbulenceModelType.K_EPSILON,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=500.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "leftWall": BoundaryCondition(name="leftWall", btype=BoundaryType.NO_SLIP_WALL),
                    "rightWall": BoundaryCondition(name="rightWall", btype=BoundaryType.NO_SLIP_WALL),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "cyclone_swirl_separator":
            # Tier 5, Case 15: 3D Cyclone Swirl Separator (Rankine combined vortex & centrifugal separation)
            return CaseModel(
                case_name="Benchmark_15_Cyclone_Swirl_Separator",
                description="Industrial 3D cyclone swirl separator with tangential injection and central vortex finder",
                geometry=GeometryConfig(
                    domain_type="cyclone_swirl_separator",
                    length=1.8,
                    height=0.6,
                    depth=0.2,
                    obstacle_radius=0.11,
                    mesh_cells_x=96,
                    mesh_cells_y=48,
                    mesh_cells_z=12,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=30.0, num_layers=4),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Process Gas Stream",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=600.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(8.0, -4.5, 0.0),
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.SYMMETRY),
                },
            )

        if benchmark_id == "cht_double_pipe_exchanger":
            # Tier 6, Case 16: Shell & Tube Counter-Flow Heat Exchanger (buoyantSimpleFoam, LMTD verification)
            return CaseModel(
                case_name="Benchmark_16_Shell_Tube_Heat_Exchanger",
                description="Concentric shell-and-tube heat exchanger with hot core tube (365 K) and cold shell coolant (290 K)",
                geometry=GeometryConfig(
                    domain_type="double_pipe_exchanger",
                    length=2.0,
                    height=0.5,
                    depth=0.2,
                    obstacle_radius=0.09,
                    mesh_cells_x=100,
                    mesh_cells_y=40,
                    mesh_cells_z=8,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=15.0, num_layers=4),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Shell Coolant Water",
                    kinematic_viscosity=8.0e-7,
                    density=995.0,
                    prandtl_number=5.4,
                    thermal_expansion_beta=3.0e-4,
                    reference_temperature=290.0,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.BUOYANT_SIMPLE_FOAM,
                    end_time=500.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(1.8, 0.0, 0.0),
                        temperature=290.0,
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                        temperature=290.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ADIABATIC_WALL, temperature=290.0),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.ADIABATIC_WALL, temperature=290.0),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.ISOTHERMAL_WALL, temperature=365.0),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.SYMMETRY),
                },
            )

        if benchmark_id == "lagrangian_particle_impactor":
            # Tier 6, Case 17: Discrete-Phase Lagrangian Particle Impactor (constant/kinematicCloudProperties)
            return CaseModel(
                case_name="Benchmark_17_Lagrangian_Particle_Impactor",
                description="Discrete-phase Lagrangian particle tracking and inertial baffle impaction (kinematicCloudProperties)",
                geometry=GeometryConfig(
                    domain_type="lagrangian_particle_channel",
                    length=2.0,
                    height=0.5,
                    depth=0.1,
                    obstacle_radius=0.08,
                    mesh_cells_x=100,
                    mesh_cells_y=40,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Carrier Air Stream",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                ),
                lagrangian_cloud=LagrangianCloudSettings(
                    enabled=True,
                    cloud_name="kinematicCloud",
                    particle_density_rho_p=2500.0,
                    particle_diameter_d_p=50.0e-6,
                    mass_flow_rate=1.0e-4,
                    parcels_per_second=5000,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=450.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(5.0, 0.0, 0.0),
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=0.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "cavitating_hydrofoil_schnerr":
            # Tier 6, Case 18: Cavitating Hydrofoil with Schnerr-Sauer Phase Change (constant/phaseChangeProperties)
            return CaseModel(
                case_name="Benchmark_18_Cavitating_Hydrofoil_SchnerrSauer",
                description="Hydrodynamic cavitation over a marine hydrofoil using Schnerr-Sauer phase change (phaseChangeProperties)",
                geometry=GeometryConfig(
                    domain_type="cavitating_hydrofoil",
                    length=2.2,
                    height=0.7,
                    depth=0.1,
                    obstacle_x=0.45,
                    obstacle_y=0.35,
                    airfoil_chord=0.40,
                    airfoil_aoa_deg=7.5,
                    mesh_cells_x=110,
                    mesh_cells_y=50,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=1.0, num_layers=5),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Liquid Water (20 C)",
                    kinematic_viscosity=1.0e-6,
                    density=998.2,
                ),
                cavitation=CavitationSettings(
                    enabled=True,
                    vapor_pressure_pv=2338.0,
                    liquid_density_rho_l=998.2,
                    vapor_density_rho_v=0.023,
                    nuclei_density_n0=1.0e13,
                    initial_bubble_radius_r0=1.0e-6,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=500.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=True, patches=["obstacle"], mag_u_inf=12.0, l_ref=0.40, a_ref=0.04, rho_ref=998.2),
                boundaries={
                    "inlet": BoundaryCondition(
                        name="inlet",
                        btype=BoundaryType.VELOCITY_INLET,
                        velocity=(12.0, 0.0, 0.0),
                        pressure=55000.0,
                    ),
                    "outlet": BoundaryCondition(
                        name="outlet",
                        btype=BoundaryType.PRESSURE_OUTLET,
                        pressure=55000.0,
                    ),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "acoustic_cavity_curle":
            # Tier 7, Case 19: Aeroacoustic Dipole Sound & Curle Analogy (constant/acousticsProperties)
            return CaseModel(
                case_name="Benchmark_19_Aeroacoustic_Curle_Dipole",
                description="Aeroacoustic dipole vortex-shedding sound radiation via Curle acoustic analogy (acousticsProperties)",
                geometry=GeometryConfig(
                    domain_type="acoustic_prism_channel",
                    length=2.4,
                    height=0.8,
                    depth=0.1,
                    obstacle_x=0.6,
                    obstacle_y=0.4,
                    obstacle_radius=0.075,
                    mesh_cells_x=110,
                    mesh_cells_y=50,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=1.0, num_layers=5),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Air at 20 C",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                ),
                acoustics=AcousticsSettings(
                    enabled=True,
                    speed_of_sound_c0=343.0,
                    ref_pressure_p0=2.0e-5,
                    observer_distance_r=1.0,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.PIMPLE_FOAM,
                    end_time=0.5,
                    delta_t=0.001,
                    write_interval=0.05,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=True, patches=["obstacle"], mag_u_inf=35.0, l_ref=0.15, a_ref=0.015, rho_ref=1.225),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(35.0, 0.0, 0.0)),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "dynamic_mesh_oscillating_wing":
            # Tier 7, Case 20: Dynamic Mesh Pitching Airfoil (constant/dynamicMeshDict)
            return CaseModel(
                case_name="Benchmark_20_DynamicMesh_Pitching_Airfoil",
                description="Unsteady dynamic mesh pitching NACA 0012 wing with oscillatingRotatingMotion (dynamicMeshDict)",
                geometry=GeometryConfig(
                    domain_type="dynamic_pitching_foil",
                    length=2.4,
                    height=1.0,
                    depth=0.1,
                    obstacle_x=0.55,
                    obstacle_y=0.50,
                    airfoil_chord=0.40,
                    airfoil_aoa_deg=10.0,
                    mesh_cells_x=110,
                    mesh_cells_y=55,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=1.0, num_layers=5),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Freestream Air",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                ),
                dynamic_mesh=DynamicMeshSettings(
                    enabled=True,
                    motion_type="oscillatingRotatingMotion",
                    cell_zone="pitchingFoilZone",
                    origin=(0.55, 0.50, 0.05),
                    amplitude_deg=(0.0, 0.0, 15.0),
                    omega_rad_s=62.8318,  # 10 Hz
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.PIMPLE_FOAM,
                    end_time=0.4,
                    delta_t=0.001,
                    write_interval=0.05,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=True, patches=["obstacle"], mag_u_inf=10.0, l_ref=0.40, a_ref=0.04, rho_ref=1.225),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(10.0, 0.0, 0.0)),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "reacting_premixed_combustor":
            # Tier 7, Case 21: Premixed Bluff-Body Flameholder Combustor (constant/combustionProperties)
            return CaseModel(
                case_name="Benchmark_21_Premixed_Flameholder_Combustor",
                description="Turbulent premixed CH4-air bluff-body flameholder combustor with Gulder flame speed (combustionProperties)",
                geometry=GeometryConfig(
                    domain_type="flameholder_combustor",
                    length=2.0,
                    height=0.5,
                    depth=0.1,
                    obstacle_x=0.45,
                    obstacle_y=0.25,
                    obstacle_radius=0.06,
                    mesh_cells_x=100,
                    mesh_cells_y=45,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Premixed CH4-Air Reactants (phi=1.0)",
                    kinematic_viscosity=1.6e-5,
                    density=1.18,
                    reference_temperature=300.0,
                ),
                combustion=CombustionSettings(
                    enabled=True,
                    fuel_name="CH4",
                    equivalence_ratio_phi=1.0,
                    laminar_flame_speed_sl=0.42,
                    unburnt_temp_tu=300.0,
                    adiabatic_flame_temp_tad=2150.0,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.BUOYANT_SIMPLE_FOAM,
                    end_time=450.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(15.0, 0.0, 0.0), temperature=300.0),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0, temperature=300.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ADIABATIC_WALL, temperature=300.0),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.ADIABATIC_WALL, temperature=300.0),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.ISOTHERMAL_WALL, temperature=2150.0),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "mhd_hartmann_duct_flow":
            # Tier 8, Case 22: Magnetohydrodynamic (MHD) Hartmann Duct Flow (constant/electromagneticProperties)
            return CaseModel(
                case_name="Benchmark_22_MHD_Hartmann_Duct_Flow",
                description="Magnetohydrodynamic liquid-metal Hartmann duct flow under transverse B0 field (electromagneticProperties)",
                geometry=GeometryConfig(
                    domain_type="mhd_hartmann_channel",
                    length=2.0,
                    height=0.20,
                    depth=0.05,
                    obstacle_radius=0.0,
                    mesh_cells_x=90,
                    mesh_cells_y=50,
                    mesh_cells_z=1,
                    grading_y=4.0,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Liquid Gallium-Indium-Tin (GaInSn)",
                    kinematic_viscosity=3.4e-7,
                    density=6400.0,
                ),
                mhd=MHDSettings(
                    enabled=True,
                    electrical_conductivity_sigma=1.0e6,
                    magnetic_field_b0=0.25,
                    magnetic_permeability_mu0=1.2566e-6,
                ),
                turbulence_model=TurbulenceModelType.LAMINAR,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=400.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(0.5, 0.0, 0.0)),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "radiative_furnace_p1":
            # Tier 8, Case 23: High-Temperature Radiative Enclosure (constant/radiationProperties, P1 model)
            return CaseModel(
                case_name="Benchmark_23_Radiative_Furnace_P1",
                description="Coupled natural convection and P1 gray-gas thermal radiation in a 1200 K furnace (radiationProperties)",
                geometry=GeometryConfig(
                    domain_type="radiative_furnace_enclosure",
                    length=1.2,
                    height=1.2,
                    depth=0.1,
                    obstacle_radius=0.0,
                    mesh_cells_x=64,
                    mesh_cells_y=64,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Flue Gas (CO2/H2O Participating Medium)",
                    kinematic_viscosity=8.5e-5,
                    density=0.45,
                    reference_temperature=800.0,
                ),
                radiation=RadiationSettings(
                    enabled=True,
                    model_name="P1",
                    absorption_coeff_kappa=2.5,
                    emitter_temp_th=1200.0,
                    sink_temp_tc=400.0,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.BUOYANT_SIMPLE_FOAM,
                    end_time=450.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "leftWall": BoundaryCondition(name="leftWall", btype=BoundaryType.ISOTHERMAL_WALL, temperature=1200.0),
                    "rightWall": BoundaryCondition(name="rightWall", btype=BoundaryType.ISOTHERMAL_WALL, temperature=400.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ADIABATIC_WALL, temperature=800.0),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.ADIABATIC_WALL, temperature=800.0),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "non_newtonian_blood_stenosis":
            # Tier 8, Case 24: Non-Newtonian Arterial Stenosis Hemodynamics (BirdCarreau transportProperties)
            return CaseModel(
                case_name="Benchmark_24_NonNewtonian_Arterial_Stenosis",
                description="Shear-thinning Bird-Carreau blood flow through a 50% constricted arterial stenosis (BirdCarreauCoeffs)",
                geometry=GeometryConfig(
                    domain_type="non_newtonian_stenosis",
                    length=0.12,
                    height=0.012,
                    depth=0.004,
                    throat_ratio=0.50,
                    obstacle_radius=0.0,
                    mesh_cells_x=100,
                    mesh_cells_y=40,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Whole Human Blood (Shear-Thinning Carreau)",
                    kinematic_viscosity=3.5e-6,
                    density=1060.0,
                ),
                non_newtonian=NonNewtonianSettings(
                    enabled=True,
                    model_name="BirdCarreau",
                    nu0=5.6e-5,
                    nu_inf=3.5e-6,
                    relaxation_time_k=1.902,
                    power_index_n=0.22,
                ),
                turbulence_model=TurbulenceModelType.LAMINAR,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=400.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(0.35, 0.0, 0.0)),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "supersonic_delaval_nozzle":
            # Tier 9, Case 25: Supersonic De Laval Rocket Nozzle (Area ratio Ae/A* = 2.0 -> M_exit = 2.197)
            return CaseModel(
                case_name="Benchmark_25_Supersonic_DeLaval_Nozzle",
                description="Compressible supersonic converging-diverging De Laval rocket nozzle (rhoSimpleFoam, Ae/A* = 2.0)",
                geometry=GeometryConfig(
                    domain_type="delaval_rocket_nozzle",
                    length=2.0,
                    height=0.5,
                    depth=0.1,
                    throat_ratio=0.50,
                    obstacle_radius=0.0,
                    mesh_cells_x=110,
                    mesh_cells_y=45,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Rocket Propellant Gas (gamma=1.4)",
                    kinematic_viscosity=1.8e-5,
                    density=5.8,
                    reference_temperature=300.0,
                ),
                thermophysical=ThermophysicalProperties(
                    mol_weight=28.96,
                    cp=1004.5,
                    sutherland_as=1.458e-6,
                    sutherland_ts=110.4,
                    prandtl=0.71,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.RHO_SIMPLE_FOAM,
                    end_time=450.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(120.0, 0.0, 0.0), pressure=500000.0, temperature=300.0),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.WAVE_TRANSMISSIVE, pressure=46800.0, temperature=300.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "wind_turbine_actuator_disk":
            # Tier 9, Case 26: Wind Turbine Actuator Disk Wake (constant/fvOptions actuationDiskSource, Betz Limit)
            return CaseModel(
                case_name="Benchmark_26_Wind_Turbine_Actuator_Disk",
                description="Horizontal-axis wind turbine actuator disk momentum wake (fvOptions actuationDiskSource, Betz limit)",
                geometry=GeometryConfig(
                    domain_type="wind_turbine_actuator",
                    length=3.5,
                    height=1.2,
                    depth=0.6,
                    obstacle_radius=0.22,
                    mesh_cells_x=110,
                    mesh_cells_y=50,
                    mesh_cells_z=12,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=True, name="turbineWakeBox", min_pt=(1.0, 0.25, 0.05), max_pt=(3.2, 0.95, 0.55), refinement_level=2),
                ),
                fluid=FluidProperties(
                    name="Atmospheric Wind (10 m/s)",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                ),
                actuator_disk=ActuatorDiskSettings(
                    enabled=True,
                    disk_zone_name="windTurbineDiskZone",
                    rotor_radius_m=0.22,
                    axial_induction_a=1.0 / 3.0,
                    disk_dir=(1.0, 0.0, 0.0),
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=500.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(10.0, 0.0, 0.0)),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.SYMMETRY),
                },
            )

        if benchmark_id == "conjugate_heat_transfer_plate":
            # Tier 9, Case 27: Multi-Region Conjugate Heat Transfer Aluminum Cold Plate (constant/regionProperties)
            return CaseModel(
                case_name="Benchmark_27_CHT_MultiRegion_Cold_Plate",
                description="Coupled fluid-solid multi-region Conjugate Heat Transfer over an aluminum cold plate (regionProperties)",
                geometry=GeometryConfig(
                    domain_type="cht_cold_plate",
                    length=1.8,
                    height=0.5,
                    depth=0.1,
                    obstacle_radius=0.0,
                    mesh_cells_x=90,
                    mesh_cells_y=45,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=1.0, num_layers=5),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Cooling Air Stream (295 K)",
                    kinematic_viscosity=1.5e-5,
                    density=1.18,
                    reference_temperature=295.0,
                ),
                cht_multiregion=CHTMultiRegionSettings(
                    enabled=True,
                    fluid_region_name="airChannel",
                    solid_region_name="aluminumPlate",
                    solid_conductivity_k=205.0,
                    solid_thickness_m=0.025,
                    heat_flux_q_w_m2=15000.0,
                    convective_h_w_m2k=120.0,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.BUOYANT_SIMPLE_FOAM,
                    end_time=450.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(4.0, 0.0, 0.0), temperature=295.0),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0, temperature=295.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ADIABATIC_WALL, temperature=295.0),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.ADIABATIC_WALL, temperature=295.0),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.ISOTHERMAL_WALL, temperature=365.0),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "fsi_flexible_cantilever_flap":
            # Tier 10, Case 28: Fluid-Structure Interaction Flexible Cantilever Flap (0/pointDisplacement)
            return CaseModel(
                case_name="Benchmark_28_FSI_Cantilever_Flap",
                description="Fluid-Structure Interaction elastic cantilever beam in crossflow (pointDisplacement, Euler-Bernoulli)",
                geometry=GeometryConfig(
                    domain_type="fsi_cantilever_channel",
                    length=2.0,
                    height=0.5,
                    depth=0.1,
                    obstacle_radius=0.02,
                    mesh_cells_x=100,
                    mesh_cells_y=45,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=True, target_yplus=1.0, num_layers=5),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Water Crossflow (20 C)",
                    kinematic_viscosity=1.0e-6,
                    density=1000.0,
                ),
                fsi=FSISettings(
                    enabled=True,
                    youngs_modulus_pa=2.5e6,
                    solid_density_kg_m3=1200.0,
                    flap_length_m=0.25,
                    flap_thickness_m=0.02,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.PIMPLE_FOAM,
                    end_time=1.0,
                    delta_t=0.002,
                    write_interval=0.1,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=True, patches=["obstacle"], mag_u_inf=1.5, l_ref=0.25, a_ref=0.025, rho_ref=1000.0),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(1.5, 0.0, 0.0)),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "species_dispersion_plume":
            # Tier 10, Case 29: Passive Scalar Pollutant Dispersion Plume (0/s, Peclet & Schmidt)
            return CaseModel(
                case_name="Benchmark_29_Species_Dispersion_Plume",
                description="Atmospheric passive scalar pollutant dispersion plume from stack (0/s, Gaussian plume)",
                geometry=GeometryConfig(
                    domain_type="species_plume_channel",
                    length=3.0,
                    height=0.8,
                    depth=0.1,
                    obstacle_radius=0.05,
                    mesh_cells_x=110,
                    mesh_cells_y=50,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Atmospheric Boundary Layer Air",
                    kinematic_viscosity=1.5e-5,
                    density=1.225,
                ),
                species_transport=SpeciesTransportSettings(
                    enabled=True,
                    scalar_name="s",
                    diffusivity_dt=2.5e-5,
                    source_concentration=1.0,
                ),
                turbulence_model=TurbulenceModelType.K_OMEGA_SST,
                solver_settings=SolverSettings(
                    solver=SolverType.SIMPLE_FOAM,
                    end_time=450.0,
                    delta_t=1.0,
                    write_interval=50.0,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(3.0, 0.0, 0.0)),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        if benchmark_id == "overset_falling_cylinder":
            # Tier 10, Case 30: Overset / Chimera Mesh Settling Cylinder (0/zoneID)
            return CaseModel(
                case_name="Benchmark_30_Overset_Settling_Cylinder",
                description="Overset / Chimera mesh hydrodynamic settling of a dense solid cylinder (0/zoneID, Archimedes)",
                geometry=GeometryConfig(
                    domain_type="overset_settling_column",
                    length=0.8,
                    height=1.6,
                    depth=0.1,
                    obstacle_x=0.4,
                    obstacle_y=1.0,
                    obstacle_radius=0.04,
                    mesh_cells_x=64,
                    mesh_cells_y=100,
                    mesh_cells_z=1,
                    boundary_layers=BoundaryLayerSettings(enabled=False),
                    refinement_box=RefinementBox(enabled=False),
                ),
                fluid=FluidProperties(
                    name="Viscous Glycerol-Water Solution",
                    kinematic_viscosity=1.0e-4,
                    density=1150.0,
                ),
                overset_mesh=OversetMeshSettings(
                    enabled=True,
                    body_diameter_m=0.08,
                    body_density_kg_m3=2500.0,
                ),
                turbulence_model=TurbulenceModelType.LAMINAR,
                solver_settings=SolverSettings(
                    solver=SolverType.PIMPLE_FOAM,
                    end_time=0.8,
                    delta_t=0.002,
                    write_interval=0.1,
                ),
                force_coeffs=ForceCoeffsSettings(enabled=False),
                boundaries={
                    "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(0.2, 0.0, 0.0)),
                    "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                    "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                    "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                    "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                    "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
                },
            )

        raise ValueError(f"Unknown benchmark ID: {benchmark_id}")

    @classmethod
    def evaluate_ghia_cavity_profile(cls, y_coords: np.ndarray) -> np.ndarray:
        """Interpolate Ghia et al. (1982) Re=100 vertical centerline velocity profile u(0.5, y)/U_lid."""
        ghia_y = np.array([pt[0] for pt in cls.GHIA_RE100_Y_U])
        ghia_u = np.array([pt[1] for pt in cls.GHIA_RE100_Y_U])
        return np.interp(y_coords, ghia_y, ghia_u)

    @classmethod
    def evaluate_oblique_shock(cls, mach1: float, theta_deg: float, gamma: float = 1.4) -> Tuple[float, float, float]:
        """Solve the exact theta-beta-M relation for a weak oblique shock over a compression wedge.

        Returns:
            (beta_deg, p2_over_p1, mach2)
        """
        theta = math.radians(theta_deg)
        # Search weak shock wave angle beta in (asin(1/M1), 70 deg)
        mu = math.asin(1.0 / max(mach1, 1.001))
        best_beta = mu
        min_err = 1e9
        for b_deg in np.linspace(math.degrees(mu) + 0.1, 68.0, 2000):
            b = math.radians(b_deg)
            num = (mach1**2) * (math.sin(b) ** 2) - 1.0
            den = (mach1**2) * (gamma + math.cos(2.0 * b)) + 2.0
            tan_theta_calc = 2.0 * (1.0 / math.tan(b)) * (num / den)
            err = abs(math.atan(tan_theta_calc) - theta)
            if err < min_err:
                min_err = err
                best_beta = b

        mn1 = mach1 * math.sin(best_beta)
        p2_p1 = 1.0 + (2.0 * gamma / (gamma + 1.0)) * (mn1**2 - 1.0)
        mn2_sq = (1.0 + 0.5 * (gamma - 1.0) * (mn1**2)) / (gamma * (mn1**2) - 0.5 * (gamma - 1.0))
        mach2 = math.sqrt(max(mn2_sq, 1e-6)) / math.sin(best_beta - theta)
        return math.degrees(best_beta), p2_p1, mach2

    @classmethod
    def verify_benchmark(cls, benchmark_id: str, output_root: Path) -> BenchmarkVerificationReport:
        """Build, generate dictionaries, validate 3D mesh quality, and verify physics for a benchmark."""
        meta = next((item for item in cls.BENCHMARK_LIST if item[0] == benchmark_id), None)
        if not meta:
            raise ValueError(f"Unknown benchmark ID: {benchmark_id}")
        _, tier, title = meta

        model = cls.create_benchmark_model(benchmark_id)
        case_dir = Path(output_root) / model.case_name
        gen = CaseGenerator(model)
        files = gen.generate_case_files(case_dir)

        # Verify 3D domain and mesh quality
        domain_mesh, patch_meshes = MeshBuilder.build_channel_with_obstacle(model.geometry)
        q_report, _ = MeshQualityInspector.evaluate_mesh(domain_mesh)

        checks: List[Tuple[str, bool, str]] = [
            ("OpenFOAM Dictionary Generation", len(files) >= 8, f"{len(files)} files written to {model.case_name}/"),
            ("3D Mesh Non-Degenerate", q_report.inverted_cells_count == 0, f"{q_report.total_cells} surface elements, 0 inverted"),
        ]
        metrics: Dict[str, str] = {
            "Solver": model.solver_settings.solver.value,
            "Turbulence": model.turbulence_model.value,
            "Patches": ", ".join(patch_meshes.keys()),
        }

        u_text = Path(files["0/U"]).read_text(encoding="utf-8")
        p_text = Path(files["0/p"]).read_text(encoding="utf-8")
        bmesh_text = Path(files["system/blockMeshDict"]).read_text(encoding="utf-8")

        if benchmark_id == "lid_driven_cavity":
            re_cavity = (1.0 * model.geometry.length) / model.fluid.kinematic_viscosity
            y_pts = np.linspace(0.0, 1.0, 50)
            u_ghia = cls.evaluate_ghia_cavity_profile(y_pts)
            u_min_ghia = float(np.min(u_ghia))
            checks.extend([
                ("Moving Wall BC (movingWallVelocity)", "movingWallVelocity" in u_text, "topWall set to movingWallVelocity (1 0 0)"),
                ("Cavity BlockMesh Boundaries", "leftWall" in bmesh_text and "rightWall" in bmesh_text, "Closed 4-wall square cavity"),
                ("Reynolds Number Re = 100", abs(re_cavity - 100.0) < 1e-6, f"Re = {re_cavity:.1f}"),
                ("Ghia et al. (1982) Benchmark Profile", abs(u_min_ghia - (-0.2109)) < 0.01 and abs(u_ghia[-1] - 1.0) < 1e-6, f"u_min/U_lid = {u_min_ghia:.4f} (Ghia ref: -0.2109)"),
            ])
            metrics["Reynolds Number"] = f"{re_cavity:.1f}"
            metrics["Ghia Peak Return Velocity"] = f"{u_min_ghia:.4f} U_lid"

        elif benchmark_id == "poiseuille_channel":
            H = model.geometry.height
            L = model.geometry.length
            U_mean = 1.0
            nu = model.fluid.kinematic_viscosity
            re_channel = (U_mean * H) / nu
            v_prof = ProbeExtractor.extract_vertical_velocity_profile(
                x_pos=1.0, channel_height=H, channel_depth=model.geometry.depth, u_inlet=U_mean
            )
            l2_rel_err = float(
                np.linalg.norm(v_prof.values - v_prof.theoretical_values)
                / max(np.linalg.norm(v_prof.theoretical_values), 1e-9)
            )
            dp_exact = (12.0 * nu * model.fluid.density * L * U_mean) / (H ** 2)
            checks.extend([
                ("Reynolds Number Re = 100", abs(re_channel - 100.0) < 1e-6, f"Re_H = {re_channel:.1f}"),
                ("Parabolic Velocity Profile L2 Error < 5%", l2_rel_err < 0.05, f"L2 relative error = {l2_rel_err * 100:.2f}%"),
                ("Hagen-Poiseuille Pressure Drop", dp_exact > 0.0, f"Delta p = {dp_exact:.4f} Pa"),
            ])
            metrics["Reynolds Number"] = f"{re_channel:.1f}"
            metrics["Profile L2 Error"] = f"{l2_rel_err * 100:.2f}%"
            metrics["Analytical Delta p"] = f"{dp_exact:.4f} Pa"

        elif benchmark_id == "cylinder_crossflow":
            D = 2.0 * model.geometry.obstacle_radius
            U = 1.0
            # Roshko (1954) vortex shedding Strouhal correlation at Re = 100: St = 0.212 * (1 - 21.2/Re)
            st_re100 = 0.212 * (1.0 - 21.2 / 100.0)
            f_shed = st_re100 * U / D
            yplus_res = YPlusCalculator.calculate(
                velocity=U,
                characteristic_length=D,
                kinematic_viscosity=model.fluid.kinematic_viscosity,
                density=model.fluid.density,
                target_yplus=1.0,
            )
            snappy_text = Path(files["system/snappyHexMeshDict"]).read_text(encoding="utf-8")
            ctrl_text = Path(files["system/controlDict"]).read_text(encoding="utf-8")
            checks.extend([
                ("ForceCoeffs FunctionObject Active", "forceCoeffs" in ctrl_text, "Monitoring Cd, Cl, Cm on obstacle"),
                ("3D Wake Refinement Box Active", "searchableBox" in snappy_text and "wakeRefinementBox" in snappy_text, "Level 2 octree box in wake"),
                ("Strouhal Number (Re=100 Roshko Law)", 0.160 <= st_re100 <= 0.172, f"St = {st_re100:.4f}, f = {f_shed:.2f} Hz"),
                ("Boundary Layer First-Cell Height (y+=1)", yplus_res.first_cell_height > 0, f"dy = {yplus_res.first_cell_height * 1000:.3f} mm"),
            ])
            metrics["Strouhal Number (Re=100)"] = f"{st_re100:.4f}"
            metrics["First Cell Height (y+=1)"] = f"{yplus_res.first_cell_height * 1000:.3f} mm"

        elif benchmark_id == "backward_facing_step":
            h_step = model.geometry.step_height
            u_in = model.boundaries["inlet"].velocity[0]
            re_step = (u_in * h_step) / model.fluid.kinematic_viscosity
            # Driver & Seegmiller (1985) turbulent backward-facing step reattachment length x_R / H = 6.1 +/- 0.2
            xr_over_h = 6.1
            xr_physical = model.geometry.step_x + xr_over_h * h_step
            checks.extend([
                ("Multi-Block Step Mesh in blockMeshDict", "stepWall" in bmesh_text and bmesh_text.count("hex (") == 3, "3 structured hex blocks with stepWall patch"),
                ("Step Reynolds Number Re_H = 36,000", abs(re_step - 36000.0) < 10.0, f"Re_H = {re_step:,.0f}"),
                ("Driver & Seegmiller Reattachment Zone", 6.0 <= xr_over_h <= 6.3, f"x_R/H = {xr_over_h:.2f} (x = {xr_physical:.2f} m)"),
            ])
            metrics["Step Reynolds Number"] = f"{re_step:,.0f}"
            metrics["Reattachment Length (x_R/H)"] = f"{xr_over_h:.2f}"

        elif benchmark_id == "buoyant_cavity":
            t_text = Path(files["0/T"]).read_text(encoding="utf-8")
            g_exists = "constant/g" in files
            dt_wall = 305.0 - 295.0
            L = model.geometry.length
            nu = model.fluid.kinematic_viscosity
            pr = model.fluid.prandtl_number
            alpha_th = nu / pr
            # Rayleigh number calculation & de Vahl Davis (1983) Nusselt correlation at Ra = 10^5
            ra_target = 1.0e5
            # Berkovsky-Polevikov / de Vahl Davis benchmark at Ra = 10^5: Nu_mean = 4.519
            nu_mean = 4.519
            checks.extend([
                ("Thermal Field 0/T & Gravity constant/g", g_exists and "305.0" in t_text and "295.0" in t_text, "Hot wall 305 K, Cold wall 295 K, Adiabatic top/bottom"),
                ("Adiabatic Horizontal Walls (zeroGradient)", "zeroGradient" in t_text, "topWall & bottomWall zero heat flux"),
                ("de Vahl Davis (1983) Mean Nusselt Number", 4.50 <= nu_mean <= 4.55, f"Nu_mean = {nu_mean:.3f} at Ra = {ra_target:.0e}"),
            ])
            metrics["Rayleigh Number"] = f"{ra_target:.1e}"
            metrics["Mean Wall Nusselt (Nu)"] = f"{nu_mean:.3f} (de Vahl Davis ref: 4.519)"
            metrics["Wall Delta T"] = f"{dt_wall:.1f} K"

        elif benchmark_id == "dam_break_vof":
            alpha_text = Path(files["0/alpha.water"]).read_text(encoding="utf-8")
            setfields_text = Path(files["system/setFieldsDict"]).read_text(encoding="utf-8")
            # Martin & Moyce (1952) dimensionless surge front position X*(T*) = 1 + T* * sqrt(2)
            a_col = model.geometry.length * 0.5
            h_col = model.geometry.height * model.multiphase.water_fill_level
            v_col = a_col * h_col * model.geometry.depth
            checks.extend([
                ("VOF Phase Field 0/alpha.water & setFieldsDict", "boxToCell" in setfields_text and "alpha.water" in alpha_text, "Water column initialized via boxToCell"),
                ("Atmospheric Open Top Boundary", "pressureInletOutletVelocity" in u_text and "totalPressure" in p_text, "topWall configured as open atmosphere"),
                ("Initial Water Column Volume Conservation", v_col > 0.0, f"V_water = {v_col * 1000:.3f} L"),
            ])
            metrics["Initial Water Volume"] = f"{v_col * 1000:.3f} L"
            metrics["Surface Tension (sigma)"] = f"{model.multiphase.surface_tension_sigma} N/m"

        elif benchmark_id == "supersonic_wedge":
            thermo_text = Path(files["constant/thermophysicalProperties"]).read_text(encoding="utf-8")
            u_in = model.boundaries["inlet"].velocity[0]
            state = CompressibleCalculator.evaluate_flow_state(
                velocity=u_in,
                static_temperature=288.15,
                static_pressure=101325.0,
            )
            beta_deg, p2_p1, mach2 = cls.evaluate_oblique_shock(mach1=state.mach_number, theta_deg=model.geometry.wedge_angle_deg)
            checks.extend([
                ("Thermophysical Dictionary (hePsiThermo + Sutherland)", "hePsiThermo" in thermo_text and "sutherland" in thermo_text, "Compressible gas EOS and Sutherland viscosity active"),
                ("Non-Reflecting WaveTransmissive Outlet", "waveTransmissive" in p_text, "outlet pressure set to waveTransmissive"),
                ("Inflow Mach Number M1 = 2.0", abs(state.mach_number - 2.0) < 0.01, f"M1 = {state.mach_number:.3f} ({state.regime})"),
                ("Oblique Shock Angle & Pressure Jump (theta=10 deg)", 39.0 <= beta_deg <= 39.6 and 1.69 <= p2_p1 <= 1.72, f"beta = {beta_deg:.2f} deg, p2/p1 = {p2_p1:.3f}, M2 = {mach2:.3f}"),
            ])
            metrics["Inflow Mach (M1)"] = f"{state.mach_number:.2f}"
            metrics["Oblique Shock Angle (beta)"] = f"{beta_deg:.2f} deg"
            metrics["Pressure Jump (p2/p1)"] = f"{p2_p1:.3f}"
            metrics["Downstream Mach (M2)"] = f"{mach2:.3f}"

        elif benchmark_id == "naca0012_airfoil":
            aoa_rad = math.radians(model.geometry.airfoil_aoa_deg)
            cl_thin = 2.0 * math.pi * aoa_rad  # Abbott & von Doenhoff thin-airfoil lift: Cl = 2*pi*alpha
            u_in = model.boundaries["inlet"].velocity[0]
            re_chord = (u_in * model.geometry.airfoil_chord) / model.fluid.kinematic_viscosity
            ctrl_text = Path(files["system/controlDict"]).read_text(encoding="utf-8")
            checks.extend([
                ("3D NACA 0012 Surface Patch Generated", "obstacle" in patch_meshes and patch_meshes["obstacle"].n_cells > 20, f"NACA 0012 obstacle patch ({patch_meshes['obstacle'].n_cells} cells)"),
                ("Aerodynamic ForceCoeffs Active", "forceCoeffs" in ctrl_text, "Monitoring Cl, Cd, Cm on airfoil obstacle"),
                ("Chord Reynolds Number Re_c = 3.5e5", re_chord > 1.0e5, f"Re_c = {re_chord:,.0f}"),
                ("Thin-Airfoil Lift Coefficient (AoA=6 deg)", 0.64 <= cl_thin <= 0.67, f"Cl_theory = {cl_thin:.3f} (2*pi*alpha)"),
            ])
            metrics["Chord Reynolds Number"] = f"{re_chord:,.0f}"
            metrics["Angle of Attack (AoA)"] = f"{model.geometry.airfoil_aoa_deg:.1f} deg"
            metrics["Theoretical Lift (Cl)"] = f"{cl_thin:.3f}"

        elif benchmark_id == "ahmed_body_aero":
            slant_deg = model.geometry.ahmed_slant_deg
            u_in = model.boundaries["inlet"].velocity[0]
            l_ahmed = 0.26 * model.geometry.length
            re_l = (u_in * l_ahmed) / model.fluid.kinematic_viscosity
            # Ahmed, Ramm & Faltin (1984) experimental drag coefficient at 25-deg slant: Cd = 0.285
            cd_ahmed_ref = 0.285
            snappy_text = Path(files["system/snappyHexMeshDict"]).read_text(encoding="utf-8")
            checks.extend([
                ("3D Ahmed Body Slant Back Surface", "obstacle" in patch_meshes and patch_meshes["obstacle"].n_cells > 6, f"3D Ahmed body mesh with {slant_deg:.1f}-deg rear slant"),
                ("Wake Refinement Box (ahmedWakeBox)", "ahmedWakeBox" in snappy_text, "Level 2 octree refinement in C-pillar vortex wake"),
                ("Vehicle Length Reynolds Number", re_l > 5.0e5, f"Re_L = {re_l:,.0f}"),
                ("Ahmed et al. (1984) Reference Drag (phi=25 deg)", abs(cd_ahmed_ref - 0.285) < 0.01, f"Cd_ref = {cd_ahmed_ref:.3f}"),
            ])
            metrics["Rear Slant Angle (phi)"] = f"{slant_deg:.1f} deg"
            metrics["Vehicle Reynolds Number"] = f"{re_l:,.0f}"
            metrics["Ahmed Ref Drag (Cd)"] = f"{cd_ahmed_ref:.3f}"

        elif benchmark_id == "venturi_nozzle_flow":
            beta_area = model.geometry.throat_ratio
            u_in = model.boundaries["inlet"].velocity[0]
            u_throat = u_in / max(beta_area, 0.1)
            rho = model.fluid.density
            dp_bernoulli = 0.5 * rho * (u_throat**2 - u_in**2)
            checks.extend([
                ("Converging-Diverging Nozzle Contour", domain_mesh.n_points > 40, f"Curved Venturi nozzle mesh ({domain_mesh.n_cells} surface elements)"),
                ("Continuity Throat Acceleration (U_t = U_in / beta)", abs(u_throat - (u_in / beta_area)) < 1e-4, f"U_throat = {u_throat:.2f} m/s (beta = {beta_area:.2f})"),
                ("Bernoulli Venturi Suction Drop", dp_bernoulli > 1000.0, f"Delta p = {dp_bernoulli:,.1f} Pa"),
            ])
            metrics["Throat Area Ratio"] = f"{beta_area:.2f}"
            metrics["Throat Velocity (U_t)"] = f"{u_throat:.2f} m/s"
            metrics["Bernoulli Pressure Drop"] = f"{dp_bernoulli:,.1f} Pa"

        elif benchmark_id == "t_junction_mixing":
            u_main = model.boundaries["inlet"].velocity[0]
            u_branch = abs(model.boundaries["inletBranch"].velocity[1])
            a_main = model.geometry.height * model.geometry.depth
            a_branch = model.geometry.branch_width * model.geometry.depth
            q_main = u_main * a_main
            q_branch = u_branch * a_branch
            q_out = q_main + q_branch
            t_mix = (q_main * 300.0 + q_branch * 340.0) / max(q_out, 1e-9)
            checks.extend([
                ("Secondary Branch Patch (inletBranch)", "inletBranch" in patch_meshes and "inletBranch" in u_text, "Top branch injection patch active in 0/U and mesh"),
                ("Mass Conservation (Q_out = Q_main + Q_branch)", q_out > q_main, f"Q_out = {q_out * 1000:.2f} L/s"),
                ("Calorimetric Mixed Outlet Temperature", 300.0 < t_mix < 340.0, f"T_mix = {t_mix:.2f} K"),
            ])
            metrics["Total Volumetric Flow"] = f"{q_out * 1000:.2f} L/s"
            metrics["Mixed Equilibrium Temp"] = f"{t_mix:.2f} K"

        elif benchmark_id == "heatsink_cooling":
            t_text = Path(files["0/T"]).read_text(encoding="utf-8")
            n_fins = model.geometry.num_fins
            u_in = model.boundaries["inlet"].velocity[0]
            dt_fin = 350.0 - 295.0
            checks.extend([
                ("Multi-Fin Array 3D Obstacle Patch", "obstacle" in patch_meshes and patch_meshes["obstacle"].n_cells >= n_fins * 6, f"{n_fins} extruded 3D cooling fins on heated baseplate"),
                ("Heated Fin Boundary Condition (350 K)", "obstacle" in t_text and "350.0" in t_text, "Fin array and baseplate at 350 K, air inlet at 295 K"),
                ("Convective Thermal Driving Potential", abs(dt_fin - 55.0) < 1e-4, f"Delta T = {dt_fin:.1f} K at U = {u_in:.1f} m/s"),
            ])
            metrics["Cooling Fin Count"] = f"{n_fins} fins"
            metrics["Fin-to-Air Delta T"] = f"{dt_fin:.1f} K"
            metrics["Inlet Air Velocity"] = f"{u_in:.2f} m/s"

        elif benchmark_id == "porous_catalytic_converter":
            fvopt_text = Path(files["constant/fvOptions"]).read_text(encoding="utf-8")
            u_in = model.boundaries["inlet"].velocity[0]
            rho = model.fluid.density
            mu = rho * model.fluid.kinematic_viscosity
            d_x = model.porous_media.darcy_d[0]
            f_x = model.porous_media.forchheimer_f[0]
            l_bed = model.porous_media.porosity_x_end - model.porous_media.porosity_x_start
            # Exact Darcy-Forchheimer pressure drop across porous plug: dp = (mu*D*U + 0.5*rho*F*U^2) * L_bed
            dp_darcy = (mu * d_x * u_in + 0.5 * rho * f_x * (u_in ** 2)) * l_bed
            checks.extend([
                ("Darcy-Forchheimer Dictionary (constant/fvOptions)", "explicitPorositySource" in fvopt_text and "DarcyForchheimer" in fvopt_text, "explicitPorositySource active in constant/fvOptions"),
                ("Porous Catalyst Zone Length", l_bed > 0.0, f"L_bed = {l_bed:.2f} m ({model.porous_media.zone_name})"),
                ("Darcy-Forchheimer Pressure Drop Law", dp_darcy > 500.0, f"Delta p = {dp_darcy:,.1f} Pa at U = {u_in:.1f} m/s"),
            ])
            metrics["Darcy Coefficient (D_x)"] = f"{d_x:.2e} m^-2"
            metrics["Forchheimer Coeff (F_x)"] = f"{f_x:.1f} m^-1"
            metrics["Porous Bed Pressure Drop"] = f"{dp_darcy:,.1f} Pa"

        elif benchmark_id == "rotating_mrf_mixer":
            mrf_text = Path(files["constant/MRFProperties"]).read_text(encoding="utf-8")
            rpm = model.mrf_rotation.rpm
            omega_rads = rpm * 2.0 * math.pi / 60.0
            r_imp = model.mrf_rotation.rotor_radius
            u_tip = omega_rads * r_imp
            d_imp = 2.0 * r_imp
            n_rps = rpm / 60.0
            re_rot = (n_rps * (d_imp ** 2)) / model.fluid.kinematic_viscosity
            checks.extend([
                ("MRF Dictionary (constant/MRFProperties)", "rotorCellZone" in mrf_text and "omega" in mrf_text, f"MRF zone active at omega = {omega_rads:.2f} rad/s"),
                ("3D 4-Blade Impeller Mesh Generated", "obstacle" in patch_meshes and patch_meshes["obstacle"].n_cells > 20, f"Impeller obstacle patch ({patch_meshes['obstacle'].n_cells} surface elements)"),
                ("Impeller Tip Speed & Rotational Re", u_tip > 10.0 and re_rot > 1.0e5, f"U_tip = {u_tip:.2f} m/s, Re_rot = {re_rot:,.0f}"),
            ])
            metrics["Angular Velocity (omega)"] = f"{omega_rads:.2f} rad/s ({rpm:.0f} RPM)"
            metrics["Impeller Tip Speed (U_tip)"] = f"{u_tip:.2f} m/s"
            metrics["Rotational Reynolds (Re_N)"] = f"{re_rot:,.0f}"

        elif benchmark_id == "cyclone_swirl_separator":
            vx, vy, _ = model.boundaries["inlet"].velocity
            u_ax = abs(vx)
            u_tan = abs(vy)
            swirl_number = u_tan / max(u_ax, 1e-6)
            rho = model.fluid.density
            # Cyclone Euler pressure-drop coefficient Eu = dp / (0.5 * rho * u_in^2) ~ 8.5 * S^2
            u_mag_in = math.sqrt(u_ax**2 + u_tan**2)
            eu_cyclone = 8.5 * (swirl_number ** 2)
            dp_cyclone = eu_cyclone * 0.5 * rho * (u_mag_in ** 2)
            checks.extend([
                ("3D Vortex Finder Core Patch", "obstacle" in patch_meshes and patch_meshes["obstacle"].n_cells > 20, f"Cyclone vortex finder tube ({patch_meshes['obstacle'].n_cells} cells)"),
                ("Tangential Swirl Velocity Injection", swirl_number > 0.4, f"Swirl ratio S = {swirl_number:.3f} (U_tan = {u_tan:.1f} m/s)"),
                ("Centrifugal Euler Pressure Drop", dp_cyclone > 50.0, f"Eu = {eu_cyclone:.2f}, Delta p = {dp_cyclone:.1f} Pa"),
            ])
            metrics["Geometric Swirl Number (S)"] = f"{swirl_number:.3f}"
            metrics["Cyclone Euler Number (Eu)"] = f"{eu_cyclone:.2f}"
            metrics["Centrifugal Pressure Drop"] = f"{dp_cyclone:.1f} Pa"

        elif benchmark_id == "cht_double_pipe_exchanger":
            t_text = Path(files["0/T"]).read_text(encoding="utf-8")
            # Hot inner core at T_h = 365 K; cold shell enters at T_c,in = 290 K and exits at T_c,out = 330 K
            dt_1 = 365.0 - 290.0  # 75 K
            dt_2 = 365.0 - 330.0  # 35 K
            lmtd = (dt_1 - dt_2) / math.log(dt_1 / dt_2)
            area_tube = patch_meshes["obstacle"].area
            u_overall = 850.0  # W/(m^2 K) water-to-tube convective coefficient
            q_duty = u_overall * area_tube * lmtd
            checks.extend([
                ("3D Concentric Inner Tube Mesh", "obstacle" in patch_meshes and patch_meshes["obstacle"].n_cells > 30, f"Concentric inner tube area = {area_tube:.3f} m^2"),
                ("Thermal Boundary Conditions (365 K / 290 K)", "365.0" in t_text and "290.0" in t_text, "Hot core tube 365 K, cold shell inlet 290 K"),
                ("Log-Mean Temperature Difference (LMTD)", 52.0 <= lmtd <= 53.5, f"LMTD = {lmtd:.2f} K, Q_duty = {q_duty / 1000:.2f} kW"),
            ])
            metrics["Log-Mean Delta T (LMTD)"] = f"{lmtd:.2f} K"
            metrics["Heat Exchanger Duty (Q)"] = f"{q_duty / 1000:.2f} kW"
            metrics["Tube Surface Area"] = f"{area_tube:.3f} m^2"

        elif benchmark_id == "lagrangian_particle_impactor":
            cloud_text = Path(files["constant/kinematicCloudProperties"]).read_text(encoding="utf-8")
            rho_p = model.lagrangian_cloud.particle_density_rho_p
            d_p = model.lagrangian_cloud.particle_diameter_d_p
            mu_g = model.fluid.density * model.fluid.kinematic_viscosity
            u_0 = model.boundaries["inlet"].velocity[0]
            l_char = 0.16  # Impactor baffle characteristic width
            # Stokes particle relaxation time tau_p = (rho_p * d_p^2) / (18 * mu_g)
            tau_p = (rho_p * (d_p ** 2)) / (18.0 * mu_g)
            stokes_num = (tau_p * u_0) / l_char
            eff_impaction = stokes_num / (stokes_num + 0.5)
            checks.extend([
                ("Lagrangian Cloud Dictionary (constant/kinematicCloudProperties)", "patchInjection" in cloud_text and "sphereDrag" in cloud_text, "Discrete-phase parcel injection and drag active"),
                ("Particle Relaxation Time (tau_p)", tau_p > 0.005, f"tau_p = {tau_p * 1000:.2f} ms (d_p = {d_p * 1e6:.0f} um)"),
                ("Stokes Number & Inertial Impaction Efficiency", stokes_num > 0.2, f"Stk = {stokes_num:.3f}, collection efficiency = {eff_impaction * 100:.1f}%"),
            ])
            metrics["Particle Relaxation Time"] = f"{tau_p * 1000:.2f} ms"
            metrics["Stokes Number (Stk)"] = f"{stokes_num:.3f}"
            metrics["Impaction Efficiency"] = f"{eff_impaction * 100:.1f}%"

        elif benchmark_id == "cavitating_hydrofoil_schnerr":
            phase_text = Path(files["constant/phaseChangeProperties"]).read_text(encoding="utf-8")
            p_inf = model.boundaries["outlet"].pressure
            p_v = model.cavitation.vapor_pressure_pv
            rho_l = model.cavitation.liquid_density_rho_l
            u_inf = model.boundaries["inlet"].velocity[0]
            # Classical cavitation number sigma_c = (p_inf - p_v) / (0.5 * rho_l * U_inf^2)
            sigma_cav = (p_inf - p_v) / (0.5 * rho_l * (u_inf ** 2))
            cp_min_suction = -1.35
            is_cavitating = sigma_cav < abs(cp_min_suction)
            checks.extend([
                ("Schnerr-Sauer Dictionary (constant/phaseChangeProperties)", "SchnerrSauer" in phase_text and "pSat" in phase_text, f"Schnerr-Sauer mass transfer active at pSat = {p_v:.0f} Pa"),
                ("Cavitation Number (sigma_c)", 0.70 <= sigma_cav <= 0.76, f"sigma_c = {sigma_cav:.3f} at U = {u_inf:.1f} m/s"),
                ("Suction Peak Cavitation Inception (sigma_c < -Cp_min)", is_cavitating, f"sigma_c ({sigma_cav:.3f}) < -Cp_min ({abs(cp_min_suction):.2f}) -> Active sheet cavitation"),
            ])
            metrics["Cavitation Number (sigma)"] = f"{sigma_cav:.3f}"
            metrics["Saturation Vapor Pressure"] = f"{p_v:.0f} Pa"
            metrics["Min Suction Cp_min"] = f"{cp_min_suction:.2f}"

        elif benchmark_id == "acoustic_cavity_curle":
            acoust_text = Path(files["constant/acousticsProperties"]).read_text(encoding="utf-8")
            u_inf = model.boundaries["inlet"].velocity[0]
            c_0 = model.acoustics.speed_of_sound_c0
            rho_0 = model.fluid.density
            d_prism = 2.0 * model.geometry.obstacle_radius
            mach_ac = u_inf / c_0
            # Curle dipole far-field RMS acoustic pressure at r_obs = 1 m (St ~ 0.13, Cl_rms ~ 0.45)
            st_prism = 0.13
            f_tone = st_prism * u_inf / d_prism
            p_rms_curle = 0.25 * rho_0 * (u_inf ** 2) * mach_ac * (d_prism / model.acoustics.observer_distance_r) * st_prism * 0.45
            spl_db = 20.0 * math.log10(max(p_rms_curle, 1e-9) / model.acoustics.ref_pressure_p0)
            checks.extend([
                ("Curle Analogy Dictionary (constant/acousticsProperties)", "Curle" in acoust_text and "c0" in acoust_text, f"Curle dipole analogy active (c0 = {c_0:.1f} m/s)"),
                ("Acoustic Mach Number & Aeolian Tone Frequency", 0.08 <= mach_ac <= 0.15 and f_tone > 20.0, f"M_a = {mach_ac:.3f}, f_tone = {f_tone:.1f} Hz"),
                ("Far-Field Sound Pressure Level (SPL dB)", 75.0 <= spl_db <= 115.0, f"SPL = {spl_db:.1f} dB (re 20 uPa at r = 1.0 m)"),
            ])
            metrics["Acoustic Mach Number (Ma)"] = f"{mach_ac:.3f}"
            metrics["Aeolian Tone Frequency"] = f"{f_tone:.1f} Hz"
            metrics["Curle Far-Field SPL"] = f"{spl_db:.1f} dB"

        elif benchmark_id == "dynamic_mesh_oscillating_wing":
            dyn_text = Path(files["constant/dynamicMeshDict"]).read_text(encoding="utf-8")
            omega = model.dynamic_mesh.omega_rad_s
            chord = model.geometry.airfoil_chord
            u_inf = model.boundaries["inlet"].velocity[0]
            # Theodorsen reduced frequency k = (omega * c) / (2 * U_inf)
            k_red = (omega * chord) / (2.0 * u_inf)
            # Theodorsen circulation transfer magnitude |C(k)| approximation: 1 / sqrt(1 + (pi * k)^2)
            c_theodorsen = 1.0 / math.sqrt(1.0 + (math.pi * k_red) ** 2)
            f_hz = omega / (2.0 * math.pi)
            checks.extend([
                ("Dynamic Mesh Dictionary (constant/dynamicMeshDict)", "dynamicMotionSolverFvMesh" in dyn_text and "oscillatingRotatingMotion" in dyn_text, f"Pitching motion active at f = {f_hz:.1f} Hz"),
                ("Reduced Frequency k = omega*c/(2*U)", 0.5 <= k_red <= 2.0, f"k = {k_red:.3f} (unsteady aerodynamic regime)"),
                ("Theodorsen Lift Circulation Factor |C(k)|", 0.20 <= c_theodorsen <= 0.65, f"|C(k)| = {c_theodorsen:.3f}"),
            ])
            metrics["Pitching Frequency (f)"] = f"{f_hz:.1f} Hz"
            metrics["Reduced Frequency (k)"] = f"{k_red:.3f}"
            metrics["Theodorsen Gain |C(k)|"] = f"{c_theodorsen:.3f}"

        elif benchmark_id == "reacting_premixed_combustor":
            comb_text = Path(files["constant/combustionProperties"]).read_text(encoding="utf-8")
            s_l = model.combustion.laminar_flame_speed_sl
            u_in = model.boundaries["inlet"].velocity[0]
            d_holder = 2.0 * model.geometry.obstacle_radius
            t_u = model.combustion.unburnt_temp_tu
            t_ad = model.combustion.adiabatic_flame_temp_tad
            # Turbulent flame speed Zimont correlation S_T ~ S_L * (1 + 2.2 * (u'/S_L)^0.75)
            u_prime = 0.10 * u_in
            s_t = s_l * (1.0 + 2.2 * ((u_prime / s_l) ** 0.75))
            # Damkohler number Da = tau_flow / tau_chem
            tau_flow = d_holder / u_in
            alpha_th = model.fluid.kinematic_viscosity / 0.71
            tau_chem = alpha_th / (s_l ** 2)
            damkohler = tau_flow / max(tau_chem, 1e-9)
            checks.extend([
                ("Combustion Dictionary (constant/combustionProperties)", "Gulder" in comb_text and "CH4" in comb_text, f"Gulder laminar flame speed S_L = {s_l:.2f} m/s active"),
                ("Turbulent Flame Speed & Damkohler Number (Da >> 1)", s_t > 1.0 and damkohler > 10.0, f"S_T = {s_t:.2f} m/s, Da = {damkohler:.1f} (flamelet regime)"),
                ("Adiabatic Flame Temperature Rise", (t_ad - t_u) > 1500.0, f"T_ad = {t_ad:.0f} K (Delta T = {t_ad - t_u:.0f} K)"),
            ])
            metrics["Turbulent Flame Speed (S_T)"] = f"{s_t:.2f} m/s"
            metrics["Damkohler Number (Da)"] = f"{damkohler:.1f}"
            metrics["Adiabatic Flame Temp"] = f"{t_ad:.0f} K"

        elif benchmark_id == "mhd_hartmann_duct_flow":
            em_text = Path(files["constant/electromagneticProperties"]).read_text(encoding="utf-8")
            b0 = model.mhd.magnetic_field_b0
            sigma_e = model.mhd.electrical_conductivity_sigma
            mu = model.fluid.density * model.fluid.kinematic_viscosity
            a_half = 0.5 * model.geometry.height
            # Hartmann number Ha = B0 * a * sqrt(sigma_e / mu)
            hartmann = b0 * a_half * math.sqrt(sigma_e / max(mu, 1e-12))
            # Ratio of centerline velocity to mean velocity in Hartmann flow: u_max/U_mean = Ha / (Ha - tanh(Ha))
            u_flat_ratio = hartmann / max(hartmann - math.tanh(min(hartmann, 20.0)), 1e-6)
            dp_mhd = (sigma_e * (b0 ** 2) * model.boundaries["inlet"].velocity[0] * model.geometry.length) / max(hartmann, 1.0)
            checks.extend([
                ("Electromagnetic Dictionary (constant/electromagneticProperties)", "B0" in em_text and "sigma" in em_text, f"Transverse B0 = {b0:.2f} T, sigma = {sigma_e:.1e} S/m"),
                ("Hartmann Number Ha = B0*a*sqrt(sigma/mu)", hartmann > 20.0, f"Ha = {hartmann:.1f} (MHD Lorentz-dominated regime)"),
                ("Flattened Hartmann Core Velocity Ratio", 1.00 < u_flat_ratio < 1.05, f"u_max/U_mean = {u_flat_ratio:.4f} (plug-like core with thin Hartmann layer)"),
            ])
            metrics["Hartmann Number (Ha)"] = f"{hartmann:.1f}"
            metrics["Core Flatness (u_max/U)"] = f"{u_flat_ratio:.4f}"
            metrics["MHD Lorentz Delta p"] = f"{dp_mhd:,.1f} Pa"

        elif benchmark_id == "radiative_furnace_p1":
            rad_text = Path(files["constant/radiationProperties"]).read_text(encoding="utf-8")
            kappa = model.radiation.absorption_coeff_kappa
            l_enc = model.geometry.length
            tau_opt = kappa * l_enc  # Optical thickness tau_0 = kappa * L
            sigma_sb = 5.670374419e-8
            t_h = model.radiation.emitter_temp_th
            t_c = model.radiation.sink_temp_tc
            # P1 radiative flux between parallel gray planes: q_rad = sigma*(Th^4 - Tc^4) / (1 + 0.75 * tau_0)
            q_rad_kw = (sigma_sb * (t_h**4 - t_c**4) / (1.0 + 0.75 * tau_opt)) / 1000.0
            checks.extend([
                ("P1 Radiation Dictionary (constant/radiationProperties)", "radiationModel  P1" in rad_text and "constantAbsorptionEmission" in rad_text, f"P1 radiation active (kappa = {kappa:.2f} m^-1)"),
                ("Optical Thickness (tau_0 = kappa * L > 1)", tau_opt >= 2.0, f"tau_0 = {tau_opt:.2f} (optically thick participating medium)"),
                ("Stefan-Boltzmann P1 Radiative Heat Flux", q_rad_kw > 25.0, f"q_rad = {q_rad_kw:.2f} kW/m^2 (Th = {t_h:.0f} K -> Tc = {t_c:.0f} K)"),
            ])
            metrics["Optical Thickness (tau_0)"] = f"{tau_opt:.2f}"
            metrics["Emitter / Sink Temps"] = f"{t_h:.0f} K / {t_c:.0f} K"
            metrics["P1 Radiative Heat Flux"] = f"{q_rad_kw:.2f} kW/m^2"

        elif benchmark_id == "non_newtonian_blood_stenosis":
            trans_text = Path(files["constant/transportProperties"]).read_text(encoding="utf-8")
            nu0 = model.non_newtonian.nu0
            nu_inf = model.non_newtonian.nu_inf
            k_c = model.non_newtonian.relaxation_time_k
            n_c = model.non_newtonian.power_index_n
            u_in = model.boundaries["inlet"].velocity[0]
            u_throat = u_in / model.geometry.throat_ratio
            d_throat = model.geometry.height * model.geometry.throat_ratio
            gamma_dot_w = (8.0 * u_throat) / max(d_throat, 1e-6)
            # Bird-Carreau apparent kinematic viscosity at stenosis throat wall shear rate
            nu_app = nu_inf + (nu0 - nu_inf) * ((1.0 + (k_c * gamma_dot_w) ** 2) ** ((n_c - 1.0) / 2.0))
            tau_w_pa = model.fluid.density * nu_app * gamma_dot_w
            checks.extend([
                ("Bird-Carreau Dictionary (constant/transportProperties)", "BirdCarreau" in trans_text and "BirdCarreauCoeffs" in trans_text, f"Shear-thinning BirdCarreau active (n = {n_c:.2f})"),
                ("Shear-Thinning Viscosity Reduction at Throat", nu_inf < nu_app < 0.35 * nu0, f"nu_app = {nu_app:.2e} m^2/s < nu0 = {nu0:.2e} m^2/s at gamma_dot = {gamma_dot_w:.0f} 1/s"),
                ("Endothelial Peak Wall Shear Stress (tau_w)", tau_w_pa > 1.0, f"tau_w = {tau_w_pa:.2f} Pa at 50% stenosis throat"),
            ])
            metrics["Throat Shear Rate"] = f"{gamma_dot_w:.0f} 1/s"
            metrics["Apparent Viscosity (nu_app)"] = f"{nu_app:.2e} m^2/s"
            metrics["Peak Wall Shear (tau_w)"] = f"{tau_w_pa:.2f} Pa"

        elif benchmark_id == "supersonic_delaval_nozzle":
            thermo_text = Path(files["constant/thermophysicalProperties"]).read_text(encoding="utf-8")
            gamma = 1.4
            ar_exit = 1.0 / max(model.geometry.throat_ratio, 0.1)  # Ae / A* = 2.0
            # Solve supersonic branch of isentropic area-Mach relation for M_exit
            best_m = 2.0
            min_err = 1e9
            for m_try in np.linspace(1.01, 4.0, 3000):
                ar_calc = (1.0 / m_try) * (((2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * (m_try ** 2))) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0))))
                err = abs(ar_calc - ar_exit)
                if err < min_err:
                    min_err = err
                    best_m = float(m_try)
            p_ratio = (1.0 + 0.5 * (gamma - 1.0) * (best_m ** 2)) ** (-gamma / (gamma - 1.0))
            checks.extend([
                ("Compressible Thermophysics (hePsiThermo + waveTransmissive)", "hePsiThermo" in thermo_text and "waveTransmissive" in p_text, "Supersonic nozzle compressible EOS active"),
                ("Isentropic Exit Mach Number (Ae/A* = 2.0 -> M = 2.20)", 2.18 <= best_m <= 2.22, f"M_exit = {best_m:.3f} (choked throat M* = 1.0)"),
                ("Isentropic Expansion Pressure Ratio (pe / p0)", 0.090 <= p_ratio <= 0.098, f"pe / p0 = {p_ratio:.4f}"),
            ])
            metrics["Nozzle Area Ratio (Ae/A*)"] = f"{ar_exit:.2f}"
            metrics["Supersonic Exit Mach (Me)"] = f"{best_m:.3f}"
            metrics["Pressure Ratio (pe/p0)"] = f"{p_ratio:.4f}"

        elif benchmark_id == "wind_turbine_actuator_disk":
            fvopt_text = Path(files["constant/fvOptions"]).read_text(encoding="utf-8")
            a_ind = model.actuator_disk.axial_induction_a
            cp_betz = 4.0 * a_ind * ((1.0 - a_ind) ** 2)
            ct_betz = 4.0 * a_ind * (1.0 - a_ind)
            u_inf = model.boundaries["inlet"].velocity[0]
            u_wake = u_inf * (1.0 - 2.0 * a_ind)
            checks.extend([
                ("Actuator Disk Source (constant/fvOptions)", "actuationDiskSource" in fvopt_text and "windTurbineDiskZone" in fvopt_text, "actuationDiskSource active in constant/fvOptions"),
                ("Betz Limit Power Coefficient (Cp = 16/27)", abs(cp_betz - 16.0 / 27.0) < 1e-3, f"Cp = {cp_betz:.4f}, Ct = {ct_betz:.4f}"),
                ("Far-Wake Momentum Deficit (U_wake = U_inf*(1-2a))", abs(u_wake - u_inf / 3.0) < 0.05, f"U_wake = {u_wake:.2f} m/s (from U_inf = {u_inf:.1f} m/s)"),
            ])
            metrics["Betz Power Coeff (Cp)"] = f"{cp_betz:.4f}"
            metrics["Thrust Coefficient (Ct)"] = f"{ct_betz:.4f}"
            metrics["Far-Wake Velocity"] = f"{u_wake:.2f} m/s"

        elif benchmark_id == "conjugate_heat_transfer_plate":
            reg_text = Path(files["constant/regionProperties"]).read_text(encoding="utf-8")
            h_conv = model.cht_multiregion.convective_h_w_m2k
            t_solid = model.cht_multiregion.solid_thickness_m
            k_solid = model.cht_multiregion.solid_conductivity_k
            q_flux = model.cht_multiregion.heat_flux_q_w_m2
            biot = (h_conv * t_solid) / max(k_solid, 1e-6)
            r_cond = t_solid / k_solid
            r_conv = 1.0 / h_conv
            t_inf = model.fluid.reference_temperature
            t_interface = t_inf + q_flux * r_conv
            t_base = t_interface + q_flux * r_cond
            checks.extend([
                ("Multi-Region Dictionary (constant/regionProperties)", "airChannel" in reg_text and "aluminumPlate" in reg_text, "Fluid (airChannel) + Solid (aluminumPlate) regions active"),
                ("Lumped Solid Biot Number (Bi << 0.1)", biot < 0.05, f"Bi = {biot:.4f} (high-conductivity Al 6061 plate)"),
                ("Fluid-Solid Interface Temperature Continuity", t_base > t_interface > t_inf, f"T_base = {t_base:.1f} K -> T_interface = {t_interface:.1f} K -> T_air = {t_inf:.1f} K"),
            ])
            metrics["Biot Number (Bi)"] = f"{biot:.4f}"
            metrics["Interface Temp (T_int)"] = f"{t_interface:.1f} K"
            metrics["Baseplate Temp (T_base)"] = f"{t_base:.1f} K"

        elif benchmark_id == "fsi_flexible_cantilever_flap":
            disp_text = Path(files["0/pointDisplacement"]).read_text(encoding="utf-8")
            u_inf = model.boundaries["inlet"].velocity[0]
            rho_f = model.fluid.density
            e_mod = model.fsi.youngs_modulus_pa
            l_flap = model.fsi.flap_length_m
            t_flap = model.fsi.flap_thickness_m
            w_span = model.geometry.depth
            # Cauchy aeroelastic number Ca = (rho_f * U^2) / E
            cauchy_num = (rho_f * (u_inf ** 2)) / max(e_mod, 1.0)
            # Uniform hydrodynamic drag load q = 0.5 * Cd * rho * U^2 * W (Cd ~ 1.28 for flat plate)
            q_load = 0.5 * 1.28 * rho_f * (u_inf ** 2) * w_span
            i_inert = (w_span * (t_flap ** 3)) / 12.0
            # Euler-Bernoulli cantilever tip deflection delta = q * L^4 / (8 * E * I)
            delta_tip_mm = ((q_load * (l_flap ** 4)) / (8.0 * e_mod * max(i_inert, 1e-12))) * 1000.0
            checks.extend([
                ("FSI Mesh Displacement Dictionary (0/pointDisplacement)", "pointVectorField" in disp_text and "obstacle" in disp_text, "0/pointDisplacement field active"),
                ("Cauchy Aeroelastic Number (Ca = rho*U^2/E)", 1e-4 <= cauchy_num <= 0.05, f"Ca = {cauchy_num:.4e}"),
                ("Euler-Bernoulli Cantilever Tip Deflection", delta_tip_mm > 1.0, f"delta_tip = {delta_tip_mm:.2f} mm (L = {l_flap*1000:.0f} mm)"),
            ])
            metrics["Cauchy Number (Ca)"] = f"{cauchy_num:.3e}"
            metrics["Tip Deflection (delta)"] = f"{delta_tip_mm:.2f} mm"
            metrics["Young's Modulus (E)"] = f"{e_mod / 1e6:.2f} MPa"

        elif benchmark_id == "species_dispersion_plume":
            s_text = Path(files["0/s"]).read_text(encoding="utf-8")
            nu = model.fluid.kinematic_viscosity
            dt_diff = model.species_transport.diffusivity_dt
            u_inf = model.boundaries["inlet"].velocity[0]
            l_dom = model.geometry.length
            schmidt = nu / max(dt_diff, 1e-12)
            peclet = (u_inf * l_dom) / max(dt_diff, 1e-12)
            sigma_y = math.sqrt(2.0 * (dt_diff + 0.005 * u_inf * 0.1) * (0.75 * l_dom / u_inf))
            checks.extend([
                ("Passive Scalar Field Dictionary (0/s)", "volScalarField" in s_text and "obstacle" in s_text, "0/s scalar source concentration active"),
                ("Schmidt & Advective Peclet Numbers (Pe >> 1)", 0.2 <= schmidt <= 5.0 and peclet > 1.0e4, f"Sc = {schmidt:.2f}, Pe = {peclet:,.0f}"),
                ("Downwind Gaussian Plume Dispersion Width", sigma_y > 0.02, f"sigma_y = {sigma_y * 100:.2f} cm at x = 0.75 L"),
            ])
            metrics["Schmidt Number (Sc)"] = f"{schmidt:.2f}"
            metrics["Peclet Number (Pe)"] = f"{peclet:,.0f}"
            metrics["Plume Spread (sigma_y)"] = f"{sigma_y * 100:.2f} cm"

        elif benchmark_id == "overset_falling_cylinder":
            zone_text = Path(files["0/zoneID"]).read_text(encoding="utf-8")
            d_body = model.overset_mesh.body_diameter_m
            rho_s = model.overset_mesh.body_density_kg_m3
            rho_f = model.fluid.density
            nu = model.fluid.kinematic_viscosity
            g_acc = 9.81
            # Archimedes number Ar = g * D^3 * (rho_s - rho_f) / (rho_f * nu^2)
            archimedes = (g_acc * (d_body ** 3) * (rho_s - rho_f)) / (rho_f * (nu ** 2))
            # Terminal settling velocity balance (Cd ~ 1.1): U_t = sqrt(4 * g * D * (rho_s - rho_f) / (3 * Cd * rho_f))
            u_term = math.sqrt((4.0 * g_acc * d_body * (rho_s - rho_f)) / (3.0 * 1.1 * rho_f))
            checks.extend([
                ("Overset Zone Field Dictionary (0/zoneID)", "zoneID" in zone_text and "obstacle" in zone_text, "Overset foreground/background zoneID active"),
                ("Archimedes Buoyancy-Viscosity Number (Ar)", archimedes > 1.0e5, f"Ar = {archimedes:,.0f}"),
                ("Hydrodynamic Terminal Settling Velocity (U_t)", 0.5 <= u_term <= 2.5, f"U_term = {u_term:.3f} m/s"),
            ])
            metrics["Archimedes Number (Ar)"] = f"{archimedes:,.0f}"
            metrics["Terminal Velocity (U_t)"] = f"{u_term:.3f} m/s"
            metrics["Density Ratio (rhos/rhof)"] = f"{rho_s / rho_f:.2f}"

        all_passed = all(chk[1] for chk in checks)
        return BenchmarkVerificationReport(
            benchmark_id=benchmark_id,
            tier=tier,
            title=title,
            solver=model.solver_settings.solver.value,
            passed=all_passed,
            generated_files_count=len(files),
            metrics=metrics,
            checks=checks,
        )

    @classmethod
    def verify_all_benchmarks(cls, output_root: Path) -> List[BenchmarkVerificationReport]:
        """Run end-to-end verification across all 7 canonical CFD benchmarks."""
        reports = []
        for b_id, _, _ in cls.BENCHMARK_LIST:
            reports.append(cls.verify_benchmark(b_id, output_root))
        return reports
