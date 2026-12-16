"""Data models representing an OpenFOAM simulation case.

Stores geometry, mesh specifications, boundary conditions, fluid properties,
turbulence configuration, and solver settings in a unified model.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional, Tuple


class TurbulenceModelType(str, Enum):
    LAMINAR = "laminar"
    K_EPSILON = "kEpsilon"
    K_OMEGA_SST = "kOmegaSST"
    SPALART_ALLMARAS = "SpalartAllmaras"


class SolverType(str, Enum):
    SIMPLE_FOAM = "simpleFoam"              # Steady-state incompressible isothermal
    PIMPLE_FOAM = "pimpleFoam"              # Transient incompressible
    INTER_FOAM = "interFoam"                # Transient multiphase free surface (VOF)
    BUOYANT_SIMPLE_FOAM = "buoyantSimpleFoam" # Steady-state natural convection & heat transfer
    RHO_SIMPLE_FOAM = "rhoSimpleFoam"       # Steady-state compressible


class BoundaryType(str, Enum):
    VELOCITY_INLET = "velocityInlet"
    PRESSURE_OUTLET = "pressureOutlet"
    NO_SLIP_WALL = "noSlipWall"
    MOVING_WALL = "movingWall"             # Tangential moving wall (e.g. lid-driven cavity)
    ISOTHERMAL_WALL = "isothermalWall"     # Fixed-temperature no-slip wall (thermal CFD)
    ADIABATIC_WALL = "adiabaticWall"       # Zero-heat-flux no-slip wall
    SLIP_WALL = "slipWall"
    ATMOSPHERE_OUTLET = "atmosphereOutlet" # Free-surface VOF open top boundary
    WAVE_TRANSMISSIVE = "waveTransmissive" # Non-reflecting compressible supersonic/transonic outlet
    SYMMETRY = "symmetry"
    EMPTY_2D = "empty"                     # For 2D simulations in OpenFOAM


@dataclass
class ForceCoeffsSettings:
    """Aerodynamic forces and moment coefficients calculation settings."""
    enabled: bool = True
    patches: List[str] = field(default_factory=lambda: ["obstacle"])
    lift_dir: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    drag_dir: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    pitch_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    mag_u_inf: float = 1.0        # Freestream velocity (m/s)
    l_ref: float = 0.1            # Reference length (m)
    a_ref: float = 0.01           # Reference area (m^2)
    rho_ref: float = 1.225        # Reference density (kg/m^3)
    cof_g: Tuple[float, float, float] = (0.5, 0.25, 0.05)  # Center of rotation


@dataclass
class BoundaryCondition:
    """Represents a boundary patch condition."""
    name: str
    btype: BoundaryType = BoundaryType.NO_SLIP_WALL
    
    # Velocity parameters (m/s)
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    
    # Pressure parameters (m^2/s^2 for kinematic pressure, or Pa)
    pressure: float = 0.0

    # Temperature parameters (Kelvin) for thermal CFD
    temperature: float = 300.0   # K
    
    # Turbulence inlet specs (auto-calculated or manual)
    turbulent_intensity: float = 0.05  # 5% default
    turbulent_length_scale: float = 0.01 # m
    k_value: Optional[float] = None
    omega_value: Optional[float] = None

    def calculate_turbulence_values(self, ref_velocity: float) -> Tuple[float, float]:
        """Compute estimated k and omega from intensity and length scale."""
        u_mag = max(abs(ref_velocity), 1e-4)
        k = 1.5 * (u_mag * self.turbulent_intensity) ** 2
        l = max(self.turbulent_length_scale, 1e-4)
        omega = (k ** 0.5) / (0.09 ** 0.25 * l)
        return k, omega


@dataclass
class FluidProperties:
    """Incompressible & thermal fluid properties."""
    name: str = "Air (standard)"
    kinematic_viscosity: float = 1.5e-5  # nu [m^2/s]
    density: float = 1.225              # rho [kg/m^3]
    prandtl_number: float = 0.71        # Pr
    turbulent_prandtl: float = 0.85     # Pr_t
    thermal_expansion_beta: float = 3.3e-3 # 1/K (approx 1/T_ref for ideal gas)
    reference_temperature: float = 300.0   # T_ref [K]


@dataclass
class BoundaryLayerSettings:
    """Viscous boundary layer inflation parameters for snappyHexMesh."""
    enabled: bool = True
    target_yplus: float = 30.0          # Target y+ (30-100 for wall functions, ~1 for resolved)
    num_layers: int = 5
    expansion_ratio: float = 1.2
    final_layer_thickness_ratio: float = 0.5


@dataclass
class RefinementBox:
    """3D bounding box region for local mesh refinement in snappyHexMesh."""
    enabled: bool = True
    name: str = "wakeRefinementBox"
    min_pt: Tuple[float, float, float] = (0.4, 0.1, 0.0)
    max_pt: Tuple[float, float, float] = (1.5, 0.4, 0.1)
    refinement_level: int = 2           # Refinement level (splits cells by 2^level)


@dataclass
class ThermophysicalProperties:
    """Compressible gas thermodynamics and Sutherland transport model."""
    mol_weight: float = 28.96           # kg/kmol (Air)
    cp: float = 1004.5                  # Specific heat at constant pressure [J/(kg·K)]
    hf: float = 0.0                     # Heat of formation [J/kg]
    sutherland_as: float = 1.458e-6     # Sutherland coefficient As [kg/(m·s·K^0.5)]
    sutherland_ts: float = 110.4        # Sutherland temperature Ts [K]
    prandtl: float = 0.71               # Prandtl number [-]


@dataclass
class SolverSettings:
    """Numerical solver and time control settings."""
    solver: SolverType = SolverType.SIMPLE_FOAM
    start_time: float = 0.0
    end_time: float = 500.0             # For steady-state simpleFoam, iterations
    delta_t: float = 1.0                # Iteration step or dt
    write_interval: float = 50.0
    convergence_tolerance_p: float = 1e-4
    convergence_tolerance_u: float = 1e-4
    convergence_tolerance_k: float = 1e-4
    convergence_tolerance_omega: float = 1e-4
    convergence_tolerance_t: float = 1e-4
    num_processors: int = 1             # Parallel decomposition
    pin_pressure_reference: bool = False  # Emits pRefCell 0; pRefValue 0; in fvSolution
    adjust_time_step: bool = False        # Adaptive Courant time-stepping in controlDict
    max_courant: float = 0.8              # Target maxCo when adjust_time_step is True


@dataclass
class GeometryConfig:
    """Specification of the geometric domain and meshing."""
    domain_type: str = "channel_with_obstacle"
    length: float = 2.0   # x
    height: float = 0.5   # y
    depth: float = 0.1    # z
    obstacle_x: float = 0.5
    obstacle_y: float = 0.25
    obstacle_radius: float = 0.05
    step_x: float = 0.4
    step_height: float = 0.1
    airfoil_chord: float = 0.35
    airfoil_aoa_deg: float = 6.0
    ahmed_slant_deg: float = 25.0
    throat_ratio: float = 0.45
    branch_width: float = 0.15
    num_fins: int = 4
    wedge_angle_deg: float = 10.0
    mesh_cells_x: int = 80
    mesh_cells_y: int = 30
    mesh_cells_z: int = 1
    grading_x: float = 1.0
    grading_y: float = 1.0
    grading_z: float = 1.0
    boundary_layers: BoundaryLayerSettings = field(default_factory=BoundaryLayerSettings)
    refinement_box: RefinementBox = field(default_factory=RefinementBox)
    cad_file_path: Optional[str] = None
    custom_bodies: List[Dict[str, object]] = field(default_factory=list)


@dataclass
class MultiphaseSettings:
    """Multiphase Volume of Fluid (VOF) configuration for interFoam."""
    phase1_name: str = "water"
    phase1_rho: float = 1000.0          # kg/m^3
    phase1_nu: float = 1.0e-6           # m^2/s
    phase2_name: str = "air"
    phase2_rho: float = 1.0             # kg/m^3
    phase2_nu: float = 1.48e-5          # m^2/s
    surface_tension_sigma: float = 0.07 # N/m
    water_fill_level: float = 0.4       # Normalized fraction (0.0 - 1.0) of domain height


@dataclass
class PorousMediaSettings:
    """Darcy-Forchheimer porous media resistance settings for constant/fvOptions."""
    enabled: bool = False
    zone_name: str = "porousCatalystBed"
    darcy_d: Tuple[float, float, float] = (5.0e6, 1.0e8, 1.0e8)       # 1/m^2
    forchheimer_f: Tuple[float, float, float] = (250.0, 5000.0, 5000.0) # 1/m
    porosity_x_start: float = 0.6
    porosity_x_end: float = 1.2


@dataclass
class MRFRotationSettings:
    """Multiple Reference Frame (MRF) rotating impeller settings for constant/MRFProperties."""
    enabled: bool = False
    zone_name: str = "rotorCellZone"
    rpm: float = 1200.0                 # Rotational speed [RPM]
    rotor_radius: float = 0.22          # Impeller radius [m]
    origin: Tuple[float, float, float] = (0.5, 0.5, 0.05)
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)


@dataclass
class LagrangianCloudSettings:
    """Discrete-phase Lagrangian particle tracking settings for constant/kinematicCloudProperties."""
    enabled: bool = False
    cloud_name: str = "kinematicCloud"
    particle_density_rho_p: float = 2500.0  # Silica dust / sand [kg/m^3]
    particle_diameter_d_p: float = 50.0e-6  # 50 microns [m]
    mass_flow_rate: float = 1.0e-4          # kg/s
    parcels_per_second: int = 5000


@dataclass
class CavitationSettings:
    """Hydrodynamic phase-change cavitation settings (Schnerr-Sauer model)."""
    enabled: bool = False
    vapor_pressure_pv: float = 2338.0       # Water saturation vapor pressure at 20 C [Pa]
    liquid_density_rho_l: float = 998.2     # kg/m^3
    vapor_density_rho_v: float = 0.023      # kg/m^3
    nuclei_density_n0: float = 1.0e13       # 1/m^3
    initial_bubble_radius_r0: float = 1.0e-6 # m


@dataclass
class AcousticsSettings:
    """Curle / Ffowcs Williams-Hawkings aeroacoustic dipole settings."""
    enabled: bool = False
    speed_of_sound_c0: float = 343.0        # Speed of sound in air [m/s]
    ref_pressure_p0: float = 2.0e-5         # Hearing threshold reference pressure [Pa]
    observer_distance_r: float = 1.0        # Far-field microphone distance [m]


@dataclass
class DynamicMeshSettings:
    """Dynamic mesh solid-body oscillating / pitching motion settings (constant/dynamicMeshDict)."""
    enabled: bool = False
    motion_type: str = "oscillatingRotatingMotion"
    cell_zone: str = "pitchingFoilZone"
    origin: Tuple[float, float, float] = (0.4, 0.4, 0.05)
    amplitude_deg: Tuple[float, float, float] = (0.0, 0.0, 15.0)
    omega_rad_s: float = 62.8318            # 10 Hz angular frequency [rad/s]


@dataclass
class CombustionSettings:
    """Turbulent premixed flameholder combustion settings (constant/combustionProperties)."""
    enabled: bool = False
    fuel_name: str = "CH4"
    equivalence_ratio_phi: float = 1.0
    laminar_flame_speed_sl: float = 0.42    # Stoichiometric methane-air S_L [m/s]
    unburnt_temp_tu: float = 300.0          # Unburnt reactant temperature [K]
    adiabatic_flame_temp_tad: float = 2150.0 # Adiabatic flame temperature [K]


@dataclass
class MHDSettings:
    """Magnetohydrodynamic (MHD) Hartmann duct settings (constant/electromagneticProperties)."""
    enabled: bool = False
    electrical_conductivity_sigma: float = 1.0e6  # Liquid metal conductivity [S/m]
    magnetic_field_b0: float = 0.25               # Transverse magnetic flux density B_y [T]
    magnetic_permeability_mu0: float = 1.2566e-6  # H/m


@dataclass
class RadiationSettings:
    """Participating-media thermal radiation settings (constant/radiationProperties, P1 model)."""
    enabled: bool = False
    model_name: str = "P1"
    absorption_coeff_kappa: float = 2.5     # Gray-gas absorption coefficient [1/m]
    emitter_temp_th: float = 1200.0         # Hot furnace wall temperature [K]
    sink_temp_tc: float = 400.0             # Cold water-wall temperature [K]


@dataclass
class NonNewtonianSettings:
    """Shear-thinning Bird-Carreau rheology settings (constant/transportProperties)."""
    enabled: bool = False
    model_name: str = "BirdCarreau"
    nu0: float = 5.6e-5                     # Zero-shear kinematic viscosity [m^2/s]
    nu_inf: float = 3.5e-6                  # Infinite-shear kinematic viscosity [m^2/s]
    relaxation_time_k: float = 1.902        # Carreau time constant [s]
    power_index_n: float = 0.22             # Shear-thinning power index [-]


@dataclass
class ActuatorDiskSettings:
    """Wind turbine / propeller actuator disk settings (constant/fvOptions actuationDiskSource)."""
    enabled: bool = False
    disk_zone_name: str = "windTurbineDiskZone"
    rotor_radius_m: float = 0.22            # Rotor radius [m]
    axial_induction_a: float = 0.3333       # Betz optimal axial induction factor a = 1/3
    disk_dir: Tuple[float, float, float] = (1.0, 0.0, 0.0)


@dataclass
class CHTMultiRegionSettings:
    """Conjugate Heat Transfer multi-region settings (constant/regionProperties)."""
    enabled: bool = False
    fluid_region_name: str = "airChannel"
    solid_region_name: str = "aluminumPlate"
    solid_conductivity_k: float = 205.0     # Aluminum 6061 thermal conductivity [W/(m K)]
    solid_thickness_m: float = 0.025        # Solid plate thickness [m]
    heat_flux_q_w_m2: float = 15000.0       # Bottom baseplate heat flux [W/m^2]
    convective_h_w_m2k: float = 120.0       # Forced convection coefficient [W/(m^2 K)]


@dataclass
class FSISettings:
    """Fluid-Structure Interaction elastic cantilever flap settings (0/pointDisplacement)."""
    enabled: bool = False
    youngs_modulus_pa: float = 2.5e6        # Elastomer flap E [Pa]
    solid_density_kg_m3: float = 1200.0     # Solid density rho_s [kg/m^3]
    flap_length_m: float = 0.25             # Cantilever height L [m]
    flap_thickness_m: float = 0.02          # Flap thickness t [m]


@dataclass
class SpeciesTransportSettings:
    """Passive scalar / pollutant dispersion transport settings (0/s, DT diffusivity)."""
    enabled: bool = False
    scalar_name: str = "s"
    diffusivity_dt: float = 2.5e-5          # Mass / scalar diffusivity D_T [m^2/s]
    source_concentration: float = 1.0       # Normalized stack concentration [-]


@dataclass
class OversetMeshSettings:
    """Overset / Chimera dynamic mesh settings (0/zoneID, dynamicOversetFvMesh)."""
    enabled: bool = False
    body_diameter_m: float = 0.08           # Falling cylinder/sphere diameter [m]
    body_density_kg_m3: float = 2500.0      # Solid glass/aluminum particle density [kg/m^3]


@dataclass
class CaseModel:
    """Master model representing the whole CFD study."""
    case_name: str = "Cavity_Or_Channel_Study"
    description: str = "Incompressible flow analysis"
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    fluid: FluidProperties = field(default_factory=FluidProperties)
    thermophysical: ThermophysicalProperties = field(default_factory=ThermophysicalProperties)
    multiphase: MultiphaseSettings = field(default_factory=MultiphaseSettings)
    porous_media: PorousMediaSettings = field(default_factory=PorousMediaSettings)
    mrf_rotation: MRFRotationSettings = field(default_factory=MRFRotationSettings)
    lagrangian_cloud: LagrangianCloudSettings = field(default_factory=LagrangianCloudSettings)
    cavitation: CavitationSettings = field(default_factory=CavitationSettings)
    acoustics: AcousticsSettings = field(default_factory=AcousticsSettings)
    dynamic_mesh: DynamicMeshSettings = field(default_factory=DynamicMeshSettings)
    combustion: CombustionSettings = field(default_factory=CombustionSettings)
    mhd: MHDSettings = field(default_factory=MHDSettings)
    radiation: RadiationSettings = field(default_factory=RadiationSettings)
    non_newtonian: NonNewtonianSettings = field(default_factory=NonNewtonianSettings)
    actuator_disk: ActuatorDiskSettings = field(default_factory=ActuatorDiskSettings)
    cht_multiregion: CHTMultiRegionSettings = field(default_factory=CHTMultiRegionSettings)
    fsi: FSISettings = field(default_factory=FSISettings)
    species_transport: SpeciesTransportSettings = field(default_factory=SpeciesTransportSettings)
    overset_mesh: OversetMeshSettings = field(default_factory=OversetMeshSettings)
    turbulence_model: TurbulenceModelType = TurbulenceModelType.K_OMEGA_SST
    solver_settings: SolverSettings = field(default_factory=SolverSettings)
    force_coeffs: ForceCoeffsSettings = field(default_factory=ForceCoeffsSettings)
    boundaries: Dict[str, BoundaryCondition] = field(default_factory=dict)

    def __post_init__(self):
        if not self.boundaries:
            self.setup_default_channel_boundaries()

    def setup_default_channel_boundaries(self):
        """Populate initial boundary patches for standard channel flow."""
        self.boundaries = {
            "inlet": BoundaryCondition(
                name="inlet",
                btype=BoundaryType.VELOCITY_INLET,
                velocity=(1.0, 0.0, 0.0),
                pressure=0.0,
                turbulent_intensity=0.05,
                turbulent_length_scale=0.02
            ),
            "outlet": BoundaryCondition(
                name="outlet",
                btype=BoundaryType.PRESSURE_OUTLET,
                velocity=(0.0, 0.0, 0.0),
                pressure=0.0
            ),
            "topWall": BoundaryCondition(
                name="topWall",
                btype=BoundaryType.NO_SLIP_WALL
            ),
            "bottomWall": BoundaryCondition(
                name="bottomWall",
                btype=BoundaryType.NO_SLIP_WALL
            ),
            "obstacle": BoundaryCondition(
                name="obstacle",
                btype=BoundaryType.NO_SLIP_WALL
            ),
            "frontAndBack": BoundaryCondition(
                name="frontAndBack",
                btype=BoundaryType.EMPTY_2D
            )
        }

    def sync_boundaries_for_domain(self):
        """Ensure boundary condition dictionary matches the active domain_type patches."""
        dtype = self.geometry.domain_type
        if dtype == "square_cavity":
            self.boundaries = {
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.MOVING_WALL, velocity=(1.0, 0.0, 0.0)),
                "leftWall": BoundaryCondition(name="leftWall", btype=BoundaryType.NO_SLIP_WALL),
                "rightWall": BoundaryCondition(name="rightWall", btype=BoundaryType.NO_SLIP_WALL),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "buoyant_cavity":
            self.boundaries = {
                "leftWall": BoundaryCondition(name="leftWall", btype=BoundaryType.ISOTHERMAL_WALL, temperature=305.0),
                "rightWall": BoundaryCondition(name="rightWall", btype=BoundaryType.ISOTHERMAL_WALL, temperature=295.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ADIABATIC_WALL, temperature=300.0),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.ADIABATIC_WALL, temperature=300.0),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "dam_break_cavity":
            self.boundaries = {
                "leftWall": BoundaryCondition(name="leftWall", btype=BoundaryType.NO_SLIP_WALL),
                "rightWall": BoundaryCondition(name="rightWall", btype=BoundaryType.NO_SLIP_WALL),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ATMOSPHERE_OUTLET, pressure=0.0),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype in ("poiseuille_channel", "venturi_nozzle", "supersonic_wedge", "porous_plug_channel"):
            out_type = BoundaryType.WAVE_TRANSMISSIVE if dtype == "supersonic_wedge" else BoundaryType.PRESSURE_OUTLET
            wall_type = BoundaryType.SLIP_WALL if dtype == "supersonic_wedge" else BoundaryType.NO_SLIP_WALL
            u_x = 680.59 if dtype == "supersonic_wedge" else 1.0
            p_val = 101325.0 if dtype == "supersonic_wedge" else 0.0
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(u_x, 0.0, 0.0), pressure=p_val),
                "outlet": BoundaryCondition(name="outlet", btype=out_type, pressure=p_val),
                "topWall": BoundaryCondition(name="topWall", btype=wall_type),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=wall_type),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "rotating_mrf_mixer":
            self.boundaries = {
                "leftWall": BoundaryCondition(name="leftWall", btype=BoundaryType.NO_SLIP_WALL),
                "rightWall": BoundaryCondition(name="rightWall", btype=BoundaryType.NO_SLIP_WALL),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "cyclone_swirl_separator":
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(8.0, -2.5, 0.0)),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.SYMMETRY),
            }
        elif dtype == "backward_facing_step":
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(5.4, 0.0, 0.0)),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                "stepWall": BoundaryCondition(name="stepWall", btype=BoundaryType.NO_SLIP_WALL),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "t_junction_mixer":
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(1.5, 0.0, 0.0), temperature=300.0),
                "inletBranch": BoundaryCondition(name="inletBranch", btype=BoundaryType.VELOCITY_INLET, velocity=(0.0, -1.0, 0.0), temperature=340.0),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "heatsink_cooling":
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(2.5, 0.0, 0.0), temperature=295.0),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0, temperature=295.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ADIABATIC_WALL, temperature=295.0),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.ADIABATIC_WALL, temperature=295.0),
                "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.ISOTHERMAL_WALL, temperature=350.0),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "double_pipe_exchanger":
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(1.8, 0.0, 0.0), temperature=290.0),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0, temperature=290.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ADIABATIC_WALL, temperature=290.0),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.ADIABATIC_WALL, temperature=290.0),
                "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.ISOTHERMAL_WALL, temperature=365.0),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.SYMMETRY),
            }
        elif dtype in ("lagrangian_particle_channel", "cavitating_hydrofoil", "acoustic_prism_channel", "dynamic_pitching_foil"):
            u_in = 12.0 if dtype == "cavitating_hydrofoil" else (35.0 if dtype == "acoustic_prism_channel" else (10.0 if dtype == "dynamic_pitching_foil" else 5.0))
            p_out = 55000.0 if dtype == "cavitating_hydrofoil" else 0.0
            wall_bc = BoundaryType.SLIP_WALL if dtype in ("cavitating_hydrofoil", "dynamic_pitching_foil") else BoundaryType.NO_SLIP_WALL
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(u_in, 0.0, 0.0), pressure=p_out),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=p_out),
                "topWall": BoundaryCondition(name="topWall", btype=wall_bc),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=wall_bc),
                "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "flameholder_combustor":
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(15.0, 0.0, 0.0), temperature=300.0),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0, temperature=300.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ADIABATIC_WALL, temperature=300.0),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.ADIABATIC_WALL, temperature=300.0),
                "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.ISOTHERMAL_WALL, temperature=2150.0),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype in ("mhd_hartmann_channel", "non_newtonian_stenosis"):
            u_in = 0.5 if dtype == "mhd_hartmann_channel" else 0.35
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(u_in, 0.0, 0.0)),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "radiative_furnace_enclosure":
            self.boundaries = {
                "leftWall": BoundaryCondition(name="leftWall", btype=BoundaryType.ISOTHERMAL_WALL, temperature=1200.0),
                "rightWall": BoundaryCondition(name="rightWall", btype=BoundaryType.ISOTHERMAL_WALL, temperature=400.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ADIABATIC_WALL, temperature=800.0),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.ADIABATIC_WALL, temperature=800.0),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "delaval_rocket_nozzle":
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(120.0, 0.0, 0.0), pressure=500000.0, temperature=300.0),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.WAVE_TRANSMISSIVE, pressure=46800.0, temperature=300.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.SLIP_WALL),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.SLIP_WALL),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype == "wind_turbine_actuator":
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(10.0, 0.0, 0.0)),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.SLIP_WALL),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.SLIP_WALL),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.SYMMETRY),
            }
        elif dtype == "cht_cold_plate":
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(4.0, 0.0, 0.0), temperature=295.0),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0, temperature=295.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.ADIABATIC_WALL, temperature=295.0),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.ADIABATIC_WALL, temperature=295.0),
                "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.ISOTHERMAL_WALL, temperature=365.0),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        elif dtype in ("fsi_cantilever_channel", "species_plume_channel", "overset_settling_column"):
            u_in = 1.5 if dtype == "fsi_cantilever_channel" else (3.0 if dtype == "species_plume_channel" else 0.2)
            self.boundaries = {
                "inlet": BoundaryCondition(name="inlet", btype=BoundaryType.VELOCITY_INLET, velocity=(u_in, 0.0, 0.0)),
                "outlet": BoundaryCondition(name="outlet", btype=BoundaryType.PRESSURE_OUTLET, pressure=0.0),
                "topWall": BoundaryCondition(name="topWall", btype=BoundaryType.NO_SLIP_WALL),
                "bottomWall": BoundaryCondition(name="bottomWall", btype=BoundaryType.NO_SLIP_WALL),
                "obstacle": BoundaryCondition(name="obstacle", btype=BoundaryType.NO_SLIP_WALL),
                "frontAndBack": BoundaryCondition(name="frontAndBack", btype=BoundaryType.EMPTY_2D),
            }
        else:
            self.setup_default_channel_boundaries()

    def add_custom_csg_body(self, shape: str = "cylinder"):
        """Add a 3D CSG solid primitive obstacle inside the flow domain and ensure an obstacle BC exists."""
        g = self.geometry
        idx = len(g.custom_bodies) + 1
        # Stagger each added primitive along X and Y so multiple bodies don't overlap identically
        frac_x = min(0.32 + 0.14 * idx, 0.85)
        frac_y = 0.30 + 0.20 * (idx % 2)
        cx = round(g.length * frac_x, 3)
        cy = round(g.height * frac_y, 3)
        cz = round(g.depth * 0.5, 3)
        rad = round(min(g.length, g.height) * 0.08, 3)
        g.custom_bodies.append({
            "name": f"{shape}_{idx}",
            "shape": shape,
            "center": (cx, cy, cz),
            "radius": rad,
            "dims": (round(rad * 1.8, 3), round(rad * 2.2, 3), round(g.depth, 3)),
        })
        if "obstacle" not in self.boundaries:
            self.boundaries["obstacle"] = BoundaryCondition(
                name="obstacle",
                btype=BoundaryType.NO_SLIP_WALL,
            )

    def clear_custom_csg_bodies(self):
        """Remove all user-added CSG primitives and re-synchronize default domain boundaries."""
        self.geometry.custom_bodies.clear()
        self.sync_boundaries_for_domain()
