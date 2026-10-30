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
    SIMPLE_FOAM = "simpleFoam"      # Steady-state incompressible
    PIMPLE_FOAM = "pimpleFoam"      # Transient incompressible
    PISO_FOAM = "pisoFoam"          # Fast transient incompressible
    RHO_SIMPLE_FOAM = "rhoSimpleFoam" # Steady-state compressible


class BoundaryType(str, Enum):
    VELOCITY_INLET = "velocityInlet"
    PRESSURE_OUTLET = "pressureOutlet"
    NO_SLIP_WALL = "noSlipWall"
    SLIP_WALL = "slipWall"
    SYMMETRY = "symmetry"
    EMPTY_2D = "empty"             # For 2D simulations in OpenFOAM


@dataclass
class BoundaryCondition:
    """Represents a boundary patch condition."""
    name: str
    btype: BoundaryType = BoundaryType.NO_SLIP_WALL
    
    # Velocity parameters (m/s)
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    
    # Pressure parameters (m^2/s^2 for kinematic pressure, or Pa)
    pressure: float = 0.0
    
    # Turbulence inlet specs (auto-calculated or manual)
    turbulent_intensity: float = 0.05  # 5% default
    turbulent_length_scale: float = 0.01 # m
    k_value: Optional[float] = None
    omega_value: Optional[float] = None

    def calculate_turbulence_values(self, ref_velocity: float) -> Tuple[float, float]:
        """Compute estimated k and omega from intensity and length scale."""
        u_mag = max(abs(ref_velocity), 1e-4)
        k = 1.5 * (u_mag * self.turbulent_intensity) ** 2
        # C_mu = 0.09
        l = max(self.turbulent_length_scale, 1e-4)
        omega = (k ** 0.5) / (0.09 ** 0.25 * l)
        return k, omega


@dataclass
class FluidProperties:
    """Incompressible fluid properties."""
    name: str = "Air (standard)"
    kinematic_viscosity: float = 1.5e-5  # nu [m^2/s]
    density: float = 1.225              # rho [kg/m^3]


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
    num_processors: int = 1             # Parallel decomposition


@dataclass
class GeometryConfig:
    """Specification of the geometric domain."""
    domain_type: str = "channel_with_obstacle"  # 'channel', 'step', 'obstacle', 'custom_cad'
    length: float = 2.0   # x
    height: float = 0.5   # y
    depth: float = 0.1    # z (thickness)
    obstacle_x: float = 0.5
    obstacle_y: float = 0.25
    obstacle_radius: float = 0.05
    mesh_cells_x: int = 80
    mesh_cells_y: int = 30
    mesh_cells_z: int = 1
    cad_file_path: Optional[str] = None


@dataclass
class CaseModel:
    """Master model representing the whole CFD study."""
    case_name: str = "Cavity_Or_Channel_Study"
    description: str = "Incompressible flow analysis"
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    fluid: FluidProperties = field(default_factory=FluidProperties)
    turbulence_model: TurbulenceModelType = TurbulenceModelType.K_OMEGA_SST
    solver_settings: SolverSettings = field(default_factory=SolverSettings)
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
