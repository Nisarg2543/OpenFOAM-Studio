"""Compressible Aerodynamics and Isentropic Gas Dynamics Engine.

Computes speed of sound, Mach number, stagnation (total) pressure and temperature,
and Sutherland's viscosity law for OpenFOAM rhoSimpleFoam / sonicFoam setups.
"""

import math
from dataclasses import dataclass


@dataclass
class CompressibleFlowState:
    """Computed thermodynamic and aerodynamic state for compressible flow."""
    velocity: float                 # U [m/s]
    static_temperature: float       # T [K]
    static_pressure: float          # p [Pa]
    speed_of_sound: float           # a [m/s]
    mach_number: float              # M [-]
    total_temperature: float        # T0 [K]
    total_pressure: float           # p0 [Pa]
    dynamic_viscosity: float        # mu [Pa·s] via Sutherland's law
    density: float                  # rho [kg/m^3] via Ideal Gas EOS
    regime: str                     # "Subsonic", "Transonic", "Supersonic", "Hypersonic"


class CompressibleCalculator:
    """Calculates isentropic gas dynamics and thermophysical parameters."""

    # Standard Air Constants
    GAMMA_AIR = 1.4
    R_SPECIFIC_AIR = 287.058        # J/(kg·K)
    MOL_WEIGHT_AIR = 28.96          # kg/kmol
    CP_AIR = 1004.5                 # J/(kg·K)
    SUTHERLAND_AS = 1.458e-6        # kg/(m·s·K^0.5)
    SUTHERLAND_TS = 110.4           # K

    @classmethod
    def sutherland_viscosity(cls, temperature: float, a_s: float = SUTHERLAND_AS, t_s: float = SUTHERLAND_TS) -> float:
        """Compute dynamic viscosity mu(T) using Sutherland's law: mu = As * T^(3/2) / (T + Ts)."""
        t = max(temperature, 1.0)
        return a_s * (t ** 1.5) / (t + t_s)

    @classmethod
    def evaluate_flow_state(
        cls,
        velocity: float,
        static_temperature: float = 288.15,
        static_pressure: float = 101325.0,
        gamma: float = GAMMA_AIR,
        r_specific: float = R_SPECIFIC_AIR
    ) -> CompressibleFlowState:
        """Compute full compressible flow state from freestream conditions."""
        u = abs(velocity)
        t = max(static_temperature, 1.0)
        p = max(static_pressure, 1.0)
        g = max(gamma, 1.01)

        # 1. Speed of sound: a = sqrt(gamma * R * T)
        a = math.sqrt(g * r_specific * t)

        # 2. Mach number: M = U / a
        mach = u / max(a, 1e-6)

        # 3. Isentropic total temperature: T0 = T * (1 + (gamma - 1)/2 * M^2)
        isen_factor = 1.0 + 0.5 * (g - 1.0) * (mach ** 2)
        t0 = t * isen_factor

        # 4. Isentropic total pressure: p0 = p * (T0 / T)^(gamma / (gamma - 1))
        p0 = p * (isen_factor ** (g / (g - 1.0)))

        # 5. Ideal gas density: rho = p / (R * T)
        rho = p / (r_specific * t)

        # 6. Dynamic viscosity via Sutherland's law
        mu = cls.sutherland_viscosity(t)

        # 7. Classify Mach regime
        if mach < 0.8:
            regime = "Subsonic (M < 0.8)"
        elif mach < 1.2:
            regime = "Transonic (0.8 ≤ M < 1.2)"
        elif mach < 5.0:
            regime = "Supersonic (1.2 ≤ M < 5.0)"
        else:
            regime = "Hypersonic (M ≥ 5.0)"

        return CompressibleFlowState(
            velocity=u,
            static_temperature=t,
            static_pressure=p,
            speed_of_sound=a,
            mach_number=mach,
            total_temperature=t0,
            total_pressure=p0,
            dynamic_viscosity=mu,
            density=rho,
            regime=regime
        )
