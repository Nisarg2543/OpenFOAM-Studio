"""Aerodynamic Boundary Layer and y+ Calculator for OpenFOAM Studio.

Computes Reynolds number, skin friction coefficient, wall shear stress,
friction velocity, and the exact first-cell height (delta_y) needed to achieve
a target y+ for high-Reynolds (wall functions) or low-Reynolds (resolved) CFD meshes.
"""

import math
from dataclasses import dataclass


@dataclass
class YPlusResult:
    reynolds_number: float
    skin_friction_cf: float
    wall_shear_stress_tau_w: float
    friction_velocity_u_tau: float
    first_cell_height: float        # delta_y [m]
    first_cell_height_mm: float     # delta_y [mm]
    estimated_bl_thickness: float   # delta [m]
    estimated_bl_thickness_mm: float# delta [mm]
    regime: str                     # "Laminar", "Transitional", "Turbulent"


class YPlusCalculator:
    """Computes viscous wall spacing for OpenFOAM boundary layers."""

    @staticmethod
    def calculate(
        velocity: float,
        characteristic_length: float,
        kinematic_viscosity: float,
        density: float,
        target_yplus: float = 30.0
    ) -> YPlusResult:
        """Calculate first cell height and boundary layer parameters."""
        u = max(abs(velocity), 1e-4)
        l = max(characteristic_length, 1e-4)
        nu = max(kinematic_viscosity, 1e-9)
        rho = max(density, 1e-4)
        yplus = max(target_yplus, 0.01)

        # 1. Reynolds Number
        re = (u * l) / nu

        if re < 5e5:
            regime = "Laminar"
            # Blasius laminar skin friction: Cf = 0.664 / sqrt(Re)
            cf = 0.664 / math.sqrt(max(re, 1.0))
            # Blasius laminar boundary layer thickness: delta = 5.0 * L / sqrt(Re)
            bl_thickness = 5.0 * l / math.sqrt(max(re, 1.0))
        else:
            regime = "Turbulent"
            # Schlichting empirical turbulent formula
            cf = (2.0 * math.log10(max(re, 10.0)) - 0.65) ** (-2.3)
            # Turbulent boundary layer thickness: delta = 0.37 * L / (Re^0.2)
            bl_thickness = 0.37 * l / (re ** 0.2)

        # 2. Wall shear stress: tau_w = 0.5 * Cf * rho * U^2
        tau_w = 0.5 * cf * rho * (u ** 2)

        # 3. Friction velocity: u_tau = sqrt(tau_w / rho) = U * sqrt(Cf / 2)
        u_tau = u * math.sqrt(cf / 2.0)

        # 4. First cell height: y = (y+ * nu) / u_tau
        delta_y = (yplus * nu) / max(u_tau, 1e-8)

        return YPlusResult(
            reynolds_number=re,
            skin_friction_cf=cf,
            wall_shear_stress_tau_w=tau_w,
            friction_velocity_u_tau=u_tau,
            first_cell_height=delta_y,
            first_cell_height_mm=delta_y * 1000.0,
            estimated_bl_thickness=bl_thickness,
            estimated_bl_thickness_mm=bl_thickness * 1000.0,
            regime=regime
        )
