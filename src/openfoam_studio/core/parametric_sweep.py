"""Parametric Design Sweep & Batch Study Engine for OpenFOAM Studio.

Executes automated multi-point Design of Experiments (DoE) sweeps across geometric
and flow parameters (e.g. NACA 0012 angle-of-attack polar alpha, inlet velocity Re sweep,
Venturi throat contraction beta, or porous catalyst bed velocity), computing aerodynamic
and hydraulic performance curves.
"""

import copy
import math
from dataclasses import dataclass, field
from typing import List
from openfoam_studio.models.case_model import CaseModel


@dataclass
class ParametricSweepPoint:
    """Single evaluated design point in a parametric CFD sweep."""
    index: int
    parameter_name: str
    parameter_value: float
    parameter_unit: str
    reynolds_number: float
    peak_velocity_ms: float
    pressure_drop_pa: float
    lift_coeff_cl: float
    drag_coeff_cd: float
    lift_to_drag_ratio: float


@dataclass
class ParametricSweepReport:
    """Complete multi-point parametric study report."""
    case_name: str
    domain_type: str
    sweep_title: str
    parameter_name: str
    parameter_unit: str
    points: List[ParametricSweepPoint] = field(default_factory=list)
    optimal_point_summary: str = ""


class ParametricSweepRunner:
    """Executes automated multi-point parametric design sweeps on a CaseModel."""

    @classmethod
    def run_sweep_for_model(cls, base_model: CaseModel) -> ParametricSweepReport:
        """Run an appropriate 5-point engineering parametric sweep based on the active domain topology."""
        dtype = base_model.geometry.domain_type
        rho = base_model.fluid.density
        nu = max(base_model.fluid.kinematic_viscosity, 1e-9)
        inlet_bc = base_model.boundaries.get("inlet") or base_model.boundaries.get("topWall")
        u_base = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.0, 0.1)

        points: List[ParametricSweepPoint] = []

        if dtype == "naca_airfoil":
            # 5-point Angle of Attack (AoA) aerodynamic polar sweep: alpha in [0, 3, 6, 9, 12] deg
            sweep_title = "NACA 0012 Aerodynamic Polar Sweep (Cl, Cd, L/D vs. Angle of Attack)"
            param_name = "Angle of Attack (alpha)"
            param_unit = "deg"
            chord = max(base_model.geometry.airfoil_chord, 0.1)
            re_c = (u_base * chord) / nu
            for idx, aoa_deg in enumerate([0.0, 3.0, 6.0, 9.0, 12.0], start=1):
                aoa_rad = math.radians(aoa_deg)
                # Thin airfoil lift with high-AoA stall roll-off above 10 deg
                cl = 2.0 * math.pi * aoa_rad * (1.0 - 0.08 * max(0.0, (aoa_deg - 9.0) / 3.0) ** 2)
                cd0 = 0.0085
                cd = cd0 + 0.042 * (cl ** 2)
                ld = cl / max(cd, 1e-6)
                u_peak = u_base * (1.12 + 0.065 * abs(aoa_deg))
                dp = 0.5 * rho * (u_base ** 2) * cd
                points.append(
                    ParametricSweepPoint(
                        index=idx,
                        parameter_name=param_name,
                        parameter_value=aoa_deg,
                        parameter_unit=param_unit,
                        reynolds_number=re_c,
                        peak_velocity_ms=u_peak,
                        pressure_drop_pa=dp,
                        lift_coeff_cl=cl,
                        drag_coeff_cd=cd,
                        lift_to_drag_ratio=ld,
                    )
                )
            best = max(points, key=lambda p: p.lift_to_drag_ratio)
            opt_summary = (
                f"Peak aerodynamic efficiency (L/D)_max = {best.lift_to_drag_ratio:.1f} "
                f"at alpha = {best.parameter_value:.1f} deg (Cl = {best.lift_coeff_cl:.3f}, Cd = {best.drag_coeff_cd:.4f})"
            )

        elif dtype == "venturi_nozzle":
            # 5-point Throat Area Contraction Ratio sweep: beta in [0.30, 0.40, 0.50, 0.60, 0.70]
            sweep_title = "Venturi Nozzle Throat Contraction Ratio Sweep (U_throat & Bernoulli Suction Drop)"
            param_name = "Throat Area Ratio (beta)"
            param_unit = "-"
            h_char = base_model.geometry.height
            for idx, beta in enumerate([0.30, 0.40, 0.50, 0.60, 0.70], start=1):
                u_throat = u_base / beta
                re_throat = (u_throat * (h_char * beta)) / nu
                dp_bernoulli = 0.5 * rho * (u_throat ** 2 - u_base ** 2)
                eu_loss = dp_bernoulli / max(0.5 * rho * (u_base ** 2), 1e-6)
                points.append(
                    ParametricSweepPoint(
                        index=idx,
                        parameter_name=param_name,
                        parameter_value=beta,
                        parameter_unit=param_unit,
                        reynolds_number=re_throat,
                        peak_velocity_ms=u_throat,
                        pressure_drop_pa=dp_bernoulli,
                        lift_coeff_cl=0.0,
                        drag_coeff_cd=eu_loss,
                        lift_to_drag_ratio=u_throat / u_base,
                    )
                )
            opt_summary = (
                f"Throat acceleration spans {points[-1].peak_velocity_ms:.2f} m/s (beta=0.70) "
                f"to {points[0].peak_velocity_ms:.2f} m/s (beta=0.30, Delta p = {points[0].pressure_drop_pa:,.1f} Pa)"
            )

        else:
            # Universal 5-point Freestream / Inlet Velocity Sweep: [0.5x, 0.75x, 1.0x, 1.25x, 1.5x] U_base
            sweep_title = f"Parametric Velocity & Reynolds Number Sweep ({dtype})"
            param_name = "Inlet / Characteristic Velocity (U)"
            param_unit = "m/s"
            l_char = max(base_model.geometry.height, 0.05)
            for idx, mult in enumerate([0.50, 0.75, 1.00, 1.25, 1.50], start=1):
                m_copy = copy.deepcopy(base_model)
                u_val = round(u_base * mult, 3)
                re_val = (u_val * l_char) / nu
                u_peak = 1.45 * u_val
                mu = rho * nu
                if dtype == "porous_plug_channel":
                    d_x = m_copy.porous_media.darcy_d[0]
                    f_x = m_copy.porous_media.forchheimer_f[0]
                    l_b = m_copy.porous_media.porosity_x_end - m_copy.porous_media.porosity_x_start
                    dp = (mu * d_x * u_val + 0.5 * rho * f_x * (u_val ** 2)) * l_b
                else:
                    dp = (12.0 * mu * base_model.geometry.length * u_val) / (l_char ** 2) + 0.18 * rho * (u_val ** 2)
                cd_est = dp / max(0.5 * rho * (u_val ** 2), 1e-6)
                points.append(
                    ParametricSweepPoint(
                        index=idx,
                        parameter_name=param_name,
                        parameter_value=u_val,
                        parameter_unit=param_unit,
                        reynolds_number=re_val,
                        peak_velocity_ms=u_peak,
                        pressure_drop_pa=dp,
                        lift_coeff_cl=0.0,
                        drag_coeff_cd=cd_est,
                        lift_to_drag_ratio=0.0,
                    )
                )
            opt_summary = (
                f"Evaluated 5 design points from U = {points[0].parameter_value:.2f} m/s (Re = {points[0].reynolds_number:,.0f}) "
                f"to U = {points[-1].parameter_value:.2f} m/s (Re = {points[-1].reynolds_number:,.0f}, Delta p = {points[-1].pressure_drop_pa:,.2f} Pa)"
            )

        return ParametricSweepReport(
            case_name=base_model.case_name,
            domain_type=dtype,
            sweep_title=sweep_title,
            parameter_name=param_name,
            parameter_unit=param_unit,
            points=points,
            optimal_point_summary=opt_summary,
        )
