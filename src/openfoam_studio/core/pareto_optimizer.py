"""2D Response Surface & Multi-Objective Pareto Optimizer for OpenFOAM Studio.

Executes a 5x5 = 25-point full-factorial two-parameter Design of Experiments (DoE)
response surface tailored to the active CFD topology, performs exact non-dominated
Pareto frontier extraction (Maximize Objective 1 vs. Minimize Objective 2), identifies
the Utopia-knee trade-off optimum, and supports one-click application to CaseModel.
"""

import math
from dataclasses import dataclass, field
from typing import List, Tuple

from openfoam_studio.models.case_model import CaseModel


@dataclass
class ParetoDesignPoint:
    """Single evaluated 2-parameter design point in a 25-point response surface."""
    point_id: int
    param1_value: float
    param2_value: float
    obj1_maximize: float               # e.g., L/D [-], Heat Removal Q [W], or Peak |U| [m/s]
    obj2_minimize: float               # e.g., Drag Force F_D [N] or Pressure Drop Delta p [Pa]
    reynolds_number: float
    is_pareto_optimal: bool = False
    utopia_distance: float = 1.0


@dataclass
class ParetoOptimizationReport:
    """Complete 25-point 2D response surface and multi-objective Pareto front report."""
    case_name: str
    domain_type: str
    study_title: str
    param1_name: str
    param1_unit: str
    param2_name: str
    param2_unit: str
    obj1_name: str
    obj1_unit: str
    obj2_name: str
    obj2_unit: str
    grid_points: List[ParetoDesignPoint] = field(default_factory=list)
    pareto_front: List[ParetoDesignPoint] = field(default_factory=list)
    knee_optimum: ParetoDesignPoint | None = None
    summary_verdict: str = ""


class ParetoOptimizerEngine:
    """Evaluates 2D response surfaces and extracts Pareto-optimal engineering designs."""

    @classmethod
    def run_multi_objective_study(
        cls, base_model: CaseModel, apply_knee_to_model: bool = False
    ) -> ParetoOptimizationReport:
        """Evaluate a 5x5 response surface and compute the exact non-dominated Pareto front."""
        dtype = base_model.geometry.domain_type
        rho = base_model.fluid.density
        nu = max(base_model.fluid.kinematic_viscosity, 1e-9)
        inlet_bc = base_model.boundaries.get("inlet") or base_model.boundaries.get("topWall")
        u_base = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.5, 0.2)

        points: List[ParetoDesignPoint] = []
        pt_id = 0

        if dtype in ("naca_airfoil", "cavitating_hydrofoil", "dynamic_pitching_foil"):
            study_title = "2D Aerodynamic Response Surface & Pareto Trade-Off (AoA × Freestream Velocity)"
            p1_name, p1_unit = "Angle of Attack (alpha)", "deg"
            p2_name, p2_unit = "Freestream Velocity (U_inf)", "m/s"
            o1_name, o1_unit = "Lift-to-Drag Efficiency (L/D)", "-"
            o2_name, o2_unit = "Profile + Induced Drag Force (F_D)", "N"

            chord = max(base_model.geometry.airfoil_chord, 0.1)
            span = max(base_model.geometry.depth, 0.05)
            s_ref = chord * span
            p1_vals = [2.0, 4.0, 6.0, 8.0, 10.0]
            p2_vals = [round(u_base * m, 2) for m in (0.70, 0.85, 1.00, 1.15, 1.30)]

            for aoa in p1_vals:
                for u_inf in p2_vals:
                    pt_id += 1
                    re_c = max((u_inf * chord) / nu, 1.0e3)
                    aoa_rad = math.radians(aoa)
                    # Reynolds-dependent skin-friction drag reduction + induced drag polar
                    cf_re = 0.074 / (re_c ** 0.20)
                    cd0 = max(2.1 * cf_re, 0.0055)
                    stall_factor = 1.0 - 0.07 * max(0.0, (aoa - 7.5) / 2.5) ** 2
                    cl = 2.0 * math.pi * aoa_rad * stall_factor
                    cd = cd0 + 0.044 * (cl ** 2)
                    ld = cl / max(cd, 1e-6)
                    drag_n = 0.5 * rho * (u_inf ** 2) * s_ref * cd
                    points.append(
                        ParetoDesignPoint(
                            point_id=pt_id,
                            param1_value=aoa,
                            param2_value=u_inf,
                            obj1_maximize=ld,
                            obj2_minimize=drag_n,
                            reynolds_number=re_c,
                        )
                    )

        elif dtype in ("heatsink_cooling", "cht_cold_plate", "double_pipe_exchanger"):
            study_title = "2D Thermal-Hydraulic Pareto Optimization (Fin Count × Coolant Velocity)"
            p1_name, p1_unit = "Cooling Fin Count (N_fins)", "fins"
            p2_name, p2_unit = "Coolant Inlet Velocity (U_in)", "m/s"
            o1_name, o1_unit = "Convective Heat Rejection (Q_dot)", "W"
            o2_name, o2_unit = "Channel Pressure Drop (Delta p)", "Pa"

            l_ch = max(base_model.geometry.length, 0.1)
            h_ch = max(base_model.geometry.height, 0.02)
            pr = max(base_model.fluid.prandtl_number, 0.7)
            k_fluid = 0.60 if rho > 500.0 else 0.0262
            delta_t_k = 45.0
            p1_vals = [3.0, 4.0, 5.0, 6.0, 8.0]
            p2_vals = [round(u_base * m, 2) for m in (0.60, 0.80, 1.00, 1.25, 1.50)]

            for n_fins in p1_vals:
                for u_in in p2_vals:
                    pt_id += 1
                    s_gap = max(h_ch / (n_fins + 1.0), 0.002)
                    d_h = 2.0 * s_gap
                    u_channel = u_in * (1.0 + 0.08 * n_fins)
                    re_dh = max((u_channel * d_h) / nu, 50.0)
                    # Gnielinski / laminar developing Nusselt correlation
                    nu_num = 0.023 * (re_dh ** 0.80) * (pr ** 0.40) if re_dh > 2300.0 else 3.66 + 0.085 * (re_dh ** 0.5)
                    h_conv = (nu_num * k_fluid) / d_h
                    area_wet = 2.0 * n_fins * l_ch * (0.65 * h_ch)
                    fin_eff = 1.0 / (1.0 + 0.035 * n_fins * (u_in / max(u_base, 0.1)) ** 0.3)
                    q_watts = h_conv * area_wet * delta_t_k * fin_eff
                    f_darcy = 64.0 / re_dh if re_dh < 2300.0 else 0.3164 / (re_dh ** 0.25)
                    dp_pa = f_darcy * (l_ch / d_h) * 0.5 * rho * (u_channel ** 2) * (1.0 + 0.12 * n_fins)
                    points.append(
                        ParetoDesignPoint(
                            point_id=pt_id,
                            param1_value=n_fins,
                            param2_value=u_in,
                            obj1_maximize=q_watts,
                            obj2_minimize=dp_pa,
                            reynolds_number=re_dh,
                        )
                    )

        else:
            study_title = f"2D Flow Acceleration vs. Hydraulic Loss Pareto Study ({dtype})"
            p1_name, p1_unit = "Throat / Passage Area Ratio (beta)", "-"
            p2_name, p2_unit = "Inlet Velocity (U_in)", "m/s"
            o1_name, o1_unit = "Peak Core / Jet Velocity (|U|_max)", "m/s"
            o2_name, o2_unit = "Irreversible Pressure Loss (Delta p)", "Pa"

            h_char = max(base_model.geometry.height, 0.05)
            p1_vals = [0.35, 0.45, 0.55, 0.65, 0.75]
            p2_vals = [round(u_base * m, 2) for m in (0.60, 0.80, 1.00, 1.20, 1.40)]

            for beta in p1_vals:
                for u_in in p2_vals:
                    pt_id += 1
                    u_peak = u_in / beta
                    re_val = max((u_peak * h_char * beta) / nu, 50.0)
                    k_loss = ((1.0 / beta) - 1.0) ** 2 + 0.18
                    dp_loss = k_loss * 0.5 * rho * (u_in ** 2)
                    points.append(
                        ParetoDesignPoint(
                            point_id=pt_id,
                            param1_value=beta,
                            param2_value=u_in,
                            obj1_maximize=u_peak,
                            obj2_minimize=dp_loss,
                            reynolds_number=re_val,
                        )
                    )

        # Exact Non-Dominated Pareto Frontier Extraction:
        # Point A dominates Point B iff (A.obj1 >= B.obj1 and A.obj2 <= B.obj2) with >= 1 strict inequality
        pareto_front: List[ParetoDesignPoint] = []
        for candidate in points:
            dominated = False
            for other in points:
                if other.point_id == candidate.point_id:
                    continue
                better_or_eq = (other.obj1_maximize >= candidate.obj1_maximize) and (
                    other.obj2_minimize <= candidate.obj2_minimize
                )
                strictly_better = (other.obj1_maximize > candidate.obj1_maximize) or (
                    other.obj2_minimize < candidate.obj2_minimize
                )
                if better_or_eq and strictly_better:
                    dominated = True
                    break
            candidate.is_pareto_optimal = not dominated
            if candidate.is_pareto_optimal:
                pareto_front.append(candidate)

        pareto_front.sort(key=lambda p: p.obj1_maximize)

        # Compute normalized distance to Utopia ideal point (max obj1, min obj2) to find Knee Optimum
        o1_vals = [p.obj1_maximize for p in points]
        o2_vals = [p.obj2_minimize for p in points]
        o1_min, o1_max = min(o1_vals), max(o1_vals)
        o2_min, o2_max = min(o2_vals), max(o2_vals)
        span1 = max(o1_max - o1_min, 1e-9)
        span2 = max(o2_max - o2_min, 1e-9)

        for pt in points:
            norm_deficit_1 = (o1_max - pt.obj1_maximize) / span1
            norm_excess_2 = (pt.obj2_minimize - o2_min) / span2
            pt.utopia_distance = math.hypot(norm_deficit_1, norm_excess_2)

        knee = min(pareto_front, key=lambda p: p.utopia_distance)

        if apply_knee_to_model:
            cls._apply_point_to_model(base_model, knee)

        verdict = (
            f"Identified {len(pareto_front)} non-dominated Pareto designs out of {len(points)} DoE evaluations; "
            f"Utopia Knee Optimum at Point #{knee.point_id} ({p1_name}={knee.param1_value:g} {p1_unit}, "
            f"{p2_name}={knee.param2_value:g} {p2_unit}) achieves {o1_name}={knee.obj1_maximize:.2f} {o1_unit} "
            f"with {o2_name}={knee.obj2_minimize:.2f} {o2_unit}."
        )

        return ParetoOptimizationReport(
            case_name=base_model.case_name,
            domain_type=dtype,
            study_title=study_title,
            param1_name=p1_name,
            param1_unit=p1_unit,
            param2_name=p2_name,
            param2_unit=p2_unit,
            obj1_name=o1_name,
            obj1_unit=o1_unit,
            obj2_name=o2_name,
            obj2_unit=o2_unit,
            grid_points=points,
            pareto_front=pareto_front,
            knee_optimum=knee,
            summary_verdict=verdict,
        )

    @staticmethod
    def _apply_point_to_model(model: CaseModel, pt: ParetoDesignPoint) -> Tuple[str, str]:
        """Apply a Pareto design point's geometric and inlet velocity parameters onto CaseModel."""
        dtype = model.geometry.domain_type
        if dtype in ("naca_airfoil", "cavitating_hydrofoil", "dynamic_pitching_foil"):
            model.geometry.airfoil_aoa_deg = pt.param1_value
        elif dtype in ("heatsink_cooling", "cht_cold_plate", "double_pipe_exchanger"):
            model.geometry.num_fins = int(round(pt.param1_value))
        else:
            model.geometry.throat_ratio = pt.param1_value

        inlet_bc = model.boundaries.get("inlet") or model.boundaries.get("topWall")
        if inlet_bc:
            inlet_bc.velocity = (pt.param2_value, inlet_bc.velocity[1], inlet_bc.velocity[2])
            model.force_coeffs.mag_u_inf = pt.param2_value
        return (f"{pt.param1_value}", f"{pt.param2_value}")
