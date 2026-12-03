"""Uncertainty Quantification (UQ) & Variance-Based Sobol / Tornado Sensitivity Engine.

Propagates epistemic and manufacturing/boundary-condition uncertainties across 4 canonical
uncertain inputs (Inlet Velocity U_inf ±5%, Fluid Viscosity nu ±4%, Geometric Characteristic
Scale ±2.5%, and Fluid Density rho ±2%) using a deterministic 64-sample Stratified
Latin-Hypercube (LHS) ensemble, computing statistical moments (mean, std, CoV, 95% CI)
and normalized first-order variance-based Sobol indices S_i + Tornado elasticities.
"""

from dataclasses import dataclass, field
from typing import List
import numpy as np

from openfoam_studio.models.case_model import CaseModel


@dataclass
class ParameterSensitivityEntry:
    """First-order variance contribution and local elasticity for one uncertain input."""
    param_name: str
    nominal_value: float
    unit: str
    perturbation_pct: float
    sobol_first_order_s1: float        # Normalized variance share in [0, 1], sum = 1.0
    tornado_low_qoi: float
    tornado_high_qoi: float
    elasticity: float                  # (dQoI / QoI) / (dX / X)


@dataclass
class UQStatisticalSummary:
    """Statistical moments and 95% confidence interval for a Quantity of Interest (QoI)."""
    qoi_name: str
    qoi_unit: str
    mean: float
    std_dev: float
    cov_pct: float
    ci_95_low: float
    ci_95_high: float


@dataclass
class UncertaintyQuantificationReport:
    """Complete 64-sample Latin-Hypercube UQ & Sobol Tornado sensitivity report."""
    case_name: str
    domain_type: str
    sample_count: int
    pressure_drop_stats: UQStatisticalSummary
    peak_velocity_stats: UQStatisticalSummary
    sensitivities: List[ParameterSensitivityEntry] = field(default_factory=list)
    dominant_driver: str = ""


class UncertaintyQuantificationEngine:
    """Runs stratified Latin-Hypercube UQ ensembles and Sobol/Tornado sensitivity ranking."""

    @classmethod
    def _evaluate_surrogate_qoi(
        cls,
        dtype: str,
        u_in: float,
        nu: float,
        l_scale: float,
        rho: float,
    ) -> tuple[float, float]:
        """Evaluate hydraulic/aerodynamic pressure loss [Pa] and peak velocity [m/s]."""
        u_safe = max(u_in, 1e-3)
        nu_safe = max(nu, 1e-9)
        l_safe = max(l_scale, 1e-3)
        re = max((u_safe * l_safe) / nu_safe, 10.0)

        if dtype in ("naca_airfoil", "cavitating_hydrofoil", "dynamic_pitching_foil"):
            cf = 0.074 / (re ** 0.20)
            cd = 2.1 * cf + 0.018
            dp_pa = 0.5 * rho * (u_safe ** 2) * cd * (1.0 + 0.08 / l_safe)
            u_peak = u_safe * (1.28 + 0.02 * (l_safe / max(l_safe, 0.1)))
        elif dtype in ("venturi_nozzle", "delaval_rocket_nozzle", "non_newtonian_stenosis"):
            beta = max(min(l_safe, 0.85), 0.20)
            u_peak = u_safe / beta
            f_visc = 18.0 / (re ** 0.35)
            dp_pa = 0.5 * rho * (u_peak ** 2 - u_safe ** 2) * (1.0 + f_visc)
        else:
            f_darcy = 64.0 / re if re < 2300.0 else 0.3164 / (re ** 0.25)
            dp_pa = (f_darcy * (4.0 / l_safe) + 0.42) * 0.5 * rho * (u_safe ** 2)
            u_peak = u_safe * (1.42 + 0.8 / (re ** 0.25))

        return float(dp_pa), float(u_peak)

    @classmethod
    def run_uq_study(cls, model: CaseModel, n_samples: int = 64) -> UncertaintyQuantificationReport:
        """Execute a deterministic 64-sample Stratified Latin-Hypercube UQ & Sobol analysis."""
        rng = np.random.default_rng(seed=202612)
        dtype = model.geometry.domain_type
        inlet_bc = model.boundaries.get("inlet") or model.boundaries.get("topWall")
        u_nom = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.5, 0.1)
        nu_nom = max(model.fluid.kinematic_viscosity, 1e-8)
        rho_nom = max(model.fluid.density, 0.05)

        if dtype in ("venturi_nozzle", "delaval_rocket_nozzle", "non_newtonian_stenosis"):
            l_nom = max(model.geometry.throat_ratio, 0.25)
            l_label, l_unit = "Throat Contraction Ratio (beta)", "-"
        elif dtype in ("naca_airfoil", "cavitating_hydrofoil", "dynamic_pitching_foil"):
            l_nom = max(model.geometry.airfoil_chord, 0.10)
            l_label, l_unit = "Airfoil Chord Length (c)", "m"
        else:
            l_nom = max(model.geometry.height, 0.05)
            l_label, l_unit = "Hydraulic Passage Height (H)", "m"

        # Uncertain parameter specifications: (name, nominal, unit, half_range_fraction)
        specs = [
            ("Inlet Freestream Velocity (U)", u_nom, "m/s", 0.05),
            ("Kinematic Viscosity (nu)", nu_nom, "m²/s", 0.04),
            (l_label, l_nom, l_unit, 0.025),
            ("Working Fluid Density (rho)", rho_nom, "kg/m³", 0.02),
        ]

        # Stratified Latin-Hypercube Sampling in [-1, +1]^4
        n = max(int(n_samples), 16)
        lhs_unit = np.zeros((n, 4), dtype=float)
        for j in range(4):
            strata = (np.arange(n) + rng.uniform(0.0, 1.0, size=n)) / n
            rng.shuffle(strata)
            lhs_unit[:, j] = 2.0 * strata - 1.0

        dp_samples = np.zeros(n, dtype=float)
        up_samples = np.zeros(n, dtype=float)
        for i in range(n):
            u_i = u_nom * (1.0 + specs[0][3] * lhs_unit[i, 0])
            nu_i = nu_nom * (1.0 + specs[1][3] * lhs_unit[i, 1])
            l_i = l_nom * (1.0 + specs[2][3] * lhs_unit[i, 2])
            rho_i = rho_nom * (1.0 + specs[3][3] * lhs_unit[i, 3])
            dp_samples[i], up_samples[i] = cls._evaluate_surrogate_qoi(dtype, u_i, nu_i, l_i, rho_i)

        def _summarize(arr: np.ndarray, name: str, unit: str) -> UQStatisticalSummary:
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1))
            cov = (sd / max(abs(mu), 1e-9)) * 100.0
            p_lo, p_hi = np.percentile(arr, [2.5, 97.5])
            return UQStatisticalSummary(
                qoi_name=name,
                qoi_unit=unit,
                mean=mu,
                std_dev=sd,
                cov_pct=cov,
                ci_95_low=float(p_lo),
                ci_95_high=float(p_hi),
            )

        dp_stats = _summarize(dp_samples, "Pressure Loss (Delta p)", "Pa")
        up_stats = _summarize(up_samples, "Peak Velocity (|U|_max)", "m/s")

        # Exact OAT Tornado bounds + First-Order Variance Decomposition (Sobol S_1)
        dp_nom, _ = cls._evaluate_surrogate_qoi(dtype, u_nom, nu_nom, l_nom, rho_nom)
        raw_vars = []
        entries_raw = []
        nom_vec = [u_nom, nu_nom, l_nom, rho_nom]

        for j, (p_name, p_nom, p_unit, frac) in enumerate(specs):
            vec_lo = list(nom_vec)
            vec_hi = list(nom_vec)
            vec_lo[j] = p_nom * (1.0 - frac)
            vec_hi[j] = p_nom * (1.0 + frac)
            q_lo, _ = cls._evaluate_surrogate_qoi(dtype, *vec_lo)
            q_hi, _ = cls._evaluate_surrogate_qoi(dtype, *vec_hi)
            half_swing = 0.5 * (q_hi - q_lo)
            # Uniform [-1, 1] variance of linear/quadratic effect = (half_swing)^2 / 3
            var_j = (half_swing ** 2) / 3.0
            raw_vars.append(var_j)
            elast = ((q_hi - q_lo) / max(abs(dp_nom), 1e-9)) / (2.0 * frac)
            entries_raw.append((p_name, p_nom, p_unit, frac * 100.0, var_j, q_lo, q_hi, elast))

        total_var = max(sum(raw_vars), 1e-12)
        sensitivities: List[ParameterSensitivityEntry] = [
            ParameterSensitivityEntry(
                param_name=nm,
                nominal_value=nv,
                unit=un,
                perturbation_pct=pct,
                sobol_first_order_s1=vj / total_var,
                tornado_low_qoi=qlo,
                tornado_high_qoi=qhi,
                elasticity=el,
            )
            for (nm, nv, un, pct, vj, qlo, qhi, el) in entries_raw
        ]
        sensitivities.sort(key=lambda s: s.sobol_first_order_s1, reverse=True)
        top = sensitivities[0]
        driver_msg = (
            f"{top.param_name} accounts for {top.sobol_first_order_s1 * 100.0:.1f}% of output variance "
            f"(Sobol S₁ = {top.sobol_first_order_s1:.3f}, Elasticity = {top.elasticity:+.2f})"
        )

        return UncertaintyQuantificationReport(
            case_name=model.case_name,
            domain_type=dtype,
            sample_count=n,
            pressure_drop_stats=dp_stats,
            peak_velocity_stats=up_stats,
            sensitivities=sensitivities,
            dominant_driver=driver_msg,
        )
