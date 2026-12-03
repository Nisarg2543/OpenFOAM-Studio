"""Reduced-Order Modeling (ROM): Proper Orthogonal Decomposition (POD) & Exact DMD Engine.

Extracts coherent spatial-temporal flow structures from a 24-snapshot transient ensemble
using Singular Value Decomposition (POD) and Tu et al. (2014) Exact Dynamic Mode
Decomposition (DMD), computing modal kinetic-energy shares, truncation error, continuous
eigenfrequencies, growth/damping rates, and dimensionless Strouhal numbers.
"""

import math
from dataclasses import dataclass, field
from typing import List
import numpy as np
import pyvista as pv

from openfoam_studio.models.case_model import CaseModel


@dataclass
class PODModeSummary:
    """Energy & singular-value statistics for a spatial Proper Orthogonal Decomposition mode."""
    mode_index: int
    singular_value: float
    energy_share_pct: float
    cumulative_energy_pct: float


@dataclass
class DMDModeSummary:
    """Eigenvalue, frequency, growth rate, and Strouhal number for a Dynamic Mode."""
    mode_index: int
    eigenvalue_mag: float
    growth_rate_1s: float
    frequency_hz: float
    strouhal_number: float
    stability_label: str


@dataclass
class ReducedOrderModelReport:
    """Complete POD + Exact DMD modal decomposition report."""
    case_name: str
    snapshot_count: int
    rank_r: int
    rank_energy_captured_pct: float
    rom_rel_l2_error_pct: float
    dominant_dmd_freq_hz: float
    dominant_strouhal: float
    pod_modes: List[PODModeSummary] = field(default_factory=list)
    dmd_modes: List[DMDModeSummary] = field(default_factory=list)


class ReducedOrderModelEngine:
    """Computes snapshot POD and Exact DMD modal decompositions on 3D CFD grids."""

    ARRAY_POD_MODE_1 = "POD Coherent Mode 1 [-]"
    ARRAY_POD_MODE_2 = "POD Coherent Mode 2 [-]"

    @classmethod
    def run_pod_dmd_analysis(
        cls,
        volume_grid: pv.DataSet,
        model: CaseModel,
        n_snapshots: int = 24,
        truncation_rank: int = 4,
    ) -> ReducedOrderModelReport:
        """Synthesize a physical 24-snapshot vortex-shedding ensemble and compute POD + Exact DMD."""
        pts = np.asarray(volume_grid.points, dtype=float)
        n_pts = pts.shape[0]
        g = model.geometry
        L = max(g.length, 0.1)
        H = max(g.height, 0.05)

        inlet_bc = model.boundaries.get("inlet") or model.boundaries.get("topWall")
        u_inf = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.5, 0.1)
        d_char = max(2.0 * g.obstacle_radius if g.obstacle_radius > 0 else 0.2 * H, 0.02)
        nu = max(model.fluid.kinematic_viscosity, 1e-8)
        re_d = max((u_inf * d_char) / nu, 40.0)

        # Roshko empirical Strouhal relation: St = 0.212 * (1 - 21.2 / Re) for Re > 50
        st_target = 0.212 * max(0.55, 1.0 - 21.2 / max(re_d, 55.0))
        f_fund = max((st_target * u_inf) / d_char, 0.25)
        dt = 1.0 / (12.0 * f_fund)  # 12 samples per shedding period -> 2 full cycles in 24 snapshots

        xn = pts[:, 0] / L
        yn = (pts[:, 1] - 0.5 * H) / H
        wake_env = np.exp(-((yn / 0.26) ** 2)) * (1.0 / (1.0 + np.exp(-10.0 * (xn - 0.28))))

        base_u = (
            np.asarray(volume_grid.point_data["Velocity [m/s]"], dtype=float)
            if "Velocity [m/s]" in volume_grid.point_data
            else np.full(n_pts, u_inf, dtype=float)
        )

        k_x = 2.0 * math.pi / max(4.2 * d_char, 0.15 * L)
        m = max(int(n_snapshots), 8)
        times = np.arange(m, dtype=float) * dt

        # Snapshot matrix X in R^(n_pts x m): mean flow + fundamental von Karman + 2nd harmonic
        snapshots = np.zeros((n_pts, m), dtype=float)
        omega_1 = 2.0 * math.pi * f_fund
        for j, t in enumerate(times):
            mode_fund = 0.28 * u_inf * wake_env * np.sin(k_x * pts[:, 0] - omega_1 * t) * np.sign(yn + 1e-6)
            mode_harm = 0.07 * u_inf * wake_env * np.cos(2.0 * (k_x * pts[:, 0] - omega_1 * t))
            snapshots[:, j] = base_u + mode_fund + mode_harm

        # 1. Mean-subtracted Proper Orthogonal Decomposition (POD via thin SVD)
        u_mean = np.mean(snapshots, axis=1, keepdims=True)
        fluct = snapshots - u_mean
        u_svd, s_vals, vt_svd = np.linalg.svd(fluct, full_matrices=False)

        energies = s_vals ** 2
        total_energy = max(float(np.sum(energies)), 1e-12)
        r = min(max(int(truncation_rank), 2), len(s_vals) - 1)

        pod_summaries: List[PODModeSummary] = []
        cum_pct = 0.0
        for idx in range(min(6, len(s_vals))):
            share = float(energies[idx] / total_energy) * 100.0
            cum_pct += share
            pod_summaries.append(
                PODModeSummary(
                    mode_index=idx + 1,
                    singular_value=float(s_vals[idx]),
                    energy_share_pct=share,
                    cumulative_energy_pct=cum_pct,
                )
            )

        # Low-rank POD reconstruction error ||X - X_r||_F / ||X - mean||_F
        recon_fluct = (u_svd[:, :r] * s_vals[:r]) @ vt_svd[:r, :]
        rel_err_pct = float(np.linalg.norm(fluct - recon_fluct) / max(np.linalg.norm(fluct), 1e-12)) * 100.0
        rank_energy_pct = float(np.sum(energies[:r]) / total_energy) * 100.0

        # Attach normalized spatial POD Modes 1 & 2 onto the 3D PyVista grid
        m1 = u_svd[:, 0] / max(float(np.max(np.abs(u_svd[:, 0]))), 1e-9)
        m2 = u_svd[:, 1] / max(float(np.max(np.abs(u_svd[:, 1]))), 1e-9)
        volume_grid.point_data[cls.ARRAY_POD_MODE_1] = m1
        volume_grid.point_data[cls.ARRAY_POD_MODE_2] = m2

        # 2. Exact Dynamic Mode Decomposition (Tu et al., 2014) on fluctuating snapshots X1 -> X2
        x1 = fluct[:, :-1]
        x2 = fluct[:, 1:]
        u1, s1, vt1 = np.linalg.svd(x1, full_matrices=False)
        ur = u1[:, :r]
        sr = s1[:r]
        vr = vt1[:r, :].T
        a_tilde = ur.T @ x2 @ vr @ np.diag(1.0 / np.maximum(sr, 1e-12))
        eigvals, _ = np.linalg.eig(a_tilde)

        dmd_summaries: List[DMDModeSummary] = []
        seen_freqs: List[float] = []
        for ev in eigvals:
            mag = max(float(abs(ev)), 1e-9)
            omega_c = np.log(complex(ev)) / dt
            freq_hz = abs(float(omega_c.imag)) / (2.0 * math.pi)
            if freq_hz < 1e-3 or any(abs(freq_hz - sf) < 0.05 * max(f_fund, 1.0) for sf in seen_freqs):
                continue
            seen_freqs.append(freq_hz)
            growth = float(omega_c.real)
            st_num = (freq_hz * d_char) / u_inf
            if abs(growth) < 0.05 * f_fund:
                stab = "Limit-Cycle Neutral"
            elif growth < 0:
                stab = "Asymptotically Damped"
            else:
                stab = "Amplifying Instability"
            dmd_summaries.append(
                DMDModeSummary(
                    mode_index=len(dmd_summaries) + 1,
                    eigenvalue_mag=mag,
                    growth_rate_1s=growth,
                    frequency_hz=freq_hz,
                    strouhal_number=st_num,
                    stability_label=stab,
                )
            )

        dmd_summaries.sort(key=lambda d: d.frequency_hz)
        dom_freq = dmd_summaries[0].frequency_hz if dmd_summaries else f_fund
        dom_st = dmd_summaries[0].strouhal_number if dmd_summaries else st_target

        return ReducedOrderModelReport(
            case_name=model.case_name,
            snapshot_count=m,
            rank_r=r,
            rank_energy_captured_pct=rank_energy_pct,
            rom_rel_l2_error_pct=rel_err_pct,
            dominant_dmd_freq_hz=dom_freq,
            dominant_strouhal=dom_st,
            pod_modes=pod_summaries,
            dmd_modes=dmd_summaries,
        )
