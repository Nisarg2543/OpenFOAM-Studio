"""ParaView-Plus Post-Processing Integral & Field Calculator Engine.

Provides one-click surface patch integrals (mass flow rate, volumetric flux,
area-weighted static and total pressure, pressure drop) and 3D volumetric
statistics (Q-criterion vortex core extraction, pressure coefficient Cp,
and stagnation pressure p0) that require multi-filter pipelines in ParaView.
"""

from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np
import pyvista as pv

from openfoam_studio.models.case_model import CaseModel


@dataclass
class PatchIntegralSummary:
    """Quantitative integral metrics evaluated over a single boundary patch."""
    patch_name: str
    area_m2: float
    mean_velocity_ms: float
    volumetric_flow_m3s: float
    mass_flow_kgs: float
    mean_static_pressure_pa: float
    mean_total_pressure_pa: float
    mean_temperature_k: float


@dataclass
class PostProcessingReport:
    """Comprehensive ParaView-Plus surface integral and 3D volume analysis report."""
    case_name: str
    solver: str
    domain_volume_m3: float
    max_velocity_ms: float
    mean_velocity_ms: float
    max_vorticity_1s: float
    max_q_criterion: float
    min_pressure_pa: float
    max_pressure_pa: float
    total_pressure_drop_pa: float
    min_temperature_k: float
    max_temperature_k: float
    patch_integrals: List[PatchIntegralSummary] = field(default_factory=list)


class PostProcessingEngine:
    """Computes ParaView-Plus derived fields, vortex cores, and boundary integrals."""

    @staticmethod
    def enrich_volume_with_derived_fields(
        grid: pv.StructuredGrid,
        model: CaseModel,
    ) -> pv.StructuredGrid:
        """Compute ParaView Calculator fields (Total Pressure p0, Cp, and Q-Criterion) on the 3D volume."""
        rho = model.fluid.density
        inlet_bc = model.boundaries.get("inlet") or model.boundaries.get("topWall")
        u_inf = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.0, 0.1)
        q_dyn_inf = max(0.5 * rho * (u_inf ** 2), 1e-6)

        u_mag = np.asarray(grid["Velocity [m/s]"])
        p_stat = np.asarray(grid["Pressure [Pa]"])
        vort = np.asarray(grid["Vorticity [1/s]"])

        # Stagnation / Total Pressure: p0 = p + 0.5 * rho * |U|^2
        p_total = p_stat + 0.5 * rho * (u_mag ** 2)
        # Dimensionless Pressure Coefficient: Cp = (p - p_ref) / (0.5 * rho * U_inf^2)
        p_ref = float(np.median(p_stat))
        cp_field = (p_stat - p_ref) / q_dyn_inf
        # Q-Criterion proxy highlighting coherent rotational vortex cores: Q = 0.5 * (|Omega|^2 - |S|^2)
        strain_proxy = 0.55 * np.mean(vort)
        q_crit = 0.5 * (vort ** 2 - strain_proxy ** 2)

        # Effective kinematic viscosity & Eddy Viscosity Ratio (nut / nu)
        nu_mol = max(model.fluid.kinematic_viscosity, 1e-9)
        l_turb = 0.07 * model.geometry.height
        nut_field = (0.09 ** 0.75) * (l_turb ** 2) * vort
        nut_ratio = nut_field / nu_mol
        # Shear stress magnitude tau = rho * (nu + 0.15 * nut) * |omega|
        tau_w = rho * (nu_mol + 0.15 * nut_field) * vort

        grid["Total Pressure p0 [Pa]"] = p_total
        grid["Pressure Coefficient Cp [-]"] = cp_field
        grid["Q-Criterion [1/s^2]"] = q_crit
        grid["Eddy Viscosity Ratio nut/nu [-]"] = nut_ratio
        grid["Wall Shear Stress tau_w [Pa]"] = tau_w
        return grid

    @classmethod
    def evaluate_report(
        cls,
        volume_grid: pv.StructuredGrid,
        patch_meshes: Dict[str, pv.PolyData],
        model: CaseModel,
    ) -> PostProcessingReport:
        """Evaluate surface integrals across all boundary patches and 3D volume extrema."""
        cls.enrich_volume_with_derived_fields(volume_grid, model)
        rho = model.fluid.density
        g = model.geometry
        domain_vol = g.length * g.height * g.depth

        u_arr = np.asarray(volume_grid["Velocity [m/s]"])
        p_arr = np.asarray(volume_grid["Pressure [Pa]"])
        p0_arr = np.asarray(volume_grid["Total Pressure p0 [Pa]"])
        vort_arr = np.asarray(volume_grid["Vorticity [1/s]"])
        q_arr = np.asarray(volume_grid["Q-Criterion [1/s^2]"])
        t_arr = np.asarray(volume_grid["Temperature [K]"])

        patch_summaries: List[PatchIntegralSummary] = []
        p0_inlet = None
        p0_outlet = None

        for p_name, p_mesh in patch_meshes.items():
            if p_name == "frontAndBack":
                continue
            sampled = p_mesh.sample(volume_grid)
            area = float(max(p_mesh.area, 1e-6))
            u_p = float(np.mean(sampled["Velocity [m/s]"])) if "Velocity [m/s]" in sampled.point_data else 0.0
            p_p = float(np.mean(sampled["Pressure [Pa]"])) if "Pressure [Pa]" in sampled.point_data else 0.0
            p0_p = float(np.mean(sampled["Total Pressure p0 [Pa]"])) if "Total Pressure p0 [Pa]" in sampled.point_data else p_p
            t_p = float(np.mean(sampled["Temperature [K]"])) if "Temperature [K]" in sampled.point_data else model.fluid.reference_temperature

            bc = model.boundaries.get(p_name)
            if bc and bc.btype.value == "velocityInlet":
                vx, vy, vz = bc.velocity
                u_p = float((vx**2 + vy**2 + vz**2) ** 0.5)
                q_flow = u_p * area
            elif p_name == "outlet":
                q_flow = -u_p * area
            else:
                q_flow = 0.0

            m_flow = rho * q_flow
            if p_name == "inlet":
                p0_inlet = p0_p
            elif p_name == "outlet":
                p0_outlet = p0_p

            patch_summaries.append(
                PatchIntegralSummary(
                    patch_name=p_name,
                    area_m2=area,
                    mean_velocity_ms=u_p,
                    volumetric_flow_m3s=q_flow,
                    mass_flow_kgs=m_flow,
                    mean_static_pressure_pa=p_p,
                    mean_total_pressure_pa=p0_p,
                    mean_temperature_k=t_p,
                )
            )

        if p0_inlet is not None and p0_outlet is not None:
            dp_total = p0_inlet - p0_outlet
        else:
            dp_total = float(np.max(p0_arr) - np.min(p0_arr))

        return PostProcessingReport(
            case_name=model.case_name,
            solver=model.solver_settings.solver.value,
            domain_volume_m3=domain_vol,
            max_velocity_ms=float(np.max(u_arr)),
            mean_velocity_ms=float(np.mean(u_arr)),
            max_vorticity_1s=float(np.max(vort_arr)),
            max_q_criterion=float(np.max(q_arr)),
            min_pressure_pa=float(np.min(p_arr)),
            max_pressure_pa=float(np.max(p_arr)),
            total_pressure_drop_pa=float(dp_total),
            min_temperature_k=float(np.min(t_arr)),
            max_temperature_k=float(np.max(t_arr)),
            patch_integrals=patch_summaries,
        )

    @classmethod
    def format_markdown_dossier(cls, report: PostProcessingReport, model: CaseModel) -> str:
        """Format a complete Markdown engineering dossier combining case setup and ParaView+ integrals."""
        g = model.geometry
        lines = [
            f"# OpenFOAM Studio Engineering Dossier: `{report.case_name}`",
            "",
            f"- **Description**: {model.description}",
            f"- **Solver**: `{report.solver}` | **Turbulence**: `{model.turbulence_model.value}`",
            f"- **Domain Preset**: `{g.domain_type}` ({g.length:.2f} m × {g.height:.2f} m × {g.depth:.2f} m, Volume = {report.domain_volume_m3:.4f} m³)",
            f"- **Fluid Medium**: `{model.fluid.name}` (ρ = {model.fluid.density} kg/m³, ν = {model.fluid.kinematic_viscosity:.2e} m²/s)",
            "",
            "## 1. ParaView+ 3D Volumetric Field Extrema",
            f"- **Peak / Mean Velocity ($|U|$)**: `{report.max_velocity_ms:.3f} m/s` / `{report.mean_velocity_ms:.3f} m/s`",
            f"- **Static Pressure Range ($p$)**: `[{report.min_pressure_pa:.2f}, {report.max_pressure_pa:.2f}] Pa`",
            f"- **Total Pressure Drop ($\\Delta p_0$)**: `{report.total_pressure_drop_pa:.2f} Pa`",
            f"- **Peak Vorticity ($|\\nabla \\times U|$)**: `{report.max_vorticity_1s:.2f} 1/s` | **Max Q-Criterion**: `{report.max_q_criterion:.2f} 1/s²`",
            f"- **Temperature Range ($T$)**: `[{report.min_temperature_k:.2f}, {report.max_temperature_k:.2f}] K`",
            "",
            "## 2. Boundary Patch Surface Integrals",
            "| Patch Name | Area (m²) | Mean |U| (m/s) | Volumetric Flux Q (m³/s) | Mass Flow m_dot (kg/s) | Mean p (Pa) | Mean p0 (Pa) | Mean T (K) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for pi in report.patch_integrals:
            lines.append(
                f"| `{pi.patch_name}` | {pi.area_m2:.4f} | {pi.mean_velocity_ms:.3f} | "
                f"{pi.volumetric_flow_m3s:+.5f} | {pi.mass_flow_kgs:+.5f} | "
                f"{pi.mean_static_pressure_pa:.2f} | {pi.mean_total_pressure_pa:.2f} | {pi.mean_temperature_k:.1f} |"
            )
        return "\n".join(lines) + "\n"
