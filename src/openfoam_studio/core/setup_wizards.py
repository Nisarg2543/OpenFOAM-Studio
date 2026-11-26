"""Guided Multiphysics Setup Wizards & Automated CFD Best-Practices Tuner.

Provides 5 turnkey engineering setup wizards (External Wind Tunnel, Internal Duct/Nozzle,
Electronics Thermal/CHT, Multiphase Free-Surface VOF, and Turbomachinery MRF/Wind) plus
an automated CFD best-practices tuner that computes optimal mesh sizing, y+ first-cell
height, Courant-safe time step deltaT, and inlet turbulence (k, omega) for any CaseModel.
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List

from openfoam_studio.models.case_model import CaseModel, TurbulenceModelType, SolverType
from openfoam_studio.core.yplus_calculator import YPlusCalculator
from openfoam_studio.core.benchmarks import BenchmarkSuite


@dataclass
class WizardSummary:
    """Summary of automated CFD setup recommendations applied by a Guided Wizard."""
    wizard_name: str
    case_name: str
    solver: str
    turbulence_model: str
    reynolds_number: float
    recommended_first_cell_mm: float
    courant_safe_dt_s: float
    turbulent_k: float
    turbulent_omega: float
    applied_notes: List[str] = field(default_factory=list)


class GuidedSetupWizardEngine:
    """Turnkey multiphysics setup wizards and automated best-practices configurator."""

    WIZARD_CATALOG: Dict[str, tuple[str, str]] = {
        "external_wind_tunnel": ("External Aerodynamics Wind Tunnel Wizard", "naca0012_airfoil"),
        "internal_pipe_nozzle": ("Internal Pipe, Valve & Nozzle Hydraulics Wizard", "venturi_nozzle_flow"),
        "electronics_thermal_cht": ("Electronics Thermal & Multi-Region CHT Wizard", "conjugate_heat_transfer_plate"),
        "multiphase_vof_free_surface": ("Multiphase Free-Surface VOF & Sloshing Wizard", "dam_break_vof"),
        "turbomachinery_mrf_wind": ("Turbomachinery MRF & Wind Energy Wizard", "wind_turbine_actuator_disk"),
    }

    @classmethod
    def auto_tune_model(cls, model: CaseModel, wizard_title: str = "Automated CFD Best-Practices Wizard") -> WizardSummary:
        """Compute and apply best-practice turbulence, boundary-layer y+, and Courant deltaT settings."""
        g = model.geometry
        inlet_bc = model.boundaries.get("inlet") or model.boundaries.get("topWall")
        u_ref = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.0, 0.1)
        l_char = max(min(g.length, g.height), 0.01)
        nu = max(model.fluid.kinematic_viscosity, 1e-9)
        rho = max(model.fluid.density, 0.01)

        re_num = (u_ref * l_char) / nu
        notes: List[str] = []

        # 1. Select laminar vs kOmegaSST based on transitional Reynolds number
        if re_num < 1800.0 and model.turbulence_model != TurbulenceModelType.LAMINAR:
            model.turbulence_model = TurbulenceModelType.LAMINAR
            notes.append(f"Switched turbulence to laminar (Re = {re_num:,.0f} < 1,800).")
        elif re_num >= 2300.0 and model.turbulence_model == TurbulenceModelType.LAMINAR:
            model.turbulence_model = TurbulenceModelType.K_OMEGA_SST
            notes.append(f"Enabled kOmegaSST turbulence closure (Re = {re_num:,.0f} >= 2,300).")
        else:
            notes.append(f"Verified turbulence closure '{model.turbulence_model.value}' at Re = {re_num:,.0f}.")

        # 2. Compute first-cell height for y+ = 1.0
        yp = YPlusCalculator.calculate(
            velocity=u_ref,
            characteristic_length=l_char,
            kinematic_viscosity=nu,
            density=rho,
            target_yplus=1.0,
        )
        if re_num >= 2300.0:
            g.boundary_layers.enabled = True
            g.boundary_layers.target_yplus = 1.0
            g.boundary_layers.num_layers = max(g.boundary_layers.num_layers, 5)
            notes.append(
                f"Configured 5-layer prism inflation for y+ = 1.0 (first-cell height dy = {yp.first_cell_height_mm:.4f} mm)."
            )

        # 3. Compute inlet turbulent kinetic energy k and specific dissipation omega
        ti = inlet_bc.turbulent_intensity if inlet_bc else 0.05
        lt = max(0.07 * l_char, 1e-4)
        k_val = 1.5 * ((u_ref * ti) ** 2)
        omega_val = math.sqrt(max(k_val, 1e-8)) / ((0.09 ** 0.25) * lt)
        if inlet_bc:
            inlet_bc.turbulent_length_scale = round(lt, 5)
        notes.append(f"Tuned inlet turbulence scale L_t = {lt:.4f} m -> k = {k_val:.4e} m^2/s^2, omega = {omega_val:.2f} 1/s.")

        # 4. Courant-Friedrichs-Lewy (CFL <= 0.5) safe deltaT estimate
        dx_min = g.length / max(g.mesh_cells_x, 10)
        dt_cfl = 0.5 * dx_min / max(u_ref, 0.1)
        if model.solver_settings.solver in (SolverType.PIMPLE_FOAM, SolverType.INTER_FOAM):
            model.solver_settings.delta_t = round(min(model.solver_settings.delta_t, dt_cfl), 6)
            notes.append(f"Applied CFL <= 0.5 transient time step deltaT = {model.solver_settings.delta_t:.5f} s.")
        else:
            notes.append(f"Estimated transient CFL <= 0.5 reference step deltaT_max = {dt_cfl:.5f} s.")

        return WizardSummary(
            wizard_name=wizard_title,
            case_name=model.case_name,
            solver=model.solver_settings.solver.value,
            turbulence_model=model.turbulence_model.value,
            reynolds_number=re_num,
            recommended_first_cell_mm=yp.first_cell_height_mm,
            courant_safe_dt_s=dt_cfl,
            turbulent_k=k_val,
            turbulent_omega=omega_val,
            applied_notes=notes,
        )

    @classmethod
    def run_named_wizard(cls, wizard_key: str) -> tuple[CaseModel, WizardSummary]:
        """Instantiate a turnkey multiphysics study from WIZARD_CATALOG and auto-tune it."""
        title, b_id = cls.WIZARD_CATALOG.get(wizard_key, cls.WIZARD_CATALOG["external_wind_tunnel"])
        model = BenchmarkSuite.create_benchmark_model(b_id)
        summary = cls.auto_tune_model(model, wizard_title=title)
        return model, summary
