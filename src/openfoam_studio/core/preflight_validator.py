"""Pre-Solve CFD Physics, Boundary Condition & Stability Preflight Validator.

Audits an OpenFOAM `CaseModel` against 10 common physical, numerical, and boundary-
condition failure modes prior to dictionary export or solver execution, and provides
deterministic one-click automatic remediation (`PreflightValidator.auto_fix`).
"""

from dataclasses import dataclass, field
import math
from typing import List

from openfoam_studio.models.case_model import (
    BoundaryType,
    CaseModel,
    SolverType,
    TurbulenceModelType,
)


PRESSURE_FIXING_BOUNDARIES = {
    BoundaryType.PRESSURE_OUTLET,
    BoundaryType.ATMOSPHERE_OUTLET,
    BoundaryType.WAVE_TRANSMISSIVE,
}


@dataclass
class PreflightIssue:
    """Single physics, numerical, or boundary-condition diagnostic finding."""
    code: str
    severity: str       # "ERROR" | "WARNING"
    category: str
    title: str
    detail: str
    recommendation: str
    auto_fixable: bool = True


@dataclass
class PreflightReport:
    """Aggregated pre-solve physics & boundary-condition audit report."""
    case_name: str
    solver: str
    reynolds_number: float
    mach_number: float
    estimated_cfl: float
    cell_aspect_ratio: float
    issues: List[PreflightIssue] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "WARNING")

    @property
    def passed(self) -> bool:
        """True when zero blocking ERROR issues exist."""
        return self.error_count == 0


class PreflightValidator:
    """Audits and auto-remediates CFD physics & boundary-condition errors on `CaseModel`."""

    @staticmethod
    def _characteristic_velocity(model: CaseModel) -> float:
        u_max = 0.0
        for bc in model.boundaries.values():
            if bc.btype in (BoundaryType.VELOCITY_INLET, BoundaryType.MOVING_WALL):
                vx, vy, vz = bc.velocity
                u_max = max(u_max, math.sqrt(vx * vx + vy * vy + vz * vz))
        return u_max if u_max > 1e-6 else 1.0

    @classmethod
    def validate(cls, model: CaseModel) -> PreflightReport:
        """Run all 10 CFD physics, mesh, and boundary-condition preflight checks."""
        g = model.geometry
        f = model.fluid
        s = model.solver_settings
        issues: List[PreflightIssue] = []

        u_ref = cls._characteristic_velocity(model)
        l_char = max(min(abs(g.length), abs(g.height)), 1e-4)
        nu_safe = max(f.kinematic_viscosity, 1e-12)
        re_num = (u_ref * l_char) / nu_safe

        gamma = 1.4
        r_spec = 8314.46 / max(model.thermophysical.mol_weight, 1.0)
        t_safe = max(f.reference_temperature, 1.0)
        a_sound = math.sqrt(gamma * r_spec * t_safe)
        mach = u_ref / max(a_sound, 1e-3)

        dx = abs(g.length) / max(g.mesh_cells_x, 1)
        dy = abs(g.height) / max(g.mesh_cells_y, 1)
        dx_min = max(min(dx, dy), 1e-9)
        dx_max = max(dx, dy, 1e-9)
        aspect_ratio = dx_max / dx_min

        is_transient = s.solver in (SolverType.PIMPLE_FOAM, SolverType.INTER_FOAM)
        est_cfl = (u_ref * max(s.delta_t, 0.0) / dx_min) if is_transient else 0.0

        # PF001: Closed incompressible domain missing pRefCell / pRefValue
        has_pressure_datum = any(
            bc.btype in PRESSURE_FIXING_BOUNDARIES for bc in model.boundaries.values()
        )
        is_incompressible_p = s.solver in (SolverType.SIMPLE_FOAM, SolverType.PIMPLE_FOAM)
        if is_incompressible_p and not has_pressure_datum and not s.pin_pressure_reference:
            issues.append(PreflightIssue(
                code="PF001",
                severity="ERROR",
                category="Pressure Datum",
                title="Closed Incompressible Domain Missing Reference Pressure Cell",
                detail=(
                    "All boundary patches enforce zero-gradient kinematic pressure (walls/velocity inlets) "
                    "without a fixed-pressure outlet or `pRefCell`/`pRefValue` pin in `system/fvSolution`."
                ),
                recommendation="Enable `pin_pressure_reference` (`pRefCell 0; pRefValue 0;` in SIMPLE/PIMPLE).",
                auto_fixable=True,
            ))

        # PF002: Transient Courant-Friedrichs-Lewy (CFL) violation
        if is_transient and not s.adjust_time_step and est_cfl > 1.0:
            sev = "ERROR" if est_cfl > 5.0 else "WARNING"
            dt_safe = 0.45 * dx_min / max(u_ref, 1e-3)
            issues.append(PreflightIssue(
                code="PF002",
                severity=sev,
                category="Temporal Stability",
                title=f"Transient Convective Courant Number Exceeds Unity (CFL = {est_cfl:.2f})",
                detail=(
                    f"Fixed time step deltaT = {s.delta_t:.4g} s across dx_min = {dx_min:.4g} m at "
                    f"|U| = {u_ref:.2f} m/s yields CFL = {est_cfl:.2f} > 1.0."
                ),
                recommendation=(
                    f"Reduce `delta_t` to <= {dt_safe:.4g} s and enable adaptive `adjustTimeStep yes;`."
                ),
                auto_fixable=True,
            ))

        # PF003: Supersonic compressible inflow with subsonic reflective outlet
        if s.solver == SolverType.RHO_SIMPLE_FOAM and mach > 1.05:
            reflective = [
                name for name, bc in model.boundaries.items()
                if bc.btype == BoundaryType.PRESSURE_OUTLET
            ]
            if reflective:
                issues.append(PreflightIssue(
                    code="PF003",
                    severity="ERROR",
                    category="Compressible Gas Dynamics",
                    title=f"Supersonic Flow (M = {mach:.2f}) Paired With Reflective Subsonic Outlet",
                    detail=(
                        f"Patch(es) {', '.join(reflective)} use fixed subsonic `pressureOutlet`, which causes "
                        "spurious upstream shock reflection when exit Mach exceeds 1.0."
                    ),
                    recommendation="Switch outlet boundary type to non-reflecting `waveTransmissive`.",
                    auto_fixable=True,
                ))

        # PF004: Buoyant thermal solver with zero temperature difference across boundaries
        if s.solver == SolverType.BUOYANT_SIMPLE_FOAM:
            active_temps = [
                bc.temperature
                for bc in model.boundaries.values()
                if bc.btype not in (BoundaryType.EMPTY_2D, BoundaryType.SYMMETRY, BoundaryType.ADIABATIC_WALL)
            ]
            delta_t_span = (max(active_temps) - min(active_temps)) if len(active_temps) >= 2 else 0.0
            if delta_t_span < 0.01:
                issues.append(PreflightIssue(
                    code="PF004",
                    severity="WARNING",
                    category="Thermal Buoyancy",
                    title="Isothermal Boundaries in Buoyancy-Driven Thermal Study (Delta-T = 0 K)",
                    detail=(
                        "Active thermal boundaries all have identical temperature "
                        f"({f.reference_temperature:.1f} K), producing zero Boussinesq/hydrostatic buoyancy drive."
                    ),
                    recommendation="Assign a distinct heated/cooled temperature on at least one isothermal wall or inlet.",
                    auto_fixable=True,
                ))

        # PF005: Non-physical fluid properties
        if f.density <= 0.0 or f.kinematic_viscosity <= 0.0 or f.reference_temperature <= 0.0:
            issues.append(PreflightIssue(
                code="PF005",
                severity="ERROR",
                category="Thermophysical Media",
                title="Non-Physical Fluid Property (Zero or Negative Density, Viscosity, or Temperature)",
                detail=(
                    f"rho = {f.density} kg/m^3, nu = {f.kinematic_viscosity} m^2/s, "
                    f"T_ref = {f.reference_temperature} K."
                ),
                recommendation="Ensure rho > 0, nu > 0, and absolute temperature T_ref > 0 K.",
                auto_fixable=True,
            ))

        # PF006: Laminar closure at turbulent Reynolds number
        if (
            model.turbulence_model == TurbulenceModelType.LAMINAR
            and re_num > 5000.0
            and g.domain_type != "square_cavity"
        ):
            issues.append(PreflightIssue(
                code="PF006",
                severity="WARNING",
                category="Turbulence Closure",
                title=f"Laminar Closure Selected at High Reynolds Number (Re = {re_num:,.0f})",
                detail=(
                    f"Estimated Re = {re_num:,.0f} > 5,000 exceeds transitional laminar limits on coarse RANS meshes."
                ),
                recommendation="Switch turbulence closure to `kOmegaSST` or `kEpsilon`.",
                auto_fixable=True,
            ))

        # PF007: Extreme FVM cell aspect ratio
        if aspect_ratio > 40.0:
            issues.append(PreflightIssue(
                code="PF007",
                severity="WARNING",
                category="Mesh Conditioning",
                title=f"High Hexahedral Cell Aspect Ratio (AR = {aspect_ratio:.1f} > 40)",
                detail=(
                    f"dx = {dx:.4g} m vs dy = {dy:.4g} m degrades pressure-Poisson GAMG convergence."
                ),
                recommendation="Rebalance `mesh_cells_x` and `mesh_cells_y` so cell aspect ratio is < 15.",
                auto_fixable=True,
            ))

        # PF008: Multiphase VOF degenerate fill fraction or phase densities
        if s.solver == SolverType.INTER_FOAM:
            mp = model.multiphase
            if (
                not (0.01 <= mp.water_fill_level <= 0.99)
                or mp.phase1_rho <= 0.0
                or mp.phase2_rho <= 0.0
                or abs(mp.phase1_rho - mp.phase2_rho) < 1e-6
            ):
                issues.append(PreflightIssue(
                    code="PF008",
                    severity="ERROR",
                    category="Multiphase VOF",
                    title="Degenerate VOF Phase Fraction or Identical Phase Densities",
                    detail=(
                        f"fill_level = {mp.water_fill_level:.2f}, rho_1 = {mp.phase1_rho}, rho_2 = {mp.phase2_rho}."
                    ),
                    recommendation="Keep initial free-surface fill fraction in [0.05, 0.95] with distinct phase densities.",
                    auto_fixable=True,
                ))

        # PF009: Degenerate domain dimensions or 100% obstacle blockage
        obs_choked = (
            g.domain_type == "channel_with_obstacle"
            and g.height > 0
            and (2.0 * g.obstacle_radius) >= 0.95 * g.height
        )
        if g.length <= 0.0 or g.height <= 0.0 or g.depth <= 0.0 or obs_choked:
            issues.append(PreflightIssue(
                code="PF009",
                severity="ERROR",
                category="Domain Geometry",
                title="Degenerate Domain Extents or Cross-Section Choked by Obstacle",
                detail=(
                    f"L={g.length}, H={g.height}, D={g.depth}, R_obs={g.obstacle_radius}."
                ),
                recommendation="Ensure L, H, D > 0 and obstacle diameter 2*R < 0.8*H.",
                auto_fixable=True,
            ))

        # PF010: Invalid time/iteration stepping controls
        if s.end_time <= s.start_time or s.delta_t <= 0.0 or s.write_interval <= 0.0:
            issues.append(PreflightIssue(
                code="PF010",
                severity="ERROR",
                category="Solver Control",
                title="Invalid Time/Iteration Controls in system/controlDict",
                detail=(
                    f"startTime={s.start_time}, endTime={s.end_time}, "
                    f"deltaT={s.delta_t}, writeInterval={s.write_interval}."
                ),
                recommendation="Set endTime > startTime, deltaT > 0, and writeInterval > 0.",
                auto_fixable=True,
            ))

        return PreflightReport(
            case_name=model.case_name,
            solver=s.solver.value,
            reynolds_number=re_num,
            mach_number=mach,
            estimated_cfl=est_cfl,
            cell_aspect_ratio=aspect_ratio,
            issues=issues,
        )

    @classmethod
    def auto_fix(cls, model: CaseModel) -> List[str]:
        """Automatically remediate all detected preflight issues on `model` in place."""
        report = cls.validate(model)
        applied: List[str] = []
        g = model.geometry
        f = model.fluid
        s = model.solver_settings

        for issue in report.issues:
            if issue.code == "PF001":
                s.pin_pressure_reference = True
                applied.append("Enabled pRefCell 0 / pRefValue 0 pressure reference pin in fvSolution.")
            elif issue.code == "PF002":
                u_ref = cls._characteristic_velocity(model)
                dx_min = max(
                    min(abs(g.length) / max(g.mesh_cells_x, 1), abs(g.height) / max(g.mesh_cells_y, 1)),
                    1e-6,
                )
                s.delta_t = float(f"{max(1e-6, 0.45 * dx_min / max(u_ref, 1e-3)):.4g}")
                s.adjust_time_step = True
                applied.append(
                    f"Set Courant-safe deltaT = {s.delta_t} s and enabled adaptive adjustTimeStep (maxCo = {s.max_courant})."
                )
            elif issue.code == "PF003":
                for bc in model.boundaries.values():
                    if bc.btype == BoundaryType.PRESSURE_OUTLET:
                        bc.btype = BoundaryType.WAVE_TRANSMISSIVE
                        applied.append(f"Converted outlet patch '{bc.name}' to non-reflecting waveTransmissive.")
            elif issue.code == "PF004":
                target = (
                    model.boundaries.get("obstacle")
                    or model.boundaries.get("leftWall")
                    or model.boundaries.get("bottomWall")
                )
                if target is not None:
                    target.btype = BoundaryType.ISOTHERMAL_WALL
                    target.temperature = round(max(f.reference_temperature, 273.15) + 25.0, 2)
                    applied.append(
                        f"Assigned heated isothermal temperature {target.temperature} K on '{target.name}'."
                    )
            elif issue.code == "PF005":
                if f.density <= 0.0:
                    f.density = 1.225
                if f.kinematic_viscosity <= 0.0:
                    f.kinematic_viscosity = 1.5e-5
                if f.reference_temperature <= 0.0:
                    f.reference_temperature = 300.0
                applied.append("Restored positive physical density, kinematic viscosity, and reference temperature.")
            elif issue.code == "PF006":
                model.turbulence_model = TurbulenceModelType.K_OMEGA_SST
                applied.append("Switched turbulence closure from laminar to kOmegaSST for high-Re regime.")
            elif issue.code == "PF007":
                dx = max(abs(g.length), 1e-3) / max(g.mesh_cells_x, 1)
                dy = max(abs(g.height), 1e-3) / max(g.mesh_cells_y, 1)
                if dx > dy:
                    g.mesh_cells_x = max(10, int(math.ceil(abs(g.length) / (dy * 8.0))))
                else:
                    g.mesh_cells_y = max(10, int(math.ceil(abs(g.height) / (dx * 8.0))))
                applied.append(f"Rebalanced hex cell counts to ({g.mesh_cells_x} x {g.mesh_cells_y}) to lower aspect ratio.")
            elif issue.code == "PF008":
                model.multiphase.water_fill_level = min(0.90, max(0.10, model.multiphase.water_fill_level))
                if model.multiphase.phase1_rho <= 0.0:
                    model.multiphase.phase1_rho = 1000.0
                if model.multiphase.phase2_rho <= 0.0 or abs(model.multiphase.phase1_rho - model.multiphase.phase2_rho) < 1e-6:
                    model.multiphase.phase2_rho = 1.225
                applied.append("Restored valid multiphase VOF fill fraction and distinct phase densities.")
            elif issue.code == "PF009":
                if g.length <= 0.0:
                    g.length = 2.0
                if g.height <= 0.0:
                    g.height = 0.5
                if g.depth <= 0.0:
                    g.depth = 0.1
                if g.domain_type == "channel_with_obstacle" and (2.0 * g.obstacle_radius) >= 0.95 * g.height:
                    g.obstacle_radius = round(0.15 * g.height, 4)
                applied.append("Repaired positive domain geometry extents and unchoked obstacle radius.")
            elif issue.code == "PF010":
                if s.delta_t <= 0.0:
                    s.delta_t = 1.0 if s.solver == SolverType.SIMPLE_FOAM else 0.005
                if s.end_time <= s.start_time:
                    s.end_time = s.start_time + (200.0 if s.solver == SolverType.SIMPLE_FOAM else 1.0)
                if s.write_interval <= 0.0:
                    s.write_interval = max(1.0, (s.end_time - s.start_time) / 5.0)
                applied.append("Repaired positive endTime, deltaT, and writeInterval in SolverSettings.")

        return applied

    @staticmethod
    def format_html_report(report: PreflightReport, applied_fixes: List[str] | None = None) -> str:
        """Render an engineering HTML summary for the docked Diagnostics & Verification pane."""
        verdict_color = "#00E676" if report.passed and report.warning_count == 0 else (
            "#FFD54F" if report.passed else "#FF5252"
        )
        verdict_text = (
            "READY TO SOLVE (0 Errors, 0 Warnings)"
            if (report.passed and report.warning_count == 0)
            else (
                f"PASSED WITH {report.warning_count} ADVISORY WARNING(S)"
                if report.passed
                else f"BLOCKED — {report.error_count} CRITICAL ERROR(S), {report.warning_count} WARNING(S)"
            )
        )

        fixes_block = ""
        if applied_fixes:
            fix_items = "".join(f"• {msg}<br>" for msg in applied_fixes)
            fixes_block = (
                f"<br><b style='color:#00E676;'>Auto-Fix Remediation Applied ({len(applied_fixes)}):</b><br>"
                f"{fix_items}"
            )

        if not report.issues:
            rows = "• <span style='color:#00E676;'><b>ALL 10 PREFLIGHT CHECKS PASSED</b></span> — Boundary conditions, pressure datum, CFL stability, mesh aspect ratio, and fluid properties are well-posed.<br>"
        else:
            rows = "".join(
                f"• <span style='color:{'#FF5252' if item.severity == 'ERROR' else '#FFD54F'};'>"
                f"<b>[{item.code} {item.severity}]</b></span> <b>{item.title}</b> ({item.category})<br>"
                f"&nbsp;&nbsp;&nbsp;&nbsp;<i>Cause:</i> {item.detail}<br>"
                f"&nbsp;&nbsp;&nbsp;&nbsp;<i>Remedy:</i> {item.recommendation}<br>"
                for item in report.issues
            )

        return (
            f"<b>Pre-Solve CFD Physics, Boundary Condition &amp; Stability Preflight Audit</b><br>"
            f"• <b>Study:</b> {report.case_name} &nbsp;|&nbsp; <b>Solver:</b> <code>{report.solver}</code><br>"
            f"• <b>Verdict:</b> <span style='color:{verdict_color};'><b>{verdict_text}</b></span><br>"
            f"• <b>Dimensionless State:</b> Re = <b>{report.reynolds_number:,.1f}</b> &nbsp;|&nbsp; "
            f"Mach = <b>{report.mach_number:.4f}</b> &nbsp;|&nbsp; "
            f"Est. CFL = <b>{report.estimated_cfl:.3f}</b> &nbsp;|&nbsp; "
            f"Cell AR = <b>{report.cell_aspect_ratio:.2f}</b><br>"
            f"{fixes_block}<br>"
            f"<b>10-Rule Engineering Preflight Findings:</b><br>{rows}"
        )

    @staticmethod
    def format_text_report(report: PreflightReport) -> str:
        """Render a plain-text CLI summary for `openfoam-studio --headless --preflight`."""
        status = "PASS" if report.passed else "FAIL"
        lines = [
            f"[Preflight {status}] {report.case_name} ({report.solver}) | "
            f"Re={report.reynolds_number:,.1f}, M={report.mach_number:.4f}, "
            f"CFL={report.estimated_cfl:.3f}, AR={report.cell_aspect_ratio:.2f} | "
            f"Errors={report.error_count}, Warnings={report.warning_count}"
        ]
        for item in report.issues:
            lines.append(f"  - [{item.code} {item.severity}] {item.title}: {item.recommendation}")
        return "\n".join(lines)
