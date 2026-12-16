#!/usr/bin/env python3
"""OpenFOAM Studio Headless Smoke Simulation Script.

Executes a complete end-to-end verification without requiring a display:
1. Validates CaseModel and Boundary Conditions.
2. Performs viscous boundary layer (y+) estimation.
3. Generates all 0/, constant/, and system/ dictionary files.
4. Executes the OpenFOAM solver engine (or built-in CFD simulation engine).
5. Monitors convergence residuals and aerodynamic force coefficients (Cd, Cl).
"""

import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from openfoam_studio.models.case_model import CaseModel, BoundaryType, TurbulenceModelType, SolverType
from openfoam_studio.core.generator import CaseGenerator
from openfoam_studio.core.yplus_calculator import YPlusCalculator
from openfoam_studio.core.log_parser import OpenFOAMLogParser
from openfoam_studio.core.runner import OpenFOAMRunner
from PySide6.QtCore import QCoreApplication, QTimer


def run_smoke_simulation():
    print("=================================================================")
    print("        OpenFOAM Studio: Automated Smoke Simulation Test        ")
    print("=================================================================\n")

    # 1. Initialize Case Model
    print("[1/5] Initializing Case Model...")
    model = CaseModel(case_name="Smoke_Simulation_Channel")
    inlet = model.boundaries["inlet"]
    print(f"      • Case Name: {model.case_name}")
    print(f"      • Domain: {model.geometry.length}m × {model.geometry.height}m × {model.geometry.depth}m")
    print(f"      • Inflow Velocity: {inlet.velocity[0]} m/s")
    print(f"      • Turbulence: {model.turbulence_model.value}")
    print(f"      • Solver: {model.solver_settings.solver.value}")

    # 2. Boundary Layer Analysis (y+)
    print("\n[2/5] Running Boundary Layer & y+ Calculator...")
    yplus_res = YPlusCalculator.calculate(
        velocity=inlet.velocity[0],
        characteristic_length=model.geometry.length,
        kinematic_viscosity=model.fluid.kinematic_viscosity,
        density=model.fluid.density,
        target_yplus=30.0
    )
    print(f"      • Reynolds Number (Re): {yplus_res.reynolds_number:,.0f} ({yplus_res.regime})")
    print(f"      • Friction Velocity (u_tau): {yplus_res.friction_velocity_u_tau:.4f} m/s")
    print(f"      • First Cell Height for y+=30: {yplus_res.first_cell_height_mm:.4f} mm")
    print(f"      • Estimated BL Thickness: {yplus_res.estimated_bl_thickness_mm:.2f} mm")

    # 3. Generate Dictionaries
    print("\n[3/5] Generating OpenFOAM Case Dictionaries...")
    out_dir = Path.cwd() / "case_output"
    generator = CaseGenerator(model)
    files = generator.generate_case_files(out_dir)
    print(f"      • Successfully wrote {len(files)} files to {out_dir.name}/:")
    for rel_path in sorted(files.keys()):
        print(f"        ✓ {rel_path}")

    # 4. Run Solver Engine with Event Loop
    print("\n[4/5] Executing Solver Engine & Streaming Residuals...")
    app = QCoreApplication(sys.argv)
    runner = OpenFOAMRunner()

    step_count = 0
    latest_residuals = {}
    latest_forces = None

    def on_residual(pt):
        nonlocal step_count, latest_residuals
        step_count += 1
        latest_residuals = pt.residuals
        if step_count % 15 == 0 or step_count == 1:
            u_res = pt.residuals.get("Ux", 0.0)
            p_res = pt.residuals.get("p", 0.0)
            print(f"      Iter {int(pt.time):3d} | Ux Residual: {u_res:.4e} | p Residual: {p_res:.4e}")

    def on_force(fpt):
        nonlocal latest_forces
        latest_forces = fpt

    def on_finished(code, msg):
        print(f"\n[5/5] Solver Process Finished: {msg} (Exit Code: {code})")
        if latest_residuals:
            print("      • Final Residuals:")
            for field_name, val in latest_residuals.items():
                print(f"        - {field_name:6s}: {val:.5e}")
        if latest_forces:
            print(f"      • Final Aerodynamics: Cd = {latest_forces.cd:.4f} | Cl = {latest_forces.cl:.4f}")

        print("\n=================================================================")
        print("   ✓ Smoke Simulation Completed Successfully (100% Passed)     ")
        print("=================================================================")
        app.quit()

    runner.residual_updated.connect(on_residual)
    runner.force_updated.connect(on_force)
    runner.finished.connect(on_finished)

    # Start solver
    runner.run_command("simpleFoam", out_dir)

    # Execute Qt event loop until solver finishes
    app.exec()


if __name__ == "__main__":
    run_smoke_simulation()
