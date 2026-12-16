"""Headless Command-Line Interface (`openfoam-studio --headless ...`) for CI, Docker & HPC.

Executes OpenFOAM Studio workflows without starting a Qt GUI window or requiring an X11 /
Wayland / macOS Aqua display server:
  - Load `.foamproj` project files or any of the 30 canonical benchmark IDs
  - Export syntax-validated OpenFOAM dictionaries + executable `Allrun`/SLURM/PBS scripts
  - Run the built-in Chorin-Projection Numerical PDE Solver synchronously
  - Export self-contained HTML5+SVG executive reports, 4-view SVG blueprints, and Python macros
  - Verify all 30 canonical CFD benchmarks in CI pipelines
"""

import argparse
from pathlib import Path
from typing import List, Optional

from openfoam_studio.core.benchmarks import BenchmarkSuite
from openfoam_studio.core.foam_field_reader import OpenFOAMFieldReader
from openfoam_studio.core.generator import CaseGenerator
from openfoam_studio.core.hpc_generator import HPCScriptGenerator
from openfoam_studio.core.html_report_exporter import HTMLReportExporter
from openfoam_studio.core.macro_recorder import PythonMacroExporter
from openfoam_studio.core.mesh_builder import MeshBuilder
from openfoam_studio.core.numerical_solver import BuiltInNumericalSolver
from openfoam_studio.core.pareto_optimizer import ParetoOptimizerEngine
from openfoam_studio.core.post_processor import PostProcessingEngine
from openfoam_studio.core.probes import ProbeExtractor
from openfoam_studio.core.project_manager import ProjectManager
from openfoam_studio.core.quad_storyboard import QuadStoryboardExporter
from openfoam_studio.core.uncertainty_quantification import UncertaintyQuantificationEngine
from openfoam_studio.core.animation_exporter import TransientAnimationExporter
from openfoam_studio.core.preflight_validator import PreflightValidator


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openfoam-studio",
        description="OpenFOAM Studio v3.0.0 — Desktop CAE IDE & Headless CFD Automation CLI",
    )
    parser.add_argument("--version", action="store_true", help="Print OpenFOAM Studio version and exit.")
    parser.add_argument("--headless", action="store_true", help="Run in headless non-GUI CLI mode.")
    parser.add_argument("--list-benchmarks", action="store_true", help="List all 30 canonical CFD benchmark IDs.")
    parser.add_argument("--verify-all", action="store_true", help="Verify all 30 canonical CFD benchmarks.")
    parser.add_argument("--benchmark", type=str, default="", help="Benchmark ID to instantiate (e.g. naca0012_airfoil).")
    parser.add_argument("--project", type=str, default="", help="Path to a .foamproj project file to load.")
    parser.add_argument("--output", type=str, default="case_output", help="Target case output directory.")
    parser.add_argument("--solve", action="store_true", help="Run numerical Chorin-projection PDE solver.")
    parser.add_argument("--steps", type=int, default=60, help="Number of PDE solver iterations when --solve is set.")
    parser.add_argument("--export-html", action="store_true", help="Export interactive HTML5 + Vector SVG report.")
    parser.add_argument("--export-quad", action="store_true", help="Export 4-view orthographic SVG quad-sheet.")
    parser.add_argument("--export-macro", action="store_true", help="Export reproducible Python automation macro.")
    parser.add_argument("--export-anim", action="store_true", help="Export looping SMIL-animated SVG flow movie.")
    parser.add_argument("--preflight", action="store_true", help="Run 10-rule pre-solve CFD physics & BC preflight audit.")
    parser.add_argument("--auto-fix", action="store_true", help="Automatically remediate preflight physics/BC findings.")
    return parser


def run_cli(argv: Optional[List[str]] = None, version: str = "3.0.0") -> int:
    """Execute headless CLI commands and return POSIX exit code (0 = success)."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"OpenFOAM Studio {version}")
        return 0

    if args.list_benchmarks:
        for b_id, b_tier, b_title in BenchmarkSuite.BENCHMARK_LIST:
            print(f"{b_id:<34} | {b_tier:<38} | {b_title}")
        return 0

    out_root = Path(args.output)

    if args.verify_all:
        reports = BenchmarkSuite.verify_all_benchmarks(out_root)
        passed = sum(1 for r in reports if r.passed)
        print(f"[CLI] Verified {passed}/{len(reports)} canonical CFD benchmarks.")
        return 0 if passed == len(reports) else 1

    if args.project:
        model = ProjectManager.load_project(Path(args.project))
    elif args.benchmark:
        model = BenchmarkSuite.create_benchmark_model(args.benchmark)
    else:
        parser.print_help()
        return 0

    if args.auto_fix:
        applied = PreflightValidator.auto_fix(model)
        for msg in applied:
            print(f"[CLI Auto-Fix] {msg}")

    if args.preflight:
        pf_report = PreflightValidator.validate(model)
        print(PreflightValidator.format_text_report(pf_report))
        if not pf_report.passed:
            return 2

    case_dir = out_root / model.case_name
    dicts = CaseGenerator(model).generate_case_files(case_dir)
    scripts = HPCScriptGenerator.write_scripts(model, case_dir)
    print(f"[CLI] Exported {len(dicts)} OpenFOAM dictionaries + {len(scripts)} HPC scripts -> {case_dir}")

    if args.solve:
        solver_name = model.solver_settings.solver.value
        metrics = BuiltInNumericalSolver(case_dir, solver_name=solver_name).solve_to_completion_sync(
            total_steps=max(10, args.steps)
        )
        print(
            f"[CLI] Solved {solver_name} ({metrics.step} steps): "
            f"Cd={metrics.cd:.4f}, Cl={metrics.cl:.4f}, Ux_res={metrics.residuals['Ux']:.3e}"
        )

    if args.export_html:
        _, patches = MeshBuilder.build_channel_with_obstacle(model.geometry)
        loaded = OpenFOAMFieldReader.reconstruct_structured_volume(case_dir, model, time_phase=1.0)
        if loaded is not None:
            vol_grid, _ = loaded
        else:
            import numpy as np
            import pyvista as pv
            xx, yy, zz = np.meshgrid(
                np.linspace(0, model.geometry.length, 24),
                np.linspace(0, model.geometry.height, 14),
                np.linspace(0, model.geometry.depth, 3),
                indexing="ij",
            )
            vol_grid = pv.StructuredGrid(xx, yy, zz)
            inlet_bc = model.boundaries.get("inlet") or model.boundaries.get("topWall")
            u_val = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.0, 0.1)
            vol_grid["Velocity [m/s]"] = np.full(vol_grid.n_points, u_val)
            vol_grid["Pressure [Pa]"] = np.linspace(50.0, 0.0, vol_grid.n_points)
            vol_grid["Vorticity [1/s]"] = np.full(vol_grid.n_points, 10.0)
            vol_grid["Temperature [K]"] = np.full(vol_grid.n_points, model.fluid.reference_temperature)

        post_rep = PostProcessingEngine.evaluate_report(vol_grid, patches, model)
        inlet_bc = model.boundaries.get("inlet") or model.boundaries.get("topWall")
        u_in = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.0, 0.1)
        probe = ProbeExtractor.extract_vertical_velocity_profile(
            0.5 * model.geometry.length, model.geometry.height, model.geometry.depth, u_in
        )
        pareto_rep = ParetoOptimizerEngine.run_multi_objective_study(model)
        uq_rep = UncertaintyQuantificationEngine.run_uq_study(model, n_samples=64)
        html_path = HTMLReportExporter.export_interactive_html(
            case_dir / f"{model.case_name}_Interactive_Report.html",
            model,
            post_rep,
            probe,
            pareto_rep,
            uq_rep,
        )
        print(f"[CLI] Exported Interactive HTML5+SVG Report -> {html_path}")

    if args.export_quad:
        quad_path = QuadStoryboardExporter.export_quad_svg(
            model, case_dir / f"{model.case_name}_Quad_Blueprint.svg"
        )
        print(f"[CLI] Exported 4-View Quad Blueprint -> {quad_path}")

    if args.export_macro:
        macro_path = PythonMacroExporter.export_macro_file(
            model, case_dir / f"reproduce_{model.case_name.lower()}.py"
        )
        print(f"[CLI] Exported Python Macro -> {macro_path}")

    if args.export_anim:
        anim_path = TransientAnimationExporter.export_animated_svg(
            model, case_dir / f"{model.case_name}_Transient_Animation.svg"
        )
        print(f"[CLI] Exported Animated Flow Movie -> {anim_path}")

    return 0
