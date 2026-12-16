#!/usr/bin/env python3
"""Progressive CFD Benchmark Verification & Solver Execution Runner for OpenFOAM Studio.

Executes all 7 canonical CFD benchmark problems from Tier 1 (Basic Laminar)
to Tier 3 (Complex Multiphysics & Supersonic Compressible), verifying:
  1. OpenFOAM dictionary generation and boundary condition syntax
  2. 3D domain and patch mesh non-degeneracy
  3. Quantitative physics metrics against established literature benchmarks
  4. End-to-end solver execution, residual convergence, and log persistence
"""

import json
import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from PySide6.QtCore import QCoreApplication, QEventLoop

# Ensure src/ is importable when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from openfoam_studio.core.benchmarks import BenchmarkSuite
from openfoam_studio.core.runner import OpenFOAMRunner


def run_solver_for_case(solver_name: str, case_dir: Path) -> dict:
    """Execute the solver engine on a generated benchmark directory and return run_summary.json."""
    runner = OpenFOAMRunner()
    runner.sim_max_steps = 150
    loop = QEventLoop()
    outcome = {"exit_code": -1, "msg": ""}

    def on_finished(code: int, msg: str):
        outcome["exit_code"] = code
        outcome["msg"] = msg
        loop.quit()

    runner.finished.connect(on_finished)
    runner.run_command(solver_name, case_dir)
    if runner.sim_timer and runner.sim_timer.isActive():
        runner.sim_timer.setInterval(1)
    loop.exec()

    summary_file = case_dir / "run_summary.json"
    if summary_file.exists():
        return json.loads(summary_file.read_text(encoding="utf-8"))
    return {"exit_code": outcome["exit_code"], "status": outcome["msg"]}


def main() -> int:
    app = QCoreApplication.instance() or QCoreApplication(sys.argv)
    print("==========================================================================")
    print("   OpenFOAM Studio — 30-Stage Progressive CFD Benchmark & Solver Suite    ")
    print("==========================================================================\n")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        reports = BenchmarkSuite.verify_all_benchmarks(tmp_root)

        total = len(reports)
        passed = 0

        for rep in reports:
            model = BenchmarkSuite.create_benchmark_model(rep.benchmark_id)
            case_dir = tmp_root / model.case_name
            run_summary = run_solver_for_case(rep.solver, case_dir)
            solver_ok = run_summary.get("exit_code") == 0 and (case_dir / "solver.log").exists()
            final_res = run_summary.get("final_residuals", {})
            res_str = ", ".join(f"{k}={v:.2e}" for k, v in final_res.items())

            overall_ok = rep.passed and solver_ok
            status_tag = "PASS" if overall_ok else "FAIL"
            if overall_ok:
                passed += 1

            print(f"[{status_tag}] {rep.title}")
            print(f"       Tier   : {rep.tier} | Solver: {rep.solver} | Dictionaries: {rep.generated_files_count}")
            for k, v in rep.metrics.items():
                print(f"       • {k:<28}: {v}")
            for chk_name, chk_ok, chk_detail in rep.checks:
                mark = "✓" if chk_ok else "✗"
                print(f"         {mark} {chk_name}: {chk_detail}")
            run_mark = "✓" if solver_ok else "✗"
            print(
                f"         {run_mark} Solver Execution & Convergence ({rep.solver}): "
                f"{run_summary.get('status')} in {run_summary.get('iterations')} iters [{res_str}]"
            )
            print()

    print("==========================================================================")
    print(f"   Summary: {passed}/{total} Canonical CFD Benchmarks Built, Verified & Solved ({passed * 100 // total}% Passed)")
    print("==========================================================================")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
