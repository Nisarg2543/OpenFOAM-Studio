#!/usr/bin/env python3
"""Progressive CFD Benchmark Verification Runner for OpenFOAM Studio.

Executes all 7 canonical CFD benchmark problems from Tier 1 (Basic Laminar)
to Tier 3 (Complex Multiphysics & Supersonic Compressible), verifying:
  1. OpenFOAM dictionary generation and boundary condition syntax
  2. 3D domain and patch mesh non-degeneracy
  3. Quantitative physics metrics against established literature benchmarks
"""

import sys
import tempfile
from pathlib import Path

# Ensure src/ is importable when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from openfoam_studio.core.benchmarks import BenchmarkSuite


def main() -> int:
    print("==========================================================================")
    print("   OpenFOAM Studio — 7-Stage Progressive CFD Benchmark Verification Suite ")
    print("==========================================================================\n")

    with tempfile.TemporaryDirectory() as tmp_dir:
        reports = BenchmarkSuite.verify_all_benchmarks(Path(tmp_dir))

    total = len(reports)
    passed = 0

    for rep in reports:
        status_tag = "PASS" if rep.passed else "FAIL"
        if rep.passed:
            passed += 1
        print(f"[{status_tag}] {rep.title}")
        print(f"       Tier   : {rep.tier} | Solver: {rep.solver} | Dictionaries: {rep.generated_files_count}")
        for k, v in rep.metrics.items():
            print(f"       • {k:<28}: {v}")
        for chk_name, chk_ok, chk_detail in rep.checks:
            mark = "✓" if chk_ok else "✗"
            print(f"         {mark} {chk_name}: {chk_detail}")
        print()

    print("==========================================================================")
    print(f"   Summary: {passed}/{total} Canonical CFD Benchmarks Verified ({passed * 100 // total}% Passed)")
    print("==========================================================================")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
