"""Reproducible Python CAE Automation Macro Exporter for OpenFOAM Studio.

Serializes any interactive CaseModel configuration (domain preset, dimensions,
custom 3D CSG bodies, fluid/solid material properties, boundary conditions, solver &
turbulence parameters, OpenFOAM dictionary export, HPC scripts, Pareto optimization,
and UQ analysis) into a clean, self-contained, PEP-8 executable `.py` script.
"""

import os
import stat
from pathlib import Path

from openfoam_studio.models.case_model import CaseModel


class PythonMacroExporter:
    """Generates standalone Python automation scripts reproducing interactive Studio workflows."""

    @classmethod
    def render_macro_script(cls, model: CaseModel) -> str:
        """Render a standalone Python script reproducing `model` end-to-end."""
        g = model.geometry
        fl = model.fluid
        sol = model.solver_settings

        bc_lines = []
        for b_name, bc in model.boundaries.items():
            bc_lines.append(
                f'    model.boundaries[{b_name!r}] = BoundaryCondition(\n'
                f'        name={b_name!r},\n'
                f'        btype=BoundaryType({bc.btype.value!r}),\n'
                f'        velocity={tuple(round(v, 6) for v in bc.velocity)!r},\n'
                f'        pressure={bc.pressure!r},\n'
                f'        temperature={bc.temperature!r},\n'
                f'    )'
            )
        bc_block = "\n".join(bc_lines)

        csg_lines = []
        for body in g.custom_bodies:
            shape = body.get("shape", "cylinder")
            csg_lines.append(f"    model.add_custom_csg_body({shape!r})")
        csg_block = "\n".join(csg_lines) if csg_lines else "    # No custom CSG bodies added"

        return f'''#!/usr/bin/env python3
"""Reproducible OpenFOAM Studio CAE Automation Macro — {model.case_name}.

Execute headlessly with:
    .venv/bin/python reproduce_{model.case_name.lower()}.py
"""

from pathlib import Path

from openfoam_studio.models.case_model import (
    CaseModel,
    BoundaryCondition,
    BoundaryType,
    SolverType,
    TurbulenceModelType,
)
from openfoam_studio.core.benchmarks import BenchmarkSuite
from openfoam_studio.core.generator import CaseGenerator
from openfoam_studio.core.hpc_generator import HPCScriptGenerator
from openfoam_studio.core.pareto_optimizer import ParetoOptimizerEngine
from openfoam_studio.core.uncertainty_quantification import UncertaintyQuantificationEngine


def build_case_model() -> CaseModel:
    model = CaseModel(case_name={model.case_name!r})
    BenchmarkSuite.apply_domain_preset(model, {g.domain_type!r})
    model.case_name = {model.case_name!r}

    # Parametric Geometry & Mesh Resolution
    model.geometry.length = {g.length!r}
    model.geometry.height = {g.height!r}
    model.geometry.depth = {g.depth!r}
    model.geometry.mesh_cells_x = {g.mesh_cells_x!r}
    model.geometry.mesh_cells_y = {g.mesh_cells_y!r}
    model.geometry.mesh_cells_z = {g.mesh_cells_z!r}
    model.geometry.airfoil_aoa_deg = {g.airfoil_aoa_deg!r}
    model.geometry.throat_ratio = {g.throat_ratio!r}
    model.geometry.num_fins = {g.num_fins!r}
{csg_block}

    # Fluid & Turbulence Configuration
    model.fluid.name = {fl.name!r}
    model.fluid.density = {fl.density!r}
    model.fluid.kinematic_viscosity = {fl.kinematic_viscosity!r}
    model.fluid.prandtl_number = {fl.prandtl_number!r}
    model.turbulence_model = TurbulenceModelType({model.turbulence_model.value!r})

    # Solver & Parallel Decomposition
    model.solver_settings.solver = SolverType({sol.solver.value!r})
    model.solver_settings.end_time = {sol.end_time!r}
    model.solver_settings.delta_t = {sol.delta_t!r}
    model.solver_settings.num_processors = {sol.num_processors!r}

    # Boundary Conditions
{bc_block}
    return model


def main() -> None:
    model = build_case_model()
    out_dir = Path("case_output") / model.case_name

    dicts = CaseGenerator(model).generate_case_files(out_dir)
    scripts = HPCScriptGenerator.write_scripts(model, out_dir)
    pareto = ParetoOptimizerEngine.run_multi_objective_study(model)
    uq = UncertaintyQuantificationEngine.run_uq_study(model, n_samples=64)

    print(f"[Macro] Exported {{len(dicts)}} OpenFOAM dictionaries + {{len(scripts)}} HPC scripts to {{out_dir}}")
    print(f"[Macro] Pareto Summary: {{pareto.summary_verdict}}")
    print(f"[Macro] UQ Dominant Driver: {{uq.dominant_driver}}")


if __name__ == "__main__":
    main()
'''

    @classmethod
    def export_macro_file(cls, model: CaseModel, output_path: Path) -> Path:
        """Write the executable `.py` automation macro to `output_path`."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(cls.render_macro_script(model), encoding="utf-8")
        mode = os.stat(out).st_mode
        os.chmod(out, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return out
