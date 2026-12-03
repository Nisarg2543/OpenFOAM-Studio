"""HPC Cluster Batch Script (SLURM / PBS) & OpenFOAM Allrun / Allclean Generator.

Synthesizes executable OpenFOAM case automation scripts (`Allrun`, `Allclean`),
SLURM cluster submission scripts (`submit_slurm.sh`), and PBS Pro / Torque scripts
(`submit_pbs.pbs`) tailored to the active CaseModel's solver, cellZones, VOF fields,
and MPI processor count (`decomposePar` / `mpirun` / `reconstructPar`).
"""

import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from openfoam_studio.models.case_model import CaseModel


@dataclass
class BatchJobEntry:
    """Single queued simulation entry in a multi-case batch execution manifest."""
    job_index: int
    case_name: str
    solver: str
    num_processors: int
    estimated_seconds: float
    status: str = "QUEUED"


@dataclass
class HPCJobConfig:
    """Cluster resource allocation settings for SLURM and PBS batch submission scripts."""
    partition: str = "compute"
    nodes: int = 1
    ntasks_per_node: int = 8
    walltime_hhmmss: str = "02:00:00"
    memory_gb: int = 16
    openfoam_module: str = "openfoam/v2312"


class HPCScriptGenerator:
    """Generates OpenFOAM Allrun/Allclean and HPC SLURM/PBS batch job scripts."""

    SCRIPT_FILENAMES = ("Allrun", "Allclean", "submit_slurm.sh", "submit_pbs.pbs")

    @classmethod
    def render_scripts(cls, model: CaseModel, hpc_cfg: HPCJobConfig | None = None) -> Dict[str, str]:
        """Render Allrun, Allclean, submit_slurm.sh, and submit_pbs.pbs contents in memory."""
        cfg = hpc_cfg or HPCJobConfig(
            nodes=1,
            ntasks_per_node=max(model.solver_settings.num_processors, 1),
        )
        solver = model.solver_settings.solver.value
        n_procs = max(int(model.solver_settings.num_processors), 1)
        dtype = model.geometry.domain_type

        needs_toposet = (
            model.porous_media.enabled
            or model.actuator_disk.enabled
            or model.mrf_rotation.enabled
            or model.dynamic_mesh.enabled
            or dtype in (
                "porous_plug_channel",
                "wind_turbine_actuator",
                "rotating_mrf_mixer",
                "dynamic_pitching_foil",
            )
        )
        needs_setfields = solver == "interFoam"

        # 1. Canonical OpenFOAM Allrun script
        prep_lines = ["run_cmd blockMesh"]
        if needs_toposet:
            prep_lines.append("run_cmd topoSet")
        if needs_setfields:
            prep_lines.append("run_cmd setFields")

        if n_procs > 1:
            solve_block = (
                f"run_cmd decomposePar -force\n"
                f"echo \"[OpenFOAM Studio] Launching parallel {solver} across {n_procs} MPI ranks...\"\n"
                f"mpirun -np {n_procs} {solver} -parallel > log.{solver} 2>&1\n"
                f"run_cmd reconstructPar"
            )
        else:
            solve_block = f"run_cmd {solver}"

        prep_joined = "\n".join(prep_lines)
        allrun = f"""#!/bin/sh
cd "${{0%/*}}" || exit 1

run_cmd() {{
    app="$1"
    shift
    echo "[OpenFOAM Studio] Running $app $*"
    "$app" "$@" > "log.$app" 2>&1 || {{
        echo "[ERROR] $app failed — inspect log.$app"
        exit 1
    }}
}}

# Case: {model.case_name} | Domain: {dtype} | Solver: {solver}
{prep_joined}
{solve_block}

touch "{model.case_name}.foam"
echo "[OpenFOAM Studio] Case {model.case_name} completed cleanly."
"""

        # 2. Canonical OpenFOAM Allclean script
        allclean = f"""#!/bin/sh
cd "${{0%/*}}" || exit 1

echo "[OpenFOAM Studio] Cleaning case artifacts for {model.case_name}..."
rm -rf processor* postProcessing dynamicCode VTK
rm -rf constant/polyMesh log.* *.foam
for d in [1-9]* 0.[0-9]*; do
    [ -d "$d" ] && rm -rf "$d"
done
echo "[OpenFOAM Studio] Workspace restored to clean 0/, constant/, system/ state."
"""

        total_ranks = max(cfg.nodes * cfg.ntasks_per_node, n_procs)
        # 3. SLURM Workload Manager Script
        slurm = f"""#!/bin/bash
#SBATCH --job-name={model.case_name[:32]}
#SBATCH --partition={cfg.partition}
#SBATCH --nodes={cfg.nodes}
#SBATCH --ntasks-per-node={cfg.ntasks_per_node}
#SBATCH --mem={cfg.memory_gb}G
#SBATCH --time={cfg.walltime_hhmmss}
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err

set -euo pipefail
cd "${{SLURM_SUBMIT_DIR:-.}}"

module load {cfg.openfoam_module} 2>/dev/null || true

blockMesh > log.blockMesh 2>&1
{"topoSet > log.topoSet 2>&1" if needs_toposet else ": # No cellZone topoSet required"}
{"setFields > log.setFields 2>&1" if needs_setfields else ": # No VOF setFields required"}

if [ "{total_ranks}" -gt 1 ]; then
    decomposePar -force > log.decomposePar 2>&1
    srun -n {total_ranks} {solver} -parallel > log.{solver} 2>&1
    reconstructPar > log.reconstructPar 2>&1
else
    {solver} > log.{solver} 2>&1
fi

touch "{model.case_name}.foam"
"""

        # 4. PBS Pro / Torque Cluster Script
        pbs = f"""#!/bin/bash
#PBS -N {model.case_name[:15]}
#PBS -q {cfg.partition}
#PBS -l select={cfg.nodes}:ncpus={cfg.ntasks_per_node}:mpiprocs={cfg.ntasks_per_node}:mem={cfg.memory_gb}gb
#PBS -l walltime={cfg.walltime_hhmmss}
#PBS -j oe

set -euo pipefail
cd "${{PBS_O_WORKDIR:-.}}"

module load {cfg.openfoam_module} 2>/dev/null || true

blockMesh > log.blockMesh 2>&1
{"topoSet > log.topoSet 2>&1" if needs_toposet else ": # No cellZone topoSet required"}
{"setFields > log.setFields 2>&1" if needs_setfields else ": # No VOF setFields required"}

if [ "{total_ranks}" -gt 1 ]; then
    decomposePar -force > log.decomposePar 2>&1
    mpirun -np {total_ranks} {solver} -parallel > log.{solver} 2>&1
    reconstructPar > log.reconstructPar 2>&1
else
    {solver} > log.{solver} 2>&1
fi

touch "{model.case_name}.foam"
"""

        return {
            "Allrun": allrun,
            "Allclean": allclean,
            "submit_slurm.sh": slurm,
            "submit_pbs.pbs": pbs,
        }

    @classmethod
    def write_scripts(
        cls, model: CaseModel, output_dir: Path, hpc_cfg: HPCJobConfig | None = None
    ) -> Dict[str, str]:
        """Write Allrun, Allclean, submit_slurm.sh, and submit_pbs.pbs to output_dir with +x permissions."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        rendered = cls.render_scripts(model, hpc_cfg)
        written: Dict[str, str] = {}
        for fname, content in rendered.items():
            fpath = out / fname
            fpath.write_text(content, encoding="utf-8")
            current_mode = os.stat(fpath).st_mode
            os.chmod(fpath, current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            written[fname] = str(fpath)
        return written

    @classmethod
    def generate_batch_queue_script(
        cls, models: List[CaseModel], batch_root: Path
    ) -> tuple[List[BatchJobEntry], Path]:
        """Create a multi-case batch job queue directory and master `run_batch_queue.sh` runner."""
        root = Path(batch_root)
        root.mkdir(parents=True, exist_ok=True)
        entries: List[BatchJobEntry] = []
        lines = [
            "#!/bin/sh",
            'cd "${0%/*}" || exit 1',
            f'echo "[OpenFOAM Studio] Starting Multi-Case Batch Queue ({len(models)} jobs)..."',
        ]
        for idx, m in enumerate(models, start=1):
            sub_dir = root / m.case_name
            cls.write_scripts(m, sub_dir)
            cells = m.geometry.mesh_cells_x * m.geometry.mesh_cells_y * max(m.geometry.mesh_cells_z, 1)
            iters = max(float(m.solver_settings.end_time), 10.0)
            est_s = round(max(1.5, (cells * iters) / (2.5e5 * max(m.solver_settings.num_processors, 1))), 1)
            entries.append(
                BatchJobEntry(
                    job_index=idx,
                    case_name=m.case_name,
                    solver=m.solver_settings.solver.value,
                    num_processors=m.solver_settings.num_processors,
                    estimated_seconds=est_s,
                )
            )
            lines.append(f'echo "[{idx}/{len(models)}] Executing {m.case_name} ({m.solver_settings.solver.value}, ETA {est_s}s)..."')
            lines.append(f'(cd "{m.case_name}" && ./Allrun)')

        lines.append('echo "[OpenFOAM Studio] All queued batch simulations finished."')
        master_script = root / "run_batch_queue.sh"
        master_script.write_text("\n".join(lines) + "\n", encoding="utf-8")
        mode = os.stat(master_script).st_mode
        os.chmod(master_script, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return entries, master_script
