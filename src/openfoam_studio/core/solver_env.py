"""Solver Environment & Docker / OrbStack Preflight Inspector.

Detects native OpenFOAM binaries, MPI parallel tools, and Docker/OrbStack container
availability so users know exactly which execution backend is active.
"""

from dataclasses import dataclass, field
import os
import shutil
import subprocess
from typing import List


@dataclass
class SolverEnvReport:
    """Preflight summary of local OpenFOAM, MPI, and container execution capabilities."""
    active_backend: str
    cpu_cores: int
    native_solvers_found: List[str] = field(default_factory=list)
    native_meshing_found: List[str] = field(default_factory=list)
    mpi_available: bool = False
    docker_cli_found: bool = False
    docker_daemon_running: bool = False
    openfoam_docker_images: List[str] = field(default_factory=list)


class SolverEnvironmentInspector:
    """Inspects host OS for native OpenFOAM, MPI, and Docker/OrbStack runtimes."""

    SOLVER_BINARIES = [
        "simpleFoam",
        "pimpleFoam",
        "interFoam",
        "buoyantSimpleFoam",
        "rhoSimpleFoam",
        "chtMultiRegionFoam",
    ]
    MESH_BINARIES = [
        "blockMesh",
        "snappyHexMesh",
        "checkMesh",
        "setFields",
        "decomposePar",
        "reconstructPar",
    ]

    @classmethod
    def inspect(cls, check_docker_daemon: bool = True) -> SolverEnvReport:
        """Run a non-blocking preflight check of native OpenFOAM and container backends."""
        native_solvers = [b for b in cls.SOLVER_BINARIES if shutil.which(b)]
        native_mesh = [b for b in cls.MESH_BINARIES if shutil.which(b)]
        mpi_ok = bool(shutil.which("mpirun") or shutil.which("mpiexec"))
        docker_cli = bool(shutil.which("docker"))
        docker_running = False
        foam_images: List[str] = []

        if docker_cli and check_docker_daemon:
            try:
                proc = subprocess.run(
                    ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if proc.returncode == 0:
                    docker_running = True
                    for line in proc.stdout.splitlines():
                        if "openfoam" in line.lower() or "opencfd" in line.lower():
                            foam_images.append(line.strip())
            except Exception:
                docker_running = False

        if native_solvers:
            backend = "Native OpenFOAM Binary Engine"
        elif docker_running and foam_images:
            backend = f"Docker / OrbStack Container Engine ({foam_images[0]})"
        elif docker_running:
            backend = "Built-In Numerical Solver (Docker running; pull opencfd/openfoam-default for container solves)"
        else:
            backend = "Built-In Verification Solver Engine (Install OpenFOAM or Docker for full FVM execution)"

        return SolverEnvReport(
            active_backend=backend,
            cpu_cores=os.cpu_count() or 4,
            native_solvers_found=native_solvers,
            native_meshing_found=native_mesh,
            mpi_available=mpi_ok,
            docker_cli_found=docker_cli,
            docker_daemon_running=docker_running,
            openfoam_docker_images=foam_images,
        )
