"""Parallel MPI Execution and Domain Decomposition Manager for OpenFOAM Studio.

Handles automated multi-core partitioning via decomposePar, mpirun parallel solver
launching, and reconstructPar solution recombination.
"""

import os
import shutil
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class ParallelConfig:
    """Multi-processor execution settings."""
    enabled: bool = False
    num_processors: int = 4
    method: str = "scotch"      # 'scotch', 'hierarchical', 'simple'
    hierarchical_coeffs: Tuple[int, int, int] = (2, 2, 1)

    @classmethod
    def default_for_system(cls) -> "ParallelConfig":
        """Auto-configure based on host CPU core availability."""
        total_cores = os.cpu_count() or 4
        # Use half cores or up to 4 cores by default for stability
        safe_cores = max(2, min(4, total_cores // 2))
        return cls(enabled=False, num_processors=safe_cores)


class ParallelManager:
    """Orchestrates parallel OpenFOAM workflows."""

    @staticmethod
    def is_mpi_available() -> bool:
        """Check if mpirun or mpiexec is installed on the host."""
        return (shutil.which("mpirun") is not None) or (shutil.which("mpiexec") is not None)

    @staticmethod
    def get_parallel_solve_pipeline(solver: str, num_processors: int) -> List[Tuple[str, List[str]]]:
        """Return the sequence of commands required to run in parallel.
        
        Returns:
            [("decomposePar", ["-force"]),
             ("mpirun", ["-np", "4", "simpleFoam", "-parallel"]),
             ("reconstructPar", [])]
        """
        mpi_bin = shutil.which("mpirun") or shutil.which("mpiexec") or "mpirun"
        return [
            ("decomposePar", ["-force"]),
            (mpi_bin, ["-np", str(num_processors), solver, "-parallel"]),
            ("reconstructPar", [])
        ]
