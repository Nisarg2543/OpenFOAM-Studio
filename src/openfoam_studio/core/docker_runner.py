"""Docker and Containerized OpenFOAM Execution Engine.

Provides zero-configuration execution of OpenFOAM commands inside Docker, OrbStack,
or Podman containers on macOS, Windows, and Linux.
"""

import shutil
import subprocess
from pathlib import Path
from typing import Optional, List, Tuple


class DockerRunner:
    """Manages OpenFOAM execution inside containerized environments."""

    DEFAULT_IMAGE = "opencfd/openfoam-default"

    @classmethod
    def is_docker_available(cls) -> bool:
        """Check if Docker or Podman CLI is installed and responsive."""
        docker_bin = shutil.which("docker") or shutil.which("podman")
        if not docker_bin:
            return False
        try:
            res = subprocess.run([docker_bin, "info"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2)
            return res.returncode == 0
        except Exception:
            return False

    @classmethod
    def is_image_available(cls, image: str = DEFAULT_IMAGE) -> bool:
        """Check whether the requested OpenFOAM container image is already cached locally."""
        docker_bin = shutil.which("docker") or shutil.which("podman")
        if not docker_bin:
            return False
        try:
            res = subprocess.run(
                [docker_bin, "image", "inspect", image],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=2,
            )
            return res.returncode == 0
        except Exception:
            return False

    @classmethod
    def is_container_solver_ready(cls, image: str = DEFAULT_IMAGE) -> bool:
        """True only when Docker/Podman daemon is responsive AND the OpenFOAM image is available locally."""
        return cls.is_docker_available() and cls.is_image_available(image)

    @classmethod
    def get_container_command(
        cls,
        command: str,
        case_dir: Path,
        args: Optional[List[str]] = None,
        image: str = DEFAULT_IMAGE
    ) -> List[str]:
        """Build the full CLI command to run an OpenFOAM utility inside Docker."""
        case_dir = Path(case_dir).resolve()
        docker_bin = shutil.which("docker") or "docker"
        full_args = args or []

        # Mount case_dir into /run inside the container
        cmd = [
            docker_bin,
            "run",
            "--rm",
            "-v", f"{case_dir}:/run",
            "-w", "/run",
            "-u", "0:0",  # run as root or current uid to ensure write permissions to output files
            image,
            "bash", "-c",
            f"source /usr/lib/openfoam/openfoam*/etc/bashrc 2>/dev/null || true; {command} {' '.join(full_args)}"
        ]
        return cmd

    @classmethod
    def get_pipeline_command(
        cls,
        steps: List[Tuple[str, List[str]]],
        case_dir: Path,
        image: str = DEFAULT_IMAGE,
    ) -> List[str]:
        """Build a single Docker invocation executing a full OpenFOAM utility + solver pipeline."""
        case_dir = Path(case_dir).resolve()
        docker_bin = shutil.which("docker") or shutil.which("podman") or "docker"
        chained = " && ".join(
            f"{exe} {' '.join(a)}".strip() for exe, a in steps
        )
        return [
            docker_bin,
            "run",
            "--rm",
            "-v", f"{case_dir}:/run",
            "-w", "/run",
            "-u", "0:0",
            image,
            "bash", "-c",
            f"source /usr/lib/openfoam/openfoam*/etc/bashrc 2>/dev/null || true; set -e; {chained}",
        ]
