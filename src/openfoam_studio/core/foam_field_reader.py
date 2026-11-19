"""Native OpenFOAM PolyMesh & ASCII Field Reader.

Directly parses OpenFOAM constant/polyMesh/points and ASCII time-step field files
(volScalarField, volVectorField) into NumPy arrays without requiring foamToVTK or ParaView.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import re
import numpy as np


@dataclass
class TimeStepFieldSnapshot:
    """Parsed OpenFOAM field arrays for a single time directory."""
    time_name: str
    fields: Dict[str, Union[float, np.ndarray]] = field(default_factory=dict)
    n_points: int = 0


class OpenFOAMFieldReader:
    """Zero-dependency native parser for OpenFOAM ASCII mesh and field dictionaries."""

    @staticmethod
    def list_solved_time_directories(case_dir: Path) -> List[str]:
        """Return numerically sorted time directories (e.g. ['0', '50', '100']) in case_dir."""
        case_dir = Path(case_dir)
        if not case_dir.exists():
            return []
        times: List[Tuple[float, str]] = []
        for entry in case_dir.iterdir():
            if entry.is_dir():
                try:
                    t_val = float(entry.name)
                    times.append((t_val, entry.name))
                except ValueError:
                    continue
        times.sort(key=lambda pair: pair[0])
        return [name for _, name in times]

    @staticmethod
    def parse_ascii_scalar_field(filepath: Path) -> Tuple[str, Union[float, np.ndarray]]:
        """Parse an OpenFOAM volScalarField file's internalField into a float or 1D numpy array."""
        text = Path(filepath).read_text(encoding="utf-8", errors="ignore")
        # Uniform scalar: internalField uniform 0;
        m_unif = re.search(
            r"internalField\s+uniform\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*;",
            text,
        )
        if m_unif:
            return "uniform", float(m_unif.group(1))

        # Nonuniform List<scalar> N ( v1 v2 ... );
        m_nonunif = re.search(
            r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)\s*;",
            text,
            flags=re.DOTALL,
        )
        if m_nonunif:
            n_expected = int(m_nonunif.group(1))
            vals = np.fromstring(m_nonunif.group(2), sep=" ", dtype=float)
            if vals.size == 0:
                vals = np.array([float(x) for x in m_nonunif.group(2).split()], dtype=float)
            return "nonuniform", vals[:n_expected] if vals.size >= n_expected else vals

        return "unknown", 0.0

    @staticmethod
    def parse_ascii_vector_field(filepath: Path) -> Tuple[str, np.ndarray]:
        """Parse an OpenFOAM volVectorField file's internalField into a (3,) or (N, 3) numpy array."""
        text = Path(filepath).read_text(encoding="utf-8", errors="ignore")
        # Uniform vector: internalField uniform (1 0 0);
        m_unif = re.search(
            r"internalField\s+uniform\s*\(\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
            r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\)\s*;",
            text,
        )
        if m_unif:
            return "uniform", np.array(
                [float(m_unif.group(1)), float(m_unif.group(2)), float(m_unif.group(3))],
                dtype=float,
            )

        # Nonuniform List<vector> N ( (x y z) ... );
        m_nonunif = re.search(
            r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\((.*)\)\s*;",
            text,
            flags=re.DOTALL,
        )
        if m_nonunif:
            n_expected = int(m_nonunif.group(1))
            triples = re.findall(
                r"\(\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
                r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
                r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\)",
                m_nonunif.group(2),
            )
            arr = np.array([[float(a), float(b), float(c)] for a, b, c in triples[:n_expected]], dtype=float)
            return "nonuniform", arr

        return "unknown", np.zeros(3, dtype=float)

    @staticmethod
    def parse_polymesh_points(points_path: Path) -> np.ndarray:
        """Parse constant/polyMesh/points ASCII file into an (N, 3) coordinate array."""
        points_path = Path(points_path)
        if not points_path.exists():
            return np.zeros((0, 3), dtype=float)
        text = points_path.read_text(encoding="utf-8", errors="ignore")
        # Strip FoamFile header block
        body = re.sub(r"FoamFile\s*\{.*?\}", "", text, flags=re.DOTALL)
        m_list = re.search(r"(\d+)\s*\((.*)\)", body, flags=re.DOTALL)
        if not m_list:
            return np.zeros((0, 3), dtype=float)
        n_expected = int(m_list.group(1))
        triples = re.findall(
            r"\(\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
            r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
            r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\)",
            m_list.group(2),
        )
        return np.array([[float(a), float(b), float(c)] for a, b, c in triples[:n_expected]], dtype=float)

    @classmethod
    def load_time_step_fields(cls, case_dir: Path, time_name: str) -> TimeStepFieldSnapshot:
        """Load all recognized ASCII fields from <case_dir>/<time_name>/."""
        case_dir = Path(case_dir)
        t_dir = case_dir / time_name
        snap = TimeStepFieldSnapshot(time_name=time_name)
        pts = cls.parse_polymesh_points(case_dir / "constant" / "polyMesh" / "points")
        snap.n_points = int(pts.shape[0])

        if not t_dir.exists():
            return snap

        for f_path in sorted(t_dir.iterdir()):
            if not f_path.is_file() or f_path.name.startswith("."):
                continue
            head = f_path.read_text(encoding="utf-8", errors="ignore")[:600]
            if "volVectorField" in head:
                _, vec = cls.parse_ascii_vector_field(f_path)
                snap.fields[f_path.name] = vec
            elif "volScalarField" in head:
                _, val = cls.parse_ascii_scalar_field(f_path)
                snap.fields[f_path.name] = val

        return snap
