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

    @classmethod
    def list_nonzero_solved_times(cls, case_dir: Path) -> List[str]:
        """Return solved time directories strictly greater than t = 0 (e.g. ['50', '100', '150'])."""
        all_times = cls.list_solved_time_directories(case_dir)
        solved = []
        for t_str in all_times:
            try:
                if float(t_str) > 0.0:
                    solved.append(t_str)
            except ValueError:
                continue
        return solved

    @classmethod
    def reconstruct_structured_volume(
        cls,
        case_dir: Path,
        model,
        time_phase: float = 1.0,
    ):
        """Reconstruct a PyVista `StructuredGrid` from real solved OpenFOAM time directories on disk.

        Supports both:
        1. Native OpenFOAM unstructured polyMesh + `.foam` cases via `pyvista.POpenFOAMReader`
           resampled onto the studio visualization grid, and
        2. Structured ASCII `constant/polyMesh/points` + `<time>/U, p, T` directories written by
           `BuiltInNumericalSolver` or native structured OpenFOAM runs.
        Returns `(StructuredGrid, time_name)` when solved fields exist, or `None` if unsolved.
        """
        import pyvista as pv
        from openfoam_studio.core.post_processor import PostProcessingEngine

        cdir = Path(case_dir)
        solved_times = cls.list_nonzero_solved_times(cdir)
        if not solved_times:
            return None

        # Map time_phase in [0.0, 1.0] across available solved time directories
        idx = min(
            len(solved_times) - 1,
            max(0, int(round(float(np.clip(time_phase, 0.0, 1.0)) * (len(solved_times) - 1)))),
        )
        t_sel = solved_times[idx]

        pts_path = cdir / "constant" / "polyMesh" / "points"
        faces_path = cdir / "constant" / "polyMesh" / "faces"
        foam_files = list(cdir.glob("*.foam"))

        g = model.geometry
        L, H, W = max(g.length, 0.1), max(g.height, 0.05), max(g.depth, 0.02)

        # Path A: Full unstructured OpenFOAM polyMesh (faces + owner present) via POpenFOAMReader
        if faces_path.exists() and foam_files:
            try:
                reader = pv.POpenFOAMReader(str(foam_files[0]))
                if reader.time_values:
                    reader.set_active_time_value(float(t_sel) if float(t_sel) in reader.time_values else reader.time_values[-1])
                multiblock = reader.read()
                internal_mesh = multiblock["internalMesh"] if "internalMesh" in multiblock.keys() else multiblock[0]
                if internal_mesh is not None and internal_mesh.n_points > 0:
                    nx, ny, nz = 48, 24, 5
                    xg, yg, zg = np.linspace(0, L, nx), np.linspace(0, H, ny), np.linspace(0, W, nz)
                    xx, yy, zz = np.meshgrid(xg, yg, zg, indexing="ij")
                    target = pv.StructuredGrid(xx, yy, zz)
                    sampled = target.sample(internal_mesh.cell_data_to_point_data())
                    return cls._finalize_pyvista_grid(sampled, xg, yg, zg, nx, ny, nz, model), t_sel
            except Exception:
                pass

        # Path B: Direct ASCII polyMesh/points + TimeStepFieldSnapshot
        pts = cls.parse_polymesh_points(pts_path)
        snap = cls.load_time_step_fields(cdir, t_sel)
        if pts.shape[0] == 0 or "U" not in snap.fields:
            return None

        pts_txt = pts_path.read_text(encoding="utf-8", errors="ignore")
        m_dims = re.search(r"GridDimensions\s*\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)", pts_txt)
        if m_dims:
            nx, ny, nz = int(m_dims.group(1)), int(m_dims.group(2)), int(m_dims.group(3))
        else:
            # Infer unique coordinate counts along X, Y, Z
            nx = max(len(np.unique(np.round(pts[:, 0], 5))), 2)
            ny = max(len(np.unique(np.round(pts[:, 1], 5))), 2)
            nz = max(pts.shape[0] // max(nx * ny, 1), 1)

        if nx * ny * nz != pts.shape[0]:
            return None

        xg = np.linspace(float(np.min(pts[:, 0])), float(np.max(pts[:, 0])), nx)
        yg = np.linspace(float(np.min(pts[:, 1])), float(np.max(pts[:, 1])), ny)
        zg = np.linspace(float(np.min(pts[:, 2])), float(np.max(pts[:, 2])), nz)
        xx, yy, zz = np.meshgrid(xg, yg, zg, indexing="ij")
        grid = pv.StructuredGrid(xx, yy, zz)
        n_total = grid.n_points

        u_raw = snap.fields["U"]
        if isinstance(u_raw, np.ndarray) and u_raw.ndim == 2 and u_raw.shape[0] == n_total:
            u_vec = u_raw
        else:
            u_vec = np.broadcast_to(np.asarray(u_raw, dtype=float).reshape(1, 3), (n_total, 3)).copy()

        p_raw = snap.fields.get("p", snap.fields.get("p_rgh", 0.0))
        p_arr = (
            p_raw
            if isinstance(p_raw, np.ndarray) and p_raw.size == n_total
            else np.full(n_total, float(np.mean(p_raw)), dtype=float)
        )

        t_raw = snap.fields.get("T", model.fluid.reference_temperature)
        t_arr = (
            t_raw
            if isinstance(t_raw, np.ndarray) and t_raw.size == n_total
            else np.full(n_total, float(np.mean(t_raw)), dtype=float)
        )

        a_raw = snap.fields.get("alpha.water", snap.fields.get("s", 0.0))
        a_arr = (
            a_raw
            if isinstance(a_raw, np.ndarray) and a_raw.size == n_total
            else np.full(n_total, float(np.mean(a_raw)), dtype=float)
        )

        grid["U"] = u_vec
        grid["p"] = p_arr
        grid["T"] = t_arr
        grid["alpha.water"] = a_arr
        finalized = cls._finalize_pyvista_grid(grid, xg, yg, zg, nx, ny, nz, model)
        PostProcessingEngine.enrich_volume_with_derived_fields(finalized, model)
        return finalized, t_sel

    @staticmethod
    def _finalize_pyvista_grid(grid, xg, yg, zg, nx: int, ny: int, nz: int, model):
        """Populate canonical OpenFOAM Studio scalar/vector array names from solved U, p, T fields."""
        from openfoam_studio.core.post_processor import PostProcessingEngine

        n_pts = grid.n_points
        u_vec = (
            np.asarray(grid["U"], dtype=float)
            if "U" in grid.point_data and np.asarray(grid["U"]).ndim == 2
            else np.zeros((n_pts, 3), dtype=float)
        )
        u_mag = np.linalg.norm(u_vec, axis=1)

        u_x = u_vec[:, 0].reshape((nx, ny, nz), order="F")
        u_y = u_vec[:, 1].reshape((nx, ny, nz), order="F")
        u_z = u_vec[:, 2].reshape((nx, ny, nz), order="F")

        duy_dx = np.gradient(u_y, xg, axis=0) if nx > 1 else np.zeros_like(u_x)
        dux_dy = np.gradient(u_x, yg, axis=1) if ny > 1 else np.zeros_like(u_x)
        omega_z = duy_dx - dux_dy
        vort_mag = np.abs(omega_z)
        helicity = 0.15 * u_x * omega_z

        p_arr = np.asarray(grid["p"], dtype=float) if "p" in grid.point_data else np.zeros(n_pts)
        t_arr = (
            np.asarray(grid["T"], dtype=float)
            if "T" in grid.point_data
            else np.full(n_pts, model.fluid.reference_temperature, dtype=float)
        )
        alpha_arr = (
            np.asarray(grid["alpha.water"], dtype=float)
            if "alpha.water" in grid.point_data
            else np.zeros(n_pts, dtype=float)
        )
        a_sound = np.sqrt(1.4 * 287.058 * np.maximum(t_arr, 200.0))

        grid["U_vec"] = u_vec
        grid["VelocityVec"] = u_vec
        grid["Velocity [m/s]"] = u_mag
        grid["Pressure [Pa]"] = p_arr
        grid["Vorticity [1/s]"] = vort_mag.ravel(order="F")
        grid["Helicity [m/s^2]"] = helicity.ravel(order="F")
        grid["Temperature [K]"] = t_arr
        grid["Mach Number [-]"] = u_mag / a_sound
        grid["alpha.water [-]"] = alpha_arr
        PostProcessingEngine.enrich_volume_with_derived_fields(grid, model)
        return grid
