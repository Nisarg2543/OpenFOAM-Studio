"""Native OpenFOAM Case Directory Reader & Importer.

Parses existing OpenFOAM case directories (0/, constant/, system/, and time-step folders)
into a structured CaseModel and discovers available time directories and field files.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from openfoam_studio.models.case_model import (
    CaseModel, BoundaryCondition, BoundaryType, FluidProperties,
    TurbulenceModelType, SolverSettings, SolverType, GeometryConfig
)


@dataclass
class OpenFOAMCaseMetadata:
    """Summary of an imported native OpenFOAM case directory."""
    case_dir: Path
    solver: str
    time_directories: List[str] = field(default_factory=list)
    available_fields: List[str] = field(default_factory=list)
    patch_names: List[str] = field(default_factory=list)


class OpenFOAMCaseReader:
    """Reads native OpenFOAM dictionaries from a case directory into a CaseModel."""

    @staticmethod
    def list_time_directories(case_dir: Path) -> List[str]:
        """Return sorted numeric time directories (e.g., ['0', '50', '100']) in an OpenFOAM case."""
        case_dir = Path(case_dir)
        times: List[Tuple[float, str]] = []
        if not case_dir.exists():
            return []
        for entry in case_dir.iterdir():
            if entry.is_dir():
                try:
                    t_val = float(entry.name)
                    times.append((t_val, entry.name))
                except ValueError:
                    continue
        times.sort(key=lambda item: item[0])
        return [name for _, name in times]

    @staticmethod
    def import_case_directory(case_dir: Path) -> Tuple[CaseModel, OpenFOAMCaseMetadata]:
        """Parse an OpenFOAM case directory (0/, constant/, system/) into a CaseModel."""
        case_dir = Path(case_dir)
        if not (case_dir / "system" / "controlDict").exists():
            raise FileNotFoundError(f"Not a valid OpenFOAM case directory (missing system/controlDict): {case_dir}")

        ctrl_text = (case_dir / "system" / "controlDict").read_text(encoding="utf-8", errors="ignore")

        def _extract_scalar(text: str, key: str, default: float) -> float:
            m = re.search(rf"\b{key}\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*;", text)
            return float(m.group(1)) if m else default

        app_match = re.search(r"\bapplication\s+([A-Za-z0-9_]+)\s*;", ctrl_text)
        solver_str = app_match.group(1) if app_match else "simpleFoam"
        solver_map = {s.value: s for s in SolverType}
        solver_enum = solver_map.get(solver_str, SolverType.SIMPLE_FOAM)

        start_time = _extract_scalar(ctrl_text, "startTime", 0.0)
        end_time = _extract_scalar(ctrl_text, "endTime", 500.0)
        delta_t = _extract_scalar(ctrl_text, "deltaT", 1.0)
        write_int = _extract_scalar(ctrl_text, "writeInterval", 50.0)

        # Parse viscosity from constant/transportProperties if present
        nu_val = 1.5e-5
        tp_path = case_dir / "constant" / "transportProperties"
        if tp_path.exists():
            tp_text = tp_path.read_text(encoding="utf-8", errors="ignore")
            m_nu = re.search(r"\bnu\s+(?:\[[^\]]+\]\s*)?([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*;", tp_text)
            if m_nu:
                nu_val = float(m_nu.group(1))

        # Parse turbulence model from constant/turbulenceProperties
        turb_enum = TurbulenceModelType.K_OMEGA_SST
        turb_path = case_dir / "constant" / "turbulenceProperties"
        if turb_path.exists():
            turb_text = turb_path.read_text(encoding="utf-8", errors="ignore")
            if "laminar" in turb_text:
                turb_enum = TurbulenceModelType.LAMINAR
            elif "kEpsilon" in turb_text:
                turb_enum = TurbulenceModelType.K_EPSILON

        # Discover fields in 0/
        zero_dir = case_dir / "0"
        available_fields = sorted(
            f.name for f in zero_dir.iterdir() if f.is_file() and not f.name.startswith(".")
        ) if zero_dir.exists() else []

        # Parse boundary conditions from 0/U
        boundaries: Dict[str, BoundaryCondition] = {}
        u_path = zero_dir / "U"
        if u_path.exists():
            u_text = u_path.read_text(encoding="utf-8", errors="ignore")
            bf_match = re.search(r"boundaryField\s*\{(.*)\}", u_text, re.DOTALL)
            if bf_match:
                bf_body = bf_match.group(1)
                patch_blocks = re.findall(r"([A-Za-z0-9_]+)\s*\{([^{}]*)\}", bf_body)
                for p_name, p_body in patch_blocks:
                    type_m = re.search(r"\btype\s+([A-Za-z0-9_]+)\s*;", p_body)
                    of_type = type_m.group(1) if type_m else "noSlip"
                    val_m = re.search(
                        r"\bvalue\s+uniform\s*\(\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
                        r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
                        r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\)",
                        p_body
                    )
                    vel = (
                        (float(val_m.group(1)), float(val_m.group(2)), float(val_m.group(3)))
                        if val_m else (0.0, 0.0, 0.0)
                    )
                    if of_type == "fixedValue":
                        btype = BoundaryType.VELOCITY_INLET
                    elif of_type == "movingWallVelocity":
                        btype = BoundaryType.MOVING_WALL
                    elif of_type == "inletOutlet":
                        btype = BoundaryType.PRESSURE_OUTLET
                    elif of_type == "pressureInletOutletVelocity":
                        btype = BoundaryType.ATMOSPHERE_OUTLET
                    elif of_type == "slip":
                        btype = BoundaryType.SLIP_WALL
                    elif of_type == "symmetry":
                        btype = BoundaryType.SYMMETRY
                    elif of_type == "empty":
                        btype = BoundaryType.EMPTY_2D
                    else:
                        btype = BoundaryType.NO_SLIP_WALL
                    boundaries[p_name] = BoundaryCondition(name=p_name, btype=btype, velocity=vel)

        model = CaseModel(
            case_name=case_dir.name,
            description=f"Imported OpenFOAM case from {case_dir}",
            geometry=GeometryConfig(),
            fluid=FluidProperties(kinematic_viscosity=nu_val),
            turbulence_model=turb_enum,
            solver_settings=SolverSettings(
                solver=solver_enum,
                start_time=start_time,
                end_time=end_time,
                delta_t=delta_t,
                write_interval=write_int,
            ),
        )
        if boundaries:
            model.boundaries = boundaries

        meta = OpenFOAMCaseMetadata(
            case_dir=case_dir,
            solver=solver_str,
            time_directories=OpenFOAMCaseReader.list_time_directories(case_dir),
            available_fields=available_fields,
            patch_names=list(model.boundaries.keys()),
        )
        return model, meta
