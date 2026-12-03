"""Lossless Project Persistence Manager (Schema v2.0) for OpenFOAM Studio.

Serializes and deserializes 100% of a CaseModel — including parametric geometry,
viscous boundary layers, 3D CSG custom bodies, boundary temperatures, force
coefficients, and all 16 multiphysics sub-models — to/from `.foamproj` JSON files
with full backward compatibility for v1.0 project files.
"""

import dataclasses
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict, Type, get_args, get_origin, get_type_hints

from openfoam_studio.models.case_model import (
    AcousticsSettings,
    ActuatorDiskSettings,
    BoundaryCondition,
    BoundaryLayerSettings,
    BoundaryType,
    CaseModel,
    CavitationSettings,
    CHTMultiRegionSettings,
    CombustionSettings,
    DynamicMeshSettings,
    FluidProperties,
    ForceCoeffsSettings,
    FSISettings,
    GeometryConfig,
    LagrangianCloudSettings,
    MHDSettings,
    MRFRotationSettings,
    MultiphaseSettings,
    NonNewtonianSettings,
    OversetMeshSettings,
    PorousMediaSettings,
    RadiationSettings,
    RefinementBox,
    SolverSettings,
    SolverType,
    SpeciesTransportSettings,
    ThermophysicalProperties,
    TurbulenceModelType,
)


SCHEMA_VERSION = "2.0.0"


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses, Enums, and tuples into JSON-serializable primitives."""
    if isinstance(obj, Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _coerce_value(val: Any, target_type: Any) -> Any:
    """Coerce raw JSON values back into exact Python/dataclass/Enum/Tuple types."""
    if val is None:
        return None

    origin = get_origin(target_type)
    args = get_args(target_type)

    # Handle Optional[T] / Union[T, None]
    if origin is not None and type(None) in args:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _coerce_value(val, non_none[0])

    if isinstance(target_type, type) and issubclass(target_type, Enum):
        return target_type(val)

    if isinstance(target_type, type) and dataclasses.is_dataclass(target_type):
        if isinstance(val, dict):
            return _reconstruct_dataclass(target_type, val)
        return val

    if origin is tuple:
        if isinstance(val, (list, tuple)):
            if len(args) == len(val):
                return tuple(_coerce_value(v, t) for v, t in zip(val, args))
            return tuple(val)
        return val

    if origin is list:
        elem_type = args[0] if args else Any
        if isinstance(val, (list, tuple)):
            return [_coerce_value(v, elem_type) for v in val]
        return val

    if target_type in (float, int, str, bool):
        return target_type(val)

    return val


def _reconstruct_dataclass(cls: Type[Any], raw: Dict[str, Any]) -> Any:
    """Instantiate a dataclass `cls` from a dictionary, preserving defaults for omitted v1 keys."""
    hints = get_type_hints(cls)
    kwargs: Dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in raw:
            continue
        f_type = hints.get(f.name, f.type)
        kwargs[f.name] = _coerce_value(raw[f.name], f_type)
    return cls(**kwargs)


class ProjectManager:
    """Saves and loads lossless OpenFOAM Studio project files (`.foamproj`)."""

    @staticmethod
    def save_project(model: CaseModel, filepath: Path) -> Path:
        """Serialize the complete `CaseModel` to a `.foamproj` JSON file."""
        filepath = Path(filepath)
        if filepath.suffix != ".foamproj":
            filepath = filepath.with_suffix(".foamproj")

        payload = _to_jsonable(model)
        data = {
            "schema_version": SCHEMA_VERSION,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return filepath

    @staticmethod
    def load_project(filepath: Path) -> CaseModel:
        """Deserialize a `.foamproj` JSON file (v1.0 or v2.0) into a lossless `CaseModel`."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Project file not found: {filepath}")

        raw = json.loads(filepath.read_text(encoding="utf-8"))

        geom = _reconstruct_dataclass(GeometryConfig, raw.get("geometry", {}))
        # Restore tuples inside custom_bodies dicts (JSON stores tuples as lists)
        normalized_bodies = []
        for body in geom.custom_bodies:
            b_copy = dict(body)
            if "center" in b_copy and isinstance(b_copy["center"], list):
                b_copy["center"] = tuple(float(x) for x in b_copy["center"])
            if "dims" in b_copy and isinstance(b_copy["dims"], list):
                b_copy["dims"] = tuple(float(x) for x in b_copy["dims"])
            normalized_bodies.append(b_copy)
        geom.custom_bodies = normalized_bodies

        boundaries: Dict[str, BoundaryCondition] = {}
        for b_name, b_raw in raw.get("boundaries", {}).items():
            b_dict = dict(b_raw)
            b_dict.setdefault("name", b_name)
            boundaries[b_name] = _reconstruct_dataclass(BoundaryCondition, b_dict)

        submodel_map = {
            "fluid": FluidProperties,
            "thermophysical": ThermophysicalProperties,
            "multiphase": MultiphaseSettings,
            "porous_media": PorousMediaSettings,
            "mrf_rotation": MRFRotationSettings,
            "lagrangian_cloud": LagrangianCloudSettings,
            "cavitation": CavitationSettings,
            "acoustics": AcousticsSettings,
            "dynamic_mesh": DynamicMeshSettings,
            "combustion": CombustionSettings,
            "mhd": MHDSettings,
            "radiation": RadiationSettings,
            "non_newtonian": NonNewtonianSettings,
            "actuator_disk": ActuatorDiskSettings,
            "cht_multiregion": CHTMultiRegionSettings,
            "fsi": FSISettings,
            "species_transport": SpeciesTransportSettings,
            "overset_mesh": OversetMeshSettings,
            "solver_settings": SolverSettings,
            "force_coeffs": ForceCoeffsSettings,
        }
        sub_kwargs = {
            field_name: _reconstruct_dataclass(dc_cls, raw.get(field_name, {}))
            for field_name, dc_cls in submodel_map.items()
        }

        turb_val = raw.get("turbulence_model", TurbulenceModelType.K_OMEGA_SST.value)
        return CaseModel(
            case_name=raw.get("case_name", "Untitled_Case"),
            description=raw.get("description", ""),
            geometry=geom,
            turbulence_model=TurbulenceModelType(turb_val),
            boundaries=boundaries,
            **sub_kwargs,
        )
