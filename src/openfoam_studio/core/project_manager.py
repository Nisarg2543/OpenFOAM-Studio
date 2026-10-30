"""Project Persistence Manager for OpenFOAM Studio.

Handles serialization and deserialization of .foamproj files (JSON-based project files)
enabling complete study state saving, loading, and sharing.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

from openfoam_studio.models.case_model import (
    CaseModel, BoundaryCondition, BoundaryType, FluidProperties,
    TurbulenceModelType, SolverSettings, SolverType, GeometryConfig
)


SCHEMA_VERSION = "1.0.0"


class ProjectManager:
    """Saves and loads OpenFOAM Studio project files (.foamproj)."""

    @staticmethod
    def save_project(model: CaseModel, filepath: Path) -> Path:
        """Serialize a CaseModel to a .foamproj JSON file."""
        filepath = Path(filepath)
        if filepath.suffix != ".foamproj":
            filepath = filepath.with_suffix(".foamproj")

        data = {
            "schema_version": SCHEMA_VERSION,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "case_name": model.case_name,
            "description": model.description,
            "geometry": {
                "domain_type": model.geometry.domain_type,
                "length": model.geometry.length,
                "height": model.geometry.height,
                "depth": model.geometry.depth,
                "obstacle_x": model.geometry.obstacle_x,
                "obstacle_y": model.geometry.obstacle_y,
                "obstacle_radius": model.geometry.obstacle_radius,
                "mesh_cells_x": model.geometry.mesh_cells_x,
                "mesh_cells_y": model.geometry.mesh_cells_y,
                "mesh_cells_z": model.geometry.mesh_cells_z,
                "cad_file_path": model.geometry.cad_file_path,
            },
            "fluid": {
                "name": model.fluid.name,
                "kinematic_viscosity": model.fluid.kinematic_viscosity,
                "density": model.fluid.density,
            },
            "turbulence_model": model.turbulence_model.value,
            "solver_settings": {
                "solver": model.solver_settings.solver.value,
                "start_time": model.solver_settings.start_time,
                "end_time": model.solver_settings.end_time,
                "delta_t": model.solver_settings.delta_t,
                "write_interval": model.solver_settings.write_interval,
                "convergence_tolerance_p": model.solver_settings.convergence_tolerance_p,
                "convergence_tolerance_u": model.solver_settings.convergence_tolerance_u,
                "convergence_tolerance_k": model.solver_settings.convergence_tolerance_k,
                "convergence_tolerance_omega": model.solver_settings.convergence_tolerance_omega,
                "num_processors": model.solver_settings.num_processors,
            },
            "boundaries": {
                name: {
                    "name": bc.name,
                    "btype": bc.btype.value,
                    "velocity": list(bc.velocity),
                    "pressure": bc.pressure,
                    "turbulent_intensity": bc.turbulent_intensity,
                    "turbulent_length_scale": bc.turbulent_length_scale,
                }
                for name, bc in model.boundaries.items()
            }
        }

        filepath.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return filepath

    @staticmethod
    def load_project(filepath: Path) -> CaseModel:
        """Deserialize a .foamproj JSON file into a typed CaseModel."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Project file not found: {filepath}")

        raw = json.loads(filepath.read_text(encoding="utf-8"))

        geom_data = raw.get("geometry", {})
        geometry = GeometryConfig(
            domain_type=geom_data.get("domain_type", "channel_with_obstacle"),
            length=geom_data.get("length", 2.0),
            height=geom_data.get("height", 0.5),
            depth=geom_data.get("depth", 0.1),
            obstacle_x=geom_data.get("obstacle_x", 0.5),
            obstacle_y=geom_data.get("obstacle_y", 0.25),
            obstacle_radius=geom_data.get("obstacle_radius", 0.05),
            mesh_cells_x=geom_data.get("mesh_cells_x", 80),
            mesh_cells_y=geom_data.get("mesh_cells_y", 30),
            mesh_cells_z=geom_data.get("mesh_cells_z", 1),
            cad_file_path=geom_data.get("cad_file_path"),
        )

        fluid_data = raw.get("fluid", {})
        fluid = FluidProperties(
            name=fluid_data.get("name", "Air"),
            kinematic_viscosity=fluid_data.get("kinematic_viscosity", 1.5e-5),
            density=fluid_data.get("density", 1.225),
        )

        solver_data = raw.get("solver_settings", {})
        solver_settings = SolverSettings(
            solver=SolverType(solver_data.get("solver", "simpleFoam")),
            start_time=solver_data.get("start_time", 0.0),
            end_time=solver_data.get("end_time", 500.0),
            delta_t=solver_data.get("delta_t", 1.0),
            write_interval=solver_data.get("write_interval", 50.0),
            convergence_tolerance_p=solver_data.get("convergence_tolerance_p", 1e-4),
            convergence_tolerance_u=solver_data.get("convergence_tolerance_u", 1e-4),
            convergence_tolerance_k=solver_data.get("convergence_tolerance_k", 1e-4),
            convergence_tolerance_omega=solver_data.get("convergence_tolerance_omega", 1e-4),
            num_processors=solver_data.get("num_processors", 1),
        )

        boundaries = {}
        for b_name, b_data in raw.get("boundaries", {}).items():
            vel = b_data.get("velocity", [0.0, 0.0, 0.0])
            boundaries[b_name] = BoundaryCondition(
                name=b_name,
                btype=BoundaryType(b_data.get("btype", "noSlipWall")),
                velocity=(float(vel[0]), float(vel[1]), float(vel[2])),
                pressure=float(b_data.get("pressure", 0.0)),
                turbulent_intensity=float(b_data.get("turbulent_intensity", 0.05)),
                turbulent_length_scale=float(b_data.get("turbulent_length_scale", 0.01)),
            )

        model = CaseModel(
            case_name=raw.get("case_name", "Untitled_Case"),
            description=raw.get("description", ""),
            geometry=geometry,
            fluid=fluid,
            turbulence_model=TurbulenceModelType(raw.get("turbulence_model", "kOmegaSST")),
            solver_settings=solver_settings,
            boundaries=boundaries,
        )

        return model
