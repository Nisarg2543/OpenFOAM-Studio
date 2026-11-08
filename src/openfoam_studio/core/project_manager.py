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
    TurbulenceModelType, SolverSettings, SolverType, GeometryConfig,
    RefinementBox, ThermophysicalProperties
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
                "step_x": model.geometry.step_x,
                "step_height": model.geometry.step_height,
                "airfoil_chord": model.geometry.airfoil_chord,
                "airfoil_aoa_deg": model.geometry.airfoil_aoa_deg,
                "ahmed_slant_deg": model.geometry.ahmed_slant_deg,
                "throat_ratio": model.geometry.throat_ratio,
                "branch_width": model.geometry.branch_width,
                "num_fins": model.geometry.num_fins,
                "wedge_angle_deg": model.geometry.wedge_angle_deg,
                "mesh_cells_x": model.geometry.mesh_cells_x,
                "mesh_cells_y": model.geometry.mesh_cells_y,
                "mesh_cells_z": model.geometry.mesh_cells_z,
                "grading_x": model.geometry.grading_x,
                "grading_y": model.geometry.grading_y,
                "grading_z": model.geometry.grading_z,
                "cad_file_path": model.geometry.cad_file_path,
                "refinement_box": {
                    "enabled": model.geometry.refinement_box.enabled,
                    "name": model.geometry.refinement_box.name,
                    "min_pt": list(model.geometry.refinement_box.min_pt),
                    "max_pt": list(model.geometry.refinement_box.max_pt),
                    "refinement_level": model.geometry.refinement_box.refinement_level,
                },
            },
            "fluid": {
                "name": model.fluid.name,
                "kinematic_viscosity": model.fluid.kinematic_viscosity,
                "density": model.fluid.density,
                "prandtl_number": model.fluid.prandtl_number,
                "thermal_expansion_beta": model.fluid.thermal_expansion_beta,
                "reference_temperature": model.fluid.reference_temperature,
            },
            "thermophysical": {
                "mol_weight": model.thermophysical.mol_weight,
                "cp": model.thermophysical.cp,
                "hf": model.thermophysical.hf,
                "sutherland_as": model.thermophysical.sutherland_as,
                "sutherland_ts": model.thermophysical.sutherland_ts,
                "prandtl": model.thermophysical.prandtl,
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
        ref_data = geom_data.get("refinement_box", {})
        min_pt = ref_data.get("min_pt", [0.4, 0.1, 0.0])
        max_pt = ref_data.get("max_pt", [1.5, 0.4, 0.1])
        refinement_box = RefinementBox(
            enabled=ref_data.get("enabled", True),
            name=ref_data.get("name", "wakeRefinementBox"),
            min_pt=(float(min_pt[0]), float(min_pt[1]), float(min_pt[2])),
            max_pt=(float(max_pt[0]), float(max_pt[1]), float(max_pt[2])),
            refinement_level=int(ref_data.get("refinement_level", 2)),
        )

        geometry = GeometryConfig(
            domain_type=geom_data.get("domain_type", "channel_with_obstacle"),
            length=geom_data.get("length", 2.0),
            height=geom_data.get("height", 0.5),
            depth=geom_data.get("depth", 0.1),
            obstacle_x=geom_data.get("obstacle_x", 0.5),
            obstacle_y=geom_data.get("obstacle_y", 0.25),
            obstacle_radius=geom_data.get("obstacle_radius", 0.05),
            step_x=geom_data.get("step_x", 0.5),
            step_height=geom_data.get("step_height", 0.1),
            airfoil_chord=geom_data.get("airfoil_chord", 0.35),
            airfoil_aoa_deg=geom_data.get("airfoil_aoa_deg", 6.0),
            ahmed_slant_deg=geom_data.get("ahmed_slant_deg", 25.0),
            throat_ratio=geom_data.get("throat_ratio", 0.45),
            branch_width=geom_data.get("branch_width", 0.25),
            num_fins=int(geom_data.get("num_fins", 4)),
            wedge_angle_deg=geom_data.get("wedge_angle_deg", 10.0),
            mesh_cells_x=geom_data.get("mesh_cells_x", 80),
            mesh_cells_y=geom_data.get("mesh_cells_y", 30),
            mesh_cells_z=geom_data.get("mesh_cells_z", 1),
            grading_x=geom_data.get("grading_x", 1.0),
            grading_y=geom_data.get("grading_y", 1.0),
            grading_z=geom_data.get("grading_z", 1.0),
            cad_file_path=geom_data.get("cad_file_path"),
            refinement_box=refinement_box,
        )

        fluid_data = raw.get("fluid", {})
        fluid = FluidProperties(
            name=fluid_data.get("name", "Air"),
            kinematic_viscosity=fluid_data.get("kinematic_viscosity", 1.5e-5),
            density=fluid_data.get("density", 1.225),
            prandtl_number=fluid_data.get("prandtl_number", 0.71),
            thermal_expansion_beta=fluid_data.get("thermal_expansion_beta", 3.3e-3),
            reference_temperature=fluid_data.get("reference_temperature", 300.0),
        )

        thermo_data = raw.get("thermophysical", {})
        thermophysical = ThermophysicalProperties(
            mol_weight=thermo_data.get("mol_weight", 28.96),
            cp=thermo_data.get("cp", 1004.5),
            hf=thermo_data.get("hf", 0.0),
            sutherland_as=thermo_data.get("sutherland_as", 1.458e-6),
            sutherland_ts=thermo_data.get("sutherland_ts", 110.4),
            prandtl=thermo_data.get("prandtl", 0.71),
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
            thermophysical=thermophysical,
            turbulence_model=TurbulenceModelType(raw.get("turbulence_model", "kOmegaSST")),
            solver_settings=solver_settings,
            boundaries=boundaries,
        )

        return model
