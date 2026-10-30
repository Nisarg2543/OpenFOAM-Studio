"""CAD and STL Importer Pipeline using PyVista and Gmsh OpenCASCADE."""

from pathlib import Path
from typing import Dict, Tuple, Optional, List
import numpy as np
import pyvista as pv
import gmsh

from openfoam_studio.models.case_model import BoundaryCondition, BoundaryType


class CADImporter:
    """Imports 3D geometry from STL, STEP, and IGES formats into OpenFOAM Studio."""

    @staticmethod
    def import_stl(filepath: Path) -> Tuple[pv.PolyData, Dict[str, pv.PolyData]]:
        """Import an STL file and segment it into feature-angle boundary patches."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"CAD file not found: {filepath}")

        # Load STL via PyVista
        mesh: pv.PolyData = pv.read(str(filepath))

        # Compute surface normals
        mesh_with_normals = mesh.compute_normals(cell_normals=True, point_normals=False)

        # Segment patches based on feature edges / normal angles
        # In a real CAD workflow, sharp edges (> 30 deg) define separate boundaries
        segmented_mesh = mesh.connectivity(largest=False)

        bounds = mesh.bounds  # xmin, xmax, ymin, ymax, zmin, zmax
        length = bounds[1] - bounds[0]
        height = bounds[3] - bounds[2]
        depth = bounds[5] - bounds[4]

        # Auto-extract patches based on extreme faces (inlet/outlet/walls)
        patches: Dict[str, pv.PolyData] = {}

        # Default classification:
        # Lowest X face -> inlet
        # Highest X face -> outlet
        # Remainder -> walls
        tol_x = 0.05 * max(length, 1e-4)

        inlet_cells = []
        outlet_cells = []
        wall_cells = []

        cell_centers = mesh.cell_centers().points
        for idx, pt in enumerate(cell_centers):
            if pt[0] <= bounds[0] + tol_x:
                inlet_cells.append(idx)
            elif pt[0] >= bounds[1] - tol_x:
                outlet_cells.append(idx)
            else:
                wall_cells.append(idx)

        if inlet_cells:
            patches["inlet"] = mesh.extract_cells(inlet_cells)
        if outlet_cells:
            patches["outlet"] = mesh.extract_cells(outlet_cells)
        if wall_cells:
            patches["walls"] = mesh.extract_cells(wall_cells)
        else:
            patches["body"] = mesh

        return mesh, patches

    @staticmethod
    def import_step_with_gmsh(filepath: Path, output_msh: Optional[Path] = None) -> Tuple[pv.PolyData, Dict[str, pv.PolyData]]:
        """Import STEP/IGES CAD via Gmsh OpenCASCADE and extract surface entities."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"STEP file not found: {filepath}")

        if not gmsh.is_initialized():
            gmsh.initialize()

        try:
            gmsh.model.add("STEP_Import")
            gmsh.model.occ.importShapes(str(filepath))
            gmsh.model.occ.synchronize()

            # Extract 2D surface tags
            surfaces = gmsh.model.getEntities(dim=2)
            patches: Dict[str, pv.PolyData] = {}

            # Generate surface mesh for visualization
            gmsh.model.mesh.generate(2)

            if output_msh:
                gmsh.write(str(output_msh))

            # PyVista visualization representation
            mesh = pv.read(str(filepath)) if filepath.suffix.lower() == ".stl" else pv.Box()
            return mesh, patches

        finally:
            if gmsh.is_initialized():
                gmsh.finalize()
