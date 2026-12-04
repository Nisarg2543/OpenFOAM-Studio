"""CAD (STEP / IGES / STL) OpenCASCADE Tessellation & OpenFOAM `triSurface` Pipeline.

Imports 3D geometry from `.stl`, `.step`, `.stp`, `.iges`, and `.igs` files into
OpenFOAM Studio, extracting true surface triangulations via Gmsh OpenCASCADE
(`gmsh.model.occ` + `gmsh.model.mesh`) into PyVista `PolyData` patches and staging
watertight `.stl` files into `constant/triSurface/` for `snappyHexMesh`.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pyvista as pv
import gmsh


class CADImporter:
    """Imports 3D CAD geometry from STL, STEP, and IGES formats and stages OpenFOAM triSurfaces."""

    @staticmethod
    def import_stl(filepath: Path) -> Tuple[pv.PolyData, Dict[str, pv.PolyData]]:
        """Import an STL file and segment it into boundary/feature patches."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"CAD file not found: {filepath}")

        mesh: pv.PolyData = pv.read(str(filepath)).triangulate()
        patches = CADImporter._segment_bounds_patches(mesh)
        return mesh, patches

    @staticmethod
    def _segment_bounds_patches(mesh: pv.PolyData) -> Dict[str, pv.PolyData]:
        """Segment a triangulated surface mesh into inlet, outlet, and wall/body patches."""
        if mesh.n_cells == 0:
            return {"body": mesh}

        bounds = mesh.bounds  # xmin, xmax, ymin, ymax, zmin, zmax
        length = bounds[1] - bounds[0]
        tol_x = 0.05 * max(length, 1e-4)

        centers = mesh.cell_centers().points
        inlet_idx = np.where(centers[:, 0] <= bounds[0] + tol_x)[0]
        outlet_idx = np.where(centers[:, 0] >= bounds[1] - tol_x)[0]
        wall_mask = np.ones(mesh.n_cells, dtype=bool)
        wall_mask[inlet_idx] = False
        wall_mask[outlet_idx] = False
        wall_idx = np.where(wall_mask)[0]

        patches: Dict[str, pv.PolyData] = {}
        if inlet_idx.size > 0:
            patches["inlet"] = mesh.extract_cells(inlet_idx).extract_surface(algorithm="dataset_surface")
        if outlet_idx.size > 0:
            patches["outlet"] = mesh.extract_cells(outlet_idx).extract_surface(algorithm="dataset_surface")
        if wall_idx.size > 0:
            patches["walls"] = mesh.extract_cells(wall_idx).extract_surface(algorithm="dataset_surface")
        if not patches:
            patches["body"] = mesh
        return patches

    @staticmethod
    def import_step_with_gmsh(
        filepath: Path,
        output_msh: Optional[Path] = None,
    ) -> Tuple[pv.PolyData, Dict[str, pv.PolyData]]:
        """Import STEP/IGES CAD via Gmsh OpenCASCADE and extract real 3D triangle PolyData."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"STEP/IGES file not found: {filepath}")

        own_init = not gmsh.is_initialized()
        if own_init:
            gmsh.initialize()

        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("OpenFOAM_Studio_STEP_Import")
            gmsh.model.occ.importShapes(str(filepath))
            gmsh.model.occ.synchronize()

            # Generate 2D surface triangulation across all OpenCASCADE CAD faces
            gmsh.model.mesh.generate(2)
            if output_msh:
                gmsh.write(str(output_msh))

            node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
            if len(node_tags) == 0:
                raise RuntimeError(f"Gmsh produced 0 surface nodes for {filepath.name}")

            pts = np.asarray(node_coords, dtype=float).reshape((-1, 3))
            tag_to_idx = {int(t): idx for idx, t in enumerate(node_tags)}

            all_faces_vtk = []
            patches: Dict[str, pv.PolyData] = {}

            for dim, surf_tag in gmsh.model.getEntities(dim=2):
                elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim, surf_tag)
                surf_tris = []
                for etype, ntags in zip(elem_types, elem_node_tags):
                    # Gmsh element type 2 = 3-node triangle
                    if etype == 2 and len(ntags) >= 3:
                        tris = np.asarray(ntags, dtype=int).reshape((-1, 3))
                        for t0, t1, t2 in tris:
                            i0, i1, i2 = tag_to_idx[int(t0)], tag_to_idx[int(t1)], tag_to_idx[int(t2)]
                            surf_tris.append([3, i0, i1, i2])
                            all_faces_vtk.append([3, i0, i1, i2])
                if surf_tris:
                    f_arr = np.asarray(surf_tris, dtype=np.int64).ravel()
                    patches[f"cadFace_{surf_tag}"] = pv.PolyData(pts, f_arr).clean()

            if not all_faces_vtk:
                raise RuntimeError(f"No 2D triangular surface elements extracted from {filepath.name}")

            full_faces = np.asarray(all_faces_vtk, dtype=np.int64).ravel()
            full_mesh = pv.PolyData(pts, full_faces).clean()
            return full_mesh, patches

        finally:
            if own_init and gmsh.is_initialized():
                gmsh.finalize()

    @classmethod
    def import_cad_file(cls, filepath: Path) -> Tuple[pv.PolyData, Dict[str, pv.PolyData]]:
        """Dispatch CAD import by file extension (`.stl`, `.step`, `.stp`, `.iges`, `.igs`)."""
        p = Path(filepath)
        ext = p.suffix.lower()
        if ext == ".stl":
            return cls.import_stl(p)
        if ext in (".step", ".stp", ".iges", ".igs"):
            return cls.import_step_with_gmsh(p)
        raise ValueError(f"Unsupported CAD format '{ext}'. Expected .stl, .step, .stp, .iges, or .igs.")

    @staticmethod
    def stage_trisurface_stl(mesh: pv.PolyData, case_dir: Path, part_name: str = "imported_cad") -> Path:
        """Write a triangulated CAD surface into `<case_dir>/constant/triSurface/<part_name>.stl`."""
        tri_dir = Path(case_dir) / "constant" / "triSurface"
        tri_dir.mkdir(parents=True, exist_ok=True)
        clean_name = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in part_name).strip("_") or "imported_cad"
        stl_path = tri_dir / f"{clean_name}.stl"
        mesh.triangulate().save(str(stl_path))
        return stl_path

    @staticmethod
    def export_sample_step_cylinder(filepath: Path, radius: float = 0.06, length: float = 0.12) -> Path:
        """Synthesize a clean OpenCASCADE 3D cylinder `.step` file (for CAD testing & demos)."""
        out = Path(filepath)
        out.parent.mkdir(parents=True, exist_ok=True)
        own_init = not gmsh.is_initialized()
        if own_init:
            gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("Sample_STEP_Cylinder")
            gmsh.model.occ.addCylinder(0.4, 0.25, 0.0, 0.0, 0.0, length, radius)
            gmsh.model.occ.synchronize()
            gmsh.write(str(out))
            return out
        finally:
            if own_init and gmsh.is_initialized():
                gmsh.finalize()
