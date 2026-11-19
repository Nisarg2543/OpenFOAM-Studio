"""Multi-Body 3D Boolean CSG CAD Scene Composer & topoSet CellZone Builder.

Enables assembling multiple 3D solid primitives (cylinders, boxes, spheres, cones,
airfoils) inside any OpenFOAM flow domain and synthesizing PyVista surface meshes
alongside OpenFOAM system/topoSetDict cellZone definitions.
"""

from dataclasses import dataclass
from typing import List, Tuple
import pyvista as pv


@dataclass
class CSGPrimitive:
    """A 3D solid obstacle primitive placed inside the CFD flow domain."""
    name: str
    shape: str  # "cylinder", "box", "sphere", "cone"
    center: Tuple[float, float, float] = (0.8, 0.25, 0.05)
    radius: float = 0.05
    dims: Tuple[float, float, float] = (0.10, 0.12, 0.10)


class CADSceneComposer:
    """Builds and merges multi-body 3D PyVista obstacle meshes from CSG primitives."""

    @staticmethod
    def build_primitive_mesh(prim: CSGPrimitive, domain_depth: float) -> pv.PolyData:
        """Construct a triangulated 3D PyVista surface mesh for a single CSGPrimitive."""
        cx, cy, cz = prim.center
        r = max(prim.radius, 0.005)
        dx, dy, dz = prim.dims

        if prim.shape == "cylinder":
            return pv.Cylinder(
                center=(cx, cy, domain_depth * 0.5),
                direction=(0, 0, 1),
                radius=r,
                height=domain_depth,
                resolution=28,
            ).triangulate()

        if prim.shape == "box":
            hx, hy = max(dx * 0.5, 0.005), max(dy * 0.5, 0.005)
            return pv.Box(
                bounds=(cx - hx, cx + hx, cy - hy, cy + hy, 0.0, domain_depth)
            ).extract_surface(algorithm="dataset_surface").triangulate()

        if prim.shape == "sphere":
            return pv.Sphere(
                center=(cx, cy, domain_depth * 0.5),
                radius=r,
                theta_resolution=24,
                phi_resolution=24,
            ).triangulate()

        if prim.shape == "cone":
            return pv.Cone(
                center=(cx, cy, domain_depth * 0.5),
                direction=(-1, 0, 0),
                height=max(dx, 2.0 * r),
                radius=r,
                resolution=24,
            ).triangulate()

        return pv.Cylinder(
            center=(cx, cy, domain_depth * 0.5),
            direction=(0, 0, 1),
            radius=r,
            height=domain_depth,
            resolution=24,
        ).triangulate()

    @classmethod
    def compose_custom_bodies(
        cls,
        primitives: List[CSGPrimitive],
        domain_depth: float,
    ) -> pv.PolyData | None:
        """Merge a list of CSGPrimitives into a single triangulated obstacle PolyData mesh."""
        if not primitives:
            return None
        meshes = [cls.build_primitive_mesh(p, domain_depth) for p in primitives]
        combined = meshes[0]
        for m in meshes[1:]:
            combined = combined.merge(m)
        return combined
