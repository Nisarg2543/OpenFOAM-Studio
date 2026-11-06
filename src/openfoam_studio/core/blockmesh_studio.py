"""Interactive blockMesh Generator and Geometric Cell Grading Engine.

Generates structured 3D hexahedral grids with single and multi-directional cell grading
(wall clustering), enabling real-time visual inspection of mesh spacing before OpenFOAM execution.
"""

from dataclasses import dataclass
from typing import Tuple, List, Optional
import numpy as np
import pyvista as pv


@dataclass
class BlockMeshGrading:
    """Cell grading ratios (ratio of end cell width to start cell width) for blockMesh."""
    grading_x: float = 1.0  # simpleGrading x-ratio
    grading_y: float = 1.0  # simpleGrading y-ratio (e.g., 5.0 clusters cells at y=0, 0.2 at y=H)
    grading_z: float = 1.0  # simpleGrading z-ratio


class BlockMeshStudio:
    """Computes coordinate distributions and generates PyVista preview grids for blockMesh."""

    @staticmethod
    def compute_1d_graded_coords(length: float, num_cells: int, grading_ratio: float) -> np.ndarray:
        """Calculate 1D cell boundary coordinates with geometric expansion grading.
        
        grading_ratio R = delta_end / delta_start
        """
        N = max(1, num_cells)
        L = float(length)
        R = float(grading_ratio)

        if abs(R - 1.0) < 1e-4:
            # Uniform spacing
            return np.linspace(0.0, L, N + 1)

        # Geometric expansion ratio between consecutive cells: r = R^(1 / (N - 1))
        # Sum of delta_i = delta_0 * (1 - r^N) / (1 - r) = L
        if N == 1:
            return np.array([0.0, L])

        r = R ** (1.0 / (N - 1))
        if abs(r - 1.0) < 1e-5:
            return np.linspace(0.0, L, N + 1)

        delta_0 = L * (1.0 - r) / (1.0 - r ** N)
        coords = [0.0]
        cur = 0.0
        delta = delta_0
        for _ in range(N):
            cur += delta
            coords.append(cur)
            delta *= r

        coords = np.array(coords)
        # Ensure exact end match
        coords[-1] = L
        return coords

    @classmethod
    def generate_preview_grid(
        cls,
        length: float,
        height: float,
        depth: float,
        cells_x: int,
        cells_y: int,
        cells_z: int,
        grading: BlockMeshGrading
    ) -> pv.StructuredGrid:
        """Construct a 3D PyVista StructuredGrid representing the graded blockMesh."""
        xs = cls.compute_1d_graded_coords(length, cells_x, grading.grading_x)
        ys = cls.compute_1d_graded_coords(height, cells_y, grading.grading_y)
        zs = cls.compute_1d_graded_coords(depth, cells_z, grading.grading_z)

        # Build 3D meshgrid
        xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
        grid = pv.StructuredGrid(xx, yy, zz)
        return grid
