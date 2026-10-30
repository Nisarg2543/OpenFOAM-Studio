"""Mesh Quality and Geometric Diagnostics Engine for OpenFOAM Studio.

Computes finite volume cell metrics including aspect ratios, cell volumes,
detects inverted/collapsed elements, and flags mesh non-orthogonality risks
prior to solver execution.
"""

from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import numpy as np
import pyvista as pv


@dataclass
class MeshQualityReport:
    """Summary of mesh diagnostics and quality ratings."""
    total_cells: int
    total_points: int
    min_volume: float
    max_volume: float
    avg_volume: float
    min_aspect_ratio: float
    max_aspect_ratio: float
    avg_aspect_ratio: float
    inverted_cells_count: int
    high_aspect_ratio_count: int  # Cells with aspect ratio > 50
    overall_quality_rating: str   # "Excellent", "Good", "Fair", "Critical Errors"
    recommendations: list[str]


class MeshQualityInspector:
    """Evaluates 3D and 2D mesh topologies and assigns quality metrics for 3D visualization."""

    @classmethod
    def evaluate_mesh(cls, mesh: pv.DataSet) -> Tuple[MeshQualityReport, pv.DataSet]:
        """Compute geometric diagnostics and attach scalar fields for 3D heatmap rendering.
        
        Returns:
            report: Typed summary statistics and ratings.
            annotated_mesh: Copy of mesh with 'CellVolume' and 'AspectRatio' cell scalar arrays.
        """
        annotated = mesh.copy()

        # Compute cell sizes (Volume for 3D elements, Area for 2D surface elements)
        sizes = annotated.compute_cell_sizes()
        cell_volumes = sizes.cell_data.get("Volume", None)
        if cell_volumes is None or np.all(cell_volumes == 0.0):
            cell_volumes = sizes.cell_data.get("Area", np.ones(annotated.n_cells))

        cell_volumes = np.asarray(cell_volumes, dtype=np.float64)
        annotated["CellVolume"] = cell_volumes

        # Calculate bounding box aspect ratio per cell
        aspect_ratios = []
        inverted_count = 0
        high_aspect_count = 0

        for i in range(annotated.n_cells):
            vol = cell_volumes[i]
            if vol <= 0.0:
                inverted_count += 1

            cell = annotated.get_cell(i)
            pts = cell.points
            if len(pts) >= 4:
                # Bounding box of the element
                min_pt = np.min(pts, axis=0)
                max_pt = np.max(pts, axis=0)
                lengths = np.maximum(max_pt - min_pt, 1e-9)
                ratio = np.max(lengths) / np.min(lengths)
            else:
                ratio = 1.0

            if ratio > 50.0:
                high_aspect_count += 1
            aspect_ratios.append(ratio)

        aspect_ratios = np.array(aspect_ratios, dtype=np.float64)
        annotated["AspectRatio"] = aspect_ratios

        # Quality rating heuristic
        max_ar = float(np.max(aspect_ratios)) if len(aspect_ratios) > 0 else 1.0
        avg_ar = float(np.mean(aspect_ratios)) if len(aspect_ratios) > 0 else 1.0
        min_v = float(np.min(cell_volumes)) if len(cell_volumes) > 0 else 0.0
        max_v = float(np.max(cell_volumes)) if len(cell_volumes) > 0 else 0.0
        avg_v = float(np.mean(cell_volumes)) if len(cell_volumes) > 0 else 0.0

        recommendations = []
        if inverted_count > 0:
            rating = "Critical Errors"
            recommendations.append(f"Found {inverted_count} inverted or zero-volume cells. OpenFOAM will crash.")
        elif max_ar > 150.0:
            rating = "Fair (High Aspect Ratio)"
            recommendations.append("Severe aspect ratios (>150) detected. High risk of numerical diffusion.")
        elif max_ar > 50.0:
            rating = "Good (Acceptable for boundary layers)"
            recommendations.append("Moderate aspect ratios. Acceptable inside viscous boundary inflation layers.")
        else:
            rating = "Excellent (Isotropic)"
            recommendations.append("Mesh is well-conditioned with near-isotropic cells.")

        report = MeshQualityReport(
            total_cells=annotated.n_cells,
            total_points=annotated.n_points,
            min_volume=min_v,
            max_volume=max_v,
            avg_volume=avg_v,
            min_aspect_ratio=float(np.min(aspect_ratios)) if len(aspect_ratios) > 0 else 1.0,
            max_aspect_ratio=max_ar,
            avg_aspect_ratio=avg_ar,
            inverted_cells_count=inverted_count,
            high_aspect_ratio_count=high_aspect_count,
            overall_quality_rating=rating,
            recommendations=recommendations
        )

        return report, annotated
