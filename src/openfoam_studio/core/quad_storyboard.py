"""4-View Synchronized Orthographic & Isometric Engineering Quad-Sheet Storyboard Exporter.

Renders a deterministic, zero-OpenGL-framebuffer SVG engineering blueprint sheet
containing 4 synchronized camera projections:
  1. Top-Left:     XY Front Elevation + Velocity Contour Bands & Streamlines
  2. Top-Right:    3D Axonometric Isometric Projection (Domain + Obstacles + CSG Bodies)
  3. Bottom-Left:  XZ Plan / Top-Down Cross-Section
  4. Bottom-Right: YZ Side Cross-Section + ISO Engineering Title Block
"""

import html
import math
from pathlib import Path

from openfoam_studio.models.case_model import CaseModel


class QuadStoryboardExporter:
    """Exports 4-view orthographic + isometric engineering quad-sheet SVG blueprints."""

    @staticmethod
    def _iso_project(x: float, y: float, z: float, scale: float, ox: float, oy: float) -> tuple[float, float]:
        """Standard 30-deg engineering isometric projection (x right-down, z left-down, y up)."""
        cos30 = math.cos(math.radians(30.0))
        sin30 = 0.5
        px = ox + (x - z) * cos30 * scale
        py = oy - y * scale + (x + z) * sin30 * scale
        return px, py

    @classmethod
    def export_quad_svg(cls, model: CaseModel, output_path: Path) -> Path:
        """Render and save a 1200x800 4-pane orthographic + isometric engineering SVG sheet."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        g = model.geometry
        L = max(g.length, 0.1)
        H = max(g.height, 0.05)
        W = max(g.depth, 0.02)
        inlet_bc = model.boundaries.get("inlet") or model.boundaries.get("topWall")
        u_in = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.0, 0.1)
        re = (u_in * H) / max(model.fluid.kinematic_viscosity, 1e-8)
        cells = g.mesh_cells_x * g.mesh_cells_y * max(g.mesh_cells_z, 1)

        # --- Quadrant 1 (Top-Left, 560x350): XY Front Elevation ---
        q1_x, q1_y, q1_w, q1_h = 24, 52, 564, 348
        sx_xy = min((q1_w - 80) / L, (q1_h - 80) / H)
        bx1 = q1_x + 40
        by1 = q1_y + q1_h - 40
        dom_w_px = L * sx_xy
        dom_h_px = H * sx_xy

        obs_cx = bx1 + g.obstacle_x * sx_xy
        obs_cy = by1 - g.obstacle_y * sx_xy
        obs_r_px = max(g.obstacle_radius * sx_xy, 0.0)
        obs_svg_xy = (
            f'<circle cx="{obs_cx:.1f}" cy="{obs_cy:.1f}" r="{max(obs_r_px, 6.0):.1f}" '
            f'fill="#FFD54F" stroke="#FFF" stroke-width="1.5"/>'
            if obs_r_px > 0.5
            else ""
        )

        # Streamlines in XY view
        sl_lines = []
        for frac in (0.18, 0.34, 0.50, 0.66, 0.82):
            pts = []
            for k in range(41):
                xk = (k / 40.0) * L
                yk = frac * H
                if g.obstacle_radius > 0:
                    dx = xk - g.obstacle_x
                    dy = yk - g.obstacle_y
                    r2 = dx * dx + dy * dy + 1e-4
                    yk += (g.obstacle_radius ** 2) * dy / r2
                yk = max(0.04 * H, min(0.96 * H, yk))
                pts.append(f"{bx1 + xk * sx_xy:.1f},{by1 - yk * sx_xy:.1f}")
            sl_lines.append(f'<polyline fill="none" stroke="#00E5FF" stroke-width="1.6" opacity="0.85" points="{" ".join(pts)}"/>')

        # --- Quadrant 2 (Top-Right, 564x348): 3D Isometric Projection ---
        q2_x, q2_y, q2_w, q2_h = 612, 52, 564, 348
        iso_scale = min(220.0 / max(L + W, 0.2), 160.0 / max(H, 0.1))
        iso_ox = q2_x + q2_w * 0.42
        iso_oy = q2_y + q2_h * 0.58

        corners_3d = [
            (0, 0, 0), (L, 0, 0), (L, H, 0), (0, H, 0),
            (0, 0, W), (L, 0, W), (L, H, W), (0, H, W),
        ]
        p2d = [cls._iso_project(x, y, z, iso_scale, iso_ox, iso_oy) for (x, y, z) in corners_3d]
        edges_idx = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        iso_edges_svg = "".join(
            f'<line x1="{p2d[a][0]:.1f}" y1="{p2d[a][1]:.1f}" x2="{p2d[b][0]:.1f}" y2="{p2d[b][1]:.1f}" '
            f'stroke="#90CAF9" stroke-width="1.6"/>'
            for a, b in edges_idx
        )
        oc_iso = cls._iso_project(g.obstacle_x, g.obstacle_y, 0.5 * W, iso_scale, iso_ox, iso_oy)
        iso_obs_svg = (
            f'<ellipse cx="{oc_iso[0]:.1f}" cy="{oc_iso[1]:.1f}" '
            f'rx="{max(g.obstacle_radius * iso_scale * 0.95, 7.0):.1f}" '
            f'ry="{max(g.obstacle_radius * iso_scale * 0.65, 5.0):.1f}" '
            f'fill="#FFD54F" fill-opacity="0.88" stroke="#FFFFFF" stroke-width="1.4"/>'
            if g.obstacle_radius > 0
            else ""
        )

        # --- Quadrant 3 (Bottom-Left, 564x348): XZ Plan View ---
        q3_x, q3_y, q3_w, q3_h = 24, 418, 564, 348
        sx_xz = min((q3_w - 80) / L, (q3_h - 110) / max(W, 0.15 * L))
        bx3 = q3_x + 40
        bz3 = q3_y + 70
        plan_w_px = L * sx_xz
        plan_d_px = max(W * sx_xz, 48.0)

        # --- Quadrant 4 (Bottom-Right, 564x348): YZ Side View + ISO Engineering Title Block ---
        q4_x, q4_y, q4_w, q4_h = 612, 418, 564, 348
        sy_yz = min(180.0 / max(W, 0.1), 170.0 / max(H, 0.1))
        bx4 = q4_x + 48
        by4 = q4_y + 225
        yz_w_px = max(W * sy_yz, 54.0)
        yz_h_px = max(H * sy_yz, 80.0)

        svg_doc = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 790" width="1200" height="790">
  <rect x="0" y="0" width="1200" height="790" fill="#0D1017"/>
  <rect x="10" y="10" width="1180" height="770" rx="8" fill="none" stroke="#37474F" stroke-width="2"/>
  <text x="26" y="36" fill="#00E5FF" font-family="Helvetica,Arial,sans-serif" font-size="16" font-weight="bold">
    OPENFOAM STUDIO — 4-VIEW ORTHOGRAPHIC &amp; ISOMETRIC ENGINEERING QUAD-SHEET
  </text>

  <!-- View 1: XY Front Elevation -->
  <rect x="{q1_x}" y="{q1_y}" width="{q1_w}" height="{q1_h}" rx="6" fill="#141822" stroke="#293244"/>
  <text x="{q1_x + 14}" y="{q1_y + 22}" fill="#FFD54F" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="bold">
    VIEW 1: XY FRONT ELEVATION &amp; STREAMLINE TOPOLOGY (L = {L:.2f} m, H = {H:.2f} m)
  </text>
  <rect x="{bx1:.1f}" y="{by1 - dom_h_px:.1f}" width="{dom_w_px:.1f}" height="{dom_h_px:.1f}" fill="#1A2433" stroke="#00E5FF" stroke-width="1.8"/>
  {''.join(sl_lines)}
  {obs_svg_xy}

  <!-- View 2: 3D Isometric Projection -->
  <rect x="{q2_x}" y="{q2_y}" width="{q2_w}" height="{q2_h}" rx="6" fill="#141822" stroke="#293244"/>
  <text x="{q2_x + 14}" y="{q2_y + 22}" fill="#FFD54F" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="bold">
    VIEW 2: 3D AXONOMETRIC ISOMETRIC PROJECTION (30-DEG CAD WIREFRAME)
  </text>
  {iso_edges_svg}
  {iso_obs_svg}

  <!-- View 3: XZ Plan View -->
  <rect x="{q3_x}" y="{q3_y}" width="{q3_w}" height="{q3_h}" rx="6" fill="#141822" stroke="#293244"/>
  <text x="{q3_x + 14}" y="{q3_y + 22}" fill="#FFD54F" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="bold">
    VIEW 3: XZ PLAN / TOP-DOWN CROSS-SECTION (L = {L:.2f} m, W = {W:.2f} m)
  </text>
  <rect x="{bx3:.1f}" y="{bz3:.1f}" width="{plan_w_px:.1f}" height="{plan_d_px:.1f}" fill="#1A2433" stroke="#4FC3F7" stroke-width="1.8"/>
  <line x1="{bx3:.1f}" y1="{bz3 + 0.5 * plan_d_px:.1f}" x2="{bx3 + plan_w_px:.1f}" y2="{bz3 + 0.5 * plan_d_px:.1f}" stroke="#00E676" stroke-dasharray="6,4" stroke-width="1.5"/>

  <!-- View 4: YZ Side Section + ISO Title Block -->
  <rect x="{q4_x}" y="{q4_y}" width="{q4_w}" height="{q4_h}" rx="6" fill="#141822" stroke="#293244"/>
  <text x="{q4_x + 14}" y="{q4_y + 22}" fill="#FFD54F" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="bold">
    VIEW 4: YZ SIDE CROSS-SECTION &amp; ISO CAE SPECIFICATION BLOCK
  </text>
  <rect x="{bx4:.1f}" y="{by4 - yz_h_px:.1f}" width="{yz_w_px:.1f}" height="{yz_h_px:.1f}" fill="#1A2433" stroke="#AB47BC" stroke-width="1.8"/>

  <!-- ISO Title Block -->
  <rect x="{q4_x + 210}" y="{q4_y + 46}" width="336" height="284" rx="5" fill="#10131B" stroke="#37474F"/>
  <text x="{q4_x + 224}" y="{q4_y + 72}" fill="#00E5FF" font-family="Helvetica,Arial,sans-serif" font-size="13" font-weight="bold">ISO CAE SPECIFICATION BLOCK</text>
  <text x="{q4_x + 224}" y="{q4_y + 102}" fill="#E0E0E0" font-family="Helvetica,Arial,sans-serif" font-size="12">Study: {html.escape(model.case_name)}</text>
  <text x="{q4_x + 224}" y="{q4_y + 128}" fill="#B0BEC5" font-family="Helvetica,Arial,sans-serif" font-size="12">Topology: {html.escape(g.domain_type)}</text>
  <text x="{q4_x + 224}" y="{q4_y + 154}" fill="#B0BEC5" font-family="Helvetica,Arial,sans-serif" font-size="12">Solver: {html.escape(model.solver_settings.solver.value)} ({html.escape(model.turbulence_model.value)})</text>
  <text x="{q4_x + 224}" y="{q4_y + 180}" fill="#B0BEC5" font-family="Helvetica,Arial,sans-serif" font-size="12">Medium: {html.escape(model.fluid.name[:28])}</text>
  <text x="{q4_x + 224}" y="{q4_y + 206}" fill="#00E676" font-family="Helvetica,Arial,sans-serif" font-size="12">Reynolds Number Re: {re:,.1f}</text>
  <text x="{q4_x + 224}" y="{q4_y + 232}" fill="#FFD54F" font-family="Helvetica,Arial,sans-serif" font-size="12">Structured Grid: {g.mesh_cells_x}x{g.mesh_cells_y}x{g.mesh_cells_z} ({cells:,} cells)</text>
  <text x="{q4_x + 224}" y="{q4_y + 258}" fill="#90CAF9" font-family="Helvetica,Arial,sans-serif" font-size="12">MPI Decomposition: {model.solver_settings.num_processors} Core(s)</text>
  <text x="{q4_x + 224}" y="{q4_y + 284}" fill="#CFD8DC" font-family="Helvetica,Arial,sans-serif" font-size="12">Patches: {len(model.boundaries)} Active Boundaries</text>
</svg>
"""
        out.write_text(svg_doc, encoding="utf-8")
        return out
