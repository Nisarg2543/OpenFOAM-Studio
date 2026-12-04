"""Self-Contained Animated SVG Transient Flow Movie Exporter (`animation_exporter.py`).

Renders a zero-dependency, hardware-accelerated animated `.svg` flow movie using
native SVG `<animateMotion>` and `<animate>` elements (playable directly in Chrome,
Safari, Firefox, GitHub, or HTML presentations with zero external codecs or OpenGL).
"""

import html
import math
from pathlib import Path

from openfoam_studio.models.case_model import CaseModel


class TransientAnimationExporter:
    """Generates self-contained SMIL-animated SVG transient flow & vortex-shedding movies."""

    @classmethod
    def export_animated_svg(cls, model: CaseModel, output_path: Path, duration_s: float = 3.2) -> Path:
        """Render and save a looping 60 FPS SMIL-animated SVG flow movie."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        g = model.geometry
        L = max(g.length, 0.1)
        H = max(g.height, 0.05)
        inlet_bc = model.boundaries.get("inlet") or model.boundaries.get("topWall")
        u_in = max(abs(inlet_bc.velocity[0]) if inlet_bc else 1.5, 0.1)

        w_px, h_px = 920, 440
        pad_x, pad_y = 60, 64
        scale = min((w_px - 2 * pad_x) / L, (h_px - 2 * pad_y - 24) / H)
        dom_w = L * scale
        dom_h = H * scale
        x0 = (w_px - dom_w) * 0.5
        y0 = pad_y + dom_h  # bottom-left origin in SVG coordinates

        obs_cx = x0 + g.obstacle_x * scale
        obs_cy = y0 - g.obstacle_y * scale
        obs_r = max(g.obstacle_radius * scale, 0.0)

        paths_and_particles = []
        y_fracs = (0.14, 0.26, 0.38, 0.50, 0.62, 0.74, 0.86)
        for p_idx, yf in enumerate(y_fracs):
            pts = []
            for k in range(45):
                xk = (k / 44.0) * L
                yk = yf * H
                if g.obstacle_radius > 0:
                    dx = xk - g.obstacle_x
                    dy = yk - g.obstacle_y
                    r2 = dx * dx + dy * dy + 1e-4
                    yk += (g.obstacle_radius ** 2) * dy / r2
                    if xk > g.obstacle_x:
                        yk += 0.05 * H * math.sin(6.0 * math.pi * (xk - g.obstacle_x) / L + p_idx)
                yk = max(0.04 * H, min(0.96 * H, yk))
                cmd = "M" if k == 0 else "L"
                pts.append(f"{cmd} {x0 + xk * scale:.1f} {y0 - yk * scale:.1f}")

            path_id = f"stream_{p_idx}"
            d_str = " ".join(pts)
            paths_and_particles.append(
                f'<path id="{path_id}" d="{d_str}" fill="none" stroke="#1E88E5" stroke-width="1.5" stroke-opacity="0.45"/>'
            )
            # Stagger 3 glowing Lagrangian fluid tracer particles per streamline
            for m_idx in range(3):
                begin_s = round((m_idx / 3.0) * duration_s + 0.11 * p_idx, 2)
                color = "#00E5FF" if m_idx % 2 == 0 else "#00E676"
                paths_and_particles.append(
                    f'<circle r="4.2" fill="{color}">'
                    f'<animateMotion dur="{duration_s:.2f}s" begin="-{begin_s}s" repeatCount="indefinite">'
                    f'<mpath href="#{path_id}"/>'
                    f'</animateMotion>'
                    f'</circle>'
                )

        # Oscillating von Karman wake vortex rings behind obstacle
        vortex_rings = []
        if obs_r > 1.0:
            for v_idx in range(4):
                delay = round((v_idx / 4.0) * duration_s, 2)
                y_shift = obs_cy + (-14.0 if v_idx % 2 == 0 else 14.0)
                v_col = "#FF7043" if v_idx % 2 == 0 else "#AB47BC"
                vortex_rings.append(
                    f'<circle cx="{obs_cx + obs_r:.1f}" cy="{y_shift:.1f}" r="{max(obs_r * 0.55, 6.0):.1f}" '
                    f'fill="none" stroke="{v_col}" stroke-width="2.2" opacity="0.75">'
                    f'<animate attributeName="cx" from="{obs_cx + obs_r:.1f}" to="{x0 + dom_w - 10:.1f}" '
                    f'dur="{duration_s:.2f}s" begin="-{delay}s" repeatCount="indefinite"/>'
                    f'<animate attributeName="opacity" values="0.85;0.55;0.0" '
                    f'dur="{duration_s:.2f}s" begin="-{delay}s" repeatCount="indefinite"/>'
                    f'</circle>'
                )

        obs_svg = (
            f'<circle cx="{obs_cx:.1f}" cy="{obs_cy:.1f}" r="{max(obs_r, 8.0):.1f}" '
            f'fill="#FFD54F" stroke="#FFFFFF" stroke-width="2"/>'
            if obs_r > 0.5
            else ""
        )

        svg_doc = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w_px} {h_px}" width="{w_px}" height="{h_px}">
  <rect x="0" y="0" width="{w_px}" height="{h_px}" rx="10" fill="#0D1117"/>
  <text x="24" y="34" fill="#00E5FF" font-family="Helvetica,Arial,sans-serif" font-size="15" font-weight="bold">
    OPENFOAM STUDIO — TRANSIENT LAGRANGIAN &amp; VORTEX-SHEDDING FLOW ANIMATION
  </text>
  <text x="24" y="52" fill="#90A4AE" font-family="Helvetica,Arial,sans-serif" font-size="12">
    Case: {html.escape(model.case_name)} | Solver: {html.escape(model.solver_settings.solver.value)} | U_inf = {u_in:.2f} m/s
  </text>
  <rect x="{x0:.1f}" y="{y0 - dom_h:.1f}" width="{dom_w:.1f}" height="{dom_h:.1f}" fill="#141B26" stroke="#37474F" stroke-width="2"/>
  {''.join(vortex_rings)}
  {''.join(paths_and_particles)}
  {obs_svg}
</svg>
"""
        out.write_text(svg_doc, encoding="utf-8")
        return out
