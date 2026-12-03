"""Self-Contained Interactive HTML5 + Vector SVG Engineering Report Exporter.

Compiles a zero-dependency, dark-themed `.html` executive engineering dashboard
combining ParaView+ 3D volume/surface integrals, 1D CFD-vs-Theory velocity profile
vector SVG plots, 25-point Pareto trade-off scatter SVG plots, and Sobol/Tornado
Uncertainty Quantification bar charts.
"""

import html
from pathlib import Path

from openfoam_studio.models.case_model import CaseModel
from openfoam_studio.core.post_processor import PostProcessingReport
from openfoam_studio.core.pareto_optimizer import ParetoOptimizationReport
from openfoam_studio.core.uncertainty_quantification import UncertaintyQuantificationReport
from openfoam_studio.core.probes import ProbeLineResult


class HTMLReportExporter:
    """Renders self-contained HTML5 engineering dashboards with embedded vector SVG charts."""

    @staticmethod
    def _build_probe_svg(probe: ProbeLineResult) -> str:
        w, h, pad_l, pad_r, pad_t, pad_b = 520, 240, 52, 20, 24, 34
        pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
        xs = probe.distances
        ys_cfd = probe.values
        ys_ref = probe.theoretical_values
        x_max = max(float(xs[-1]) if len(xs) else 1.0, 1e-6)
        all_y = list(ys_cfd) + (list(ys_ref) if ys_ref is not None else [])
        y_min = min(min(all_y), 0.0) if all_y else 0.0
        y_max = max(max(all_y), y_min + 1e-4) if all_y else 1.0

        def map_pt(xv: float, yv: float) -> str:
            px = pad_l + (xv / x_max) * pw
            py = pad_t + ph - ((yv - y_min) / (y_max - y_min)) * ph
            return f"{px:.1f},{py:.1f}"

        pts_cfd = " ".join(map_pt(float(x), float(y)) for x, y in zip(xs, ys_cfd))
        ref_poly = ""
        if ys_ref is not None and len(ys_ref) == len(xs):
            pts_ref = " ".join(map_pt(float(x), float(y)) for x, y in zip(xs, ys_ref))
            ref_poly = f'<polyline fill="none" stroke="#FFB74D" stroke-width="2" stroke-dasharray="5,4" points="{pts_ref}"/>'

        return f"""<svg viewBox="0 0 {w} {h}" width="100%" height="240" role="img" aria-label="1D Velocity Probe Chart">
  <rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#14161D" stroke="#282C3A"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#455A64"/>
  <line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#455A64"/>
  {ref_poly}
  <polyline fill="none" stroke="#00E5FF" stroke-width="2.5" points="{pts_cfd}"/>
  <text x="{pad_l + 8}" y="{pad_t + 14}" fill="#00E5FF" font-size="11">CFD Profile ({html.escape(probe.name)})</text>
  <text x="{pad_l + 210}" y="{pad_t + 14}" fill="#FFB74D" font-size="11">Analytical Reference</text>
  <text x="{w // 2}" y="{h - 8}" fill="#90A4AE" font-size="11" text-anchor="middle">Arc Distance s [m] (0 to {x_max:.2f} m)</text>
</svg>"""

    @staticmethod
    def _build_pareto_svg(pareto: ParetoOptimizationReport) -> str:
        w, h, pad_l, pad_r, pad_t, pad_b = 520, 240, 56, 20, 24, 34
        pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
        xs = [p.obj2_minimize for p in pareto.grid_points]
        ys = [p.obj1_maximize for p in pareto.grid_points]
        x_min, x_max = min(xs), max(max(xs), min(xs) + 1e-6)
        y_min, y_max = min(ys), max(max(ys), min(ys) + 1e-6)

        def sx(v: float) -> float:
            return pad_l + ((v - x_min) / (x_max - x_min)) * pw

        def sy(v: float) -> float:
            return pad_t + ph - ((v - y_min) / (y_max - y_min)) * ph

        front_sorted = sorted(pareto.pareto_front, key=lambda p: p.obj2_minimize)
        front_pts = " ".join(f"{sx(p.obj2_minimize):.1f},{sy(p.obj1_maximize):.1f}" for p in front_sorted)

        dots = []
        for pt in pareto.grid_points:
            cx, cy = sx(pt.obj2_minimize), sy(pt.obj1_maximize)
            if pareto.knee_optimum and pt.point_id == pareto.knee_optimum.point_id:
                dots.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="#00E676" stroke="#FFFFFF" stroke-width="1.8"/>')
            elif pt.is_pareto_optimal:
                dots.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#FFD54F"/>')
            else:
                dots.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="#546E7A" opacity="0.75"/>')

        return f"""<svg viewBox="0 0 {w} {h}" width="100%" height="240" role="img" aria-label="2D Pareto Frontier Chart">
  <rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#14161D" stroke="#282C3A"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#455A64"/>
  <line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#455A64"/>
  <polyline fill="none" stroke="#FFD54F" stroke-width="2" points="{front_pts}"/>
  {''.join(dots)}
  <text x="{pad_l + 8}" y="{pad_t + 14}" fill="#FFD54F" font-size="11">Pareto Front ({len(pareto.pareto_front)} pts) &bull; Green = Utopia Knee</text>
  <text x="{w // 2}" y="{h - 8}" fill="#90A4AE" font-size="11" text-anchor="middle">Minimize: {html.escape(pareto.obj2_name)} [{html.escape(pareto.obj2_unit)}]</text>
</svg>"""

    @staticmethod
    def _build_sobol_svg(uq: UncertaintyQuantificationReport) -> str:
        w, h = 520, 200
        bars = []
        y0 = 36
        for idx, s in enumerate(uq.sensitivities):
            pct = max(0.0, min(100.0, s.sobol_first_order_s1 * 100.0))
            bw = max(4.0, (pct / 100.0) * 260.0)
            y = y0 + idx * 38
            bars.append(
                f'<text x="14" y="{y + 14}" fill="#CFD8DC" font-size="11">{html.escape(s.param_name[:30])}</text>'
                f'<rect x="210" y="{y}" width="{bw:.1f}" height="18" rx="4" fill="#00E5FF"/>'
                f'<text x="{218 + bw:.1f}" y="{y + 13}" fill="#00E676" font-size="11">{pct:.1f}%</text>'
            )
        return f"""<svg viewBox="0 0 {w} {h}" width="100%" height="200" role="img" aria-label="Sobol Sensitivity Tornado Chart">
  <rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#14161D" stroke="#282C3A"/>
  <text x="14" y="20" fill="#FFD54F" font-size="11" font-weight="bold">First-Order Sobol Variance Indices (S1 % Share of Pressure-Loss Uncertainty)</text>
  {''.join(bars)}
</svg>"""

    @classmethod
    def export_interactive_html(
        cls,
        output_path: Path,
        model: CaseModel,
        post_rep: PostProcessingReport,
        probe: ProbeLineResult,
        pareto_rep: ParetoOptimizationReport,
        uq_rep: UncertaintyQuantificationReport,
    ) -> Path:
        """Render and save a self-contained HTML5 + SVG engineering report."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        patch_rows = "".join(
            f"<tr><td><b>{html.escape(p.patch_name)}</b></td>"
            f"<td>{p.area_m2:.4f}</td>"
            f"<td>{p.mean_velocity_ms:.3f}</td>"
            f"<td>{p.volumetric_flow_m3s:.5f}</td>"
            f"<td>{p.mass_flow_kgs:.5f}</td>"
            f"<td>{p.mean_static_pressure_pa:.2f}</td>"
            f"<td>{p.mean_total_pressure_pa:.2f}</td>"
            f"<td>{p.mean_temperature_k:.2f}</td></tr>"
            for p in post_rep.patch_integrals
        )

        svg_probe = cls._build_probe_svg(probe)
        svg_pareto = cls._build_pareto_svg(pareto_rep)
        svg_sobol = cls._build_sobol_svg(uq_rep)
        dp_s = uq_rep.pressure_drop_stats

        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>OpenFOAM Studio Engineering Report — {html.escape(model.case_name)}</title>
<style>
  body {{ background:#0E1015; color:#E2E8F0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; margin:0; padding:24px; }}
  .wrap {{ max-width:1160px; margin:0 auto; }}
  .hdr {{ background:#161922; border:1px solid #282E3E; border-radius:10px; padding:18px 22px; margin-bottom:18px; }}
  h1 {{ margin:0 0 6px 0; font-size:22px; color:#00E5FF; }}
  h2 {{ font-size:16px; color:#FFD54F; margin:18px 0 10px 0; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:#161922; border:1px solid #282E3E; border-radius:8px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:11px; color:#90A4AE; text-transform:uppercase; }}
  .kpi .val {{ font-size:20px; font-weight:700; color:#00E676; margin-top:4px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:18px; }}
  .card {{ background:#161922; border:1px solid #282E3E; border-radius:10px; padding:14px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; background:#161922; border-radius:8px; overflow:hidden; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #262B38; text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ background:#1E2230; color:#90CAF9; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <h1>OpenFOAM Studio v2.1 — Executive CFD &amp; Multiphysics Report</h1>
    <div><b>Study:</b> {html.escape(model.case_name)} &nbsp;|&nbsp;
         <b>Topology:</b> {html.escape(model.geometry.domain_type)} &nbsp;|&nbsp;
         <b>Solver:</b> {html.escape(post_rep.solver)} ({html.escape(model.turbulence_model.value)}) &nbsp;|&nbsp;
         <b>Fluid:</b> {html.escape(model.fluid.name)}</div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Peak Velocity |U|_max</div><div class="val">{post_rep.max_velocity_ms:.3f} m/s</div></div>
    <div class="kpi"><div class="lbl">Total Pressure Loss</div><div class="val">{post_rep.total_pressure_drop_pa:.2f} Pa</div></div>
    <div class="kpi"><div class="lbl">Peak Q-Criterion</div><div class="val">{post_rep.max_q_criterion:.1f} s⁻²</div></div>
    <div class="kpi"><div class="lbl">UQ 95% CI (Delta p)</div><div class="val">[{dp_s.ci_95_low:.1f}, {dp_s.ci_95_high:.1f}] Pa</div></div>
  </div>

  <div class="grid2">
    <div class="card"><h2>1D Line Probe: CFD vs. Analytical Profile</h2>{svg_probe}</div>
    <div class="card"><h2>2D Multi-Objective Pareto Frontier (25-Pt DoE)</h2>{svg_pareto}</div>
  </div>

  <div class="card" style="margin-bottom:18px;">
    <h2>Uncertainty Quantification (64-Sample LHS) &amp; Sobol Sensitivity</h2>
    <p style="font-size:12.5px;color:#B0BEC5;margin-top:0;">{html.escape(uq_rep.dominant_driver)} &mdash; Mean &Delta;p = {dp_s.mean:.2f} &plusmn; {dp_s.std_dev:.2f} Pa (CoV = {dp_s.cov_pct:.2f}%)</p>
    {svg_sobol}
  </div>

  <div class="card">
    <h2>ParaView+ Boundary Patch Surface Integrals</h2>
    <table>
      <thead><tr><th>Patch</th><th>Area [m²]</th><th>|U| [m/s]</th><th>Flux Q [m³/s]</th><th>Mass Flow [kg/s]</th><th>Static p [Pa]</th><th>Total p₀ [Pa]</th><th>Temp T [K]</th></tr></thead>
      <tbody>{patch_rows}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
        out.write_text(doc, encoding="utf-8")
        return out
