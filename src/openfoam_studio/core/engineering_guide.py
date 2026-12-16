"""In-App Keyboard Shortcuts & CFD Engineering Reference Guide for OpenFOAM Studio.

Provides structured HTML reference documentation rendered directly inside the docked
`Diagnostics & Verification` panel (zero floating dialogs), covering keyboard accelerators,
solver selection matrices, dimensionless numbers, and y+ boundary-layer rules.
"""

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class ShortcutEntry:
    """Single keyboard shortcut binding in OpenFOAM Studio."""
    keys: str
    action: str
    category: str


class EngineeringReferenceGuide:
    """Structured CAE keyboard shortcuts and OpenFOAM solver reference manual."""

    SHORTCUTS: List[ShortcutEntry] = [
        ShortcutEntry("Ctrl+K", "Focus Docked Fuzzy Command & Asset Palette (100+ Actions)", "Navigation"),
        ShortcutEntry("Ctrl+N", "Create New OpenFOAM Study", "Project & File"),
        ShortcutEntry("Ctrl+O", "Open Saved Project (.foamproj)", "Project & File"),
        ShortcutEntry("Ctrl+S", "Save Active Project (.foamproj)", "Project & File"),
        ShortcutEntry("Ctrl+G", "Export OpenFOAM Dictionaries & HPC Scripts", "Meshing & Export"),
        ShortcutEntry("Ctrl+M", "Build 3D Gmsh Volume Mesh (Async)", "Meshing & Export"),
        ShortcutEntry("Ctrl+Z / Ctrl+Shift+Z", "Undo / Redo Property Modification", "Editing"),
        ShortcutEntry("F5", "Run Active OpenFOAM Solver", "Solver & Execution"),
        ShortcutEntry("Shift+F5", "Stop Active Solver Process", "Solver & Execution"),
        ShortcutEntry("Ctrl+Shift+V", "Run 10-Rule Pre-Solve Physics & BC Preflight Audit", "Verification"),
        ShortcutEntry("Ctrl+Shift+P", "Run 25-Point 2D Pareto Multi-Objective Optimizer", "Optimization & DoE"),
        ShortcutEntry("Ctrl+Shift+G", "Run Roache (1994) 3-Grid Convergence (GCI) Study", "Verification"),
        ShortcutEntry("Ctrl+Shift+B", "Verify All 30 Canonical CFD Benchmarks (Async)", "Verification"),
        ShortcutEntry("F1", "Open Keyboard Shortcuts & CFD Engineering Guide", "Reference"),
    ]

    SOLVER_MATRIX: List[Tuple[str, str, str, str]] = [
        ("simpleFoam", "Steady Incompressible", "0/U, 0/p [m²/s²], 0/k, 0/omega|epsilon, 0/nut", "External aero, ducts, MRF, porous, non-Newtonian"),
        ("pimpleFoam", "Transient Incompressible", "0/U, 0/p, PIMPLE fvSolution, Euler/backward ddt", "Vortex shedding, Curle acoustics, dynamic mesh, FSI, overset"),
        ("buoyantSimpleFoam", "Thermal / CHT / Radiation", "0/U, 0/p_rgh [Pa], 0/T [K], constant/g", "Heated cavities, heat sinks, heat exchangers, P1 furnace, CHT"),
        ("interFoam", "Multiphase Free-Surface VOF", "0/alpha.water, 0/p_rgh [Pa], system/setFieldsDict", "Dam break, marine sloshing, wave impact"),
        ("rhoSimpleFoam", "High-Speed Compressible", "0/p [Pa], 0/T [K], thermophysicalProperties", "Supersonic wedges, transonic wings, De Laval rocket nozzles"),
    ]

    @classmethod
    def render_html_guide(cls, version: str = "3.0.0") -> str:
        """Render the complete in-app Keyboard Shortcuts & CFD Reference Guide as docked HTML."""
        shortcut_rows = "".join(
            f"• <code><b>{s.keys}</b></code> &nbsp;({s.category}) &mdash; {s.action}<br>"
            for s in cls.SHORTCUTS
        )
        solver_rows = "".join(
            f"• <b><code>{sol}</code></b> ({regime}): Requires <code>{fields}</code> &rarr; <i>{apps}</i><br>"
            for sol, regime, fields, apps in cls.SOLVER_MATRIX
        )
        return (
            f"<b>OpenFOAM Studio v{version} — Keyboard Shortcuts & CFD Engineering Reference Guide</b><br><br>"
            f"<b>1. Pro CAE Keyboard Accelerators ({len(cls.SHORTCUTS)} Bindings):</b><br>"
            f"{shortcut_rows}<br>"
            f"<b>2. OpenFOAM Solver & Dictionary Selection Matrix:</b><br>"
            f"{solver_rows}<br>"
            f"<b>3. Dimensionless Numbers & Boundary-Layer Best Practices:</b><br>"
            f"• <b>Reynolds Number:</b> Re = U&middot;L / &nu; &nbsp;|&nbsp; "
            f"<b>Mach Number:</b> M = U / &radic;(&gamma;RT) &nbsp;|&nbsp; "
            f"<b>Rayleigh Number:</b> Ra = g&beta;&Delta;T L³ / (&nu;&alpha;)<br>"
            f"• <b>Hartmann Number (MHD):</b> Ha = B₀ L &radic;(&sigma; / &mu;) &nbsp;|&nbsp; "
            f"<b>Cauchy Number (FSI):</b> Ca = &rho; U² / E &nbsp;|&nbsp; "
            f"<b>Péclet Number:</b> Pe = Re&middot;Sc<br>"
            f"• <b>Near-Wall Prism Resolution:</b> Target <b>y+ &approx; 1</b> (5–10 layers, expansion 1.2) for resolved "
            f"<code>kOmegaSST</code> viscous sublayer, or <b>30 &le; y+ &le; 150</b> when using standard wall functions."
        )
