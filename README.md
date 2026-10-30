# OpenFOAM Studio

> An open-source, COMSOL-style GUI and Model Builder for the OpenFOAM CFD solver suite. Built with **PySide6 (Qt6)**, **PyVista / VTK**, **Gmsh**, and **PyQtGraph**.

---

## 🌟 Vision & Key Features

Setting up OpenFOAM cases manually requires writing dozens of complex, syntax-sensitive dictionary files (`0/U`, `0/p`, `constant/transportProperties`, `system/controlDict`, `system/fvSchemes`, etc.). A single syntax error crashes the solver.

**OpenFOAM Studio** brings the modern, cohesive user experience of commercial simulation suites (like COMSOL Multiphysics and Elmer Studio) to the OpenFOAM ecosystem:

- **COMSOL-Style Model Builder Tree**: Hierarchical navigation (`Geometry` → `Mesh` → `Fluid Properties` → `Turbulence` → `Boundaries` → `Study` → `Results`).
- **Interactive 3D Viewport**: Built on PyVista & VTK. Click on 3D boundary patches to inspect or change their boundary conditions.
- **Dynamic Context-Sensitive Settings**: Configure velocity vectors, pressure, turbulence intensity, and kinematic viscosity with immediate validation.
- **Automated OpenFOAM Case Generation**: Generates 100% valid, guaranteed-compilable OpenFOAM case directories (`0/`, `constant/`, `system/`) using a modular Jinja2 templating engine.
- **Real-Time Convergence Dashboard**: As `simpleFoam` or `pimpleFoam` runs, residuals ($U_x, U_y, U_z, p, k, \omega$) stream live onto a 60 FPS logarithmic PyQtGraph monitor.
- **Embedded Post-Processing**: Immediate visual inspection of velocity slices, pressure contours, and streamlines directly in the main window.
- **Dual Execution Engine**:
  - Automatically runs native `simpleFoam` / `blockMesh` / `gmshToFoam` if installed on your system or container.
  - Includes an interactive CFD simulation runner so the UI, plotting, and workflow can be developed, tested, and demonstrated anywhere.

---

## 🚀 Quickstart

Ensure you have [uv](https://docs.astral.sh/uv/) installed (or Python 3.10+):

```bash
# Run the application
uv run python main.py
```

### Run Automated Tests

```bash
# Run core & GUI test suites
uv run python -m unittest discover tests/
```

---

## 🏗️ Architecture

```
OpenFOAM/
├── main.py                     # Application launcher
├── pyproject.toml              # Dependencies & build configuration
├── src/
│   └── openfoam_studio/
│       ├── models/
│       │   └── case_model.py   # Unified in-memory Case, Boundary, and Fluid models
│       ├── core/
│       │   ├── generator.py    # Jinja2 OpenFOAM 0/, constant/, system/ dictionary generator
│       │   ├── mesh_builder.py # Gmsh 3D meshing & PyVista geometry builder
│       │   ├── log_parser.py   # Real-time regex stream parser for OpenFOAM residuals
│       │   └── runner.py       # Asynchronous QProcess runner + interactive simulator
│       └── views/
│           ├── main_window.py  # Primary window with docking layout & toolbars
│           ├── model_tree.py   # COMSOL-style hierarchical Model Tree widget
│           ├── viewport_3d.py  # PyVistaQt 3D CAD/mesh viewport with patch picking
│           ├── property_panel.py # Dynamic property settings inspector
│           └── residual_plot.py# High-performance PyQtGraph logarithmic residual chart
└── tests/
    ├── test_core.py            # Unit tests for case generator, models, and parser
    └── test_gui.py             # Headless smoke tests for GUI widgets
```
