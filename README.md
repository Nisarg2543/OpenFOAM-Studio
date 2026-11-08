# OpenFOAM Studio

> An open-source, COMSOL-style desktop GUI and Model Builder for the OpenFOAM CFD solver suite. Built with **PySide6 (Qt6)**, **PyVista / VTK**, **Gmsh**, and **PyQtGraph**.

---

## Key Capabilities

- **COMSOL-Style Model Builder & Docked Workspace**:
  - Full-height left column housing the hierarchical **Model Builder** tree and context-sensitive **Settings** inspector (with engineering unit conversion across `m/s`, `km/h`, `mph`, `knots`, `Pa`, `bar`, `psi`, `atm`, `mm`, `m`).
  - Interactive **3D Viewport** (top-right) and docked **Monitor & Diagnostics** panel (bottom-right) with zero floating popup clutter.
- **Multiphysics & Compressible Solvers**:
  - `simpleFoam` & `pimpleFoam` (steady and transient incompressible laminar/RAS turbulent CFD).
  - `buoyantSimpleFoam` (buoyancy-driven natural convection & conjugate heat transfer with `0/T` and `constant/g`).
  - `interFoam` (two-phase Volume of Fluid free-surface tracking with `0/alpha.water` and `system/setFieldsDict`).
  - `rhoSimpleFoam` (high-speed subsonic, transonic, and supersonic compressible aerodynamics with `constant/thermophysicalProperties`, `hePsiThermo`, Sutherland viscosity, and Mach / oblique shock calculators).
- **Advanced Meshing & Diagnostics**:
  - Interactive `blockMesh` Studio with 3D geometric cell grading (`simpleGrading`) and multi-block step topologies.
  - `snappyHexMesh` 3D Wake Refinement Box assistant (`searchableBox`) and $y^+$ boundary-layer first-cell height calculator.
  - Finite-volume Mesh Quality Inspector (aspect ratio heatmaps, cell volume distributions, and inverted cell detection).
- **Real-Time Monitoring & 1D Quantitative Line Probes**:
  - 60 FPS logarithmic residual convergence plot (`Ux`, `Uy`, `p`, `p_rgh`, `T`, `e`, `alpha.water`, `k`, `omega`) and aerodynamic force monitor ($C_D, C_L$).
  - 1D line probe comparison against analytical & empirical benchmarks (Hagen-Poiseuille parabolic profile, Ghia et al. lid-driven cavity, Driver & Seegmiller backward-facing step skin friction $C_f$).

---

## 7-Stage Progressive CFD Benchmark Suite

Every solver template, boundary condition, and post-processing tool is verified against 7 canonical CFD benchmark problems:

| Tier | # | Benchmark Case | Solver | Verification Target |
| :--- | :-: | :--- | :--- | :--- |
| **Tier 1: Basic** | 1 | **2D Lid-Driven Cavity** ($Re = 100$) | `simpleFoam` | `movingWallVelocity`, Ghia et al. (1982) centerline $u(0.5, y)$ |
| **Tier 1: Basic** | 2 | **2D Planar Poiseuille Channel** ($Re = 100$) | `simpleFoam` | Exact parabolic velocity profile & Hagen-Poiseuille $\Delta p$ |
| **Tier 2: Intermediate** | 3 | **Flow Past a Circular Cylinder** ($Re = 100 \rightarrow 3900$) | `simpleFoam` | `kOmegaSST`, `forceCoeffs` ($C_D, C_L$), Roshko Strouhal $St$, $y^+$ |
| **Tier 2: Intermediate** | 4 | **Turbulent Backward-Facing Step** ($Re_H = 36,000$) | `simpleFoam` | 3-block step mesh, Driver & Seegmiller reattachment $x_R / H = 6.1$ |
| **Tier 3: Complex** | 5 | **Natural Convection Heated Cavity** ($Ra = 10^5$) | `buoyantSimpleFoam` | Hot/cold isothermal & adiabatic walls, de Vahl Davis $Nu = 4.519$ |
| **Tier 3: Complex** | 6 | **Multiphase VOF Dam Break** | `interFoam` | `boxToCell` water column, `atmosphereOutlet`, phase conservation |
| **Tier 3: Complex** | 7 | **Supersonic Compression Wedge** ($M_1 = 2.0, \theta = 10^\circ$) | `rhoSimpleFoam` | `hePsiThermo`, `waveTransmissive`, oblique shock $\beta = 39.31^\circ, p_2/p_1 = 1.707$ |

---

## Quickstart

```bash
# Launch the desktop GUI
.venv/bin/python main.py

# Run the 7-stage progressive CFD benchmark & solver verification suite
.venv/bin/python verify_benchmarks.py

# Run core & headless GUI unit tests
.venv/bin/python -m unittest discover -s tests -v
```
