# OpenFOAM Studio — Architecture & Benchmark Verification Roadmap

> **Mission**: Build a production-grade, open-source, COMSOL-style graphical user interface and model builder for the OpenFOAM CFD suite, validated end-to-end against canonical fluid dynamics benchmarks from fundamental laminar flows to complex multiphysics regimes.

---

## Part I: Core Platform Architecture (Phases 1–5 Completed)

### Phase 1: Core Foundation & CAD UX
- [x] Typed Case Data Model (`src/openfoam_studio/models/case_model.py`) & Jinja2 Dictionary Generator (`src/openfoam_studio/core/generator.py`)
- [x] Interactive 3D PyVista/VTK Viewport (`src/openfoam_studio/views/viewport_3d.py`)
- [x] COMSOL-style Model Builder Tree (`src/openfoam_studio/views/model_tree.py`) & Context Property Panel (`src/openfoam_studio/views/property_panel.py`)
- [x] Real-Time Logarithmic Residual & Aerodynamic Force Plotting (`residual_plot.py`, `force_plot.py`)
- [x] Project Persistence (`.foamproj` JSON save/load in `project_manager.py`)
- [x] Unit Conversion Engine (`units.py`) & Undo/Redo Command Stack (`commands.py`)
- [x] STEP / IGES / STL CAD Surface Importer (`cad_importer.py`)

### Phase 2: Advanced Meshing & Quantitative Post-Processing
- [x] Interactive `blockMesh` Studio with 3D geometric cell grading (`blockmesh_studio.py`, `blockmesh_dialog.py`)
- [x] `snappyHexMesh` Wizard with $y^+$ boundary-layer calculator (`yplus_calculator.py`) & 3D Wake Refinement Box editor (`snappy_refinement_dialog.py`)
- [x] Mesh Quality Diagnostics & 3D Aspect Ratio Heatmap (`mesh_quality.py`)
- [x] 1D Quantitative Line Probes ($U(y)$ boundary-layer and $p(x)$ axial profiles in `probes.py`, `probe_plot.py`)

### Phase 3: Universal Execution Engine
- [x] Multi-Target Solver Execution: Native OpenFOAM $\rightarrow$ Docker/OrbStack Container (`docker_runner.py`) $\rightarrow$ Built-In Physics Simulator (`runner.py`)
- [x] Parallel MPI Execution Pipeline (`decomposePar` $\rightarrow$ `mpirun` $\rightarrow$ `reconstructPar` in `parallel.py`)

### Phase 4: Multiphysics & Compressible Solvers
- [x] Incompressible Steady & Transient (`simpleFoam`, `pimpleFoam`)
- [x] Buoyant Thermal Convection (`buoyantSimpleFoam` with `0/T` and `constant/g`)
- [x] Multiphase Free-Surface VOF (`interFoam` with `0/alpha.water` and `system/setFieldsDict`)
- [x] High-Speed Compressible Aerodynamics (`rhoSimpleFoam` with `constant/thermophysicalProperties`, Sutherland viscosity, and Mach calculator in `compressible.py`)

### Phase 5: Packaging & Cross-Platform CI/CD
- [x] Standalone Desktop Bundle Spec (`packaging/openfoam-studio.spec`) & macOS `.dmg` Builder (`scripts/build_dist.sh`)
- [x] GitHub Actions Cross-Platform Matrix CI (`.github/workflows/ci.yml`)

---

## Part II: Progressive CFD Benchmark Verification Suite (Build → Verify → Run → Commit)

To systematically verify what OpenFOAM Studio can solve and build every missing physical boundary condition, domain generator, and post-processing validator, development follows a 7-stage benchmark progression:

| Tier | # | Benchmark Problem | Solver & Physics | Target Capabilities & Verification Metrics | Status |
| :--- | :-: | :--- | :--- | :--- | :-: |
| **Tier 1: Basic** | **1** | **2D Lid-Driven Cavity** ($Re = 100, 1000$) | `simpleFoam` (Laminar) | Moving-wall tangential velocity BC (`movingWallVelocity`), square cavity domain preset (`square_cavity`), and Ghia et al. (1982) centerline velocity profile $u(y), v(x)$ verification. | [x] |
| **Tier 1: Basic** | **2** | **2D Planar Poiseuille Channel** ($Re = 100$) | `simpleFoam` (Laminar) | Obstacle-free `poiseuille_channel` preset, exact parabolic velocity profile $u(y) = \frac{3}{2}\bar{U}[1 - (2y/H)^2]$ L2-error norm $< 5\%$, and Hagen-Poiseuille $\Delta p$ verification. | [x] |
| **Tier 2: Intermediate** | **3** | **Flow Past a Circular Cylinder** ($Re = 100 \rightarrow 3900$) | `simpleFoam` / `pimpleFoam` (`kOmegaSST`) | Bluff-body crossflow preset, Strouhal number ($St = f D / U \approx 0.167$ at $Re=100$) vortex-shedding frequency analyzer, mean drag $C_D$, and $y^+$ verification. | [x] |
| **Tier 2: Intermediate** | **4** | **Turbulent Backward-Facing Step** ($Re_H = 36,000$) | `simpleFoam` (`kOmegaSST`) | Multi-block step expansion geometry (`backward_facing_step`) in `MeshBuilder` & `blockMeshDict`, plus wall shear $\tau_w = 0$ reattachment length ($x_R / H \approx 6.1$) verifier. | [x] |
| **Tier 3: Complex** | **5** | **Natural Convection in a Heated Cavity** ($Ra = 10^5$) | `buoyantSimpleFoam` (Boussinesq) | Differential `isothermalWall` hot/cold vertical walls + `adiabaticWall` (`zeroGradient` in `0/T`) horizontal walls, Rayleigh number calculator, and mean wall Nusselt number ($Nu \approx 4.52$) verifier. | [x] |
| **Tier 3: Complex** | **6** | **Multiphase VOF Dam Break** | `interFoam` (Free-Surface VOF) | Atmospheric top patch (`pressureInletOutletVelocity` + `totalPressure`), water-column `setFieldsDict` box initialization, phase conservation check, and surge-front propagation $x_{\text{front}}(t)$ verifier. | [x] |
| **Tier 3: Complex** | **7** | **Supersonic Wedge / Transonic Airfoil** ($M = 0.85 - 2.0$) | `rhoSimpleFoam` (Compressible) | Non-reflecting `waveTransmissive` outlet BC, oblique shock $\theta-\beta-M$ & Rankine-Hugoniot pressure jump ($p_2/p_1 = 1.707$) calculator, and compressible dictionary verification. | [x] |
