# OpenFOAM Studio (v3.0.0)

> An open-source, COMSOL-style desktop GUI, Multiphysics CFD Model Builder, ParaView+ 3D Post-Processing Studio, and Headless Automation CLI for the OpenFOAM solver suite. Built with **PySide6 (Qt6)**, **PyVista / VTK**, **Gmsh OpenCASCADE**, and **PyQtGraph**.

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

- **Interactive Parametric Geometry Modeling (12 Domain Topologies)**:
  - Switch and customize 3D geometries live in the **Settings** panel across Aerospace (**NACA 0012 Airfoil** with chord & AoA controls, **Supersonic Compression Wedge**), Automotive (**3D Ahmed Body** with rear slant angle $\phi$), Internal Fluidics (**Converging-Diverging Venturi Nozzle**, **3D T-Junction Pipe Mixer**), Electronics Thermal Management (**Multi-Fin Heat Sink**), and Fundamental CFD (**Cylinder Crossflow**, **Backward-Facing Step**, **Lid-Driven Cavity**, **Poiseuille Channel**, **Buoyant Heated Cavity**, **VOF Dam Break**).
- **All-In-One Built-In ParaView-Class 3D Post-Processing Studio**:
  - Full 3D volumetric solution grid with interactive **Orthogonal Slice Planes (`X-Plane`, `Y-Plane`, `Z-Plane` + live position slider)**, **ParaView 3D Clip Volume (half-domain cut)**, **ParaView 3D Iso-Surface Contours**, **ParaView 3D Velocity Vector Glyphs**, **Velocity-Colored 3D Streamlines**, **Vorticity / Shear Magnitude**, **Composable Multi-Filter Overlays (`+Streamlines`, `+Vectors`, `+Q-Cores`)**, **Arbitrary 3D Plot Over Line & CSV Export**, **7 Scientific Colormaps**, **Camera Presets**, and **PNG / VTK Volume Export**.
- **Design Exploration, Material Database & HPC Cluster Execution**:
  - **2D Multi-Objective Pareto Optimizer (`pareto_optimizer.py`)**: 25-point full-factorial response surfaces extracting exact non-dominated Pareto trade-off frontiers and Utopia-knee optimal designs.
  - **Searchable Engineering Material & Fluid Library (`materials.py`)**: 28 validated gases, liquids, coolants, liquid metals ($\text{GaInSn}$, $\text{Na}$, $\text{Hg}$, FLiBe), biofluids (Whole Blood Bird-Carreau), and structural/CHT solids (Aluminum 6061, Copper, 316L, Ti-6Al-4V, Silicon, PDMS).
  - **HPC Batch Queue & OpenFOAM Workflow Scripts (`hpc_generator.py`)**: One-click generation of executable `Allrun`, `Allclean`, `submit_slurm.sh`, `submit_pbs.pbs`, and multi-case `run_batch_queue.sh` runners with automatic `topoSet`, `setFields`, and MPI `decomposePar`/`reconstructPar` orchestration.
- **60 FPS Async Threading & Production CAE Ergonomics**:
  - Non-blocking `QThreadPool` background task engine (`async_worker.py`) with status-bar progress indicator, full keyboard accelerator bindings (`Ctrl+G`, `Ctrl+M`, `F5`, `Ctrl+Shift+P`, `Ctrl+Shift+G`, `Ctrl+Shift+B`, `Ctrl+Shift+U`, `Ctrl+Shift+H`, `F1`), and an in-app CFD Engineering & Solver Reference Guide (`engineering_guide.py`).
- **Uncertainty Quantification (UQ) & Publication HTML5 Dashboards**:
  - **64-Sample Stratified Latin-Hypercube UQ & Sobol Sensitivity (`uncertainty_quantification.py`)**: Propagates velocity, viscosity, geometry, and density tolerances into stochastic 95% confidence intervals and ranked first-order Sobol variance indices ($S_1$) + Tornado elasticities.
  - **Self-Contained Interactive HTML5 + Vector SVG Report Exporter (`html_report_exporter.py`)**: Exports zero-dependency dark-theme `.html` executive reports embedding 1D probe, 2D Pareto frontier, and Sobol Tornado `<svg>` charts alongside ParaView+ surface oil-flow streaklines.
- **Custom AST Field Calculator, Continuous Adjoint Optimization & Python Macros**:
  - **AST-Sandboxed Custom Field Expression Calculator (`field_calculator.py`)**: Evaluate arbitrary algebraic field expressions (`0.5*rho*U^2 + p`, `tau_w / (0.5*rho*U_inf^2)`, etc.) directly on the 3D volume grid (`Ctrl+Shift+E`).
  - **Continuous Adjoint Shape & Topology Sensitivity (`adjoint_optimizer.py`)**: Computes 3D surface normal shape sensitivities $\partial J/\partial n$ and topological dead-zone maps alongside syntax-validated `system/optimisationDict` files (`Ctrl+Shift+A`).
  - **Reproducible Python CAE Macro Exporter (`macro_recorder.py`)**: Exports any interactive Studio setup into a standalone executable `.py` automation script (`Ctrl+Shift+M`).
- **Modal Reduced-Order Modeling (POD/DMD), Spectral FFT & 4-View Blueprints**:
  - **Snapshot POD & Exact DMD Modal Engine (`rom_pod_dmd.py`)**: Extracts spatial POD modes, kinetic-energy spectra, and Tu et al. (2014) Exact DMD eigenvalues/Strouhal frequencies (`Ctrl+Shift+D`, 3D Filter #27).
  - **Hanning-Windowed FFT & Curle OASPL Analyzer (`spectral_fft.py`)**: Computes narrowband PSD harmonics, vortex-shedding Strouhal peaks, and far-field SPL (`Ctrl+Shift+F`).
  - **4-View Orthographic & Isometric Quad-Sheet Exporter (`quad_storyboard.py`)**: Generates vector `.svg` technical blueprints with XY, XZ, YZ, and 30° isometric projections + ISO CAE specification block (`Ctrl+Shift+Q`).
- **End-to-End Numerical Solver, OpenCASCADE CAD Pipeline & Headless CLI (v3.0.0)**:
  - **Multi-Stage Execution & Chorin-Projection PDE Solver (`runner.py`, `numerical_solver.py`)**: Chains `blockMesh` → `topoSet` → `setFields` → `mpirun` for native/Docker OpenFOAM, or runs a built-in Chorin-projection Navier-Stokes + Jacobi Pressure-Poisson solver writing genuine OpenFOAM ASCII time directories loaded live into all 27 ParaView+ filters.
  - **OpenCASCADE STEP/IGES Tessellation & Native `sampleDict` (`cad_importer.py`, `generator.py`)**: Extracts true 2D triangle `PolyData` from `.step`/`.iges`/`.stl` via Gmsh OpenCASCADE, stages `constant/triSurface/*.stl` for `snappyHexMesh`, and generates `system/sampleDict` + runtime `yPlus`, `wallShearStress`, and `probes` function objects.
  - **Zero-Display Headless CLI (`cli.py`)**: Run `python main.py --headless --benchmark naca0012_airfoil --solve --export-html --export-anim` in CI, Docker, or SLURM clusters without an X11/Wayland/Aqua display server.
  - **3D Adaptive Mesh Refinement (`amr_estimator.py`), `checkMesh` Auditor (`checkmesh_auditor.py`) & Animated Flow Movies (`animation_exporter.py`)**: Computes 3D Kelly-Hessian AMR sensors (`dynamicRefineFvMesh`, Filter #28, `Ctrl+Shift+R`), audits official OpenFOAM non-orthogonality/skewness/CFL limits (`Ctrl+Shift+K`), and exports zero-codec looping SMIL-animated `.svg` flow movies.
- **Desktop Productization: Safe Workspace, QSS Themes, `Ctrl+K` Palette & Physics Preflight (Phases 20–21)**:
  - **Per-Study Writable Workspace & Session Persistence (`workspace_manager.py`, `preferences.py`, `theme_manager.py`)**: Automatically isolates studies inside `~/Documents/OpenFOAM_Studio_Workspace/<case_name>/` (preventing read-only `/` errors in packaged `.app` bundles), tracks unsaved `*` state, persists **File → Open Recent** MRU projects, and bundles `Dark Pro`, `Light Clean`, and `High Contrast` QSS themes plus vector SVG icon assets.
  - **Docked `Ctrl+K` Fuzzy Command Palette & 10-Rule Physics Preflight (`command_palette.py`, `preflight_validator.py`)**: Indexes 110+ benchmarks, 3D ParaView+ filters, engineering materials, multiphysics wizards, themes, and CAE actions in an inline zero-popup search bar (`Ctrl+K`), paired with a 10-rule pre-solve physics & boundary-condition auditor (`Ctrl+Shift+V` / `--preflight --auto-fix`) detecting and repairing missing `pRefCell` pins, transient CFL violations, supersonic reflective outlets, zero-buoyancy thermal setups, and choked geometries.

---

## 30-Stage Progressive CFD Benchmark & Official OpenFOAM Tutorial Suite

Every solver template, boundary condition, parametric geometry, and post-processing filter is verified against 30 canonical OpenFOAM benchmark problems:

| Tier | # | Benchmark Case | Solver | Verification Target |
| :--- | :-: | :--- | :--- | :--- |
| **Tier 1: Basic** | 1 | **2D Lid-Driven Cavity** ($Re = 100$) | `simpleFoam` | `movingWallVelocity`, Ghia et al. (1982) centerline $u(0.5, y)$ |
| **Tier 1: Basic** | 2 | **2D Planar Poiseuille Channel** ($Re = 100$) | `simpleFoam` | Exact parabolic velocity profile & Hagen-Poiseuille $\Delta p$ |
| **Tier 2: Intermediate** | 3 | **Flow Past a Circular Cylinder** ($Re = 100 \rightarrow 3900$) | `simpleFoam` | `kOmegaSST`, `forceCoeffs` ($C_D, C_L$), Roshko Strouhal $St$, $y^+$ |
| **Tier 2: Intermediate** | 4 | **Turbulent Backward-Facing Step** ($Re_H = 36,000$) | `simpleFoam` | 3-block step mesh, Driver & Seegmiller reattachment $x_R / H = 6.1$ |
| **Tier 3: Complex** | 5 | **Natural Convection Heated Cavity** ($Ra = 10^5$) | `buoyantSimpleFoam` | Hot/cold isothermal & adiabatic walls, de Vahl Davis $Nu = 4.519$ |
| **Tier 3: Complex** | 6 | **Multiphase VOF Dam Break** | `interFoam` | `boxToCell` water column, `atmosphereOutlet`, phase conservation |
| **Tier 3: Complex** | 7 | **Supersonic Compression Wedge** ($M_1 = 2.0, \theta = 10^\circ$) | `rhoSimpleFoam` | `hePsiThermo`, `waveTransmissive`, oblique shock $\beta = 39.31^\circ, p_2/p_1 = 1.707$ |
| **Tier 4: Aerospace & Auto** | 8 | **NACA 0012 Airfoil Aerodynamics** ($\alpha = 6^\circ$) | `simpleFoam` | 3D NACA 0012 airfoil mesh, $Re_c = 3.5 \times 10^5$, Abbott & von Doenhoff lift $C_L = 0.658$ |
| **Tier 4: Aerospace & Auto** | 9 | **3D Ahmed Body Bluff Wake** ($\phi = 25^\circ$) | `simpleFoam` | 3D slant-back vehicle wake box, Ahmed et al. (1984) reference drag $C_D = 0.285$ |
| **Tier 4: Industrial & Thermal** | 10 | **Converging-Diverging Venturi Nozzle** ($\beta = 0.45$) | `simpleFoam` | Continuity throat acceleration $U_t = U_{\text{in}}/\beta$ & Bernoulli pressure drop |
| **Tier 4: Industrial & Thermal** | 11 | **3D T-Junction Pipe Thermal Mixer** | `simpleFoam` | `inletBranch` jet injection, mass conservation & calorimetric mixed temperature |
| **Tier 4: Industrial & Thermal** | 12 | **Electronics Multi-Fin Heat Sink Cooling** | `buoyantSimpleFoam` | 4-fin 3D heated array ($350\text{ K}$) forced-convection thermal plume |
| **Tier 5: Porous, MRF & Swirl** | 13 | **Porous Media Catalytic Converter** | `simpleFoam` | `constant/fvOptions` Darcy-Forchheimer porous bed $\Delta p = 1,413.6\text{ Pa}$ |
| **Tier 5: Porous, MRF & Swirl** | 14 | **Rotating Impeller Vessel (MRF)** | `simpleFoam` | `constant/MRFProperties` ($1200\text{ RPM}$), $U_{\text{tip}} = 27.65\text{ m/s}$, $Re_N = 3.87 \times 10^6$ |
| **Tier 5: Porous, MRF & Swirl** | 15 | **3D Cyclone Vortex Swirl Separator** | `simpleFoam` | 3D vortex finder tube, swirl ratio $S = 0.562$, Euler number $Eu = 2.69$ |
| **Tier 6: CHT, Lagrangian & Cavitation** | 16 | **Shell & Tube Counter-Flow Heat Exchanger** | `buoyantSimpleFoam` | Concentric hot core tube ($365\text{ K}$), $\text{LMTD} = 52.85\text{ K}$, thermal duty $\dot{Q}$ |
| **Tier 6: CHT, Lagrangian & Cavitation** | 17 | **Discrete-Phase Lagrangian Particle Impactor** | `simpleFoam` | `constant/kinematicCloudProperties`, Stokes number $St_k$, inertial impaction efficiency |
| **Tier 6: CHT, Lagrangian & Cavitation** | 18 | **Cavitating Hydrofoil (Schnerr-Sauer)** | `simpleFoam` | `constant/phaseChangeProperties` ($p_{\text{sat}} = 2338\text{ Pa}$), cavitation index $\sigma_c = 0.733$ |
| **Tier 7: Acoustics, Dynamic Mesh & Combustion** | 19 | **Aeroacoustic Dipole Sound (Curle Analogy)** | `pimpleFoam` | `constant/acousticsProperties` (`Curle`), $M_a = 0.102$, $\text{SPL} = 95.3\text{ dB}$ |
| **Tier 7: Acoustics, Dynamic Mesh & Combustion** | 20 | **Dynamic Mesh Pitching Airfoil** | `pimpleFoam` | `constant/dynamicMeshDict` (`oscillatingRotatingMotion`), reduced frequency $k = 1.257$, $|C(k)| = 0.245$ |
| **Tier 7: Acoustics, Dynamic Mesh & Combustion** | 21 | **Premixed Bluff-Body Flameholder Combustor** | `buoyantSimpleFoam` | `constant/combustionProperties` (`Gulder` $S_L = 0.42\text{ m/s}$), $Da = 62.6$, $T_{\text{ad}} = 2150\text{ K}$ |
| **Tier 8: MHD, Radiation & Non-Newtonian** | 22 | **Magnetohydrodynamic Hartmann Duct Flow** | `simpleFoam` | `constant/electromagneticProperties` ($B_0 = 0.25\text{ T}$), Hartmann number $Ha = 534.5$ |
| **Tier 8: MHD, Radiation & Non-Newtonian** | 23 | **High-Temperature Radiative Enclosure (P1)** | `buoyantSimpleFoam` | `constant/radiationProperties` (`P1`), optical thickness $\tau_0 = 3.0$, $q_{\text{rad}} = 35.8\text{ kW/m}^2$ |
| **Tier 8: MHD, Radiation & Non-Newtonian** | 24 | **Non-Newtonian Arterial Stenosis Hemodynamics** | `simpleFoam` | `constant/transportProperties` (`BirdCarreau`), shear-thinning $\nu_{\text{app}}$ & endothelial $\tau_w$ |
| **Tier 9: Propulsion, Energy & Multi-Region CHT** | 25 | **Supersonic De Laval Rocket Nozzle** | `rhoSimpleFoam` | Isentropic area-Mach ($A_e/A^* = 2.0 \rightarrow M_e = 2.197$), $p_e/p_0 = 0.094$ |
| **Tier 9: Propulsion, Energy & Multi-Region CHT** | 26 | **Wind Turbine Actuator Disk Wake** | `simpleFoam` | `constant/fvOptions` (`actuationDiskSource`), Betz limit $C_P = 0.5926$, $C_T = 0.8889$ |
| **Tier 9: Propulsion, Energy & Multi-Region CHT** | 27 | **Multi-Region CHT Aluminum Cold Plate** | `buoyantSimpleFoam` | `constant/regionProperties` (`airChannel`/`aluminumPlate`), Biot $Bi = 0.0146$ |
| **Tier 10: FSI, Species Plume & Overset Mesh** | 28 | **Fluid-Structure Interaction Cantilever Flap** | `pimpleFoam` | `0/pointDisplacement`, Cauchy number $Ca$, Euler-Bernoulli tip deflection $\delta_{\text{tip}}$ |
| **Tier 10: FSI, Species Plume & Overset Mesh** | 29 | **Passive Scalar Pollutant Dispersion Plume** | `simpleFoam` | `0/s` scalar field, Schmidt $Sc = 0.60$, Péclet $Pe = 360,000$, Gaussian $\sigma_y$ |
| **Tier 10: FSI, Species Plume & Overset Mesh** | 30 | **Overset Chimera Mesh Settling Cylinder** | `pimpleFoam` | `0/zoneID` overset zones, Archimedes $Ar = 589,231$, terminal velocity $U_t = 1.098\text{ m/s}$ |

---

## Quickstart

```bash
.venv/bin/python main.py
.venv/bin/python verify_benchmarks.py
.venv/bin/python -m unittest discover -s tests -v
```
