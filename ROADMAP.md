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

### Phases 6–11: Endgame CAE IDE, CSG Composer, ParaView+ Analytics, Wizards, Pareto & v2.0 Release (Completed)
- [x] Live OpenFOAM Dictionary IDE & Syntax Validator (`dict_editor.py`, `dict_validator.py`), Native ASCII Field Reader (`foam_field_reader.py`), and Solver/Docker Preflight (`solver_env.py`)
- [x] 3D Multi-Body CSG Scene Composer (`cad_composer.py`), `system/topoSetDict` CellZone Generator, 3D Patch Picker, and Roache (1994) 3-Grid Convergence Index GCI (`grid_convergence.py`)
- [x] Composable ParaView+ Multi-Filter Overlays, Arbitrary 3D Plot Over Line + CSV Export (`probes.py`), and Side-by-Side Case Variant Comparator (`case_comparator.py`)
- [x] Turnkey Guided Multiphysics Setup Wizards (`setup_wizards.py`) & 30/30 Canonical OpenFOAM Tutorials
- [x] 2D Multi-Objective Pareto Optimizer (`pareto_optimizer.py`), 28-Medium Temperature-Dependent Material Library (`materials.py`), and Executable `Allrun`/`Allclean`/SLURM/PBS + Batch Queue Generator (`hpc_generator.py`)
- [x] Non-Blocking `QThreadPool` Async Worker Engine (`async_worker.py`), CAE Keyboard Accelerators & Reference Guide (`engineering_guide.py`), 59 Automated Regression Tests, and v2.0+ Cross-Platform Desktop Packaging (`packaging/openfoam-studio.spec`)
- [x] **Phase 12**: 64-Sample Stratified Latin-Hypercube Uncertainty Quantification & Sobol/Tornado Sensitivity (`uncertainty_quantification.py`), Self-Contained HTML5 + Vector SVG Executive Report Exporter (`html_report_exporter.py`), and ParaView+ 3D Surface Oil-Flow & Skin-Friction Streaklines (`viewport_3d.py`)
- [x] **Phase 13**: AST-Sandboxed Custom Field Expression Calculator (`field_calculator.py`), Continuous Adjoint Shape & Topology Sensitivity Engine + `system/optimisationDict` (`adjoint_optimizer.py`), and Reproducible Python CAE Macro Exporter (`macro_recorder.py`)
- [x] **Phase 14**: Snapshot POD & Exact DMD Modal Decomposition (`rom_pod_dmd.py`), Hanning-FFT Spectral & Strouhal/OASPL Analyzer (`spectral_fft.py`), and 4-View Orthographic & Isometric SVG Quad-Sheet Exporter (`quad_storyboard.py`)
- [x] **Phase 15**: Lossless Schema v2.0 `.foamproj` Persistence across all 16 Multiphysics Models (`project_manager.py`), Docked Mesh & Multiphysics Settings Inspectors (`property_panel.py`, `model_tree.py`), and Universal `ModifyAttributeCommand` Undo/Redo (`commands.py`)
- [x] **Phase 16**: Multi-Stage OpenFOAM Execution Pipeline (`blockMesh` -> `topoSet` -> `setFields` -> `mpirun` in `runner.py` & `docker_runner.py`), Vectorized Chorin-Projection Navier-Stokes PDE Solver writing genuine OpenFOAM ASCII Time Directories (`numerical_solver.py`), and Live Solved-Field Bridge into `Viewport3D` (`foam_field_reader.py`)
- [x] **Phase 17**: Real STEP/IGES OpenCASCADE Surface Tessellation & `constant/triSurface` Staging (`cad_importer.py`), plus `system/sampleDict` & Runtime `yPlus`/`wallShearStress`/`probes` FunctionObjects (`generator.py`)
- [x] **Phase 18 (v3.0.0 Flagship Release)**: Zero-Display Headless Automation CLI (`cli.py`), Full End-to-End Regression Gate (`tests/`), and Lossless 30-Benchmark Verification (`verify_benchmarks.py`)
- [x] **Phase 19**: 3D Kelly-Hessian Adaptive Mesh Refinement Sensor & `dynamicRefineFvMesh` (`amr_estimator.py`), OpenFOAM `checkMesh` Non-Orthogonality/Skewness/CFL Auditor (`checkmesh_auditor.py`), SMIL-Animated Transient SVG Flow Movie Exporter (`animation_exporter.py`), and 80 Automated Regression Tests

---

## Part II: 30-Stage Progressive CFD Benchmark & Official OpenFOAM Tutorial Suite (Build → Verify → Run → Commit)

To systematically verify what OpenFOAM Studio can solve across every major engineering discipline, development follows a 30-stage benchmark progression with interactive parametric geometry modeling and built-in ParaView-class 3D post-processing:

| Tier | # | Benchmark Problem | Solver & Physics | Target Capabilities & Verification Metrics | Status |
| :--- | :-: | :--- | :--- | :--- | :-: |
| **Tier 1: Basic** | **1** | **2D Lid-Driven Cavity** ($Re = 100, 1000$) | `simpleFoam` (Laminar) | Moving-wall tangential velocity BC (`movingWallVelocity`), square cavity domain preset (`square_cavity`), and Ghia et al. (1982) centerline velocity profile $u(y), v(x)$ verification. | [x] |
| **Tier 1: Basic** | **2** | **2D Planar Poiseuille Channel** ($Re = 100$) | `simpleFoam` (Laminar) | Obstacle-free `poiseuille_channel` preset, exact parabolic velocity profile $u(y) = \frac{3}{2}\bar{U}[1 - (2y/H)^2]$ L2-error norm $< 5\%$, and Hagen-Poiseuille $\Delta p$ verification. | [x] |
| **Tier 2: Intermediate** | **3** | **Flow Past a Circular Cylinder** ($Re = 100 \rightarrow 3900$) | `simpleFoam` / `pimpleFoam` (`kOmegaSST`) | Bluff-body crossflow preset, Strouhal number ($St = f D / U \approx 0.167$ at $Re=100$) vortex-shedding frequency analyzer, mean drag $C_D$, and $y^+$ verification. | [x] |
| **Tier 2: Intermediate** | **4** | **Turbulent Backward-Facing Step** ($Re_H = 36,000$) | `simpleFoam` (`kOmegaSST`) | Multi-block step expansion geometry (`backward_facing_step`) in `MeshBuilder` & `blockMeshDict`, plus wall shear $\tau_w = 0$ reattachment length ($x_R / H \approx 6.1$) verifier. | [x] |
| **Tier 3: Complex** | **5** | **Natural Convection in a Heated Cavity** ($Ra = 10^5$) | `buoyantSimpleFoam` (Boussinesq) | Differential `isothermalWall` hot/cold vertical walls + `adiabaticWall` (`zeroGradient` in `0/T`) horizontal walls, Rayleigh number calculator, and mean wall Nusselt number ($Nu \approx 4.52$) verifier. | [x] |
| **Tier 3: Complex** | **6** | **Multiphase VOF Dam Break** | `interFoam` (Free-Surface VOF) | Atmospheric top patch (`pressureInletOutletVelocity` + `totalPressure`), water-column `setFieldsDict` box initialization, phase conservation check, and surge-front propagation $x_{\text{front}}(t)$ verifier. | [x] |
| **Tier 3: Complex** | **7** | **Supersonic Compression Wedge** ($M = 2.0, \theta = 10^\circ$) | `rhoSimpleFoam` (Compressible) | Non-reflecting `waveTransmissive` outlet BC, oblique shock $\theta-\beta-M$ & Rankine-Hugoniot pressure jump ($p_2/p_1 = 1.707$) calculator, and compressible dictionary verification. | [x] |
| **Tier 4: Aerospace & Auto** | **8** | **NACA 0012 Airfoil Aerodynamics** ($\alpha = 6^\circ$) | `simpleFoam` (`kOmegaSST`) | Parametric 3D NACA 0012 airfoil mesh (`naca_airfoil`), angle-of-attack rotation, chord Reynolds number $Re_c = 3.5 \times 10^5$, and thin-airfoil lift $C_L = 2\pi\alpha \approx 0.658$ verification. | [x] |
| **Tier 4: Aerospace & Auto** | **9** | **3D Ahmed Body Automotive Bluff Wake** ($\phi = 25^\circ$) | `simpleFoam` (`kOmegaSST`) | 3D automotive bluff body with parametric rear slant angle $\phi$, C-pillar wake refinement box, and Ahmed et al. (1984) drag $C_D = 0.285$ verification. | [x] |
| **Tier 4: Industrial & Thermal** | **10** | **Converging-Diverging Venturi Nozzle** | `simpleFoam` (`kOmegaSST`) | Parametric Venturi throat contraction ratio $\beta = 0.45$, continuity throat acceleration $U_t = U_{\text{in}}/\beta$, and Bernoulli suction pressure drop $\Delta p$ verification. | [x] |
| **Tier 4: Industrial & Thermal** | **11** | **3D T-Junction Pipe Thermal & Species Mixer** | `simpleFoam` (`kEpsilon`) | Secondary top branch injection patch (`inletBranch`), volumetric mass conservation $Q_{\text{out}} = Q_{\text{main}} + Q_{\text{branch}}$, and calorimetric mixed equilibrium temperature verification. | [x] |
| **Tier 4: Industrial & Thermal** | **12** | **Electronics Multi-Fin Heat Sink Cooling** | `buoyantSimpleFoam` (`kOmegaSST`) | Parametric 3D multi-fin heat sink obstacle array (`heatsink_cooling`), heated fin isothermal BC ($350\text{ K}$), and convective cooling verification. | [x] |
| **Tier 5: Porous, MRF & Swirl** | **13** | **Porous Media Catalytic Converter** | `simpleFoam` (`fvOptions` Darcy-Forchheimer) | `constant/fvOptions` (`explicitPorositySource`), Darcy $D_x$ & Forchheimer $F_x$ resistance tensors, and exact Darcy-Forchheimer $\Delta p = (\mu D U + \frac{1}{2}\rho F U^2)L_p$ verification. | [x] |
| **Tier 5: Porous, MRF & Swirl** | **14** | **Rotating Impeller Vessel (MRF)** | `simpleFoam` (`MRFProperties`) | `constant/MRFProperties` (`rotorCellZone` at $1200\text{ RPM}$), 3D 4-blade Rushton impeller mesh, tip speed $U_{\text{tip}} = \omega R$, and rotational Reynolds $Re_N$ verification. | [x] |
| **Tier 5: Porous, MRF & Swirl** | **15** | **3D Cyclone Vortex Swirl Separator** | `simpleFoam` (`kOmegaSST`) | 3D vortex finder core tube, tangential swirl injection, geometric swirl number $S = U_\theta / U_x$, and centrifugal Euler pressure drop $Eu$ verification. | [x] |
| **Tier 6: CHT, Lagrangian & Cavitation** | **16** | **Shell & Tube Counter-Flow Heat Exchanger** | `buoyantSimpleFoam` (`kOmegaSST`) | 3D concentric inner hot core tube ($365\text{ K}$) in cold shell ($290\text{ K}$), Log-Mean Temperature Difference ($\text{LMTD} = 52.85\text{ K}$), and thermal duty $\dot{Q}$ verification. | [x] |
| **Tier 6: CHT, Lagrangian & Cavitation** | **17** | **Discrete-Phase Lagrangian Particle Impactor** | `simpleFoam` (`kinematicCloudProperties`) | `constant/kinematicCloudProperties` (`patchInjection`, `sphereDrag`), particle relaxation time $\tau_p = \rho_p d_p^2 / (18\mu)$, Stokes number $St_k$, and impaction efficiency verification. | [x] |
| **Tier 6: CHT, Lagrangian & Cavitation** | **18** | **Cavitating Hydrofoil (Schnerr-Sauer)** | `simpleFoam` (`phaseChangeProperties`) | `constant/phaseChangeProperties` (`SchnerrSauer`, $p_{\text{sat}} = 2338\text{ Pa}$), cavitation number $\sigma_c = (p_\infty - p_v)/(\frac{1}{2}\rho U_\infty^2)$, and sheet cavitation inception verification. | [x] |
| **Tier 7: Acoustics, Dynamic Mesh & Combustion** | **19** | **Aeroacoustic Dipole Sound (Curle Analogy)** | `pimpleFoam` (`acousticsProperties`) | `constant/acousticsProperties` (`Curle`), acoustic Mach number $M_a = U/c_0$, aeolian tone frequency $f$, and far-field Sound Pressure Level ($\text{SPL dB}$) verification. | [x] |
| **Tier 7: Acoustics, Dynamic Mesh & Combustion** | **20** | **Dynamic Mesh Pitching Airfoil** | `pimpleFoam` (`dynamicMeshDict`) | `constant/dynamicMeshDict` (`oscillatingRotatingMotion`), reduced frequency $k = \omega c / (2U_\infty)$, and Theodorsen unsteady lift factor $|C(k)|$ verification. | [x] |
| **Tier 7: Acoustics, Dynamic Mesh & Combustion** | **21** | **Premixed Bluff-Body Flameholder Combustor** | `buoyantSimpleFoam` (`combustionProperties`) | `constant/combustionProperties` (`Gulder` laminar flame speed $S_L$), turbulent flame speed $S_T$, Damköhler number $Da \gg 1$, and adiabatic flame temperature $T_{\text{ad}} = 2150\text{ K}$ verification. | [x] |
| **Tier 8: MHD, Radiation & Non-Newtonian** | **22** | **Magnetohydrodynamic Hartmann Duct Flow** | `simpleFoam` (`electromagneticProperties`) | `constant/electromagneticProperties` ($\sigma_e = 10^6\text{ S/m}$, $B_0 = 0.25\text{ T}$), Hartmann number $Ha = 534.5$, and flattened Hartmann core velocity ratio verification. | [x] |
| **Tier 8: MHD, Radiation & Non-Newtonian** | **23** | **High-Temperature Radiative Enclosure (P1)** | `buoyantSimpleFoam` (`radiationProperties`) | `constant/radiationProperties` (`radiationModel P1`), optical thickness $\tau_0 = \kappa L = 3.0$, and Stefan-Boltzmann P1 radiative flux $q_{\text{rad}}$ verification. | [x] |
| **Tier 8: MHD, Radiation & Non-Newtonian** | **24** | **Non-Newtonian Arterial Stenosis Hemodynamics** | `simpleFoam` (`BirdCarreau` rheology) | `constant/transportProperties` (`BirdCarreauCoeffs`), throat shear rate $\dot{\gamma}_w$, shear-thinning apparent viscosity $\nu_{\text{app}}$, and peak endothelial wall shear stress $\tau_w$ verification. | [x] |
| **Tier 9: Propulsion, Energy & Multi-Region CHT** | **25** | **Supersonic De Laval Rocket Nozzle** | `rhoSimpleFoam` (Compressible) | Converging-diverging rocket nozzle ($A_e/A^* = 2.0$), choked throat ($M^* = 1.0$), exact isentropic supersonic exit Mach ($M_e = 2.197$), and pressure ratio $p_e/p_0$ verification. | [x] |
| **Tier 9: Propulsion, Energy & Multi-Region CHT** | **26** | **Wind Turbine Actuator Disk Wake** | `simpleFoam` (`actuationDiskSource`) | `constant/fvOptions` (`actuationDiskSource`), Betz limit power coefficient ($C_P = 16/27 \approx 0.5926$), thrust coefficient ($C_T = 8/9$), and wake velocity deficit verification. | [x] |
| **Tier 9: Propulsion, Energy & Multi-Region CHT** | **27** | **Multi-Region CHT Aluminum Cold Plate** | `buoyantSimpleFoam` (`regionProperties`) | `constant/regionProperties` (`airChannel` + `aluminumPlate`), solid Biot number ($Bi \ll 0.1$), and fluid-solid interface temperature continuity verification. | [x] |
| **Tier 10: FSI, Species Plume & Overset Mesh** | **28** | **Fluid-Structure Interaction Cantilever Flap** | `pimpleFoam` (`0/pointDisplacement`) | `0/pointDisplacement`, aeroelastic Cauchy number $Ca$, and Euler-Bernoulli cantilever tip deflection $\delta_{\text{tip}}$ verification. | [x] |
| **Tier 10: FSI, Species Plume & Overset Mesh** | **29** | **Passive Scalar Pollutant Dispersion Plume** | `simpleFoam` (`0/s` scalar transport) | `0/s` passive scalar field, Schmidt number $Sc$, Péclet number $Pe \gg 1$, and Gaussian plume spread $\sigma_y(x)$ verification. | [x] |
| **Tier 10: FSI, Species Plume & Overset Mesh** | **30** | **Overset Chimera Mesh Settling Cylinder** | `pimpleFoam` (`0/zoneID` overset) | `0/zoneID` overset background/foreground zones, Archimedes number $Ar$, and terminal settling velocity $U_t$ verification. | [x] |
