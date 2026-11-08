# Engineering & Verification Workflow

Contributions to **OpenFOAM Studio** follow a strict **Build → Verify → Run → Commit** verification protocol. Every solver template, boundary condition mapping, and post-processing tool is validated against canonical CFD benchmark problems progressing from fundamental laminar flows to complex multiphysics regimes.

---

## 1. Progressive Benchmark Verification Tiers

### Tier 1: Fundamental Laminar Flows
1. **2D Lid-Driven Cavity (`lid_driven_cavity`)**
   - **Physics**: Steady incompressible laminar flow ($\text{Re} = 100, 1000$).
   - **Verification**: Centerline $u(y)$ and $v(x)$ velocity profiles compared against the classical benchmark data of Ghia, Ghia, and Shin (1982).
2. **2D Planar Poiseuille Channel (`poiseuille_channel`)**
   - **Physics**: Fully developed laminar channel flow.
   - **Verification**: Parabolic velocity distribution $u(y) = \frac{3}{2} U_{\text{mean}} \left[1 - \left(\frac{2y}{H}\right)^2\right]$ and axial pressure drop $\Delta p = \frac{12 \mu L U_{\text{mean}}}{H^2}$.

### Tier 2: Separated & Turbulent Aerodynamics
3. **Flow Around a Circular Cylinder (`cylinder_crossflow`)**
   - **Physics**: External bluff-body aerodynamics with `kOmegaSST` turbulence closure and viscous boundary-layer inflation (`snappyHexMesh` + wake refinement box).
   - **Verification**: Mean drag coefficient ($C_D$), lift fluctuations ($C_L$), and dimensionless wall distance ($y^+$).
4. **Turbulent Backward-Facing Step (`backward_facing_step`)**
   - **Physics**: Adverse pressure gradient flow separation and shear-layer reattachment (`simpleFoam` + `kOmegaSST`).
   - **Verification**: Recirculation zone reattachment length ($x_R / H \approx 6.1$) and downstream velocity recovery.

### Tier 3: Multiphysics, Free-Surface & Compressible Regimes
5. **Natural Convection in a Differentially Heated Cavity (`buoyant_cavity`)**
   - **Physics**: Buoyancy-driven thermal convection (`buoyantSimpleFoam`, Boussinesq approximation, $\text{Ra} = 10^5$).
   - **Verification**: Hot/cold wall temperature boundary conditions (`0/T`), gravity vector (`constant/g`), and convective circulation.
6. **Multiphase VOF Dam Break (`dam_break_vof`)**
   - **Physics**: Free-surface water/air interface tracking (`interFoam`, Volume of Fluid).
   - **Verification**: Phase fraction initialization (`0/alpha.water`, `system/setFieldsDict`), surface tension $\sigma$, and boundedness of $0 \le \alpha \le 1$.
7. **High-Speed Compressible Flow (`compressible_aerodynamics`)**
   - **Physics**: Subsonic, transonic, and supersonic gas dynamics (`rhoSimpleFoam`, `hePsiThermo`, Sutherland viscosity).
   - **Verification**: Mach number $M = U / \sqrt{\gamma R T}$, isentropic stagnation pressure/temperature ratios ($p_0/p$, $T_0/T$), and `constant/thermophysicalProperties` syntax.

---

## 2. Standard Verification & Commit Loop

Before committing any change to the repository:

```bash
# 1. Run the core & headless GUI unit test suite
QT_QPA_PLATFORM=offscreen PYVISTA_OFF_SCREEN=true .venv/bin/python -m unittest discover -s tests -v

# 2. Run the end-to-end simulation smoke test
.venv/bin/python smoke_test.py
```

Only after all dictionary syntax checks, quantitative physics assertions, and GUI tests pass should changes be committed using conventional commit prefixes (`feat:`, `fix:`, `test:`, `docs:`).
