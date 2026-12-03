"""Searchable Engineering Material & Fluid Property Library for OpenFOAM Studio.

Provides thermophysical, transport, rheological, electromagnetic, and structural properties
across 28 canonical gases, liquids, coolants, liquid metals, biofluids, and CHT/FSI solids,
with one-click application to a CaseModel.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from openfoam_studio.models.case_model import CaseModel


@dataclass(frozen=True)
class MaterialSpec:
    """Thermophysical, transport, and structural specification for an engineering medium."""
    key: str
    name: str
    category: str                      # Gas | Liquid | Liquid Metal | Biofluid | Solid
    density_kg_m3: float               # rho [kg/m^3]
    kinematic_viscosity_m2_s: float    # nu [m^2/s] (0.0 for solids)
    specific_heat_cp: float            # Cp [J/(kg*K)]
    thermal_conductivity_k: float      # k_th [W/(m*K)]
    prandtl_number: float              # Pr [-]
    thermal_expansion_beta: float = 0.0
    mol_weight_kg_kmol: float = 28.96
    electrical_conductivity_s_m: float = 0.0
    youngs_modulus_pa: float = 0.0
    poisson_ratio: float = 0.30
    notes: str = ""


class MaterialLibrary:
    """Curated, searchable engineering database of 28 fluids, gases, liquid metals, biofluids, and solids."""

    CATALOG: Dict[str, MaterialSpec] = {
        # --- Gases (7) ---
        "air_standard": MaterialSpec(
            key="air_standard",
            name="Air (Standard Dry, 300 K, 1 atm)",
            category="Gas",
            density_kg_m3=1.225,
            kinematic_viscosity_m2_s=1.50e-5,
            specific_heat_cp=1004.5,
            thermal_conductivity_k=0.0262,
            prandtl_number=0.71,
            thermal_expansion_beta=3.33e-3,
            mol_weight_kg_kmol=28.96,
            notes="Standard ISA sea-level dry air for subsonic & compressible aerodynamics.",
        ),
        "nitrogen_n2": MaterialSpec(
            key="nitrogen_n2",
            name="Nitrogen Gas (N2, 300 K)",
            category="Gas",
            density_kg_m3=1.138,
            kinematic_viscosity_m2_s=1.56e-5,
            specific_heat_cp=1040.0,
            thermal_conductivity_k=0.0258,
            prandtl_number=0.71,
            thermal_expansion_beta=3.33e-3,
            mol_weight_kg_kmol=28.013,
            notes="Inert purge and cryogenic wind-tunnel working gas.",
        ),
        "carbon_dioxide_co2": MaterialSpec(
            key="carbon_dioxide_co2",
            name="Carbon Dioxide (CO2, 300 K)",
            category="Gas",
            density_kg_m3=1.797,
            kinematic_viscosity_m2_s=8.32e-6,
            specific_heat_cp=846.0,
            thermal_conductivity_k=0.0166,
            prandtl_number=0.77,
            thermal_expansion_beta=3.35e-3,
            mol_weight_kg_kmol=44.01,
            notes="High-molecular-weight gas for flue-gas dispersion and carbon capture.",
        ),
        "methane_ch4": MaterialSpec(
            key="methane_ch4",
            name="Methane Fuel Gas (CH4, 300 K)",
            category="Gas",
            density_kg_m3=0.657,
            kinematic_viscosity_m2_s=1.69e-5,
            specific_heat_cp=2226.0,
            thermal_conductivity_k=0.0343,
            prandtl_number=0.74,
            thermal_expansion_beta=3.34e-3,
            mol_weight_kg_kmol=16.04,
            notes="Primary natural-gas hydrocarbon fuel for premixed & non-premixed combustors.",
        ),
        "hydrogen_h2": MaterialSpec(
            key="hydrogen_h2",
            name="Hydrogen Gas (H2, 300 K)",
            category="Gas",
            density_kg_m3=0.0819,
            kinematic_viscosity_m2_s=1.09e-4,
            specific_heat_cp=14307.0,
            thermal_conductivity_k=0.1869,
            prandtl_number=0.69,
            thermal_expansion_beta=3.33e-3,
            mol_weight_kg_kmol=2.016,
            notes="Low-density high-diffusivity fuel cell and propulsion gas.",
        ),
        "helium_he": MaterialSpec(
            key="helium_he",
            name="Helium Gas (He, 300 K)",
            category="Gas",
            density_kg_m3=0.1625,
            kinematic_viscosity_m2_s=1.22e-4,
            specific_heat_cp=5193.0,
            thermal_conductivity_k=0.1560,
            prandtl_number=0.67,
            thermal_expansion_beta=3.33e-3,
            mol_weight_kg_kmol=4.003,
            notes="Monatomic gas coolant for HTGR nuclear and aerospace systems.",
        ),
        "steam_400k": MaterialSpec(
            key="steam_400k",
            name="Superheated Steam (H2O Vapor, 400 K)",
            category="Gas",
            density_kg_m3=0.554,
            kinematic_viscosity_m2_s=2.42e-5,
            specific_heat_cp=2014.0,
            thermal_conductivity_k=0.0261,
            prandtl_number=0.98,
            thermal_expansion_beta=2.55e-3,
            mol_weight_kg_kmol=18.015,
            notes="Turbine & process steam vapor at atmospheric pressure.",
        ),

        # --- Liquids & Coolants (8) ---
        "water_20c": MaterialSpec(
            key="water_20c",
            name="Liquid Water (Pure H2O, 293 K)",
            category="Liquid",
            density_kg_m3=998.2,
            kinematic_viscosity_m2_s=1.004e-6,
            specific_heat_cp=4182.0,
            thermal_conductivity_k=0.598,
            prandtl_number=6.99,
            thermal_expansion_beta=2.07e-4,
            mol_weight_kg_kmol=18.015,
            notes="Standard fresh water for hydraulics, marine VOF, and cold-plate cooling.",
        ),
        "seawater_35psu": MaterialSpec(
            key="seawater_35psu",
            name="Ocean Seawater (35 PSU, 293 K)",
            category="Liquid",
            density_kg_m3=1025.0,
            kinematic_viscosity_m2_s=1.05e-6,
            specific_heat_cp=3993.0,
            thermal_conductivity_k=0.596,
            prandtl_number=7.20,
            thermal_expansion_beta=2.14e-4,
            mol_weight_kg_kmol=18.40,
            electrical_conductivity_s_m=4.8,
            notes="Standard marine naval architecture & hydrofoil cavitation medium.",
        ),
        "ethylene_glycol_50": MaterialSpec(
            key="ethylene_glycol_50",
            name="50/50 Water-Ethylene Glycol Coolant (300 K)",
            category="Liquid",
            density_kg_m3=1065.0,
            kinematic_viscosity_m2_s=3.65e-6,
            specific_heat_cp=3350.0,
            thermal_conductivity_k=0.415,
            prandtl_number=29.5,
            thermal_expansion_beta=5.20e-4,
            mol_weight_kg_kmol=29.8,
            notes="EV battery cold-plate and automotive radiator liquid coolant.",
        ),
        "sae30_engine_oil": MaterialSpec(
            key="sae30_engine_oil",
            name="SAE 30 Lubricating Oil (313 K)",
            category="Liquid",
            density_kg_m3=876.0,
            kinematic_viscosity_m2_s=1.10e-4,
            specific_heat_cp=1964.0,
            thermal_conductivity_k=0.144,
            prandtl_number=1450.0,
            thermal_expansion_beta=7.00e-4,
            mol_weight_kg_kmol=380.0,
            notes="High-viscosity laminar lubrication and oil-cooler heat-exchanger medium.",
        ),
        "glycerin_pure": MaterialSpec(
            key="glycerin_pure",
            name="Pure Glycerin (C3H8O3, 298 K)",
            category="Liquid",
            density_kg_m3=1261.0,
            kinematic_viscosity_m2_s=7.50e-4,
            specific_heat_cp=2427.0,
            thermal_conductivity_k=0.286,
            prandtl_number=7950.0,
            thermal_expansion_beta=4.85e-4,
            mol_weight_kg_kmol=92.09,
            notes="Creeping low-Reynolds-number Stokes & impeller mixing benchmark liquid.",
        ),
        "jet_a1_kerosene": MaterialSpec(
            key="jet_a1_kerosene",
            name="Jet-A1 Aviation Kerosene (293 K)",
            category="Liquid",
            density_kg_m3=804.0,
            kinematic_viscosity_m2_s=1.65e-6,
            specific_heat_cp=2010.0,
            thermal_conductivity_k=0.138,
            prandtl_number=19.2,
            thermal_expansion_beta=9.50e-4,
            mol_weight_kg_kmol=167.0,
            notes="Gas-turbine fuel injector and regenerative fuel-cooling liquid.",
        ),
        "ethanol_liquid": MaterialSpec(
            key="ethanol_liquid",
            name="Liquid Ethanol (C2H5OH, 298 K)",
            category="Liquid",
            density_kg_m3=789.0,
            kinematic_viscosity_m2_s=1.39e-6,
            specific_heat_cp=2440.0,
            thermal_conductivity_k=0.167,
            prandtl_number=16.6,
            thermal_expansion_beta=1.09e-3,
            mol_weight_kg_kmol=46.07,
            notes="Chemical process solvent and rocket propellant regenerative coolant.",
        ),
        "refrigerant_r134a": MaterialSpec(
            key="refrigerant_r134a",
            name="Refrigerant R-134a Saturated Liquid (298 K)",
            category="Liquid",
            density_kg_m3=1206.0,
            kinematic_viscosity_m2_s=1.64e-7,
            specific_heat_cp=1425.0,
            thermal_conductivity_k=0.081,
            prandtl_number=3.45,
            thermal_expansion_beta=3.10e-3,
            mol_weight_kg_kmol=102.03,
            notes="Two-phase chiller, heat-pump, and data-center direct-to-chip coolant.",
        ),

        # --- Liquid Metals & Molten Salts (4) ---
        "liquid_gainsn": MaterialSpec(
            key="liquid_gainsn",
            name="Galinstan Liquid Metal (GaInSn, 298 K)",
            category="Liquid Metal",
            density_kg_m3=6440.0,
            kinematic_viscosity_m2_s=3.73e-7,
            specific_heat_cp=296.0,
            thermal_conductivity_k=16.5,
            prandtl_number=0.024,
            thermal_expansion_beta=1.20e-4,
            mol_weight_kg_kmol=84.2,
            electrical_conductivity_s_m=3.46e6,
            notes="Room-temperature MHD Hartmann duct and high-heat-flux liquid metal.",
        ),
        "liquid_sodium_na": MaterialSpec(
            key="liquid_sodium_na",
            name="Liquid Sodium Coolant (Na, 600 K)",
            category="Liquid Metal",
            density_kg_m3=873.0,
            kinematic_viscosity_m2_s=3.85e-7,
            specific_heat_cp=1300.0,
            thermal_conductivity_k=76.0,
            prandtl_number=0.0056,
            thermal_expansion_beta=2.75e-4,
            mol_weight_kg_kmol=22.99,
            electrical_conductivity_s_m=5.90e6,
            notes="Fast-reactor & solar-receiver ultra-low-Prandtl MHD liquid metal.",
        ),
        "mercury_hg": MaterialSpec(
            key="mercury_hg",
            name="Liquid Mercury (Hg, 298 K)",
            category="Liquid Metal",
            density_kg_m3=13534.0,
            kinematic_viscosity_m2_s=1.13e-7,
            specific_heat_cp=139.5,
            thermal_conductivity_k=8.30,
            prandtl_number=0.025,
            thermal_expansion_beta=1.81e-4,
            mol_weight_kg_kmol=200.59,
            electrical_conductivity_s_m=1.02e6,
            notes="Classical Hartmann MHD and spallation target benchmark fluid.",
        ),
        "flibe_molten_salt": MaterialSpec(
            key="flibe_molten_salt",
            name="FLiBe Molten Salt (Li2BeF4, 900 K)",
            category="Liquid Metal",
            density_kg_m3=1970.0,
            kinematic_viscosity_m2_s=3.95e-6,
            specific_heat_cp=2414.0,
            thermal_conductivity_k=1.00,
            prandtl_number=18.7,
            thermal_expansion_beta=2.50e-4,
            mol_weight_kg_kmol=98.89,
            electrical_conductivity_s_m=210.0,
            notes="Fusion blanket & molten-salt reactor high-temperature heat-transfer salt.",
        ),

        # --- Biofluids & Non-Newtonian Media (3) ---
        "human_whole_blood": MaterialSpec(
            key="human_whole_blood",
            name="Human Whole Blood (310 K, Bird-Carreau)",
            category="Biofluid",
            density_kg_m3=1060.0,
            kinematic_viscosity_m2_s=3.50e-6,
            specific_heat_cp=3617.0,
            thermal_conductivity_k=0.520,
            prandtl_number=25.0,
            thermal_expansion_beta=3.00e-4,
            notes="Shear-thinning arterial hemodynamics fluid (activates Bird-Carreau rheology).",
        ),
        "blood_plasma": MaterialSpec(
            key="blood_plasma",
            name="Human Blood Plasma (310 K, Newtonian)",
            category="Biofluid",
            density_kg_m3=1025.0,
            kinematic_viscosity_m2_s=1.20e-6,
            specific_heat_cp=3930.0,
            thermal_conductivity_k=0.580,
            prandtl_number=9.10,
            thermal_expansion_beta=2.90e-4,
            notes="Cell-free Newtonian plasma for microfluidic lab-on-chip studies.",
        ),
        "polymer_xanthan_02pct": MaterialSpec(
            key="polymer_xanthan_02pct",
            name="0.2 wt% Xanthan Gum Solution (Shear-Thinning)",
            category="Biofluid",
            density_kg_m3=1002.0,
            kinematic_viscosity_m2_s=1.20e-5,
            specific_heat_cp=4160.0,
            thermal_conductivity_k=0.595,
            prandtl_number=82.0,
            thermal_expansion_beta=2.10e-4,
            notes="Biopolymer non-Newtonian bioreactor mixing benchmark fluid.",
        ),

        # --- Structural & CHT Solids (6) ---
        "aluminum_6061_t6": MaterialSpec(
            key="aluminum_6061_t6",
            name="Aluminum 6061-T6 (CHT / Structural Solid)",
            category="Solid",
            density_kg_m3=2700.0,
            kinematic_viscosity_m2_s=0.0,
            specific_heat_cp=896.0,
            thermal_conductivity_k=167.0,
            prandtl_number=0.0,
            youngs_modulus_pa=68.9e9,
            poisson_ratio=0.33,
            notes="Extruded heatsink, cold-plate, and aeroelastic wing-spar alloy.",
        ),
        "copper_c11000": MaterialSpec(
            key="copper_c11000",
            name="Oxygen-Free Copper C11000 (CHT Solid)",
            category="Solid",
            density_kg_m3=8960.0,
            kinematic_viscosity_m2_s=0.0,
            specific_heat_cp=385.0,
            thermal_conductivity_k=388.0,
            prandtl_number=0.0,
            electrical_conductivity_s_m=5.80e7,
            youngs_modulus_pa=117.0e9,
            poisson_ratio=0.34,
            notes="Ultra-high thermal conductivity microchannel cold-plate solid.",
        ),
        "stainless_steel_316l": MaterialSpec(
            key="stainless_steel_316l",
            name="Stainless Steel 316L (CHT / Pressure Vessel)",
            category="Solid",
            density_kg_m3=7990.0,
            kinematic_viscosity_m2_s=0.0,
            specific_heat_cp=500.0,
            thermal_conductivity_k=16.3,
            prandtl_number=0.0,
            youngs_modulus_pa=193.0e9,
            poisson_ratio=0.27,
            notes="Corrosion-resistant shell-and-tube heat exchanger and chemical piping solid.",
        ),
        "titanium_ti6al4v": MaterialSpec(
            key="titanium_ti6al4v",
            name="Titanium Alloy Ti-6Al-4V (Aerospace / Marine)",
            category="Solid",
            density_kg_m3=4430.0,
            kinematic_viscosity_m2_s=0.0,
            specific_heat_cp=526.0,
            thermal_conductivity_k=6.70,
            prandtl_number=0.0,
            youngs_modulus_pa=113.8e9,
            poisson_ratio=0.34,
            notes="High-strength aerospace compressor blade and marine hydrofoil solid.",
        ),
        "silicon_crystalline": MaterialSpec(
            key="silicon_crystalline",
            name="Single-Crystal Silicon (IC Die Substrate)",
            category="Solid",
            density_kg_m3=2329.0,
            kinematic_viscosity_m2_s=0.0,
            specific_heat_cp=700.0,
            thermal_conductivity_k=148.0,
            prandtl_number=0.0,
            youngs_modulus_pa=169.0e9,
            poisson_ratio=0.22,
            notes="Semiconductor chip substrate for electronics CHT packaging.",
        ),
        "silicone_elastomer_pdms": MaterialSpec(
            key="silicone_elastomer_pdms",
            name="PDMS Silicone Elastomer (Compliant FSI Solid)",
            category="Solid",
            density_kg_m3=965.0,
            kinematic_viscosity_m2_s=0.0,
            specific_heat_cp=1460.0,
            thermal_conductivity_k=0.16,
            prandtl_number=0.0,
            youngs_modulus_pa=2.5e6,
            poisson_ratio=0.49,
            notes="Hyperelastic compliant valve & Turek-Hron FSI cantilever flap elastomer.",
        ),
    }

    @classmethod
    def list_all(cls) -> List[MaterialSpec]:
        """Return all 28 engineering materials in catalog order."""
        return list(cls.CATALOG.values())

    @classmethod
    def search(cls, query: str = "", category: Optional[str] = None) -> List[MaterialSpec]:
        """Case-insensitive substring search across material names, keys, categories, and notes."""
        q = query.strip().lower()
        results: List[MaterialSpec] = []
        for spec in cls.CATALOG.values():
            if category and category != "All" and spec.category.lower() != category.lower():
                continue
            if not q or (
                q in spec.key.lower()
                or q in spec.name.lower()
                or q in spec.category.lower()
                or q in spec.notes.lower()
            ):
                results.append(spec)
        return results

    @classmethod
    def apply_to_model(cls, model: CaseModel, material_key: str) -> MaterialSpec:
        """Apply a selected fluid or solid material's properties onto the active CaseModel."""
        if material_key not in cls.CATALOG:
            raise KeyError(f"Unknown material key: {material_key}")
        spec = cls.CATALOG[material_key]

        if spec.category == "Solid":
            # Apply structural & CHT solid properties without zeroing fluid viscosity
            model.cht_multiregion.solid_thermal_k = spec.thermal_conductivity_k
            model.cht_multiregion.solid_rho = spec.density_kg_m3
            model.cht_multiregion.solid_cp = spec.specific_heat_cp
            if spec.youngs_modulus_pa > 0.0:
                model.fsi.solid_youngs_modulus_pa = spec.youngs_modulus_pa
                model.fsi.solid_density_rho_s = spec.density_kg_m3
                model.fsi.poisson_ratio_nu = spec.poisson_ratio
        else:
            model.fluid.name = spec.name
            model.fluid.density = spec.density_kg_m3
            model.fluid.kinematic_viscosity = spec.kinematic_viscosity_m2_s
            model.fluid.prandtl_number = spec.prandtl_number
            if spec.thermal_expansion_beta > 0.0:
                model.fluid.thermal_expansion_beta = spec.thermal_expansion_beta

            # Sync ForceCoeffs reference density
            model.force_coeffs.rho_ref = spec.density_kg_m3

            # Sync compressible gas thermophysical dictionary when selecting a gas
            if spec.category == "Gas":
                model.thermophysical.mol_weight = spec.mol_weight_kg_kmol
                model.thermophysical.cp = spec.specific_heat_cp
                model.thermophysical.prandtl = spec.prandtl_number

            # Sync liquid-metal electrical conductivity for MHD studies
            if spec.electrical_conductivity_s_m > 0.0:
                model.mhd.electrical_conductivity_sigma = spec.electrical_conductivity_s_m

            # Sync Bird-Carreau rheology when selecting shear-thinning biofluids
            if material_key in ("human_whole_blood", "polymer_xanthan_02pct"):
                model.non_newtonian.enabled = True
                model.non_newtonian.nu_inf = spec.kinematic_viscosity_m2_s
                model.non_newtonian.nu0 = spec.kinematic_viscosity_m2_s * 16.0

        return spec

    @classmethod
    def evaluate_at_temperature(cls, material_key: str, temperature_k: float) -> MaterialSpec:
        """Compute temperature-adjusted density, kinematic viscosity, and conductivity at T [K].

        Uses ideal-gas density + Sutherland dynamic viscosity for gases, Andrade exponential
        viscosity + thermal expansion for liquids/biofluids/liquid metals, and weak phonon/electron
        thermal conductivity scaling for solids.
        """
        import math
        if material_key not in cls.CATALOG:
            raise KeyError(f"Unknown material key: {material_key}")
        base = cls.CATALOG[material_key]
        t_k = max(float(temperature_k), 50.0)
        t_ref = 300.0

        if base.category == "Gas":
            # Ideal gas density rho(T) = rho_ref * (T_ref / T) & Sutherland viscosity law
            rho_t = base.density_kg_m3 * (t_ref / t_k)
            mu_ref = base.density_kg_m3 * base.kinematic_viscosity_m2_s
            s_const = 110.4
            mu_t = mu_ref * ((t_k / t_ref) ** 1.5) * ((t_ref + s_const) / (t_k + s_const))
            nu_t = mu_t / max(rho_t, 1e-6)
            k_t = base.thermal_conductivity_k * ((t_k / t_ref) ** 0.80)
        elif base.category in ("Liquid", "Liquid Metal", "Biofluid"):
            beta = base.thermal_expansion_beta if base.thermal_expansion_beta > 0.0 else 2.5e-4
            rho_t = max(base.density_kg_m3 * (1.0 - beta * (t_k - t_ref)), 50.0)
            # Andrade liquid viscosity correlation: nu(T) = nu_ref * exp(B * (1/T - 1/T_ref))
            b_act = 1650.0 if base.category != "Liquid Metal" else 650.0
            nu_t = base.kinematic_viscosity_m2_s * math.exp(b_act * ((1.0 / t_k) - (1.0 / t_ref)))
            k_t = base.thermal_conductivity_k * (1.0 + 0.0005 * (t_k - t_ref))
        else:
            rho_t = base.density_kg_m3
            nu_t = 0.0
            k_t = base.thermal_conductivity_k * (1.0 - 0.0002 * (t_k - t_ref))

        return MaterialSpec(
            key=base.key,
            name=f"{base.name} @ {t_k:.0f} K",
            category=base.category,
            density_kg_m3=round(rho_t, 5),
            kinematic_viscosity_m2_s=nu_t,
            specific_heat_cp=base.specific_heat_cp,
            thermal_conductivity_k=round(k_t, 5),
            prandtl_number=base.prandtl_number,
            thermal_expansion_beta=base.thermal_expansion_beta,
            mol_weight_kg_kmol=base.mol_weight_kg_kmol,
            electrical_conductivity_s_m=base.electrical_conductivity_s_m,
            youngs_modulus_pa=base.youngs_modulus_pa,
            poisson_ratio=base.poisson_ratio,
            notes=base.notes,
        )
