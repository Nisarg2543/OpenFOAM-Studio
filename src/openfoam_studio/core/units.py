"""Engineering Unit Conversion Engine for OpenFOAM Studio.

Provides robust, dimension-checked unit conversions between engineering units
(Imperial, non-SI metric) and OpenFOAM strict SI requirements.
"""

from enum import Enum
from typing import Dict, Tuple


class UnitCategory(str, Enum):
    LENGTH = "length"
    VELOCITY = "velocity"
    PRESSURE = "pressure"
    KINEMATIC_VISCOSITY = "kinematic_viscosity"
    DENSITY = "density"
    TEMPERATURE = "temperature"


class Units:
    """Conversion factors relative to Base SI units."""

    # Length (base: meter [m])
    LENGTH_CONVERSIONS: Dict[str, float] = {
        "m": 1.0,
        "mm": 0.001,
        "cm": 0.01,
        "km": 1000.0,
        "in": 0.0254,
        "ft": 0.3048,
    }

    # Velocity (base: meter/second [m/s])
    VELOCITY_CONVERSIONS: Dict[str, float] = {
        "m/s": 1.0,
        "km/h": 1.0 / 3.6,
        "mph": 0.44704,
        "ft/s": 0.3048,
        "knot": 0.514444,
    }

    # Pressure (base: Pascal [Pa] or N/m^2)
    PRESSURE_CONVERSIONS: Dict[str, float] = {
        "Pa": 1.0,
        "kPa": 1000.0,
        "MPa": 1e6,
        "bar": 1e5,
        "mbar": 100.0,
        "psi": 6894.757,
        "atm": 101325.0,
    }

    # Kinematic Viscosity (base: m^2/s)
    VISCOSITY_CONVERSIONS: Dict[str, float] = {
        "m²/s": 1.0,
        "m^2/s": 1.0,
        "cSt": 1e-6,      # Centistokes
        "St": 1e-4,       # Stokes
        "mm²/s": 1e-6,
    }

    # Density (base: kg/m^3)
    DENSITY_CONVERSIONS: Dict[str, float] = {
        "kg/m³": 1.0,
        "kg/m^3": 1.0,
        "g/cm³": 1000.0,
        "lb/ft³": 16.0185,
    }

    @classmethod
    def to_si(cls, value: float, unit: str, category: UnitCategory) -> float:
        """Convert a value from specified unit to base SI unit."""
        table = cls._get_table(category)
        if unit not in table:
            raise ValueError(f"Unknown unit '{unit}' for category {category}")
        return value * table[unit]

    @classmethod
    def from_si(cls, si_value: float, target_unit: str, category: UnitCategory) -> float:
        """Convert a base SI value to the specified target unit."""
        table = cls._get_table(category)
        if target_unit not in table:
            raise ValueError(f"Unknown unit '{target_unit}' for category {category}")
        return si_value / table[target_unit]

    @classmethod
    def available_units(cls, category: UnitCategory) -> list[str]:
        """Return list of valid unit symbols for a category."""
        return list(cls._get_table(category).keys())

    @classmethod
    def _get_table(cls, category: UnitCategory) -> Dict[str, float]:
        if category == UnitCategory.LENGTH:
            return cls.LENGTH_CONVERSIONS
        elif category == UnitCategory.VELOCITY:
            return cls.VELOCITY_CONVERSIONS
        elif category == UnitCategory.PRESSURE:
            return cls.PRESSURE_CONVERSIONS
        elif category == UnitCategory.KINEMATIC_VISCOSITY:
            return cls.VISCOSITY_CONVERSIONS
        elif category == UnitCategory.DENSITY:
            return cls.DENSITY_CONVERSIONS
        raise ValueError(f"Unsupported category: {category}")
