"""Analytical LPBF melt-pool and printability screening with the Rosenthal point source."""

__version__ = "0.1.0"

from .materials import Material, get_material, load_materials
from .model import (
    BEAM_SIZE_FACTORS,
    DEFAULT_BEAM_SIZE,
    DEFAULT_KEYHOLE_THRESHOLD,
    REGIMES,
    MeltPool,
    PointResult,
    Solidification,
    beam_length,
    classify_regime,
    equivalent_keyhole_threshold,
    evaluate_point,
    melt_depth,
    melt_pool,
    normalized_enthalpy,
    solidification,
    temperature,
    temperature_gradient,
    volumetric_energy_density,
)

__all__ = [
    "BEAM_SIZE_FACTORS",
    "DEFAULT_BEAM_SIZE",
    "DEFAULT_KEYHOLE_THRESHOLD",
    "REGIMES",
    "Material",
    "MeltPool",
    "PointResult",
    "Solidification",
    "__version__",
    "beam_length",
    "classify_regime",
    "equivalent_keyhole_threshold",
    "evaluate_point",
    "get_material",
    "load_materials",
    "melt_depth",
    "melt_pool",
    "normalized_enthalpy",
    "solidification",
    "temperature",
    "temperature_gradient",
    "volumetric_energy_density",
]
