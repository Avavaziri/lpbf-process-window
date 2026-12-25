"""Material presets: constant-property inputs for the Rosenthal model."""

from __future__ import annotations

import dataclasses
import hashlib
import math
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

_FIELDS = ("k", "rho", "cp", "T_melt", "T0", "eta", "a", "t", "h")


@dataclass(frozen=True)
class Material:
    """Constant (temperature-independent) material and process inputs, SI units."""

    name: str
    k: float
    rho: float
    cp: float
    T_melt: float
    T0: float
    eta: float
    a: float
    t: float
    h: float
    description: str = ""

    def __post_init__(self) -> None:
        for field in _FIELDS:
            value = getattr(self, field)
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise TypeError(f"{self.name}: '{field}' must be a number, got {value!r}")
            if not math.isfinite(value):
                raise ValueError(f"{self.name}: '{field}' must be finite, got {value!r}")
        for field in ("k", "rho", "cp", "T_melt", "T0", "a", "t", "h"):
            if getattr(self, field) <= 0:
                raise ValueError(f"{self.name}: '{field}' must be > 0, got {getattr(self, field)}")
        if not 0.0 < self.eta <= 1.0:
            raise ValueError(f"{self.name}: 'eta' must be in (0, 1], got {self.eta}")
        if self.T_melt <= self.T0:
            raise ValueError(
                f"{self.name}: 'T_melt' ({self.T_melt} K) must exceed 'T0' ({self.T0} K)"
            )

    @property
    def alpha(self) -> float:
        """Thermal diffusivity k / (rho cp), m^2/s."""
        return self.k / (self.rho * self.cp)

    @property
    def h_s(self) -> float:
        """Volumetric enthalpy to heat from T0 to T_melt, rho cp (T_melt - T0), J/m^3."""
        return self.rho * self.cp * (self.T_melt - self.T0)

    def replace(self, **changes: Any) -> Material:
        """Return a copy with some fields changed (validated again)."""
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["alpha"] = self.alpha
        data["h_s"] = self.h_s
        return data


def default_config_path() -> Path:
    """Location of the bundled `materials.yaml`.

    Installed wheels carry a copy inside the package; an editable install reads the
    repository's `configs/materials.yaml`.
    """
    packaged = resources.files("lpbf_process_window").joinpath("configs/materials.yaml")
    if packaged.is_file():
        return Path(str(packaged))
    repo_copy = Path(__file__).resolve().parents[2] / "configs" / "materials.yaml"
    if repo_copy.is_file():
        return repo_copy
    raise FileNotFoundError(
        "materials.yaml not found in the package or at configs/materials.yaml; pass --config"
    )


def config_sha256(path: str | Path) -> str:
    """SHA-256 of the config file bytes, recorded in run metadata."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_materials(path: str | Path | None = None) -> dict[str, Material]:
    """Load every preset in a materials YAML file."""
    path = Path(path) if path is not None else default_config_path()
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict) or not isinstance(raw.get("materials"), dict):
        raise ValueError(f"{path}: expected a top-level 'materials' mapping")
    materials: dict[str, Material] = {}
    for name, entry in raw["materials"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: material '{name}' must be a mapping")
        missing = [f for f in _FIELDS if f not in entry]
        if missing:
            raise ValueError(f"{path}: material '{name}' is missing {', '.join(missing)}")
        unknown = sorted(set(entry) - set(_FIELDS) - {"description"})
        if unknown:
            raise ValueError(f"{path}: material '{name}' has unknown keys {', '.join(unknown)}")
        materials[str(name)] = Material(
            name=str(name),
            description=str(entry.get("description", "")),
            **{f: entry[f] for f in _FIELDS},
        )
    if not materials:
        raise ValueError(f"{path}: no materials defined")
    return materials


def get_material(name: str, path: str | Path | None = None) -> Material:
    """Look up one preset by name (case-insensitive)."""
    materials = load_materials(path)
    for key, material in materials.items():
        if key.lower() == name.lower():
            return material
    raise KeyError(f"unknown material '{name}'; available: {', '.join(sorted(materials))}")
