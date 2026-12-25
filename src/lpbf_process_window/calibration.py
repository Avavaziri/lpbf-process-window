"""Fit the effective absorptivity eta to measured melt-pool depths."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from .materials import Material
from .model import DEFAULT_R_MIN, melt_depth
from .synthetic import CSV_COLUMNS, SYNTHETIC_TAG

ETA_BOUNDS = (1.0e-4, 1.0)


@dataclass(frozen=True)
class DepthData:
    power_W: np.ndarray
    scan_speed_mps: np.ndarray
    measured_depth_um: np.ndarray
    synthetic: bool
    source: str

    def __len__(self) -> int:
        return len(self.power_W)


def load_depth_csv(path: str | Path) -> DepthData:
    """Read `power_W,scan_speed_mps,measured_depth_um`. Lines starting with '#' are comments;
    a comment containing SYNTHETIC_DEMO_DATA marks the data as synthetic. Extra columns are
    ignored. Raises ValueError for a missing column, a bad value or no rows."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path}: file not found")
    text = path.read_text(encoding="utf-8-sig")
    comments = [ln for ln in text.splitlines() if ln.lstrip().startswith("#")]
    body = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not body:
        raise ValueError(f"{path}: no header row")
    reader = csv.DictReader(body)
    header = [h.strip() for h in (reader.fieldnames or [])]
    missing = [c for c in CSV_COLUMNS if c not in header]
    if missing:
        raise ValueError(
            f"{path}: missing column(s) {', '.join(missing)}; expected {','.join(CSV_COLUMNS)}"
        )
    columns: dict[str, list[float]] = {c: [] for c in CSV_COLUMNS}
    for line_no, row in enumerate(reader, start=2):
        row = {(k or "").strip(): v for k, v in row.items()}
        for c in CSV_COLUMNS:
            raw = (row.get(c) or "").strip()
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(f"{path}: row {line_no}: '{c}' is not a number: {raw!r}") from None
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{path}: row {line_no}: '{c}' must be finite and > 0: {raw!r}")
            columns[c].append(value)
    if not columns[CSV_COLUMNS[0]]:
        raise ValueError(f"{path}: no data rows")
    return DepthData(
        power_W=np.array(columns["power_W"]),
        scan_speed_mps=np.array(columns["scan_speed_mps"]),
        measured_depth_um=np.array(columns["measured_depth_um"]),
        synthetic=any(SYNTHETIC_TAG in c for c in comments),
        source=str(path),
    )


def predict_depth_um(
    material: Material, P, v, eta: float, r_min: float = DEFAULT_R_MIN
) -> np.ndarray:
    return np.asarray(melt_depth(material, P, v, eta=eta, r_min=r_min), dtype=float) * 1e6


def _fit_eta(material: Material, P, v, measured, r_min: float) -> float:
    """Least squares in depth: coarse scan over eta to bracket the minimum, then bounded Brent."""

    def sse(eta: float) -> float:
        return float(np.sum((measured - predict_depth_um(material, P, v, eta, r_min)) ** 2))

    lo, hi = ETA_BOUNDS
    grid = np.geomspace(lo, hi, 80)
    pred = np.asarray(melt_depth(material, P[None, :], v[None, :], eta=grid[:, None], r_min=r_min))
    costs = np.sum((measured[None, :] - pred * 1e6) ** 2, axis=1)
    i = int(np.argmin(costs))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(sse, bounds=(a, b), method="bounded", options={"xatol": 1e-10})
    if not res.success:  # pragma: no cover
        raise RuntimeError(f"eta fit failed: {res.message}")
    return float(res.x)


@dataclass(frozen=True)
class CalibrationResult:
    eta_hat: float
    eta_ci95: tuple[float, float]
    eta_bootstrap_se: float
    n_bootstrap: int
    n_points: int
    rmse_um: float
    mae_um: float
    max_abs_residual_um: float
    r2: float
    at_bound: bool
    predicted_depth_um: np.ndarray
    residual_um: np.ndarray

    def summary(self) -> dict:
        return {
            "eta_hat": self.eta_hat,
            "eta_ci95": list(self.eta_ci95),
            "eta_bootstrap_se": self.eta_bootstrap_se,
            "n_bootstrap": self.n_bootstrap,
            "n_points": self.n_points,
            "rmse_um": self.rmse_um,
            "mae_um": self.mae_um,
            "max_abs_residual_um": self.max_abs_residual_um,
            "r2": self.r2,
            "eta_at_bound": self.at_bound,
        }


def calibrate_eta(
    material: Material,
    data: DepthData,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
    r_min: float = DEFAULT_R_MIN,
) -> CalibrationResult:
    """Fit eta in (0, 1] and report RMSE, MAE, max residual, R^2 and a bootstrap 95% CI.

    The CI is the 2.5th-97.5th percentile of eta refitted on rows resampled with replacement.
    """
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be >= 10")
    if len(data) < 2:
        raise ValueError("need at least 2 data points to calibrate")
    P, v, measured = data.power_W, data.scan_speed_mps, data.measured_depth_um
    eta_hat = _fit_eta(material, P, v, measured, r_min)
    predicted = predict_depth_um(material, P, v, eta_hat, r_min)
    residual = measured - predicted
    ss_tot = float(np.sum((measured - measured.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual**2)) / ss_tot if ss_tot > 0 else float("nan")

    rng = np.random.default_rng(seed)
    boot = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, len(data), len(data))
        boot[b] = _fit_eta(material, P[idx], v[idx], measured[idx], r_min)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return CalibrationResult(
        eta_hat=eta_hat,
        eta_ci95=(float(lo), float(hi)),
        eta_bootstrap_se=float(np.std(boot, ddof=1)),
        n_bootstrap=n_bootstrap,
        n_points=len(data),
        rmse_um=float(np.sqrt(np.mean(residual**2))),
        mae_um=float(np.mean(np.abs(residual))),
        max_abs_residual_um=float(np.max(np.abs(residual))),
        r2=r2,
        at_bound=bool(eta_hat >= ETA_BOUNDS[1] - 1e-6 or eta_hat <= ETA_BOUNDS[0] + 1e-6),
        predicted_depth_um=predicted,
        residual_um=residual,
    )
