"""Batch runs behind the CLI: P-v sweep and eta calibration, with metadata for every run."""

from __future__ import annotations

import csv
import json
import math
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import __version__
from .calibration import calibrate_eta, load_depth_csv
from .materials import Material, config_sha256
from .model import (
    BEAM_SIZE_FACTORS,
    DEFAULT_BEAM_SIZE,
    DEFAULT_KEYHOLE_THRESHOLD,
    DEFAULT_R_MIN,
    equivalent_keyhole_threshold,
    evaluate_point,
)
from .plotting import calibration_fit, melt_pool_thermal, process_map
from .synthetic import SYNTHETIC_TAG, generate_synthetic_depths, write_synthetic_csv


def _git_commit() -> dict:
    """Commit of the source tree, or the reason it is unknown."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"commit": None, "reason": f"git not available: {exc}"}
    if out.returncode != 0:
        return {"commit": None, "reason": out.stderr.strip() or "not a git checkout"}
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return {"commit": out.stdout.strip(), "dirty": bool(dirty.stdout.strip())}


def _base_metadata(material: Material, config_path: Path) -> dict:
    return {
        "tool": "lpbf-process-window",
        "version": __version__,
        "utc_timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "git": _git_commit(),
        "config_path": str(config_path),
        "config_sha256": config_sha256(config_path),
        "material": material.to_dict(),
        "disclaimer": "Analytical Rosenthal estimate. Not a calibrated machine recipe.",
    }


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, indent=2, default=_json_safe) + "\n", encoding="utf-8")
    return path


def run_sweep(
    material: Material,
    powers_W,
    speeds_mps,
    *,
    eta: float | None = None,
    keyhole_threshold: float = DEFAULT_KEYHOLE_THRESHOLD,
    r_min: float = DEFAULT_R_MIN,
    beam_size: str = DEFAULT_BEAM_SIZE,
) -> list[dict]:
    rows = []
    for P in powers_W:
        for v in speeds_mps:
            point = evaluate_point(
                material,
                float(P),
                float(v),
                eta=eta,
                r_min=r_min,
                keyhole_threshold=keyhole_threshold,
                beam_size=beam_size,
            )
            rows.append(point.to_row())
    return rows


def write_rows_csv(rows: list[dict], path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def sweep(
    material: Material,
    config_path: Path,
    out_dir: Path,
    *,
    p_range: tuple[float, float] = (50.0, 400.0),
    n_p: int = 36,
    v_range: tuple[float, float] = (0.2, 2.5),
    n_v: int = 47,
    eta: float | None = None,
    keyhole_threshold: float = DEFAULT_KEYHOLE_THRESHOLD,
    r_min: float = DEFAULT_R_MIN,
    thermal_point: tuple[float, float] = (200.0, 0.8),
    beam_size: str = DEFAULT_BEAM_SIZE,
) -> dict[str, Path]:
    """Write sweep.csv, run_metadata.json, process_map.png and melt_pool_thermal.png."""
    if n_p < 1 or n_v < 1:
        raise ValueError("n_p and n_v must be >= 1")
    for name, (lo, hi) in (("power", p_range), ("speed", v_range)):
        if not (lo > 0 and hi >= lo):
            raise ValueError(f"{name} range must satisfy 0 < min <= max, got {lo}..{hi}")
    eta_used = material.eta if eta is None else eta
    powers = np.linspace(*p_range, n_p)
    speeds = np.linspace(*v_range, n_v)
    rows = run_sweep(
        material,
        powers,
        speeds,
        eta=eta_used,
        keyhole_threshold=keyhole_threshold,
        r_min=r_min,
        beam_size=beam_size,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"sweep_csv": write_rows_csv(rows, out_dir / "sweep.csv")}
    counts = {
        name: sum(r["regime"] == name for r in rows) for name in sorted({r["regime"] for r in rows})
    }
    metadata = _base_metadata(material, config_path) | {
        "command": "sweep",
        "eta": eta_used,
        "regime_thresholds": {
            "keyhole_risk": {
                "normalized_enthalpy_gt": keyhole_threshold,
                "formula": "eta P / (h_s sqrt(pi alpha v L^3)), h_s = rho cp (T_melt - T0)",
                "beam_size_convention": beam_size,
                "beam_length_m": BEAM_SIZE_FACTORS[beam_size] * material.a,
                "same_screen_under_other_conventions": {
                    name: equivalent_keyhole_threshold(keyhole_threshold, beam_size, name)
                    for name in BEAM_SIZE_FACTORS
                },
            },
            "lack_of_fusion": "D < t or (h/W)^2 + (t/D)^2 > 1",
            "no_melt": f"trailing isotherm radius <= r_min ({r_min} m)",
        },
        "r_min_m": r_min,
        "grid": {
            "power_W": {"min": p_range[0], "max": p_range[1], "n": n_p},
            "scan_speed_mps": {"min": v_range[0], "max": v_range[1], "n": n_v},
        },
        "thermal_point": {"power_W": thermal_point[0], "scan_speed_mps": thermal_point[1]},
        "regime_counts": counts,
    }
    paths["run_metadata"] = _write_json(out_dir / "run_metadata.json", metadata)
    paths["process_map"] = process_map(
        rows,
        material,
        out_dir / "process_map.png",
        eta=eta_used,
        keyhole_threshold=keyhole_threshold,
        beam_size=beam_size,
    )
    paths["melt_pool_thermal"] = melt_pool_thermal(
        material, *thermal_point, out_dir / "melt_pool_thermal.png", eta=eta_used, r_min=r_min
    )
    return paths


def calibrate(
    material: Material,
    config_path: Path,
    out_dir: Path,
    *,
    csv_path: Path | None = None,
    generate_synthetic: bool = False,
    eta_true: float = 0.42,
    noise_um: float = 3.0,
    seed: int = 20240601,
    n_bootstrap: int = 1000,
    r_min: float = DEFAULT_R_MIN,
) -> dict[str, Path]:
    """Write calibration_summary.json, residuals.csv and calibration_fit.png."""
    if (csv_path is None) == (not generate_synthetic):
        raise ValueError("give exactly one of csv_path or generate_synthetic")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    synthetic_meta = None
    if generate_synthetic:
        dataset = generate_synthetic_depths(
            material, eta_true=eta_true, noise_um=noise_um, seed=seed, r_min=r_min
        )
        csv_path, meta_path = write_synthetic_csv(dataset, out_dir / "synthetic_depths.csv")
        paths["synthetic_csv"], paths["synthetic_metadata"] = csv_path, meta_path
        synthetic_meta = dataset.metadata
    data = load_depth_csv(csv_path)
    result = calibrate_eta(material, data, n_bootstrap=n_bootstrap, seed=seed, r_min=r_min)

    residual_rows = [
        {
            "power_W": float(P),
            "scan_speed_mps": float(v),
            "measured_depth_um": float(m),
            "predicted_depth_um": float(p),
            "residual_um": float(r),
        }
        for P, v, m, p, r in zip(
            data.power_W,
            data.scan_speed_mps,
            data.measured_depth_um,
            result.predicted_depth_um,
            result.residual_um,
            strict=True,
        )
    ]
    paths["residuals"] = write_rows_csv(residual_rows, out_dir / "residuals.csv")
    summary = _base_metadata(material, config_path) | {
        "command": "calibrate",
        "data_source": str(csv_path),
        "data_tag": SYNTHETIC_TAG if data.synthetic else "USER_SUPPLIED",
        "synthetic_generation": synthetic_meta,
        "model": "Rosenthal point source; depth D at y = 0; least squares in depth",
        "eta_search_bounds": [1.0e-4, 1.0],
        "bootstrap_seed": seed,
        "r_min_m": r_min,
        "fit": result.summary(),
    }
    paths["calibration_summary"] = _write_json(out_dir / "calibration_summary.json", summary)
    paths["calibration_fit"] = calibration_fit(
        data.measured_depth_um,
        result.predicted_depth_um,
        out_dir / "calibration_fit.png",
        material=material,
        eta_hat=result.eta_hat,
        ci=result.eta_ci95,
        synthetic=data.synthetic,
    )
    return paths
