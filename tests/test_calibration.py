"""Calibration recovers a known absorptivity and refuses bad data."""

import json

import numpy as np
import pytest

from lpbf_process_window import melt_pool
from lpbf_process_window.calibration import (
    DepthData,
    calibrate_eta,
    load_depth_csv,
    predict_depth_um,
)
from lpbf_process_window.synthetic import (
    SYNTHETIC_TAG,
    generate_synthetic_depths,
    write_synthetic_csv,
)


def test_noiseless_data_recovers_eta(material, tmp_path):
    data_set = generate_synthetic_depths(material, eta_true=0.42, noise_um=0.0)
    csv_path, _ = write_synthetic_csv(data_set, tmp_path / "d.csv")
    result = calibrate_eta(material, load_depth_csv(csv_path), n_bootstrap=50)
    assert abs(result.eta_hat - 0.42) < 1e-3
    assert result.rmse_um < 1e-3
    assert result.r2 > 0.999999


def test_noisy_data_recovers_eta_within_three_bootstrap_se(steel, tmp_path):
    # Documented tolerance: |eta_hat - eta_true| <= 3 bootstrap standard errors. A single
    # 95% interval misses the true value for about 1 seed in 20 (seed 7 is such a miss);
    # coverage itself is tested below.
    data_set = generate_synthetic_depths(steel, eta_true=0.42, noise_um=3.0, seed=7)
    csv_path, _ = write_synthetic_csv(data_set, tmp_path / "d.csv")
    result = calibrate_eta(steel, load_depth_csv(csv_path), n_bootstrap=400, seed=11)
    lo, hi = result.eta_ci95
    assert lo < result.eta_hat < hi
    assert abs(result.eta_hat - 0.42) <= 3.0 * result.eta_bootstrap_se
    assert abs(result.eta_hat - 0.42) < 0.02
    assert hi - lo < 0.05
    assert 1.0 < result.rmse_um < 6.0
    assert result.max_abs_residual_um >= result.mae_um
    assert not result.at_bound


def test_bootstrap_interval_covers_eta_true_for_most_seeds(steel):
    # Seeds are fixed, so this is deterministic (28/30 today). Even with fresh seeds, a working
    # 95% interval would score below 24/30 with probability 0.0006 (binomial, SE ~0.04).
    seeds = range(1000, 1030)
    hits = 0
    for seed in seeds:
        d = generate_synthetic_depths(steel, eta_true=0.42, noise_um=3.0, seed=seed)
        data = DepthData(d.power_W, d.scan_speed_mps, d.measured_depth_um, True, "test")
        lo, hi = calibrate_eta(steel, data, n_bootstrap=100, seed=seed).eta_ci95
        hits += lo <= 0.42 <= hi
    assert hits / len(seeds) >= 0.8


def test_fast_fit_uses_the_same_depths_as_the_solver(steel):
    P = np.array([150.0, 250.0, 350.0])
    v = np.array([1.5, 1.0, 0.5])
    np.testing.assert_allclose(
        predict_depth_um(steel, P, v, 0.42),
        [melt_pool(steel, p, s, eta=0.42).depth_um for p, s in zip(P, v, strict=True)],
        rtol=1e-14,
    )


def test_synthetic_outputs_are_tagged(steel, tmp_path):
    data_set = generate_synthetic_depths(steel)
    csv_path, meta_path = write_synthetic_csv(data_set, tmp_path / "d.csv")
    assert csv_path.read_text().startswith(f"# {SYNTHETIC_TAG}")
    assert json.loads(meta_path.read_text())["data_tag"] == SYNTHETIC_TAG
    assert load_depth_csv(csv_path).synthetic


def test_generation_is_deterministic(steel):
    a = generate_synthetic_depths(steel, seed=3)
    b = generate_synthetic_depths(steel, seed=3)
    c = generate_synthetic_depths(steel, seed=4)
    np.testing.assert_array_equal(a.measured_depth_um, b.measured_depth_um)
    assert not np.array_equal(a.measured_depth_um, c.measured_depth_um)


def test_user_csv_is_not_marked_synthetic(tmp_path):
    path = tmp_path / "user.csv"
    path.write_text("power_W,scan_speed_mps,measured_depth_um,notes\n200,0.8,60,a\n250,1,62,b\n")
    data = load_depth_csv(path)
    assert not data.synthetic
    assert len(data) == 2
    np.testing.assert_array_equal(data.measured_depth_um, [60.0, 62.0])


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("power_W,scan_speed_mps\n200,0.8\n", "missing column"),
        ("power_W,speed,measured_depth_um\n200,0.8,50\n", "missing column"),
        ("power_W,scan_speed_mps,measured_depth_um\n", "no data rows"),
        ("", "no header"),
        ("power_W,scan_speed_mps,measured_depth_um\n200,0.8,-5\n", "must be finite and > 0"),
        ("power_W,scan_speed_mps,measured_depth_um\n200,0,50\n", "must be finite and > 0"),
        ("power_W,scan_speed_mps,measured_depth_um\n200,fast,50\n", "not a number"),
        ("power_W,scan_speed_mps,measured_depth_um\n200,0.8,nan\n", "must be finite and > 0"),
        ("power_W,scan_speed_mps,measured_depth_um\n200,0.8\n", "not a number"),
    ],
)
def test_bad_csv_is_rejected(tmp_path, content, message):
    path = tmp_path / "bad.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_depth_csv(path)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_depth_csv(tmp_path / "nope.csv")


def test_bad_generation_settings_are_rejected(steel):
    with pytest.raises(ValueError):
        generate_synthetic_depths(steel, eta_true=1.5)
    with pytest.raises(ValueError):
        generate_synthetic_depths(steel, noise_um=-1.0)
