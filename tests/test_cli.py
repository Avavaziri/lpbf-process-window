"""End to end: both subcommands write every expected file."""

import csv
import json

import pytest

from lpbf_process_window.cli import main
from lpbf_process_window.materials import load_materials


def test_sweep_writes_all_outputs(tmp_path):
    out = tmp_path / "sweep"
    code = main(["sweep", "--material", "316L", "--out", str(out), "--n-p", "6", "--n-v", "5"])
    assert code == 0
    for name in ("sweep.csv", "run_metadata.json", "process_map.png", "melt_pool_thermal.png"):
        assert (out / name).stat().st_size > 0, name
    rows = list(csv.DictReader((out / "sweep.csv").open()))
    assert len(rows) == 30
    assert {"regime", "depth_um", "VED_J_per_mm3", "dH_hs", "G_tail_K_per_m"} <= set(rows[0])
    meta = json.loads((out / "run_metadata.json").read_text())
    assert meta["material"]["name"] == "316L"
    keyhole = meta["regime_thresholds"]["keyhole_risk"]
    assert keyhole["normalized_enthalpy_gt"] == 6.0
    assert keyhole["beam_size_convention"] == "diameter"
    assert keyhole["beam_length_m"] == pytest.approx(80e-6)
    assert keyhole["same_screen_under_other_conventions"]["radius"] == pytest.approx(6 * 2**1.5)
    assert len(meta["config_sha256"]) == 64
    assert meta["utc_timestamp"].endswith("+00:00")


def test_calibrate_with_synthetic_data_writes_all_outputs(tmp_path):
    out = tmp_path / "cal"
    code = main(
        [
            "calibrate",
            "--material",
            "Ti-6Al-4V",
            "--generate-synthetic",
            "--out",
            str(out),
            "--n-bootstrap",
            "40",
        ]
    )
    assert code == 0
    for name in (
        "calibration_summary.json",
        "residuals.csv",
        "calibration_fit.png",
        "synthetic_depths.csv",
        "synthetic_depths_metadata.json",
    ):
        assert (out / name).stat().st_size > 0, name
    summary = json.loads((out / "calibration_summary.json").read_text())
    assert summary["data_tag"] == "SYNTHETIC_DEMO_DATA"
    assert abs(summary["fit"]["eta_hat"] - 0.42) < 0.02


def test_calibrate_from_a_user_csv(tmp_path):
    rows = "power_W,scan_speed_mps,measured_depth_um\n150,1.0,45\n250,0.8,70\n300,0.6,90\n"
    path = tmp_path / "user.csv"
    path.write_text(rows)
    out = tmp_path / "cal"
    assert main(["calibrate", "--csv", str(path), "--out", str(out), "--n-bootstrap", "20"]) == 0
    summary = json.loads((out / "calibration_summary.json").read_text())
    assert summary["data_tag"] == "USER_SUPPLIED"


def test_bad_inputs_exit_with_an_error(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("power_W,scan_speed_mps\n200,0.8\n")
    assert main(["calibrate", "--csv", str(bad), "--out", str(tmp_path / "o")]) == 2
    assert "missing column" in capsys.readouterr().err
    assert main(["sweep", "--material", "unobtainium", "--out", str(tmp_path / "o")]) == 2
    assert main(["sweep", "--p-min", "-1", "--out", str(tmp_path / "o")]) == 2


def test_calibrate_needs_exactly_one_data_source(tmp_path):
    with pytest.raises(SystemExit):
        main(["calibrate", "--out", str(tmp_path)])


def test_bundled_presets_load():
    materials = load_materials()
    assert {"316L", "Ti-6Al-4V"} <= set(materials)
    for m in materials.values():
        assert 0 < m.eta <= 1 and m.T_melt > m.T0


def test_sweep_beam_size_option_is_recorded(tmp_path):
    out = tmp_path / "radius"
    args = ["sweep", "--out", str(out), "--n-p", "3", "--n-v", "3", "--beam-size", "radius"]
    assert main(args) == 0
    meta = json.loads((out / "run_metadata.json").read_text())
    assert meta["regime_thresholds"]["keyhole_risk"]["beam_size_convention"] == "radius"
    with pytest.raises(SystemExit) as exc:
        main(["sweep", "--out", str(out), "--beam-size", "waist"])
    assert exc.value.code == 2
