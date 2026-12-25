"""Command line: `lpbf-window sweep` and `lpbf-window calibrate`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .materials import default_config_path, get_material
from .model import BEAM_SIZE_FACTORS, DEFAULT_BEAM_SIZE, DEFAULT_KEYHOLE_THRESHOLD, DEFAULT_R_MIN
from .pipeline import calibrate, sweep


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--material", default="316L", help="preset name in the config (default 316L)")
    p.add_argument("--config", type=Path, default=None, help="materials YAML (default: bundled)")
    p.add_argument("--out", type=Path, default=Path("outputs"), help="output folder")
    p.add_argument(
        "--r-min",
        type=float,
        default=DEFAULT_R_MIN,
        help=f"guard radius around the point source, m (default {DEFAULT_R_MIN})",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lpbf-window",
        description="Analytical LPBF melt-pool and process-window screening (Rosenthal). "
        "Results are estimates, not calibrated machine recipes.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sweep", help="P-v grid sweep: sweep.csv, metadata, process map, sections")
    _common(s)
    s.add_argument("--p-min", type=float, default=50.0, help="lowest power, W")
    s.add_argument("--p-max", type=float, default=400.0, help="highest power, W")
    s.add_argument("--n-p", type=int, default=36, help="number of powers")
    s.add_argument("--v-min", type=float, default=0.2, help="lowest scan speed, m/s")
    s.add_argument("--v-max", type=float, default=2.5, help="highest scan speed, m/s")
    s.add_argument("--n-v", type=int, default=47, help="number of speeds")
    s.add_argument("--eta", type=float, default=None, help="absorptivity (default: preset)")
    s.add_argument(
        "--keyhole-threshold",
        type=float,
        default=DEFAULT_KEYHOLE_THRESHOLD,
        help=(
            "keyhole_risk when dH/h_s exceeds this; it must match --beam-size "
            f"(default {DEFAULT_KEYHOLE_THRESHOLD:g} with the spot diameter)"
        ),
    )
    s.add_argument(
        "--beam-size",
        choices=sorted(BEAM_SIZE_FACTORS),
        default=DEFAULT_BEAM_SIZE,
        help="beam length in dH/h_s: diameter 2a, radius a or sigma a/2 (default diameter)",
    )
    s.add_argument("--thermal-power", type=float, default=200.0, help="P for the sections, W")
    s.add_argument("--thermal-speed", type=float, default=0.8, help="v for the sections, m/s")

    c = sub.add_parser("calibrate", help="fit absorptivity eta to measured melt-pool depths")
    _common(c)
    src = c.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path, help="CSV with power_W,scan_speed_mps,measured_depth_um")
    src.add_argument(
        "--generate-synthetic",
        action="store_true",
        help="generate SYNTHETIC demo data into the output folder and fit it",
    )
    c.add_argument("--eta-true", type=float, default=0.42, help="eta for synthetic data")
    c.add_argument("--noise-um", type=float, default=3.0, help="synthetic noise sigma, um")
    c.add_argument("--seed", type=int, default=20240601, help="seed for noise and bootstrap")
    c.add_argument("--n-bootstrap", type=int, default=1000, help="bootstrap resamples")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = args.config or default_config_path()
        material = get_material(args.material, config)
        if args.command == "sweep":
            paths = sweep(
                material,
                Path(config),
                args.out,
                p_range=(args.p_min, args.p_max),
                n_p=args.n_p,
                v_range=(args.v_min, args.v_max),
                n_v=args.n_v,
                eta=args.eta,
                keyhole_threshold=args.keyhole_threshold,
                r_min=args.r_min,
                thermal_point=(args.thermal_power, args.thermal_speed),
                beam_size=args.beam_size,
            )
        else:
            paths = calibrate(
                material,
                Path(config),
                args.out,
                csv_path=args.csv,
                generate_synthetic=args.generate_synthetic,
                eta_true=args.eta_true,
                noise_um=args.noise_um,
                seed=args.seed,
                n_bootstrap=args.n_bootstrap,
                r_min=args.r_min,
            )
    except (ValueError, KeyError, FileNotFoundError, TypeError) as exc:
        print(f"lpbf-window: error: {exc}", file=sys.stderr)
        return 2
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
