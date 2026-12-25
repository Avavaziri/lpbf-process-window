"""Publication-style figures. Uses matplotlib's object API, so no display backend is needed."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .materials import Material
from .model import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_R_MIN,
    REGIMES,
    beam_length,
    melt_pool,
    solidification,
    temperature,
)

DPI = 200
SUBTITLE = "Analytical Rosenthal Estimate — Not a Calibrated Machine Recipe"

# Okabe-Ito colours (colour-vision-deficiency safe).
REGIME_COLOURS = {
    "no_melt": "#BBBBBB",
    "lack_of_fusion": "#56B4E9",
    "keyhole_risk": "#D55E00",
    "conduction": "#009E73",
}
REGIME_LABELS = {
    "no_melt": "No melt",
    "lack_of_fusion": "Lack of fusion",
    "keyhole_risk": "Keyhole risk",
    "conduction": "Conduction",
}
INK = "#222222"
ACCENT = "#0072B2"


@contextmanager
def _style():
    rc = {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "savefig.dpi": DPI,
        "figure.dpi": 100,
    }
    with mpl.rc_context(rc):
        yield


def _save(fig: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    return path


def _sci(value: float) -> str:
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def _ved_label_positions(levels, speeds, powers, material: Material) -> list[tuple[float, float]]:
    """One label per iso-VED line, placed inside the plot away from the corners."""
    v_lo, v_hi = speeds[0], speeds[-1]
    p_lo, p_hi = powers[0], powers[-1]
    positions = []
    for lv in levels:
        per_speed = lv * material.h * material.t * 1e9  # W per (m/s) on this line
        p = p_lo + 0.8 * (p_hi - p_lo)
        v = p / per_speed
        if not v_lo + 0.08 * (v_hi - v_lo) <= v <= v_hi - 0.08 * (v_hi - v_lo):
            v = v_hi - 0.12 * (v_hi - v_lo)
            p = per_speed * v
        positions.append((v, p))
    return positions


def process_map(
    rows: list[dict],
    material: Material,
    path: str | Path,
    *,
    eta: float,
    keyhole_threshold: float,
    beam_size: str = DEFAULT_BEAM_SIZE,
) -> Path:
    """Regime map over the P-v grid, with iso-VED lines."""
    speeds = np.unique([r["scan_speed_mps"] for r in rows])
    powers = np.unique([r["power_W"] for r in rows])
    code = {name: i for i, name in enumerate(REGIMES)}
    grid = np.full((len(powers), len(speeds)), np.nan)
    ved = np.full_like(grid, np.nan)
    p_index = {p: i for i, p in enumerate(powers)}
    v_index = {v: j for j, v in enumerate(speeds)}
    for r in rows:
        i, j = p_index[r["power_W"]], v_index[r["scan_speed_mps"]]
        grid[i, j] = code[r["regime"]]
        ved[i, j] = r["VED_J_per_mm3"]

    def edges(c: np.ndarray) -> np.ndarray:
        if len(c) == 1:
            return np.array([c[0] * 0.95, c[0] * 1.05])
        mid = 0.5 * (c[1:] + c[:-1])
        return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])

    cmap = ListedColormap([REGIME_COLOURS[n] for n in REGIMES])
    norm = BoundaryNorm(np.arange(len(REGIMES) + 1) - 0.5, cmap.N)
    with _style():
        fig = Figure(figsize=(7.2, 5.4))
        ax = fig.add_subplot()
        ax.pcolormesh(
            edges(speeds),
            edges(powers),
            grid,
            cmap=cmap,
            norm=norm,
            shading="flat",
            rasterized=True,
        )
        if len(speeds) > 1 and len(powers) > 1:
            levels = [
                lv for lv in (20, 40, 60, 80, 120, 160, 240) if np.nanmin(ved) < lv < np.nanmax(ved)
            ]
            if levels:
                cs = ax.contour(
                    speeds, powers, ved, levels=levels, colors=INK, linewidths=0.7, linestyles="--"
                )
                ax.clabel(
                    cs,
                    fmt=lambda x: f"{x:g} J/mm³",
                    fontsize=7.5,
                    inline_spacing=3,
                    manual=_ved_label_positions(levels, speeds, powers, material),
                )
        ax.set_xlabel("Scan speed $v$ (m/s)")
        ax.set_ylabel("Laser power $P$ (W)")
        ax.set_xlim(edges(speeds)[[0, -1]])
        ax.set_ylim(edges(powers)[[0, -1]])
        present = [n for n in REGIMES if np.any(grid == code[n])]
        handles = [
            Patch(facecolor=REGIME_COLOURS[n], edgecolor="none", label=REGIME_LABELS[n])
            for n in present
        ]
        handles.append(Line2D([], [], color=INK, lw=0.7, ls="--", label="Iso-VED"))
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
        fig.suptitle(
            f"{material.name}: process window (P–v)",
            x=0.02,
            ha="left",
            fontsize=12,
            fontweight="bold",
            color=INK,
        )
        ax.set_title(SUBTITLE, loc="left", fontsize=9, color="#555555", style="italic")
        symbol = {"diameter": "d", "radius": "a", "sigma": r"\sigma"}[beam_size]
        notes = (
            rf"$\eta$ = {eta:g},  $t$ = {material.t * 1e6:g} µm,  $h$ = {material.h * 1e6:g} µm,"
            f"  beam radius $a$ = {material.a * 1e6:g} µm\n"
            "Lack of fusion: $D<t$ or $(h/W)^2+(t/D)^2>1$.\n"
            rf"Keyhole risk: $\Delta H/h_s>{keyhole_threshold:g}$ with "
            rf"$\eta P/(h_s\sqrt{{\pi\alpha v {symbol}^3}})$, "
            rf"${symbol}$ = {beam_length(material, beam_size) * 1e6:g} µm ({beam_size})."
        )
        if "conduction" not in present:
            notes += "\nNo grid point meets the conduction rule at these settings."
        fig.text(0.02, -0.04, notes, fontsize=8, color="#444444", va="top")
        return _save(fig, path)


def melt_pool_thermal(
    material: Material,
    P: float,
    v: float,
    path: str | Path,
    *,
    eta: float,
    r_min: float = DEFAULT_R_MIN,
) -> Path:
    """Longitudinal (x-z, y = 0) and transverse (y-z at the widest x) temperature sections."""
    pool = melt_pool(material, P, v, eta=eta, r_min=r_min)
    if not pool.melted:
        raise ValueError(f"no melt at P = {P} W, v = {v} m/s; choose another thermal point")
    sol = solidification(material, P, v, eta=eta, r_min=r_min)
    um = 1e6
    L, D, W = pool.length, pool.depth, pool.width
    x_lo, x_hi = pool.x_rear - 0.25 * L, pool.x_front + 0.35 * L
    z_hi = 2.0 * D
    vmax = material.T_melt * 1.6
    tm_label = rf"$T_m$ = {material.T_melt:g} K"

    xs = np.linspace(x_lo, x_hi, 700)
    zs = np.linspace(0.0, z_hi, 260)
    X, Z = np.meshgrid(xs, zs)
    T_long = temperature(material, P, v, X, 0.0, Z, eta=eta, r_min=r_min)
    ys = np.linspace(-1.6 * W / 2 * 1.25, 1.6 * W / 2 * 1.25, 360)
    Y, Z2 = np.meshgrid(ys, zs)
    T_tran = temperature(material, P, v, pool.x_max_width, Y, Z2, eta=eta, r_min=r_min)

    with _style():
        fig = Figure(figsize=(8.6, 5.3))
        gs = fig.add_gridspec(
            2, 2, width_ratios=[1.0, 1.0], height_ratios=[0.75, 1.0], hspace=0.42, wspace=0.35
        )
        ax1 = fig.add_subplot(gs[0, :])
        ax2 = fig.add_subplot(gs[1, 0])
        ax3 = fig.add_subplot(gs[1, 1])
        cmap = mpl.colormaps["inferno"].copy()
        cmap = cmap.with_extremes(bad="white")
        kw = dict(cmap=cmap, vmin=material.T0, vmax=vmax, shading="auto", rasterized=True)
        m = ax1.pcolormesh(xs * um, zs * um, np.ma.masked_invalid(T_long), **kw)
        ax1.contour(
            xs * um, zs * um, T_long, levels=[material.T_melt], colors="#56B4E9", linewidths=1.4
        )
        ax1.plot(sol.x * um, sol.z * um, color="white", lw=0, marker="o", ms=1.6, alpha=0.8)
        ax1.set_ylim(z_hi * um, 0)
        ax1.set_aspect("equal")
        ax1.set_xlabel("$x$ (µm), laser travels in +x")
        ax1.set_ylabel("Depth $z$ (µm)")
        ax1.set_title(
            f"Longitudinal section, y = 0   (melt pool length L = {L * um:.0f} µm)", loc="left"
        )
        tail_x = pool.x_rear * um
        ax1.annotate(
            "Trailing edge\n"
            rf"$G$ = ${_sci(sol.G_tail)}$ K/m"
            "\n"
            rf"$|dT/dt|$ = ${_sci(sol.cooling_rate_tail)}$ K/s",
            xy=(tail_x, 0),
            xytext=(tail_x + 0.05 * L * um, z_hi * um * 0.78),
            fontsize=8,
            color=INK,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888", lw=0.6),
            arrowprops=dict(arrowstyle="-|>", color="#56B4E9", lw=1.0),
        )

        ax2.pcolormesh(ys * um, zs * um, np.ma.masked_invalid(T_tran), **kw)
        ax2.contour(
            ys * um, zs * um, T_tran, levels=[material.T_melt], colors="#56B4E9", linewidths=1.4
        )
        ax2.set_ylim(z_hi * um, 0)
        ax2.set_aspect("equal")
        ax2.set_xlabel("$y$ (µm)")
        ax2.set_ylabel("Depth $z$ (µm)")
        ax2.set_title(f"Transverse section at x = {pool.x_max_width * um:.0f} µm", loc="left")
        ax2.text(
            0,
            z_hi * um * 0.93,
            f"W = {W * um:.1f} µm,  D = {D * um:.1f} µm",
            ha="center",
            va="bottom",
            fontsize=8,
            color="white",
        )

        depth_um = sol.z * um
        ax3.plot(depth_um, sol.G, color=ACCENT, lw=1.6, label="$G$ (K/m)")
        ax3.plot(
            depth_um, sol.cooling_rate, color="#D55E00", lw=1.6, ls="--", label="$|dT/dt|$ (K/s)"
        )
        ax3.set_yscale("log")
        floor = 1e-2 * min(np.nanmax(sol.G), np.nanmax(sol.cooling_rate))
        ax3.set_ylim(floor, 3.0 * max(np.nanmax(sol.G), np.nanmax(sol.cooling_rate)))
        ax3.text(
            0.98,
            0.04,
            "$|dT/dt| \\to 0$ at the widest point",
            transform=ax3.transAxes,
            ha="right",
            fontsize=7.5,
            color="#555555",
        )
        ax3.set_xlabel("Depth of rear-boundary point (µm)")
        ax3.set_ylabel("$G$ (K/m),  $|dT/dt|$ (K/s)")
        ax3.set_title("Along the rear boundary (y = 0)", loc="left")
        ax3.legend(loc="upper left", fontsize=8)
        ax3.grid(True, which="major", color="#DDDDDD", lw=0.5)

        cbar = fig.colorbar(m, ax=[ax1], fraction=0.025, pad=0.01, extend="max")
        cbar.set_label("Temperature (K)")
        cbar.ax.axhline(material.T_melt, color="#56B4E9", lw=1.4)
        fig.suptitle(
            f"{material.name}: Rosenthal temperature field at P = {P:g} W, v = {v:g} m/s "
            rf"($\eta$ = {eta:g})",
            x=0.02,
            ha="left",
            fontsize=12,
            fontweight="bold",
            color=INK,
        )
        fig.text(
            0.02,
            0.005,
            f"{SUBTITLE}. Blue line: {tm_label} isotherm. Colour scale clipped at "
            f"{vmax:.0f} K; the point-source pole (R < {r_min * um:g} µm) is masked.",
            fontsize=7.5,
            color="#555555",
        )
        return _save(fig, path)


def calibration_fit(
    measured_um: np.ndarray,
    predicted_um: np.ndarray,
    path: str | Path,
    *,
    material: Material,
    eta_hat: float,
    ci: tuple[float, float],
    synthetic: bool,
) -> Path:
    """Parity and residual panels for the eta fit."""
    residual = measured_um - predicted_um
    with _style():
        fig = Figure(figsize=(8.4, 3.9))
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"wspace": 0.32})
        lo = 0.9 * min(measured_um.min(), predicted_um.min())
        hi = 1.05 * max(measured_um.max(), predicted_um.max())
        ax1.plot([lo, hi], [lo, hi], color="#888888", lw=0.9, ls="--", label="1:1")
        ax1.scatter(
            predicted_um,
            measured_um,
            s=22,
            color=ACCENT,
            edgecolor="white",
            lw=0.5,
            zorder=3,
            label="Data",
        )
        ax1.set_xlim(lo, hi)
        ax1.set_ylim(lo, hi)
        ax1.set_aspect("equal")
        ax1.set_xlabel("Predicted depth (µm)")
        ax1.set_ylabel("Measured depth (µm)")
        ax1.set_title("Parity", loc="left")
        ax1.legend(loc="upper left")

        ax2.axhline(0, color="#888888", lw=0.9, ls="--")
        ax2.scatter(
            predicted_um, residual, s=22, color="#D55E00", edgecolor="white", lw=0.5, zorder=3
        )
        ax2.set_xlabel("Predicted depth (µm)")
        ax2.set_ylabel("Residual, measured − predicted (µm)")
        ax2.set_title("Residuals", loc="left")
        lim = 1.15 * max(np.max(np.abs(residual)), 1e-9)
        ax2.set_ylim(-lim, lim)
        ax2.grid(True, color="#EEEEEE", lw=0.5)

        title = (
            rf"{material.name}: fitted absorptivity $\hat\eta$ = {eta_hat:.4f}  "
            f"(bootstrap 95% CI {ci[0]:.4f}–{ci[1]:.4f})"
        )
        fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold", color=INK, y=1.02)
        if synthetic:
            for ax in (ax1, ax2):
                ax.text(
                    0.5,
                    0.5,
                    "SYNTHETIC DATA",
                    transform=ax.transAxes,
                    fontsize=22,
                    color="#D55E00",
                    alpha=0.13,
                    rotation=30,
                    ha="center",
                    va="center",
                    fontweight="bold",
                    zorder=0,
                )
            fig.text(
                0.02,
                -0.04,
                "SYNTHETIC DATA (SYNTHETIC_DEMO_DATA): generated by this "
                "package's own model, not measured.",
                fontsize=8,
                color="#D55E00",
                fontweight="bold",
            )
        return _save(fig, path)
