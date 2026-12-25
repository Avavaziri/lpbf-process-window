"""Quasi-steady Rosenthal moving point source: temperature field, melt pool, solidification.

Coordinates are attached to the laser, which travels in +x over a semi-infinite body; z >= 0 is
depth below the surface. With q = eta P, alpha = k / (rho cp) and R = sqrt(x^2 + y^2 + z^2):

    T(x, y, z) = T0 + q / (2 pi k R) * exp(-v (R + x) / (2 alpha))

Melt-pool geometry uses the exact scaled form of the T = T_melt isotherm (see `_scaled_isotherm`)
with bracketed root finding, not a grid lookup.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import expit, lambertw

from .materials import Material

DEFAULT_R_MIN = 1.0e-6
"""Guard radius (m). The field is masked (NaN) for R < r_min, and a pool whose trailing radius
does not exceed r_min counts as no melt."""

BEAM_SIZE_FACTORS = {"diameter": 2.0, "radius": 1.0, "sigma": 0.5}
"""Beam length L used in the normalised enthalpy, as a multiple of the beam radius `a`:
spot diameter d = 2a, radius a, or Gaussian width sigma = a/2 (taking a as the 1/e^2 radius)."""

DEFAULT_BEAM_SIZE = "diameter"
"""Default beam-size convention for the normalised enthalpy: spot diameter d = 2a."""

DEFAULT_KEYHOLE_THRESHOLD = 6.0
"""Default `keyhole_risk` threshold on dH/h_s. It belongs to the spot-diameter convention only;
see `equivalent_keyhole_threshold` for the same screen under another convention."""

REGIMES = ("no_melt", "lack_of_fusion", "keyhole_risk", "conduction")


# --------------------------------------------------------------------------------------------
# Input checks
# --------------------------------------------------------------------------------------------


def _resolve_eta(material: Material, eta: float | None) -> float:
    value = material.eta if eta is None else eta
    if not isinstance(value, int | float) or not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError(f"eta must be in (0, 1], got {value!r}")
    return float(value)


def _check_positive(name: str, value) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return arr


def _check_r_min(r_min: float) -> float:
    if not isinstance(r_min, int | float) or not math.isfinite(r_min) or r_min <= 0:
        raise ValueError(f"r_min must be finite and > 0, got {r_min!r}")
    return float(r_min)


def _scalar_or_array(arr: np.ndarray):
    return float(arr) if arr.ndim == 0 else arr


# --------------------------------------------------------------------------------------------
# Field
# --------------------------------------------------------------------------------------------


def _field_inputs(material, P, v, x, y, z, eta, r_min):
    eta = _resolve_eta(material, eta)
    P = _check_positive("P", P)
    v = _check_positive("v", v)
    r_min = _check_r_min(r_min)
    x, y, z = np.broadcast_arrays(*(np.asarray(c, dtype=float) for c in (x, y, z)))
    if np.any(z < 0):
        raise ValueError("z must be >= 0 (depth below the surface)")
    R = np.sqrt(x * x + y * y + z * z)
    q = eta * P
    s = v / (2.0 * material.alpha)
    return x, y, z, R, q, s, r_min


def temperature(
    material: Material,
    P,
    v,
    x,
    y,
    z,
    *,
    eta: float | None = None,
    r_min: float = DEFAULT_R_MIN,
):
    """Rosenthal temperature (K). Points with R < r_min are masked to NaN (point-source pole)."""
    x, y, z, R, q, s, r_min = _field_inputs(material, P, v, x, y, z, eta, r_min)
    inside = R >= r_min
    R_safe = np.where(inside, R, r_min)
    theta = q / (2.0 * math.pi * material.k * R_safe) * np.exp(-s * (R_safe + x))
    return _scalar_or_array(np.where(inside, material.T0 + theta, np.nan))


def temperature_gradient(
    material: Material,
    P,
    v,
    x,
    y,
    z,
    *,
    eta: float | None = None,
    r_min: float = DEFAULT_R_MIN,
):
    """Analytical gradient (dT/dx, dT/dy, dT/dz) in K/m; NaN where R < r_min.

    With theta = T - T0:  d(theta)/dx_i = theta * (-x_i / R^2 - s (x_i / R + delta_ix)),
    where s = v / (2 alpha).
    """
    x, y, z, R, q, s, r_min = _field_inputs(material, P, v, x, y, z, eta, r_min)
    inside = R >= r_min
    R_safe = np.where(inside, R, r_min)
    theta = q / (2.0 * math.pi * material.k * R_safe) * np.exp(-s * (R_safe + x))
    radial = 1.0 / R_safe**2 + s / R_safe
    dTdx = theta * (-x * radial - s)
    dTdy = theta * (-y * radial)
    dTdz = theta * (-z * radial)
    return tuple(_scalar_or_array(np.where(inside, g, np.nan)) for g in (dTdx, dTdy, dTdz))


# --------------------------------------------------------------------------------------------
# Scalar indicators
# --------------------------------------------------------------------------------------------


def volumetric_energy_density(P, v, h: float, t: float) -> tuple:
    """VED = P / (v h t). Returns (J/m^3, J/mm^3)."""
    P = _check_positive("P", P)
    v = _check_positive("v", v)
    _check_positive("h", h)
    _check_positive("t", t)
    ved = P / (v * h * t)
    return _scalar_or_array(ved), _scalar_or_array(ved * 1.0e-9)


def beam_length(material: Material, beam_size: str = DEFAULT_BEAM_SIZE) -> float:
    """Beam length L (m) for a convention in BEAM_SIZE_FACTORS: 2a, a or a/2."""
    if beam_size not in BEAM_SIZE_FACTORS:
        raise ValueError(f"beam_size must be one of {sorted(BEAM_SIZE_FACTORS)}, got {beam_size!r}")
    return BEAM_SIZE_FACTORS[beam_size] * material.a


def equivalent_keyhole_threshold(
    threshold: float, from_beam_size: str, to_beam_size: str = DEFAULT_BEAM_SIZE
) -> float:
    """Threshold that flags the same (P, v) points under another beam-size convention.

    dH/h_s scales as L^(-3/2), so the threshold scales by (L_from / L_to)^(3/2).
    """
    for name in (from_beam_size, to_beam_size):
        if name not in BEAM_SIZE_FACTORS:
            raise ValueError(f"beam_size must be one of {sorted(BEAM_SIZE_FACTORS)}, got {name!r}")
    ratio = BEAM_SIZE_FACTORS[from_beam_size] / BEAM_SIZE_FACTORS[to_beam_size]
    return float(threshold) * ratio**1.5


def normalized_enthalpy(
    material: Material, P, v, *, eta: float | None = None, beam_size: str = DEFAULT_BEAM_SIZE
):
    """Normalised enthalpy proxy dH/h_s = eta P / (h_s sqrt(pi alpha v L^3)).

    L is the beam length chosen by `beam_size` (default spot diameter d = 2a) and
    h_s = rho cp (T_melt - T0). The value at a given (P, v) changes by 2^(3/2) ~ 2.83 between
    neighbouring conventions, so a threshold is only meaningful together with its convention.
    """
    L = beam_length(material, beam_size)
    eta = _resolve_eta(material, eta)
    P = _check_positive("P", P)
    v = _check_positive("v", v)
    value = eta * P / (material.h_s * np.sqrt(math.pi * material.alpha * v * L**3))
    return _scalar_or_array(value)


# --------------------------------------------------------------------------------------------
# Melt-pool geometry (exact scaled isotherm)
# --------------------------------------------------------------------------------------------
#
# Lengths scaled by s = v / (2 alpha): X = s x, rho = s R. The isotherm T = T_melt becomes
#     exp(-(rho + X)) / rho = 1 / n,   n = q s / (2 pi k (T_melt - T0)),
# so along it X = ln(n / rho) - rho, and the radial distance from the x axis is
#     r^2 = rho^2 - X^2.
# The rear tip is rho = n (X = -n); the front tip solves 2 rho e^(2 rho) = 2 n, i.e.
# rho = W0(2n) / 2. d(r^2)/d(rho) = 0 gives ln(n / rho) = rho / (rho + 1), whose root lies in
# [n / e, n]; there X* = -rho^2 / (rho + 1) and r* = rho sqrt(2 rho + 1) / (rho + 1).
# The field depends on y and z only through y^2 + z^2, so depth D = r*/s and width W = 2 r*/s.


def _solve_max_width_rho(n: np.ndarray, max_iter: int = 100) -> np.ndarray:
    """Root of g(u) = ln n - u - sigmoid(u), u = ln rho, by safeguarded Newton in [ln n - 1, ln n].

    g is strictly decreasing with -1.25 <= g' <= -1, so the bracket always holds the root.
    """
    ln_n = np.log(n)
    lo = ln_n - 1.0
    hi = ln_n.copy()
    u = ln_n - 0.5
    for _ in range(max_iter):
        sig = expit(u)
        g = ln_n - u - sig
        lo = np.where(g > 0, u, lo)
        hi = np.where(g < 0, u, hi)
        u_new = u - g / (-1.0 - sig * (1.0 - sig))
        outside = (u_new <= lo) | (u_new >= hi)
        u_new = np.where(outside, 0.5 * (lo + hi), u_new)
        done = np.abs(u_new - u) <= 4.0 * np.finfo(float).eps * np.maximum(1.0, np.abs(u))
        u = u_new
        if np.all(done | (g == 0)):
            return np.exp(u)
    raise RuntimeError("max-width root did not converge")  # pragma: no cover


def _scaled_isotherm(n: np.ndarray) -> dict[str, np.ndarray]:
    rho_star = _solve_max_width_rho(n)
    return {
        "rho_star": rho_star,
        "X_star": -(rho_star**2) / (rho_star + 1.0),
        "r_star": rho_star * np.sqrt(2.0 * rho_star + 1.0) / (rho_star + 1.0),
        "X_front": np.real(lambertw(2.0 * n)) / 2.0,
        "X_rear": -n,
    }


def _pool_parameters(material: Material, P, v, eta: float):
    q = eta * P
    s = v / (2.0 * material.alpha)
    trail = q / (2.0 * math.pi * material.k * (material.T_melt - material.T0))  # rear radius, m
    return s, trail, trail * s


def melt_depth(material: Material, P, v, *, eta: float | None = None, r_min: float = DEFAULT_R_MIN):
    """Melt-pool depth D (m) for scalar or array P, v and eta (broadcast). Zero where no melt."""
    eta = np.asarray(material.eta if eta is None else eta, dtype=float)
    if not np.all(np.isfinite(eta)) or np.any(eta <= 0) or np.any(eta > 1):
        raise ValueError(f"eta must be in (0, 1], got {eta!r}")
    P, v, eta = np.broadcast_arrays(_check_positive("P", P), _check_positive("v", v), eta)
    r_min = _check_r_min(r_min)
    s, trail, n = _pool_parameters(material, P, v, eta)
    melted = trail > r_min
    depth = np.zeros_like(n)
    if np.any(melted):
        depth[melted] = _scaled_isotherm(n[melted])["r_star"] / s[melted]
    return _scalar_or_array(depth)


@dataclass(frozen=True)
class MeltPool:
    """Melt-pool geometry from the T = T_melt isotherm (lengths in m)."""

    melted: bool
    width: float
    depth: float
    length: float
    x_front: float
    x_rear: float
    x_max_width: float
    n: float
    T_max_guarded: float

    @property
    def width_um(self) -> float:
        return self.width * 1e6

    @property
    def depth_um(self) -> float:
        return self.depth * 1e6

    @property
    def length_um(self) -> float:
        return self.length * 1e6


def melt_pool(
    material: Material,
    P: float,
    v: float,
    *,
    eta: float | None = None,
    r_min: float = DEFAULT_R_MIN,
) -> MeltPool:
    """Width (at z = 0), depth (at y = 0) and length (on y = z = 0) of the melt pool.

    `melted` is False, and every length 0.0, when the highest temperature outside the guard
    sphere, T0 + q / (2 pi k r_min), stays at or below T_melt.
    """
    eta = _resolve_eta(material, eta)
    for name, value in (("P", P), ("v", v)):
        if np.ndim(value) != 0:
            raise ValueError(f"{name} must be a scalar; use melt_depth for arrays")
    _check_positive("P", P)
    _check_positive("v", v)
    r_min = _check_r_min(r_min)
    s, trail, n = _pool_parameters(material, float(P), float(v), eta)
    T_max = material.T0 + trail * (material.T_melt - material.T0) / r_min
    if trail <= r_min:
        return MeltPool(False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(n), float(T_max))
    iso = {key: float(val[0]) for key, val in _scaled_isotherm(np.array([n])).items()}
    depth = iso["r_star"] / s
    return MeltPool(
        melted=True,
        width=2.0 * depth,
        depth=depth,
        length=(iso["X_front"] - iso["X_rear"]) / s,
        x_front=iso["X_front"] / s,
        x_rear=iso["X_rear"] / s,
        x_max_width=iso["X_star"] / s,
        n=float(n),
        T_max_guarded=float(T_max),
    )


# --------------------------------------------------------------------------------------------
# Solidification along the rear boundary
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Solidification:
    """Solidification metrics sampled on the rear (x < 0) T = T_melt boundary in the y = 0 plane.

    Samples run from the widest point (V_s = 0) to the trailing tip on the centreline (V_s = v).
    """

    x: np.ndarray
    z: np.ndarray
    G: np.ndarray
    V_s: np.ndarray
    cooling_rate: np.ndarray
    G_over_Vs: np.ndarray

    @property
    def G_tail(self) -> float:
        return float(self.G[-1])

    @property
    def Vs_tail(self) -> float:
        return float(self.V_s[-1])

    @property
    def cooling_rate_tail(self) -> float:
        return float(self.cooling_rate[-1])

    @property
    def G_over_Vs_tail(self) -> float:
        return float(self.G_over_Vs[-1])


def solidification(
    material: Material,
    P: float,
    v: float,
    *,
    eta: float | None = None,
    r_min: float = DEFAULT_R_MIN,
    n_points: int = 64,
) -> Solidification | None:
    """G = |grad T|, V_s = v |dT/dx| / G, |dT/dt| = v |dT/dx| = G V_s, and G / V_s.

    Returns None when there is no melt. G / V_s is +inf where V_s = 0 (the widest point).
    """
    if n_points < 2:
        raise ValueError("n_points must be >= 2")
    pool = melt_pool(material, P, v, eta=eta, r_min=r_min)
    if not pool.melted:
        return None
    eta = _resolve_eta(material, eta)
    s, _, n = _pool_parameters(material, float(P), float(v), eta)
    rho_star = _solve_max_width_rho(np.array([n]))[0]
    rho = np.linspace(rho_star, n, n_points)
    X = np.log(n / rho) - rho
    r = np.sqrt(np.clip(rho**2 - X**2, 0.0, None))
    r[-1] = 0.0  # trailing tip lies exactly on the axis
    x, z = X / s, r / s
    dTdx, dTdy, dTdz = temperature_gradient(material, P, v, x, 0.0, z, eta=eta, r_min=r_min)
    G = np.sqrt(dTdx**2 + dTdy**2 + dTdz**2)
    cooling = float(v) * np.abs(dTdx)
    V_s = cooling / G
    with np.errstate(divide="ignore"):
        ratio = np.where(V_s > 0, G / np.where(V_s > 0, V_s, 1.0), np.inf)
    return Solidification(x=x, z=z, G=G, V_s=V_s, cooling_rate=cooling, G_over_Vs=ratio)


# --------------------------------------------------------------------------------------------
# Regime classification
# --------------------------------------------------------------------------------------------


def classify_regime(
    material: Material,
    pool: MeltPool,
    dH_hs: float,
    *,
    keyhole_threshold: float = DEFAULT_KEYHOLE_THRESHOLD,
) -> str:
    """Analytical heuristic regime, checked in order:

    1. no_melt: no T_melt isotherm outside the guard radius.
    2. lack_of_fusion: D < t, or (h / W)^2 + (t / D)^2 > 1 (neighbouring tracks and layers
       do not overlap).
    3. keyhole_risk: normalised enthalpy dH/h_s > keyhole_threshold (the threshold must match
       the beam-size convention dH_hs was computed with).
    4. conduction: otherwise.

    These are screening heuristics, not calibrated machine recipes.
    """
    if not math.isfinite(keyhole_threshold) or keyhole_threshold <= 0:
        raise ValueError(f"keyhole_threshold must be finite and > 0, got {keyhole_threshold!r}")
    if not pool.melted:
        return "no_melt"
    if (
        pool.depth < material.t
        or (material.h / pool.width) ** 2 + (material.t / pool.depth) ** 2 > 1.0
    ):
        return "lack_of_fusion"
    if dH_hs > keyhole_threshold:
        return "keyhole_risk"
    return "conduction"


@dataclass(frozen=True)
class PointResult:
    """Everything computed for one (P, v) point."""

    power_W: float
    scan_speed_mps: float
    eta: float
    melted: bool
    width_um: float
    depth_um: float
    length_um: float
    VED_J_per_m3: float
    VED_J_per_mm3: float
    dH_hs: float
    G_tail_K_per_m: float
    Vs_tail_m_per_s: float
    cooling_rate_tail_K_per_s: float
    G_over_Vs_tail_K_s_per_m2: float
    regime: str

    def to_row(self) -> dict:
        return asdict(self)


def evaluate_point(
    material: Material,
    P: float,
    v: float,
    *,
    eta: float | None = None,
    r_min: float = DEFAULT_R_MIN,
    keyhole_threshold: float = DEFAULT_KEYHOLE_THRESHOLD,
    beam_size: str = DEFAULT_BEAM_SIZE,
) -> PointResult:
    eta = _resolve_eta(material, eta)
    pool = melt_pool(material, P, v, eta=eta, r_min=r_min)
    ved_m3, ved_mm3 = volumetric_energy_density(P, v, material.h, material.t)
    dH = normalized_enthalpy(material, P, v, eta=eta, beam_size=beam_size)
    sol = solidification(material, P, v, eta=eta, r_min=r_min) if pool.melted else None
    nan = float("nan")
    return PointResult(
        power_W=float(P),
        scan_speed_mps=float(v),
        eta=eta,
        melted=pool.melted,
        width_um=pool.width_um,
        depth_um=pool.depth_um,
        length_um=pool.length_um,
        VED_J_per_m3=float(ved_m3),
        VED_J_per_mm3=float(ved_mm3),
        dH_hs=float(dH),
        G_tail_K_per_m=sol.G_tail if sol else nan,
        Vs_tail_m_per_s=sol.Vs_tail if sol else nan,
        cooling_rate_tail_K_per_s=sol.cooling_rate_tail if sol else nan,
        G_over_Vs_tail_K_s_per_m2=sol.G_over_Vs_tail if sol else nan,
        regime=classify_regime(material, pool, float(dH), keyhole_threshold=keyhole_threshold),
    )
