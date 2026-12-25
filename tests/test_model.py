"""Physics invariants of the Rosenthal solution and the melt-pool solver."""

import math

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar

from lpbf_process_window import (
    BEAM_SIZE_FACTORS,
    DEFAULT_BEAM_SIZE,
    DEFAULT_KEYHOLE_THRESHOLD,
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
from lpbf_process_window.model import MeltPool
from lpbf_process_window.pipeline import run_sweep

POINTS = [(-2e-4, 3e-5, 4e-5), (1e-4, -2e-5, 1e-5), (-5e-5, 0.0, 6e-5), (3e-6, 2e-6, 1e-6)]
CASES = [(80.0, 1.6), (150.0, 1.0), (200.0, 0.8), (300.0, 0.5), (380.0, 0.25)]


# --- field -------------------------------------------------------------------------------


@pytest.mark.parametrize("point", POINTS)
def test_rise_is_linear_in_eta_times_power(material, point):
    base = temperature(material, 120.0, 0.9, *point, eta=0.3) - material.T0
    twice_p = temperature(material, 240.0, 0.9, *point, eta=0.3) - material.T0
    twice_eta = temperature(material, 120.0, 0.9, *point, eta=0.6) - material.T0
    assert twice_p == pytest.approx(2.0 * base, rel=1e-12)
    assert twice_eta == pytest.approx(2.0 * base, rel=1e-12)


@pytest.mark.parametrize("point", POINTS)
def test_field_is_symmetric_in_y(material, point):
    x, y, z = point
    assert temperature(material, 200.0, 0.8, x, y, z) == temperature(material, 200.0, 0.8, x, -y, z)


@pytest.mark.parametrize("distance", [1e-5, 5e-5, 2e-4, 8e-4])
def test_wake_is_hotter_than_the_same_distance_ahead(material, distance):
    behind = temperature(material, 200.0, 0.8, -distance, 0.0, 0.0)
    ahead = temperature(material, 200.0, 0.8, distance, 0.0, 0.0)
    assert behind > ahead


def test_far_field_tends_to_preheat(steel):
    assert temperature(steel, 200.0, 0.8, -1.0, 0.0, 0.0) - steel.T0 < 1.0


def test_point_source_pole_is_masked(steel):
    assert math.isnan(temperature(steel, 200.0, 0.8, 0.0, 0.0, 0.0))
    assert math.isnan(temperature(steel, 200.0, 0.8, 5e-7, 0.0, 0.0, r_min=1e-6))
    assert math.isfinite(temperature(steel, 200.0, 0.8, 2e-6, 0.0, 0.0, r_min=1e-6))
    assert all(math.isnan(g) for g in temperature_gradient(steel, 200.0, 0.8, 0.0, 0.0, 0.0))


def test_negative_depth_is_rejected(steel):
    with pytest.raises(ValueError, match="z must be >= 0"):
        temperature(steel, 200.0, 0.8, 1e-5, 0.0, -1e-6)


@pytest.mark.parametrize("point", POINTS)
def test_analytic_gradient_matches_central_differences(material, point):
    P, v = 200.0, 0.8
    x, y, z = point
    analytic = temperature_gradient(material, P, v, x, y, z)
    # Fourth-order central stencil; the step follows the smallest local length scale
    # (distance to the source, or the diffusion length 2 alpha / v).
    length = min(math.sqrt(x * x + y * y + z * z), 2 * material.alpha / v)
    step = 1e-2 * length

    def theta(*p):
        return temperature(material, P, v, *p) - material.T0

    numeric = []
    for axis in range(3):

        def at(k, axis=axis):
            p = [x, y, z]
            p[axis] += k * step
            return theta(*p)

        numeric.append((-at(2) + 8 * at(1) - 8 * at(-1) + at(-2)) / (12 * step))
    scale = max(abs(g) for g in analytic)
    for a, n in zip(analytic, numeric, strict=True):
        assert a == pytest.approx(n, rel=1e-7, abs=1e-8 * scale)


# --- melt-pool geometry -------------------------------------------------------------------


@pytest.mark.parametrize(("P", "v"), CASES)
def test_reported_extremes_lie_on_the_melt_isotherm(material, P, v):
    pool = melt_pool(material, P, v)
    assert pool.melted
    on_isotherm = [
        (pool.x_front, 0.0, 0.0),
        (pool.x_rear, 0.0, 0.0),
        (pool.x_max_width, pool.width / 2, 0.0),
        (pool.x_max_width, 0.0, pool.depth),
    ]
    for point in on_isotherm:
        assert temperature(material, P, v, *point) == pytest.approx(material.T_melt, rel=1e-10)
    assert pool.length == pytest.approx(pool.x_front - pool.x_rear, rel=1e-12)
    assert pool.x_rear < pool.x_max_width < 0.0 < pool.x_front


def _brute_force_half_extent(material, P, v, pool, axis):
    """Widest isotherm extent along y (axis=1) or z (axis=2), straight from the field."""

    def extent(x):
        def f(c):
            point = [x, 0.0, 0.0]
            point[axis] = c
            return temperature(material, P, v, *point) - material.T_melt

        hi = 2.0 * (pool.x_rear * -1.0)
        return brentq(f, 1e-9, hi, xtol=1e-16, rtol=1e-14) if f(1e-9) > 0 else 0.0

    res = minimize_scalar(
        lambda x: -extent(x),
        bounds=(pool.x_rear * 0.999, pool.x_front * 0.999),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return -res.fun


@pytest.mark.parametrize(("P", "v"), CASES)
def test_solver_matches_brute_force_search_and_section_is_round(material, P, v):
    pool = melt_pool(material, P, v)
    half_width = _brute_force_half_extent(material, P, v, pool, axis=1)
    depth = _brute_force_half_extent(material, P, v, pool, axis=2)
    assert pool.width / 2 == pytest.approx(half_width, rel=1e-6)
    assert pool.depth == pytest.approx(depth, rel=1e-6)
    assert abs(depth / half_width - 1.0) < 0.03


def test_section_stays_round_across_conduction_cases(material):
    found = 0
    for P in np.linspace(60, 400, 12):
        for v in np.linspace(0.2, 2.5, 12):
            point = evaluate_point(material, P, v, keyhole_threshold=60.0)
            if point.regime != "conduction":
                continue
            found += 1
            assert abs(point.depth_um / (point.width_um / 2) - 1.0) < 0.03
    assert found >= 3


def test_depth_increases_with_power_and_falls_with_speed(material):
    powers = np.linspace(20.0, 400.0, 40)
    speeds = np.linspace(0.1, 3.0, 40)
    d_power = np.array([melt_pool(material, P, 1.0).depth for P in powers])
    d_speed = np.array([melt_pool(material, 200.0, v).depth for v in speeds])
    assert np.all(np.diff(d_power) > 0)
    assert np.all(np.diff(d_speed) < 0)


def test_vectorised_depth_matches_scalar_solver(steel):
    P = np.array([60.0, 150.0, 390.0])
    v = np.array([2.0, 1.0, 0.3])
    vector = melt_depth(steel, P, v)
    scalar = [melt_pool(steel, p, s).depth for p, s in zip(P, v, strict=True)]
    np.testing.assert_allclose(vector, scalar, rtol=1e-14)


def test_slow_limit_is_a_hemisphere(steel):
    # As v -> 0 the isotherm tends to a hemisphere of radius eta P / (2 pi k dT).
    pool = melt_pool(steel, 100.0, 1e-6)
    radius = steel.eta * 100.0 / (2 * math.pi * steel.k * (steel.T_melt - steel.T0))
    assert pool.depth == pytest.approx(radius, rel=1e-4)
    assert pool.length == pytest.approx(2 * radius, rel=1e-4)


def test_unreachable_melting_point_gives_no_melt(steel):
    hot = steel.replace(T_melt=1.0e7)
    pool = melt_pool(hot, 200.0, 0.8)
    assert not pool.melted
    assert (pool.width, pool.depth, pool.length) == (0.0, 0.0, 0.0)
    assert pool.T_max_guarded < hot.T_melt
    assert solidification(hot, 200.0, 0.8) is None
    assert melt_depth(hot, 200.0, 0.8) == 0.0
    point = evaluate_point(hot, 200.0, 0.8)
    assert point.regime == "no_melt" and not point.melted
    assert math.isnan(point.G_tail_K_per_m)


# --- solidification -----------------------------------------------------------------------


@pytest.mark.parametrize(("P", "v"), CASES)
def test_solidification_metrics_are_consistent(material, P, v):
    sol = solidification(material, P, v)
    assert np.all(sol.x < 0)
    assert np.all(sol.V_s >= 0)
    assert np.all(sol.V_s <= v * (1 + 1e-12))
    np.testing.assert_allclose(sol.G * sol.V_s, sol.cooling_rate, rtol=1e-12)
    T = temperature(material, P, v, sol.x, 0.0, sol.z)
    np.testing.assert_allclose(T, material.T_melt, rtol=1e-9)
    # Trailing tip on the centreline: the front moves at the scan speed.
    assert sol.Vs_tail == pytest.approx(v, rel=1e-12)
    dT = material.T_melt - material.T0
    trail = material.eta * P / (2 * math.pi * material.k * dT)
    assert sol.G_tail == pytest.approx(dT / trail, rel=1e-9)
    # Widest point: the boundary is parallel to the scan, so it barely moves.
    assert sol.V_s[0] < 1e-6 * v
    assert np.all(np.diff(sol.V_s) > 0)


# --- indicators and regimes ---------------------------------------------------------------


def test_ved_units(steel):
    j_m3, j_mm3 = volumetric_energy_density(200.0, 0.8, 100e-6, 30e-6)
    assert j_m3 == pytest.approx(200.0 / (0.8 * 100e-6 * 30e-6))
    assert j_mm3 == pytest.approx(j_m3 * 1e-9)
    assert j_mm3 == pytest.approx(83.333333, rel=1e-6)


def test_default_convention_is_spot_diameter_with_threshold_six():
    assert DEFAULT_BEAM_SIZE == "diameter"
    assert DEFAULT_KEYHOLE_THRESHOLD == 6.0
    assert BEAM_SIZE_FACTORS == {"diameter": 2.0, "radius": 1.0, "sigma": 0.5}


@pytest.mark.parametrize(
    ("beam_size", "factor"), [("diameter", 2.0), ("radius", 1.0), ("sigma", 0.5)]
)
def test_normalized_enthalpy_formula(steel, beam_size, factor):
    L = factor * steel.a
    assert beam_length(steel, beam_size) == L
    expected = steel.eta * 200.0 / (steel.h_s * math.sqrt(math.pi * steel.alpha * 0.8 * L**3))
    value = normalized_enthalpy(steel, 200.0, 0.8, beam_size=beam_size)
    assert value == pytest.approx(expected, rel=1e-14)


def test_normalized_enthalpy_default_uses_spot_diameter(steel):
    assert normalized_enthalpy(steel, 200.0, 0.8) == normalized_enthalpy(
        steel, 200.0, 0.8, beam_size="diameter"
    )
    # Hand value for 316L at 200 W, 0.8 m/s with d = 80 um.
    assert normalized_enthalpy(steel, 200.0, 0.8) == pytest.approx(4.9591, rel=1e-4)


def test_conventions_differ_by_two_to_the_three_halves(steel):
    d = normalized_enthalpy(steel, 200.0, 0.8, beam_size="diameter")
    a = normalized_enthalpy(steel, 200.0, 0.8, beam_size="radius")
    s = normalized_enthalpy(steel, 200.0, 0.8, beam_size="sigma")
    assert a / d == pytest.approx(2**1.5, rel=1e-12)
    assert s / a == pytest.approx(2**1.5, rel=1e-12)


def test_equivalent_thresholds_flag_the_same_points(steel):
    assert equivalent_keyhole_threshold(6.0, "diameter", "radius") == pytest.approx(6 * 2**1.5)
    assert equivalent_keyhole_threshold(6.0, "diameter", "sigma") == pytest.approx(48.0)
    assert equivalent_keyhole_threshold(6.0, "diameter", "diameter") == 6.0
    P, v = np.linspace(60, 400, 12), np.linspace(0.2, 2.5, 11)
    ref = [r["regime"] for r in run_sweep(steel, P, v, beam_size="diameter")]
    for name in ("radius", "sigma"):
        threshold = equivalent_keyhole_threshold(6.0, "diameter", name)
        rows = run_sweep(steel, P, v, beam_size=name, keyhole_threshold=threshold)
        assert [r["regime"] for r in rows] == ref


def test_default_map_has_all_three_melted_regimes(material):
    # Regression for the beam-size mix-up: with the radius inside the root, 6.0 left no
    # conduction point on this grid for either preset.
    rows = run_sweep(material, np.linspace(50, 400, 36), np.linspace(0.2, 2.5, 47))
    regimes = {r["regime"] for r in rows}
    assert {"lack_of_fusion", "conduction", "keyhole_risk"} <= regimes
    radius_rows = run_sweep(
        material, np.linspace(50, 400, 36), np.linspace(0.2, 2.5, 47), beam_size="radius"
    )
    assert "conduction" not in {r["regime"] for r in radius_rows}


def test_unknown_beam_size_is_rejected(steel):
    with pytest.raises(ValueError, match="beam_size"):
        normalized_enthalpy(steel, 200.0, 0.8, beam_size="waist")
    with pytest.raises(ValueError, match="beam_size"):
        equivalent_keyhole_threshold(6.0, "diameter", "waist")


def _pool(width, depth):
    return MeltPool(True, width, depth, 3 * width, width, -2 * width, -width, 10.0, 5000.0)


def test_regime_rules(steel):
    t, h = steel.t, steel.h
    none = MeltPool(False, 0, 0, 0, 0, 0, 0, 0.1, 400.0)
    assert classify_regime(steel, none, 100.0) == "no_melt"
    assert classify_regime(steel, _pool(4 * h, 0.9 * t), 1.0) == "lack_of_fusion"
    assert classify_regime(steel, _pool(1.05 * h, 1.05 * t), 1.0) == "lack_of_fusion"
    deep = _pool(3 * h, 3 * t)
    assert classify_regime(steel, deep, 5.9) == "conduction"
    assert classify_regime(steel, deep, 6.1) == "keyhole_risk"
    assert classify_regime(steel, deep, 6.1, keyhole_threshold=10.0) == "conduction"


# --- input guards -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("P", "v", "eta"),
    [
        (0.0, 0.8, None),
        (-5.0, 0.8, None),
        (200.0, 0.0, None),
        (200.0, -1.0, None),
        (200.0, 0.8, 0.0),
        (200.0, 0.8, 1.2),
        (200.0, 0.8, -0.1),
        (math.nan, 0.8, None),
    ],
)
def test_bad_process_inputs_are_rejected(steel, P, v, eta):
    with pytest.raises(ValueError):
        melt_pool(steel, P, v, eta=eta)
    with pytest.raises(ValueError):
        temperature(steel, P, v, -1e-5, 0.0, 0.0, eta=eta)


def test_eta_of_one_is_allowed(steel):
    assert melt_pool(steel, 200.0, 0.8, eta=1.0).melted


def test_bad_material_values_are_rejected(steel):
    with pytest.raises(ValueError):
        steel.replace(eta=0.0)
    with pytest.raises(ValueError):
        steel.replace(k=-1.0)
    with pytest.raises(ValueError):
        steel.replace(T_melt=steel.T0)


def test_bad_guard_radius_and_threshold_are_rejected(steel):
    with pytest.raises(ValueError):
        melt_pool(steel, 200.0, 0.8, r_min=0.0)
    with pytest.raises(ValueError):
        classify_regime(steel, _pool(1e-4, 1e-4), 1.0, keyhole_threshold=-1.0)
