"""Mojo vs pure-NumPy parity tests for float32 and float64 across global & polar grids."""

from __future__ import annotations

import numpy as np
import pytest

from boreal.solar import available_mojo, solar_events, solar_position

pytestmark = [pytest.mark.unit]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("day_mode", ["utc_day", "local_day", "next_prev"])
def test_mojo_vs_python_events_parity(dtype: type, day_mode: str) -> None:
    if not available_mojo():
        pytest.skip("Mojo kernels not available")

    lats = np.array([-85.0, -66.5, -33.9, 0.0, 45.5, 66.5, 74.7, 89.9, np.nan], dtype=dtype)
    lons = np.array([-179.9, -123.1, 151.2, -78.5, -73.6, 200.0, -95.0, 0.0, -70.0], dtype=dtype)
    times = ["2026-03-20T06:00Z", "2026-06-21T18:00Z", "2026-12-21T00:30Z"]

    ev_m = solar_events(lats, lons, times, day_mode=day_mode, use_boreal_tz=False, backend="mojo")
    ev_p = solar_events(lats, lons, times, day_mode=day_mode, use_boreal_tz=False, backend="python")

    assert ev_m.sunrise.dtype == ev_p.sunrise.dtype == np.dtype(dtype)
    assert ev_m.daylight_duration.dtype == ev_p.daylight_duration.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(ev_m.solar_regime, ev_p.solar_regime)
    np.testing.assert_array_equal(ev_m.is_daylight, ev_p.is_daylight)

    tol = 1e-4 if dtype == np.float32 else 1e-10
    np.testing.assert_allclose(ev_m.daylight_duration, ev_p.daylight_duration, atol=tol, equal_nan=True)
    # Circular wraparound safe check for sunrise/sunset in [0, 24)
    for arr_m, arr_p in ((ev_m.sunrise, ev_p.sunrise), (ev_m.sunset, ev_p.sunset)):
        nan_m = np.isnan(arr_m)
        nan_p = np.isnan(arr_p)
        np.testing.assert_array_equal(nan_m, nan_p)
        v = ~nan_m
        diff = np.abs(((arr_m[v] - arr_p[v] + 12.0) % 24.0) - 12.0)
        assert np.all(diff < tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mojo_vs_python_position_parity(dtype: type) -> None:
    if not available_mojo():
        pytest.skip("Mojo kernels not available")

    rng = np.random.default_rng(42)
    lats = rng.uniform(-89.5, 89.5, size=(32, 64)).astype(dtype)
    lons = rng.uniform(-180.0, 360.0, size=(32, 64)).astype(dtype)
    lats[0, 0] = np.nan
    times = ["2026-01-15T03:00Z", "2026-07-15T15:30Z"]

    pm = solar_position(lats, lons, times, backend="mojo")
    pp = solar_position(lats, lons, times, backend="python")

    assert pm.elevation.dtype == pp.elevation.dtype == np.dtype(dtype)
    tol = 2e-4 if dtype == np.float32 else 1e-10
    np.testing.assert_allclose(pm.elevation, pp.elevation, atol=tol, equal_nan=True)
    np.testing.assert_allclose(pm.cos_sza, pp.cos_sza, atol=tol, equal_nan=True)
    np.testing.assert_array_equal(pm.is_daylight, pp.is_daylight)
    # Azimuth circular diff
    v = ~np.isnan(pm.azimuth)
    adiff = np.abs(((pm.azimuth[v] - pp.azimuth[v] + 180.0) % 360.0) - 180.0)
    assert np.all(adiff < tol)
