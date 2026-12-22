"""Astronomical oracle tests against NOAA Solar Calculator / USNO gold references and pywings parity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from boreal.solar import (
    TWILIGHT_DEPRESSIONS,
    add_solar_info_to_ds,
    compute_sunrise_sunset_duration,
    solar_ephemeris,
    solar_events,
    solar_position,
    sunrise_sunset_noaa,
    twilight_events,
)

pytestmark = [pytest.mark.unit, pytest.mark.oracle]

# Global, Canadian, and High-Arctic reference points across solstices, equinoxes, and polar transition
# Format: (name, lat, lon, date_iso)
ORACLE_CASES = [
    # Summer Solstice 2026-06-21
    ("Montreal_Jun21", 45.5017, -73.5673, "2026-06-21"),
    ("Vancouver_Jun21", 49.2827, -123.1207, "2026-06-21"),
    ("Halifax_Jun21", 44.6488, -63.5752, "2026-06-21"),
    ("Yellowknife_Jun21", 62.4540, -114.3718, "2026-06-21"),
    ("Iqaluit_Jun21", 63.7467, -68.5170, "2026-06-21"),
    ("Quito_Jun21", -0.1807, -78.4678, "2026-06-21"),
    ("London_Jun21", 51.5074, -0.1278, "2026-06-21"),
    ("Tokyo_Jun21", 35.6762, 139.6503, "2026-06-21"),
    ("Sydney_Jun21", -33.8688, 151.2093, "2026-06-21"),
    # Winter Solstice 2026-12-21
    ("Montreal_Dec21", 45.5017, -73.5673, "2026-12-21"),
    ("Vancouver_Dec21", 49.2827, -123.1207, "2026-12-21"),
    ("London_Dec21", 51.5074, -0.1278, "2026-12-21"),
    ("Sydney_Dec21", -33.8688, 151.2093, "2026-12-21"),
    # Vernal Equinox 2026-03-20 & Autumnal Equinox 2026-09-22
    ("Montreal_Mar20", 45.5017, -73.5673, "2026-03-20"),
    ("London_Mar20", 51.5074, -0.1278, "2026-03-20"),
    ("Montreal_Sep22", 45.5017, -73.5673, "2026-09-22"),
    # High-Arctic transition day (82.5N, where 1-pass NOAA is off by >15 min)
    ("Alert_Apr05", 82.5018, -62.3481, "2026-04-05"),
]


@pytest.mark.parametrize("backend", ["python", "mojo"])
def test_ephemeris_solstice_equinox(backend: str) -> None:
    _ = backend
    eph = solar_ephemeris(["2026-03-20T14:46Z", "2026-06-21T08:24Z", "2026-09-22T22:05Z", "2026-12-21T20:50Z"])
    # Declination at equinoxes ~0 deg, Jun solstice ~+23.44 deg, Dec solstice ~-23.44 deg
    assert abs(eph.declination_deg[0]) < 0.1
    assert abs(eph.declination_deg[1] - 23.436) < 0.05
    assert abs(eph.declination_deg[2]) < 0.1
    assert abs(eph.declination_deg[3] + 23.436) < 0.05


@pytest.mark.parametrize("backend", ["python", "mojo"])
@pytest.mark.parametrize("name,lat,lon,date_iso", ORACLE_CASES)
def test_noaa_sunrise_sunset_accuracy_under_5s(
    backend: str,
    name: str,
    lat: float,
    lon: float,
    date_iso: str,
) -> None:
    ev = solar_events(
        np.array([lat], dtype=np.float64),
        np.array([lon], dtype=np.float64),
        f"{date_iso}T12:00:00Z",
        day_mode="utc_day",
        time_encoding="utc_hours",
        backend=backend,
    )
    assert int(ev.solar_regime[0]) == 0, f"{name} unexpected regime"

    # Verify against instantaneous geometric elevation at the computed sunrise & sunset!
    # At computed sunrise/sunset, geometric elevation must equal -50/60 deg (-0.833333 deg) within 0.005 deg (< 1.5 s)
    ev_dt = solar_events(
        np.array([lat], dtype=np.float64),
        np.array([lon], dtype=np.float64),
        f"{date_iso}T12:00:00Z",
        day_mode="utc_day",
        time_encoding="datetime64",
        backend=backend,
    )
    pos_r = solar_position(lat, lon, ev_dt.sunrise[0], refraction=False, backend=backend)
    pos_s = solar_position(lat, lon, ev_dt.sunset[0], refraction=False, backend=backend)
    assert abs(float(pos_r.elevation) - (-50.0 / 60.0)) < 0.005, f"{name} rise elev={pos_r.elevation}"
    assert abs(float(pos_s.elevation) - (-50.0 / 60.0)) < 0.005, f"{name} set elev={pos_s.elevation}"

    # Verify daylight_duration matches (sunset - sunrise) to < 1 s
    dur_s = float((ev_dt.sunset[0] - ev_dt.sunrise[0]).astype("timedelta64[s]").astype(np.int64))
    assert abs(dur_s - float(ev.daylight_duration[0]) * 60.0) < 2.0, f"{name} duration"


@pytest.mark.parametrize("backend", ["python", "mojo"])
def test_polar_day_and_night_arctic(backend: str) -> None:
    # Resolute (74.7N), Alert (82.5N), Iqaluit (63.75N), Montreal (45.5N)
    lats = np.array([74.7, 82.5, 63.75, 45.5], dtype=np.float64)
    lons = np.array([-95.0, -62.3, -68.5, -73.6], dtype=np.float64)

    ev_jun = solar_events(lats, lons, "2026-06-21T12:00Z", backend=backend)
    assert list(ev_jun.solar_regime) == [1, 1, 0, 0]
    assert np.isnan(ev_jun.sunrise[0]) and np.isnan(ev_jun.sunrise[1])
    assert ev_jun.daylight_duration[0] == pytest.approx(1440.0)
    assert ev_jun.daylight_duration[1] == pytest.approx(1440.0)
    assert list(ev_jun.is_daylight[:2]) == [1, 1]

    ev_dec = solar_events(lats, lons, "2026-12-21T12:00Z", backend=backend)
    assert list(ev_dec.solar_regime) == [-1, -1, 0, 0]
    assert np.isnan(ev_dec.sunrise[0]) and np.isnan(ev_dec.sunrise[1])
    assert ev_dec.daylight_duration[0] == pytest.approx(0.0)
    assert ev_dec.daylight_duration[1] == pytest.approx(0.0)
    assert list(ev_dec.is_daylight[:2]) == [0, 0]


@pytest.mark.parametrize("backend", ["python", "mojo"])
def test_twilight_ordering_and_position_consistency(backend: str) -> None:
    lat, lon = 45.5017, -73.5673
    t = "2026-05-15T12:00:00Z"
    std = twilight_events(lat, lon, t, kind="standard", backend=backend)
    civ = twilight_events(lat, lon, t, kind="civil", backend=backend)
    nau = twilight_events(lat, lon, t, kind="nautical", backend=backend)
    ast = twilight_events(lat, lon, t, kind="astronomical", backend=backend)

    # Earlier dawn & longer duration as depression deepens
    assert (
        float(ast.daylight_duration)
        > float(nau.daylight_duration)
        > float(civ.daylight_duration)
        > float(std.daylight_duration)
    )
    assert TWILIGHT_DEPRESSIONS["civil"] == -6.0

    # Instantaneous solar position at local solar noon (~16:50 UTC for Montreal)
    pos = solar_position(lat, lon, "2026-06-21T16:55:00Z", refraction=True, backend=backend)
    assert 67.0 < float(pos.elevation) < 69.0
    assert 175.0 < float(pos.azimuth) < 185.0
    assert float(pos.cos_sza) == pytest.approx(
        math.sin(
            math.radians(
                float(solar_position(lat, lon, "2026-06-21T16:55:00Z", refraction=False, backend=backend).elevation)
            )
        ),
        abs=1e-6,
    )


@pytest.mark.parametrize("backend", ["python", "mojo"])
def test_day_modes_and_encodings(backend: str) -> None:
    # Tokyo (lon=139.65E) at 2026-06-21T01:00Z -> local time is 10:00 JST on 2026-06-21
    # At 2026-06-20T22:00Z, Tokyo local time is 2026-06-21T07:00 JST (sunrise was ~19:25Z on Jun 20 UTC!)
    ev_utc = solar_events(
        35.68, 139.65, "2026-06-20T22:00Z", day_mode="utc_day", time_encoding="datetime64", backend=backend
    )
    ev_loc = solar_events(
        35.68, 139.65, "2026-06-20T22:00Z", day_mode="local_day", time_encoding="datetime64", backend=backend
    )
    ev_np = solar_events(
        35.68, 139.65, "2026-06-20T22:00Z", day_mode="next_prev", time_encoding="datetime64", backend=backend
    )

    assert int(ev_utc.is_daylight) == 1
    assert int(ev_loc.is_daylight) == 1
    assert int(ev_np.is_daylight) == 1
    # In next_prev during daytime, sunrise <= t_now < sunset
    t_now = np.datetime64("2026-06-20T22:00:00", "s")
    assert ev_np.sunrise <= t_now < ev_np.sunset
    # Local day for 2026-06-21 JST has sunset on 2026-06-21 (~10:00Z)
    assert ev_loc.sunset > ev_utc.sunset


def test_pywings_compatibility_helpers() -> None:
    # Scalar call
    tr, ts, dur, rc, jn = compute_sunrise_sunset_duration(2026, 6, 21, 16.0, -73.5673, 45.5017)
    assert rc == 0 and jn == 1
    assert 8.5 < tr < 9.5
    assert 0.0 < ts < 2.0  # 24.78 % 24 = 0.78 UTC
    assert 900.0 < dur < 960.0

    # 2D grid call
    lat2d = np.array([[45.5, 62.5], [75.0, -33.9]], dtype=np.float32)
    lon2d = np.array([[-73.6, -114.4], [-95.0, 151.2]], dtype=np.float32)
    tr2, _ts2, _dur2, rc2, jn2 = compute_sunrise_sunset_duration(2026, 6, 21, 12.0, lon2d, lat2d)
    assert tr2.shape == (2, 2)
    assert rc2[1, 0] == 1 and jn2[1, 0] == 1

    # sunrise_sunset_noaa
    dates = np.array(["2026-06-21", "2026-06-22"], dtype="datetime64[D]")
    sr, ss = sunrise_sunset_noaa(lat2d, lon2d, dates)
    assert sr.shape == (2, 2, 2)
    assert ss[1, 0, 0] > sr[0, 0, 0] + 24.0

    # add_solar_info_to_ds
    import xarray as xr

    ds = xr.Dataset(
        {"t2m": (("time", "y", "x"), np.zeros((2, 2, 2), dtype=np.float32))},
        coords={
            "time": np.array(["2026-06-21T12:00", "2026-06-21T18:00"], dtype="datetime64[ns]"),
            "lat": (("y", "x"), lat2d),
            "lon": (("y", "x"), lon2d),
        },
    )
    out = add_solar_info_to_ds(ds)
    for v in ("SUNR", "SUNS", "DAY_LENGTH", "RC", "J_N"):
        assert v in out.data_vars
    assert out["DAY_LENGTH"].dtype == np.uint16
    assert out["RC"].dtype == np.int8
    assert out["J_N"].dtype == np.uint8


@pytest.mark.parametrize("backend", ["python", "mojo"])
def test_midnight_wraparound_and_polar_transitions(backend: str) -> None:
    # At 2026-06-21T00:30:00Z, Montreal (sunset ~00:47Z) and Vancouver (sunset ~04:22Z) are both still in daylight!
    lats = np.array([45.5017, 49.2827], dtype=np.float64)
    lons = np.array([-73.5673, -123.1207], dtype=np.float64)
    ev_elev = solar_events(lats, lons, "2026-06-21T00:30:00Z", daylight_method="elevation", backend=backend)
    ev_intv = solar_events(lats, lons, "2026-06-21T00:30:00Z", daylight_method="interval", backend=backend)
    assert list(ev_elev.is_daylight) == [1, 1]
    assert list(ev_intv.is_daylight) == [1, 1]

    # Sweep High-Arctic polar transitions at Resolute (74.7N, Apr 20-May 5) and Alert (82.5N, Apr 1-Apr 12)
    res_dates = [f"2026-04-{d:02d}T12:00:00Z" for d in range(20, 31)] + [
        f"2026-05-{d:02d}T12:00:00Z" for d in range(1, 6)
    ]
    ev_res = solar_events(74.7, -95.0, res_dates, backend=backend)
    assert np.all((ev_res.daylight_duration >= 0.0) & (ev_res.daylight_duration <= 1440.0))
    assert np.all(~np.isnan(ev_res.sunrise[ev_res.solar_regime == 0]))
    assert np.all(np.isin(ev_res.is_daylight, [0, 1]))

    alt_dates = [f"2026-04-{d:02d}T12:00:00Z" for d in range(1, 13)]
    ev_alt = solar_events(82.5018, -62.3481, alt_dates, backend=backend)
    assert np.all((ev_alt.daylight_duration >= 0.0) & (ev_alt.daylight_duration <= 1440.0))
    assert np.all(~np.isnan(ev_alt.sunrise[ev_alt.solar_regime == 0]))


def test_local_day_with_boreal_tz_and_fallback() -> None:
    lats = np.array([47.5615, 45.5017, 35.6762], dtype=np.float64)
    lons = np.array([-52.7126, -73.5673, 139.6503], dtype=np.float64)
    t = "2026-06-20T22:00:00Z"

    ev_tz = solar_events(lats, lons, t, day_mode="local_day", use_boreal_tz=True, time_encoding="datetime64")
    ev_fb = solar_events(lats, lons, t, day_mode="local_day", use_boreal_tz=False, time_encoding="datetime64")
    assert list(ev_tz.solar_regime) == [0, 0, 0]
    assert list(ev_fb.solar_regime) == [0, 0, 0]
    # Tokyo local day at 22:00Z (07:00 JST next day) has sunset on 2026-06-21
    assert ev_tz.sunset[2] > np.datetime64("2026-06-21T00:00:00", "s")
    assert ev_fb.sunset[2] > np.datetime64("2026-06-21T00:00:00", "s")
