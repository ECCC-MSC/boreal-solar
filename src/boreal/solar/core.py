"""Core solar ephemeris, position, sunrise/sunset, twilight, and pywings compatibility."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal

import numpy as np

from boreal.solar._fallback import solar_events_py, solar_position_py
from boreal.solar._mojo import available as available_mojo
from boreal.solar._mojo import kernels as mojo_kernels
from boreal.solar.ephemeris import SolarEphemeris, build_daily_ephemeris_lut, compute_ephemeris

BackendName = Literal["auto", "mojo", "python"]
DayMode = Literal["utc_day", "local_day", "next_prev"]
TimeEncoding = Literal["utc_hours", "continuous_hours", "datetime64"]
DurationUnits = Literal["minutes", "hours", "seconds"]
DaylightMethod = Literal["elevation", "interval"]

TWILIGHT_DEPRESSIONS: dict[str, float] = {
    "standard": -50.0 / 60.0,
    "civil": -6.0,
    "nautical": -12.0,
    "astronomical": -18.0,
}

_DAY_MODE_MAP: dict[str, int] = {"utc_day": 0, "local_day": 1, "next_prev": 2}
_TIME_ENC_MAP: dict[str, int] = {"utc_hours": 0, "continuous_hours": 1, "datetime64": 2}
_DAYLIGHT_MAP: dict[str, int] = {"elevation": 0, "interval": 1}
_DUR_SCALE_MAP: dict[str, float] = {"hours": 1.0, "minutes": 60.0, "seconds": 3600.0}
_INT64_MIN = np.iinfo(np.int64).min


@dataclass(frozen=True, slots=True)
class SolarPosition:
    """Instantaneous solar geometry."""

    elevation: np.ndarray
    azimuth: np.ndarray
    cos_sza: np.ndarray
    is_daylight: np.ndarray


@dataclass(frozen=True, slots=True)
class SolarEvents:
    """Sunrise, sunset, daylight duration, solar regime, and daylight mask."""

    sunrise: np.ndarray
    sunset: np.ndarray
    daylight_duration: np.ndarray
    solar_regime: np.ndarray
    is_daylight: np.ndarray


def _use_mojo(backend: BackendName) -> bool:
    if backend == "python":
        return False
    if backend == "mojo":
        if not available_mojo():
            raise RuntimeError("Mojo backend requested but boreal_solar_kernels is unavailable")
        return True
    if backend == "auto":
        return available_mojo()
    raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'mojo', or 'python'")


def _resolve_depression(depression: float | str) -> float:
    if isinstance(depression, str):
        key = depression.lower().strip()
        if key not in TWILIGHT_DEPRESSIONS:
            raise ValueError(
                f"Unknown twilight kind {depression!r}; expected one of {tuple(TWILIGHT_DEPRESSIONS)} or float"
            )
        return TWILIGHT_DEPRESSIONS[key]
    return float(depression)


def _to_unix_seconds_one(val: Any) -> int:
    if isinstance(val, np.datetime64):
        return int(val.astype("datetime64[s]").astype("int64"))
    if isinstance(val, datetime):
        dt = val.astimezone(UTC) if val.tzinfo is not None else val.replace(tzinfo=UTC)
        return round(dt.timestamp())
    if isinstance(val, date):
        dt = datetime(val.year, val.month, val.day, tzinfo=UTC)
        return round(dt.timestamp())
    if isinstance(val, str):
        s = val.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        return round(dt.timestamp())
    to_py = getattr(val, "to_pydatetime", None)
    if callable(to_py):
        dt = to_py()
        if isinstance(dt, datetime):
            dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
            return round(dt.timestamp())
    raise TypeError(f"Unsupported timestamp value: {val!r}")


def _normalize_times_sec(valid_times: Any) -> tuple[np.ndarray, bool]:
    if isinstance(valid_times, (datetime, date, np.datetime64, str)):
        return np.array([_to_unix_seconds_one(valid_times)], dtype=np.int64), True
    if isinstance(valid_times, np.ndarray) and valid_times.ndim == 0:
        return np.array([_to_unix_seconds_one(valid_times.item())], dtype=np.int64), True
    if isinstance(valid_times, np.ndarray) and np.issubdtype(valid_times.dtype, np.datetime64):
        if valid_times.size == 0:
            raise ValueError("valid_times cannot be empty")
        return np.ascontiguousarray(valid_times.astype("datetime64[s]").astype("int64").reshape(-1)), False
    if isinstance(valid_times, (Sequence, np.ndarray)):
        seq = list(valid_times)
        if not seq:
            raise ValueError("valid_times cannot be empty")
        return np.array([_to_unix_seconds_one(t) for t in seq], dtype=np.int64), False
    raise TypeError(f"Unsupported valid_times type: {type(valid_times)!r}")


def _prepare_coords(lat: Any, lon: Any) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], np.dtype]:
    lat_arr = np.asarray(lat)
    lon_arr = np.asarray(lon)
    if lat_arr.shape != lon_arr.shape:
        lat_arr, lon_arr = np.broadcast_arrays(lat_arr, lon_arr)
    out_dtype = (
        np.dtype(np.float32) if (lat_arr.dtype == np.float32 and lon_arr.dtype == np.float32) else np.dtype(np.float64)
    )
    shape = lat_arr.shape
    lat_1d = np.ascontiguousarray(lat_arr.reshape(-1), dtype=out_dtype)
    lon_1d = np.ascontiguousarray(lon_arr.reshape(-1), dtype=out_dtype)
    return lat_1d, lon_1d, shape, out_dtype


def _resolve_tz_offsets(
    lat_1d: np.ndarray,
    lon_1d: np.ndarray,
    t_utc_sec: np.ndarray,
    tz_offsets: Any,
    use_boreal_tz: bool,
) -> np.ndarray:
    if tz_offsets is not None:
        arr = np.asarray(tz_offsets, dtype=np.float64).reshape(-1)
        if arr.size == 1:
            return np.full(lat_1d.size, float(arr[0]), dtype=np.float64)
        if arr.size != lat_1d.size:
            raise ValueError(f"tz_offsets size {arr.size} != coordinate size {lat_1d.size}")
        return np.ascontiguousarray(arr, dtype=np.float64)

    if use_boreal_tz:
        try:
            btz = importlib.import_module("boreal.tz")
            zidx = btz.lookup_zones(lat_1d, lon_1d)
            ref_dt = datetime.fromtimestamp(float(t_utc_sec[0]), tz=UTC)
            off = np.asarray(btz.offsets_from_zones(zidx, ref_dt, units="hours"), dtype=np.float64).reshape(-1)
            # Fill ocean/unassigned NaNs with nautical solar longitude offset
            nan_mask = np.isnan(off)
            if np.any(nan_mask):
                lon_w = lon_1d[nan_mask].astype(np.float64)
                lon_w = lon_w - 360.0 * np.floor((lon_w + 180.0) / 360.0)
                off[nan_mask] = np.round(lon_w / 15.0)
            return np.ascontiguousarray(off, dtype=np.float64)
        except Exception:
            pass

    lon64 = lon_1d.astype(np.float64)
    lon_w = lon64 - 360.0 * np.floor((lon64 + 180.0) / 360.0)
    return np.ascontiguousarray(np.round(lon_w / 15.0), dtype=np.float64)


def solar_ephemeris(valid_times: Any) -> SolarEphemeris:
    """Compute time-only Meeus / NOAA solar ephemeris for UTC timestamps."""
    t_sec, _ = _normalize_times_sec(valid_times)
    return compute_ephemeris(t_sec.astype(np.float64))


def solar_position(
    lat: Any,
    lon: Any,
    valid_times: Any,
    *,
    refraction: bool = True,
    depression: float | str = -50.0 / 60.0,
    backend: BackendName = "auto",
) -> SolarPosition:
    """Compute instantaneous solar elevation, azimuth, cos_sza, and is_daylight."""
    lat_1d, lon_1d, spatial_shape, out_dtype = _prepare_coords(lat, lon)
    t_sec, is_scalar_time = _normalize_times_sec(valid_times)
    dep_deg = _resolve_depression(depression)

    eph = compute_ephemeris(t_sec.astype(np.float64))
    gast_ra = np.ascontiguousarray(eph.gast_deg - eph.ra_deg, dtype=np.float64)
    sdec = np.ascontiguousarray(eph.sin_dec, dtype=np.float64)
    cdec = np.ascontiguousarray(eph.cos_dec, dtype=np.float64)

    n_pts = lat_1d.size
    n_times = t_sec.size
    use_mojo = _use_mojo(backend)

    if use_mojo and n_pts > 0 and n_times > 0:
        mod = mojo_kernels()
        assert mod is not None
        elev_flat = np.empty(n_times * n_pts, dtype=out_dtype)
        azim_flat = np.empty(n_times * n_pts, dtype=out_dtype)
        csza_flat = np.empty(n_times * n_pts, dtype=out_dtype)
        day_flat = np.empty(n_times * n_pts, dtype=np.uint8)
        fn = mod.solar_position_f32 if out_dtype == np.float32 else mod.solar_position_f64
        fn(
            lat_1d,
            lon_1d,
            sdec,
            cdec,
            gast_ra,
            elev_flat,
            azim_flat,
            csza_flat,
            day_flat,
            n_times,
            1 if refraction else 0,
            dep_deg,
        )
        elev = elev_flat.reshape((n_times, n_pts))
        azim = azim_flat.reshape((n_times, n_pts))
        csza = csza_flat.reshape((n_times, n_pts))
        is_day = day_flat.reshape((n_times, n_pts))
    else:
        elev, azim, csza, is_day = solar_position_py(
            lat_1d,
            lon_1d,
            sdec,
            cdec,
            gast_ra,
            refraction=refraction,
            depression_deg=dep_deg,
            out_dtype=out_dtype,
        )

    out_shape = spatial_shape if is_scalar_time else (n_times, *spatial_shape)
    return SolarPosition(
        elevation=elev.reshape(out_shape),
        azimuth=azim.reshape(out_shape),
        cos_sza=csza.reshape(out_shape),
        is_daylight=is_day.reshape(out_shape),
    )


def solar_events(
    lat: Any,
    lon: Any,
    valid_times: Any,
    *,
    depression: float | str = -50.0 / 60.0,
    day_mode: DayMode = "utc_day",
    time_encoding: TimeEncoding = "utc_hours",
    duration_units: DurationUnits = "minutes",
    tz_offsets: Any = None,
    use_boreal_tz: bool = True,
    daylight_method: DaylightMethod = "elevation",
    dynamic_semidiameter: bool = False,
    backend: BackendName = "auto",
) -> SolarEvents:
    """Compute refined sunrise, sunset, daylight duration, solar regime, and daylight mask."""
    if day_mode not in _DAY_MODE_MAP:
        raise ValueError(f"Unknown day_mode {day_mode!r}; expected {tuple(_DAY_MODE_MAP)}")
    if time_encoding not in _TIME_ENC_MAP:
        raise ValueError(f"Unknown time_encoding {time_encoding!r}; expected {tuple(_TIME_ENC_MAP)}")
    if duration_units not in _DUR_SCALE_MAP:
        raise ValueError(f"Unknown duration_units {duration_units!r}; expected {tuple(_DUR_SCALE_MAP)}")
    if daylight_method not in _DAYLIGHT_MAP:
        raise ValueError(f"Unknown daylight_method {daylight_method!r}; expected {tuple(_DAYLIGHT_MAP)}")

    dep_deg = _resolve_depression(depression)
    lat_1d, lon_1d, spatial_shape, out_dtype = _prepare_coords(lat, lon)
    t_sec, is_scalar_time = _normalize_times_sec(valid_times)

    n_pts = lat_1d.size
    n_times = t_sec.size

    # Contiguous UTC epoch days with +-1 day padding for local_day and next_prev
    utc_epoch_days = np.floor_divide(t_sec, 86400)
    day_min = int(np.min(utc_epoch_days)) - 1
    day_max = int(np.max(utc_epoch_days)) + 1
    all_days = np.arange(day_min, day_max + 1, dtype=np.int64)
    day_mid_sec = np.ascontiguousarray(all_days * 86400, dtype=np.int64)
    t_day_idx = np.ascontiguousarray((utc_epoch_days - day_min).astype(np.int32))
    ref_midnight_sec = int(utc_epoch_days[0]) * 86400

    lut_sdec, lut_cdec, lut_eot, lut_sd = build_daily_ephemeris_lut(day_mid_sec)

    inst_eph = compute_ephemeris(t_sec.astype(np.float64))
    inst_sdec = np.ascontiguousarray(inst_eph.sin_dec, dtype=np.float64)
    inst_cdec = np.ascontiguousarray(inst_eph.cos_dec, dtype=np.float64)
    inst_gra = np.ascontiguousarray(inst_eph.gast_deg - inst_eph.ra_deg, dtype=np.float64)

    if day_mode == "local_day":
        tz_off_1d = _resolve_tz_offsets(lat_1d, lon_1d, t_sec, tz_offsets, use_boreal_tz)
    else:
        tz_off_1d = np.zeros(max(1, n_pts), dtype=np.float64)

    dm_int = _DAY_MODE_MAP[day_mode]
    te_int = _TIME_ENC_MAP[time_encoding]
    dl_int = _DAYLIGHT_MAP[daylight_method]
    dur_scale = _DUR_SCALE_MAP[duration_units]
    use_mojo = _use_mojo(backend)

    if use_mojo and n_pts > 0 and n_times > 0:
        mod = mojo_kernels()
        assert mod is not None
        if te_int == 2:
            out_rf = np.empty(1, dtype=out_dtype)
            out_sf = np.empty(1, dtype=out_dtype)
            out_ri = np.empty(n_times * n_pts, dtype=np.int64)
            out_si = np.empty(n_times * n_pts, dtype=np.int64)
        else:
            out_rf = np.empty(n_times * n_pts, dtype=out_dtype)
            out_sf = np.empty(n_times * n_pts, dtype=out_dtype)
            out_ri = np.empty(1, dtype=np.int64)
            out_si = np.empty(1, dtype=np.int64)

        out_dur = np.empty(n_times * n_pts, dtype=out_dtype)
        out_reg = np.empty(n_times * n_pts, dtype=np.int8)
        out_day = np.empty(n_times * n_pts, dtype=np.uint8)

        fn = mod.solar_events_f32 if out_dtype == np.float32 else mod.solar_events_f64
        fn(
            lat_1d,
            lon_1d,
            tz_off_1d,
            lut_sdec.reshape(-1),
            lut_cdec.reshape(-1),
            lut_eot.reshape(-1),
            lut_sd.reshape(-1),
            day_mid_sec,
            t_sec,
            t_day_idx,
            inst_sdec,
            inst_cdec,
            inst_gra,
            out_rf,
            out_sf,
            out_ri,
            out_si,
            out_dur,
            out_reg,
            out_day,
            n_pts,
            n_times,
            day_mid_sec.size,
            dm_int,
            te_int,
            dl_int,
            dep_deg,
            1 if dynamic_semidiameter else 0,
            dur_scale,
            ref_midnight_sec,
        )
        rise_arr = (out_ri if te_int == 2 else out_rf).reshape((n_times, n_pts))
        set_arr = (out_si if te_int == 2 else out_sf).reshape((n_times, n_pts))
        dur_arr = out_dur.reshape((n_times, n_pts))
        reg_arr = out_reg.reshape((n_times, n_pts))
        day_arr = out_day.reshape((n_times, n_pts))
    else:
        rise_arr, set_arr, dur_arr, reg_arr, day_arr = solar_events_py(
            lat_1d,
            lon_1d,
            tz_off_1d,
            lut_sdec,
            lut_cdec,
            lut_eot,
            lut_sd,
            day_mid_sec,
            t_sec,
            t_day_idx,
            inst_sdec,
            inst_cdec,
            inst_gra,
            day_mode=dm_int,
            time_encoding=te_int,
            daylight_method=dl_int,
            depression_deg=dep_deg,
            dynamic_sd=dynamic_semidiameter,
            duration_scale=dur_scale,
            ref_midnight_sec=ref_midnight_sec,
            out_dtype=out_dtype,
        )

    if te_int == 2:
        rise_arr = rise_arr.view("datetime64[s]")
        set_arr = set_arr.view("datetime64[s]")

    out_shape = spatial_shape if is_scalar_time else (n_times, *spatial_shape)
    return SolarEvents(
        sunrise=rise_arr.reshape(out_shape),
        sunset=set_arr.reshape(out_shape),
        daylight_duration=dur_arr.reshape(out_shape),
        solar_regime=reg_arr.reshape(out_shape),
        is_daylight=day_arr.reshape(out_shape),
    )


def twilight_events(
    lat: Any,
    lon: Any,
    valid_times: Any,
    *,
    kind: Literal["civil", "nautical", "astronomical", "standard"] | float = "civil",
    day_mode: DayMode = "utc_day",
    time_encoding: TimeEncoding = "utc_hours",
    duration_units: DurationUnits = "minutes",
    tz_offsets: Any = None,
    use_boreal_tz: bool = True,
    backend: BackendName = "auto",
) -> SolarEvents:
    """Compute twilight begin/end, duration, regime, and mask for a twilight depression angle."""
    return solar_events(
        lat,
        lon,
        valid_times,
        depression=kind,
        day_mode=day_mode,
        time_encoding=time_encoding,
        duration_units=duration_units,
        tz_offsets=tz_offsets,
        use_boreal_tz=use_boreal_tz,
        backend=backend,
    )


def compute_sunrise_sunset_duration(
    year: int | None = None,
    month: int | None = None,
    day: int | None = None,
    hour_utc: float | None = None,
    lon2d: Any = None,
    lat2d: Any = None,
    altit: float = -35.0 / 60.0,
    upper_limb: bool = True,
    *,
    backend: BackendName = "auto",
) -> tuple[Any, Any, Any, Any, Any]:
    """Drop-in replacement for ``pywings.pymeticons.meticons.compute_sunrise_sunset_duration``."""
    if None in (year, month, day, hour_utc):
        raise ValueError("The parameters year, month, day and hour_utc must be defined")
    if lat2d is None or lon2d is None:
        raise ValueError("The parameters lat2d and lon2d must be defined")

    assert year is not None and month is not None and day is not None and hour_utc is not None
    sec_in_day = round(float(hour_utc) * 3600.0)
    dt_base = datetime(int(year), int(month), int(day), tzinfo=UTC)
    dt_valid = datetime.fromtimestamp(dt_base.timestamp() + sec_in_day, tz=UTC)

    is_scalar = np.ndim(lat2d) == 0 and np.ndim(lon2d) == 0
    dep = float(altit) - (0.2665638888888889 if upper_limb else 0.0)
    ev = solar_events(
        lat2d,
        lon2d,
        dt_valid,
        depression=dep,
        day_mode="utc_day",
        time_encoding="utc_hours",
        duration_units="minutes",
        dynamic_semidiameter=upper_limb,
        backend=backend,
    )
    if is_scalar:
        return (
            float(ev.sunrise.item()),
            float(ev.sunset.item()),
            float(ev.daylight_duration.item()),
            int(ev.solar_regime.item()),
            int(ev.is_daylight.item()),
        )
    return ev.sunrise, ev.sunset, ev.daylight_duration, ev.solar_regime, ev.is_daylight


def sunrise_sunset_noaa(
    y: Any,
    x: Any,
    dates: Any,
    *,
    backend: BackendName = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Drop-in replacement for ``pywings.pymeticons.meticons.sunrise_sunset_noaa``."""
    y_arr = np.asarray(y)
    x_arr = np.asarray(x)
    is_scalar_spatial = y_arr.ndim == 0 and x_arr.ndim == 0

    dates_arr = np.asarray(dates, dtype="datetime64[D]")
    scalar_date = dates_arr.ndim == 0
    dates_1d = np.atleast_1d(dates_arr)

    ev = solar_events(
        y_arr,
        x_arr,
        dates_1d,
        depression=-50.0 / 60.0,
        day_mode="utc_day",
        time_encoding="continuous_hours",
        backend=backend,
    )
    sunrise_utc = ev.sunrise
    sunset_utc = ev.sunset
    if is_scalar_spatial and scalar_date:
        return sunrise_utc.squeeze(), sunset_utc.squeeze()
    if is_scalar_spatial:
        return sunrise_utc.reshape(dates_1d.shape), sunset_utc.reshape(dates_1d.shape)
    return sunrise_utc, sunset_utc
