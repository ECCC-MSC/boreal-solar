"""Xarray, aether, Dask, and boreal-io / FST integration for ``boreal.solar``."""

from __future__ import annotations

import importlib
import itertools
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

from boreal.solar.core import (
    BackendName,
    DaylightMethod,
    DayMode,
    DurationUnits,
    TimeEncoding,
    _normalize_times_sec,
    solar_events,
    solar_position,
)

NamingMode = Literal["cf", "pywings"]

_LAT_NAMES = ("lat", "latitude", "nav_lat")
_LON_NAMES = ("lon", "longitude", "nav_lon")
_TIME_NAMES = ("valid_time", "time")

_EVENT_VARS = ("sunrise", "sunset", "daylight_duration", "solar_regime", "is_daylight")
_POS_VARS = ("solar_elevation", "solar_azimuth", "cos_sza")
_ALL_VARS = (*_EVENT_VARS, *_POS_VARS)

_PYWINGS_NAME_MAP: dict[str, str] = {
    "sunrise": "SUNR",
    "sunset": "SUNS",
    "daylight_duration": "DAY_LENGTH",
    "solar_regime": "RC",
    "is_daylight": "J_N",
    "solar_elevation": "SELV",
    "solar_azimuth": "SAZM",
    "cos_sza": "CX",
}

_CANONICAL_FROM_ALIAS: dict[str, str] = {
    **{k: k for k in _ALL_VARS},
    **{v: k for k, v in _PYWINGS_NAME_MAP.items()},
    "DAYL": "daylight_duration",
    "SLRG": "solar_regime",
    "CSZA": "cos_sza",
}

_FST_NOMVAR_MAP: dict[str, str] = {
    "sunrise": "SUNR",
    "sunset": "SUNS",
    "daylight_duration": "DAYL",
    "solar_regime": "SLRG",
    "is_daylight": "J_N",
    "solar_elevation": "SELV",
    "solar_azimuth": "SAZM",
    "cos_sza": "CX",
}


def _find_coord(obj: xr.Dataset | xr.DataArray, candidates: tuple[str, ...]) -> xr.DataArray | None:
    for name in candidates:
        if name in obj.coords:
            return obj.coords[name]
    if isinstance(obj, xr.Dataset):
        for name in candidates:
            if name in obj.data_vars:
                return obj.data_vars[name]
    return None


def _preserve_float_dtype(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.float32:
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _extract_lonlat(
    obj: Any,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], dict[str, xr.DataArray]]:
    """Return ``(lat_arr, lon_arr, spatial_dims, spatial_coords)``."""
    if isinstance(obj, tuple) and len(obj) == 2:
        lat = _preserve_float_dtype(np.asarray(obj[0]))
        lon = _preserve_float_dtype(np.asarray(obj[1]))
        if lat.shape != lon.shape:
            lat, lon = np.broadcast_arrays(lat, lon)
        dims = tuple(f"dim_{i}" for i in range(lat.ndim)) if lat.ndim != 2 else ("y", "x")
        return lat, lon, dims, {}

    if hasattr(obj, "lat") and hasattr(obj, "lon") and not isinstance(obj, (xr.Dataset, xr.DataArray)):
        lat = _preserve_float_dtype(np.asarray(obj.lat))
        lon = _preserve_float_dtype(np.asarray(obj.lon))
        dims = ("y", "x") if lat.ndim == 2 else tuple(f"dim_{i}" for i in range(lat.ndim))
        return lat, lon, dims, {}

    if not isinstance(obj, (xr.Dataset, xr.DataArray)):
        raise TypeError(f"Expected xr.Dataset, xr.DataArray, Grid, or (lat, lon) tuple; got {type(obj)!r}")

    lat_da = _find_coord(obj, _LAT_NAMES)
    lon_da = _find_coord(obj, _LON_NAMES)

    if lat_da is not None and lon_da is not None:
        if lat_da.ndim >= 2 and lon_da.ndim == lat_da.ndim and lat_da.dims == lon_da.dims:
            coords = {k: obj.coords[k] for k in obj.coords if set(obj.coords[k].dims).issubset(set(lat_da.dims))}
            return (
                _preserve_float_dtype(np.asarray(lat_da.values)),
                _preserve_float_dtype(np.asarray(lon_da.values)),
                tuple(str(d) for d in lat_da.dims),
                coords,
            )
        if lat_da.ndim == 1 and lon_da.ndim == 1:
            if lat_da.dims == lon_da.dims:
                dims = (str(lat_da.dims[0]),)
                return (
                    _preserve_float_dtype(np.asarray(lat_da.values)),
                    _preserve_float_dtype(np.asarray(lon_da.values)),
                    dims,
                    {dims[0]: lat_da},
                )
            lon_raw = _preserve_float_dtype(np.asarray(lon_da.values))
            lat_raw = _preserve_float_dtype(np.asarray(lat_da.values))
            lon_2d, lat_2d = np.meshgrid(lon_raw, lat_raw, indexing="xy")
            dims = (str(lat_da.dims[0]), str(lon_da.dims[0]))
            coords = {dims[0]: lat_da, dims[1]: lon_da}
            return lat_2d, lon_2d, dims, coords

    if isinstance(obj, xr.Dataset):
        try:
            aether_grid_mod = importlib.import_module("aether.grid")
            grid = aether_grid_mod.Grid.from_dataset(obj)
            lat = _preserve_float_dtype(np.asarray(grid.lat))
            lon = _preserve_float_dtype(np.asarray(grid.lon))
            spatial_dims: tuple[str, ...] = ("y", "x")
            for dv in obj.data_vars.values():
                if dv.ndim >= 2 and dv.shape[-2:] == lat.shape:
                    spatial_dims = tuple(str(d) for d in dv.dims[-2:])
                    break
            coords = {k: obj.coords[k] for k in obj.coords if set(obj.coords[k].dims).issubset(set(spatial_dims))}
            return lat, lon, spatial_dims, coords
        except Exception:
            pass

    raise ValueError("Could not extract lat/lon coordinates from input object")


def _decode_fst_datev(datev_int: int) -> datetime | None:
    try:
        dates_mod = importlib.import_module("boreal.io.fst.dates")
        tdate, _ = dates_mod._stamp_to_true(int(datev_int))
        return datetime(1980, 1, 1, tzinfo=UTC) + timedelta(seconds=int(tdate) * 5)
    except Exception:
        return None


def _extract_times_from_ds(
    obj: xr.Dataset | xr.DataArray,
    valid_time: Any,
) -> tuple[np.ndarray, str | None, xr.DataArray | None, bool]:
    if valid_time is not None:
        t_sec, is_scalar = _normalize_times_sec(valid_time)
        return t_sec, (None if is_scalar else "time"), None, is_scalar

    for tname in _TIME_NAMES:
        if tname in obj.coords or (isinstance(obj, xr.Dataset) and tname in obj.data_vars):
            t_da = obj[tname]
            vals = t_da.values
            if t_da.ndim == 0 or np.ndim(vals) == 0:
                t_sec, _ = _normalize_times_sec(vals.item() if hasattr(vals, "item") else vals)
                return t_sec, None, t_da, True
            t_sec, _ = _normalize_times_sec(vals)
            return t_sec, str(t_da.dims[0]), t_da, False

    for attr_name in ("valid_time", "date_of_validity"):
        if attr_name in obj.attrs:
            t_sec, is_scalar = _normalize_times_sec(obj.attrs[attr_name])
            return t_sec, (None if is_scalar else "time"), None, is_scalar

    if "fst_datev" in obj.attrs:
        dt = _decode_fst_datev(int(obj.attrs["fst_datev"]))
        if dt is not None:
            t_sec, _ = _normalize_times_sec(dt)
            return t_sec, None, None, True

    raise ValueError("valid_time is required when Dataset/DataArray has no time/valid_time coordinate or fst_datev")


def _template_var(obj: Any, skip_names: set[str]) -> xr.DataArray | None:
    if isinstance(obj, xr.DataArray):
        return obj
    if isinstance(obj, xr.Dataset):
        for vname, dv in obj.data_vars.items():
            if str(vname) not in skip_names and dv.ndim >= 2:
                return dv
    return None


def _template_grid_attrs(
    obj: Any,
    spatial_dims: tuple[str, ...],
    spatial_coords: dict[str, xr.DataArray],
    skip_names: set[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, xr.Dataset):
        for vname, dv in obj.data_vars.items():
            if str(vname) in skip_names:
                continue
            for k in (
                "grid_mapping",
                "coordinates",
                "fst_grtyp",
                "fst_ig1",
                "fst_ig2",
                "fst_ig3",
                "fst_ig4",
                "fst_etiket",
            ):
                if k in dv.attrs:
                    out[k] = dv.attrs[k]
            if out:
                break
        if "grid_mapping" not in out:
            for gm_name in ("rotated_pole_grid", "latitude_longitude_grid", "crs", "spatial_ref"):
                if gm_name in obj.data_vars or gm_name in obj.coords:
                    out["grid_mapping"] = gm_name
                    break
        if "fst_grtyp" not in out and "grtyp" in obj.attrs:
            out["fst_grtyp"] = obj.attrs["grtyp"]
    elif hasattr(obj, "grtyp") and not isinstance(obj, (xr.Dataset, xr.DataArray)):
        out["fst_grtyp"] = str(obj.grtyp)
        grid_attrs = getattr(obj, "attrs", {}) or {}
        for k in ("ig1", "ig2", "ig3", "ig4"):
            if k in grid_attrs:
                out[f"fst_{k}"] = int(grid_attrs[k])

    if (
        "coordinates" not in out
        and len(spatial_dims) >= 2
        and "lat" in spatial_coords
        and "lon" in spatial_coords
        and spatial_coords["lat"].ndim >= 2
    ):
        out["coordinates"] = "lat lon"
    return out


def _split_chunks(size: int, chunk_size: int) -> tuple[int, ...]:
    if chunk_size <= 0 or chunk_size >= size:
        return (size,)
    n_full, rem = divmod(size, chunk_size)
    parts = [chunk_size] * n_full
    if rem:
        parts.append(rem)
    return tuple(parts)


def _resolve_dask_chunks(
    obj: Any,
    dims: tuple[str, ...],
    shape: tuple[int, ...],
    chunks: Any,
    skip_names: set[str],
) -> tuple[tuple[int, ...], ...] | None:
    if chunks is None or chunks is False:
        return None
    if chunks == "auto":
        tmpl = _template_var(obj, skip_names)
        if tmpl is None or tmpl.chunks is None:
            return None
        dim_to_chunks = dict(zip(tmpl.dims, tmpl.chunks, strict=True))
        if all(d in dim_to_chunks for d in dims):
            return tuple(dim_to_chunks[d] for d in dims)
        return None
    if isinstance(chunks, dict):
        return tuple(_split_chunks(sz, chunks.get(d, sz)) for d, sz in zip(dims, shape, strict=True))
    if isinstance(chunks, (tuple, list)) and len(chunks) == len(dims):
        return tuple(
            tuple(c) if isinstance(c, (tuple, list)) else _split_chunks(sz, int(c))
            for sz, c in zip(shape, chunks, strict=True)
        )
    return None


def _normalize_variables(variables: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(variables, str):
        key = variables.lower().strip()
        if key == "all":
            return _ALL_VARS
        if key == "events":
            return _EVENT_VARS
        if key == "position":
            return _POS_VARS
        variables = (variables,)

    out: list[str] = []
    seen: set[str] = set()
    for v in variables:
        canon = _CANONICAL_FROM_ALIAS.get(v) or _CANONICAL_FROM_ALIAS.get(v.lower())
        if canon is None:
            raise ValueError(f"Unknown solar variable {v!r}; expected one of {_ALL_VARS}")
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    if not out:
        raise ValueError("variables cannot be empty")
    return tuple(out)


def _var_attrs(
    canon: str,
    *,
    time_encoding: TimeEncoding,
    duration_units: DurationUnits,
    refraction: bool,
    depression: float | str,
    day_mode: DayMode,
    grid_attrs: dict[str, Any],
) -> dict[str, Any]:
    nomvar = _FST_NOMVAR_MAP[canon]
    base: dict[str, Any] = {
        "fst_nomvar": nomvar,
        "fst_typvar": "P",
        "fst_datyp": 1,
        "fst_nbits": 16,
        "fst_ip1": 0,
        "fst_etiket": "SOLAR",
    }
    if canon == "sunrise":
        base.update(
            {
                "long_name": "Sunrise time (UTC)",
                "opendata_name": "SunriseTimeUTC",
                "day_mode": day_mode,
                "solar_depression": str(depression),
            }
        )
        if time_encoding != "datetime64":
            base["units"] = "h"
    elif canon == "sunset":
        base.update(
            {
                "long_name": "Sunset time (UTC)",
                "opendata_name": "SunsetTimeUTC",
                "day_mode": day_mode,
                "solar_depression": str(depression),
            }
        )
        if time_encoding != "datetime64":
            base["units"] = "h"
    elif canon == "daylight_duration":
        u_map = {"minutes": "min", "hours": "h", "seconds": "s"}
        base.update(
            {
                "long_name": "Daylight duration",
                "units": u_map[duration_units],
                "opendata_name": "DaylightDuration",
            }
        )
    elif canon == "solar_regime":
        base.update(
            {
                "long_name": "Diurnal solar regime",
                "units": "1",
                "flag_values": np.array([-1, 0, 1], dtype=np.int8),
                "flag_meanings": "polar_night normal_daylight_cycle polar_day",
                "opendata_name": "SolarRegime",
                "fst_datyp": 2,
                "fst_nbits": 8,
            }
        )
    elif canon == "is_daylight":
        base.update(
            {
                "long_name": "Daylight mask",
                "units": "1",
                "flag_values": np.array([0, 1], dtype=np.uint8),
                "flag_meanings": "night day",
                "opendata_name": "IsDaylight",
                "fst_datyp": 2,
                "fst_nbits": 8,
            }
        )
    elif canon == "solar_elevation":
        base.update(
            {
                "long_name": "Solar elevation angle",
                "standard_name": "solar_elevation_angle",
                "units": "degree",
                "refraction_corrected": int(refraction),
                "opendata_name": "SolarElevationAngle",
            }
        )
    elif canon == "solar_azimuth":
        base.update(
            {
                "long_name": "Solar azimuth angle",
                "standard_name": "solar_azimuth_angle",
                "units": "degree",
                "opendata_name": "SolarAzimuthAngle",
            }
        )
    elif canon == "cos_sza":
        base.update(
            {
                "long_name": "Cosine of solar zenith angle",
                "units": "1",
                "opendata_name": "CosineSolarZenithAngle",
            }
        )
    base.update(grid_attrs)
    return base


def _eval_block_vars(
    lat_blk: np.ndarray,
    lon_blk: np.ndarray,
    t_blk: np.ndarray,
    has_time: bool,
    need_events: bool,
    need_pos: bool,
    need_day_from_events: bool,
    depression: float | str,
    day_mode: DayMode,
    time_encoding: TimeEncoding,
    duration_units: DurationUnits,
    daylight_method: DaylightMethod,
    dynamic_semidiameter: bool,
    refraction: bool,
    naming: NamingMode,
    backend: BackendName,
) -> dict[str, np.ndarray]:
    res: dict[str, np.ndarray] = {}
    t_arg = t_blk if has_time else t_blk[0]
    if need_events:
        ev = solar_events(
            lat_blk,
            lon_blk,
            t_arg,
            depression=depression,
            day_mode=day_mode,
            time_encoding=time_encoding,
            duration_units=duration_units,
            daylight_method=daylight_method,
            dynamic_semidiameter=dynamic_semidiameter,
            backend=backend,
        )
        res["sunrise"] = ev.sunrise
        res["sunset"] = ev.sunset
        if naming == "pywings" and duration_units == "minutes":
            res["daylight_duration"] = np.round(np.nan_to_num(ev.daylight_duration, nan=0.0)).astype(np.uint16)
        else:
            res["daylight_duration"] = ev.daylight_duration
        res["solar_regime"] = ev.solar_regime
        res["is_daylight"] = ev.is_daylight

    if need_pos:
        pos = solar_position(
            lat_blk,
            lon_blk,
            t_arg,
            refraction=refraction,
            depression=depression,
            backend=backend,
        )
        res["solar_elevation"] = pos.elevation
        res["solar_azimuth"] = pos.azimuth
        res["cos_sza"] = pos.cos_sza
        if not need_day_from_events:
            res["is_daylight"] = pos.is_daylight

    return res


def _lazy_dask_solar(
    lat: np.ndarray,
    lon: np.ndarray,
    t_dt64: np.ndarray,
    chunk_tuples: tuple[tuple[int, ...], ...],
    has_time: bool,
    selected: tuple[str, ...],
    *,
    depression: float | str,
    day_mode: DayMode,
    time_encoding: TimeEncoding,
    duration_units: DurationUnits,
    daylight_method: DaylightMethod,
    dynamic_semidiameter: bool,
    refraction: bool,
    naming: NamingMode,
    backend: BackendName,
) -> dict[str, Any]:
    import dask
    import dask.array as da

    spatial_dtype = lat.dtype if lat.dtype == np.float32 else np.dtype(np.float64)
    dtype_map: dict[str, np.dtype] = {
        "sunrise": np.dtype("datetime64[s]") if time_encoding == "datetime64" else spatial_dtype,
        "sunset": np.dtype("datetime64[s]") if time_encoding == "datetime64" else spatial_dtype,
        "daylight_duration": np.dtype(np.uint16)
        if (naming == "pywings" and duration_units == "minutes")
        else spatial_dtype,
        "solar_regime": np.dtype(np.int8),
        "is_daylight": np.dtype(np.uint8),
        "solar_elevation": spatial_dtype,
        "solar_azimuth": spatial_dtype,
        "cos_sza": spatial_dtype,
    }

    def _eval_one(canon: str, la_b: np.ndarray, lo_b: np.ndarray, tb: np.ndarray) -> np.ndarray:
        out_map = _eval_block_vars(
            la_b,
            lo_b,
            tb,
            has_time,
            canon in _EVENT_VARS,
            canon in _POS_VARS or (canon == "is_daylight" and daylight_method == "elevation"),
            canon == "is_daylight" and daylight_method == "interval",
            depression,
            day_mode,
            time_encoding,
            duration_units,
            daylight_method,
            dynamic_semidiameter,
            refraction,
            naming,
            backend,
        )
        return out_map[canon]

    delayed_fn = dask.delayed(_eval_one)

    spatial_chunks = chunk_tuples[1:] if has_time else chunk_tuples
    spatial_slices: list[list[slice]] = []
    for dim_chunks in spatial_chunks:
        pos = 0
        sl_list: list[slice] = []
        for sz in dim_chunks:
            sl_list.append(slice(pos, pos + sz))
            pos += sz
        spatial_slices.append(sl_list)

    out_arrays: dict[str, Any] = {}
    for canon in selected:
        dt = dtype_map[canon]
        if not has_time:
            grid = np.empty(tuple(len(s) for s in spatial_slices), dtype=object)
            for idx in itertools.product(*(range(len(s)) for s in spatial_slices)):
                sl = tuple(spatial_slices[d][idx[d]] for d in range(len(idx)))
                la_b = np.ascontiguousarray(lat[sl])
                lo_b = np.ascontiguousarray(lon[sl])
                grid[idx] = da.from_delayed(delayed_fn(canon, la_b, lo_b, t_dt64), shape=la_b.shape, dtype=dt)
            out_arrays[canon] = da.block(grid.tolist())
        else:
            time_chunks = chunk_tuples[0]
            time_slices: list[slice] = []
            pos = 0
            for sz in time_chunks:
                time_slices.append(slice(pos, pos + sz))
                pos += sz

            grid = np.empty((len(time_slices), *(len(s) for s in spatial_slices)), dtype=object)
            for t_i, t_sl in enumerate(time_slices):
                t_b = np.ascontiguousarray(t_dt64[t_sl])
                nt = int(t_b.size)
                for s_idx in itertools.product(*(range(len(s)) for s in spatial_slices)):
                    sl = tuple(spatial_slices[d][s_idx[d]] for d in range(len(s_idx)))
                    la_b = np.ascontiguousarray(lat[sl])
                    lo_b = np.ascontiguousarray(lon[sl])
                    grid[(t_i, *s_idx)] = da.from_delayed(
                        delayed_fn(canon, la_b, lo_b, t_b), shape=(nt, *la_b.shape), dtype=dt
                    )
            out_arrays[canon] = da.block(grid.tolist())
    return out_arrays


def solar_info(
    obj: Any,
    valid_time: Any = None,
    *,
    variables: str | Sequence[str] = _EVENT_VARS,
    depression: float | str = -50.0 / 60.0,
    day_mode: DayMode = "utc_day",
    time_encoding: TimeEncoding = "utc_hours",
    duration_units: DurationUnits = "minutes",
    daylight_method: DaylightMethod = "elevation",
    dynamic_semidiameter: bool = False,
    refraction: bool = True,
    naming: NamingMode = "cf",
    chunks: Any = "auto",
    backend: BackendName = "auto",
) -> xr.Dataset:
    """Compute CF-, OpenData-, and FST-annotated ``xr.Dataset`` of solar variables."""
    selected = _normalize_variables(variables)
    lat, lon, spatial_dims, spatial_coords = _extract_lonlat(obj)

    if isinstance(obj, (xr.Dataset, xr.DataArray)):
        t_sec, time_dim, time_coord, is_scalar = _extract_times_from_ds(obj, valid_time)
    else:
        if valid_time is None:
            raise ValueError("valid_time is required when input is not an xarray Dataset/DataArray")
        t_sec, is_scalar = _normalize_times_sec(valid_time)
        time_dim = None if is_scalar else "time"
        time_coord = None

    has_time = not is_scalar
    t_dt64 = t_sec.view("datetime64[s]")

    if not has_time:
        dims = spatial_dims
        shape = lat.shape
        coords: dict[str, Any] = dict(spatial_coords)
    else:
        assert time_dim is not None
        dims = (time_dim, *spatial_dims)
        shape = (t_sec.size, *lat.shape)
        coords = dict(spatial_coords)
        if time_coord is not None:
            coords[time_dim] = time_coord
        else:
            coords[time_dim] = xr.DataArray(t_dt64.astype("datetime64[ns]"), dims=[time_dim])

    skip_names = set(_ALL_VARS) | set(_PYWINGS_NAME_MAP.values()) | set(_FST_NOMVAR_MAP.values())
    chunk_tuples = _resolve_dask_chunks(obj, dims, shape, chunks, skip_names)

    if chunk_tuples is not None:
        arrays_by_canon = _lazy_dask_solar(
            lat,
            lon,
            t_dt64,
            chunk_tuples,
            has_time,
            selected,
            depression=depression,
            day_mode=day_mode,
            time_encoding=time_encoding,
            duration_units=duration_units,
            daylight_method=daylight_method,
            dynamic_semidiameter=dynamic_semidiameter,
            refraction=refraction,
            naming=naming,
            backend=backend,
        )
    else:
        need_events = any(v in selected for v in ("sunrise", "sunset", "daylight_duration", "solar_regime")) or (
            "is_daylight" in selected and daylight_method == "interval"
        )
        need_pos = any(v in selected for v in _POS_VARS) or ("is_daylight" in selected and not need_events)
        arrays_by_canon = _eval_block_vars(
            lat,
            lon,
            t_dt64,
            has_time,
            need_events,
            need_pos,
            need_events and daylight_method == "interval",
            depression,
            day_mode,
            time_encoding,
            duration_units,
            daylight_method,
            dynamic_semidiameter,
            refraction,
            naming,
            backend,
        )

    grid_attrs = _template_grid_attrs(obj, spatial_dims, spatial_coords, skip_names)
    data_vars: dict[str, xr.DataArray] = {}
    for canon in selected:
        out_name = _PYWINGS_NAME_MAP[canon] if naming == "pywings" else canon
        attrs = _var_attrs(
            canon,
            time_encoding=time_encoding,
            duration_units=duration_units,
            refraction=refraction,
            depression=depression,
            day_mode=day_mode,
            grid_attrs=grid_attrs,
        )
        data_vars[out_name] = xr.DataArray(arrays_by_canon[canon], dims=dims, coords=coords, name=out_name, attrs=attrs)

    return xr.Dataset(data_vars=data_vars, coords=coords)


def attach_solar(
    ds: xr.Dataset,
    valid_time: Any = None,
    *,
    variables: str | Sequence[str] = _EVENT_VARS,
    depression: float | str = -50.0 / 60.0,
    day_mode: DayMode = "utc_day",
    time_encoding: TimeEncoding = "utc_hours",
    duration_units: DurationUnits = "minutes",
    daylight_method: DaylightMethod = "elevation",
    dynamic_semidiameter: bool = False,
    refraction: bool = True,
    naming: NamingMode = "cf",
    chunks: Any = "auto",
    backend: BackendName = "auto",
) -> xr.Dataset:
    """Return a copy of ``ds`` with requested solar variables attached."""
    if not isinstance(ds, xr.Dataset):
        raise TypeError(f"attach_solar expects xr.Dataset, got {type(ds)!r}")
    sol_ds = solar_info(
        ds,
        valid_time=valid_time,
        variables=variables,
        depression=depression,
        day_mode=day_mode,
        time_encoding=time_encoding,
        duration_units=duration_units,
        daylight_method=daylight_method,
        dynamic_semidiameter=dynamic_semidiameter,
        refraction=refraction,
        naming=naming,
        chunks=chunks,
        backend=backend,
    )
    return ds.assign(sol_ds.data_vars)


def add_solar_info_to_ds(
    ds: xr.Dataset | None = None,
    reference_file: str | Path | xr.Dataset | None = None,
    date_of_validity: Any = None,
    logger: Any = None,
    *,
    backend: BackendName = "auto",
) -> xr.Dataset:
    """Drop-in replacement for ``pywings.pymeticons.meticons.add_solar_info_to_ds``."""
    if logger is not None:
        logger.info("Adding solar information to Dataset")

    if ds is not None:
        if "time" not in ds.dims:
            raise ValueError("Dataset must contain 'time' dimension")
        return attach_solar(ds, naming="pywings", backend=backend)

    if reference_file is None:
        raise ValueError("If ds is None, reference_file must be provided")
    if date_of_validity is None:
        raise ValueError("date_of_validity must be provided if ds is None")

    ds_ref = xr.open_dataset(reference_file) if isinstance(reference_file, (str, Path)) else reference_file
    sol = solar_info(
        ds_ref,
        valid_time=date_of_validity,
        naming="pywings",
        chunks=None,
        backend=backend,
    )
    if "time" not in sol.dims:
        sol = sol.expand_dims("time")
    return sol
