"""GeoParquet and Apache Arrow integration for ``boreal.solar``."""

from __future__ import annotations

import importlib
import json
import struct
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from boreal.solar.core import (
    BackendName,
    DayMode,
    DurationUnits,
    TimeEncoding,
    _to_unix_seconds_one,
)
from boreal.solar.fst_api import _compute_selected_for_points
from boreal.solar.xarray_api import _EVENT_VARS, _normalize_variables


def _extract_wkb_lonlat(geom_col: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(lon, lat)`` float64 arrays from a WKB Arrow geometry column."""
    n = len(geom_col)
    lons = np.full(n, np.nan, dtype=np.float64)
    lats = np.full(n, np.nan, dtype=np.float64)
    fallback_indices: list[int] = []
    fallback_wkbs: list[bytes] = []

    raw_list = geom_col.to_pylist()
    for i, wkb in enumerate(raw_list):
        if wkb is None or len(wkb) < 21:
            continue
        endian = "<" if wkb[0] == 1 else ">"
        gtype = struct.unpack_from(f"{endian}I", wkb, 1)[0]
        if gtype in (1, 1001, 2001, 3001) and len(wkb) >= 21:
            x, y = struct.unpack_from(f"{endian}dd", wkb, 5)
            lons[i] = x
            lats[i] = y
        elif (gtype & 0xFFFF) == 1 and (gtype & 0x20000000) and len(wkb) >= 25:
            x, y = struct.unpack_from(f"{endian}dd", wkb, 9)
            lons[i] = x
            lats[i] = y
        else:
            fallback_indices.append(i)
            fallback_wkbs.append(bytes(wkb))

    if fallback_indices:
        import shapely

        geoms = shapely.from_wkb(fallback_wkbs)
        pts = shapely.point_on_surface(geoms)
        xs = shapely.get_x(pts)
        ys = shapely.get_y(pts)
        for idx, x, y in zip(fallback_indices, xs, ys, strict=True):
            lons[idx] = x
            lats[idx] = y

    return lons, lats


def _crs_to_lonlat(xs: np.ndarray, ys: np.ndarray, crs: Any) -> tuple[np.ndarray, np.ndarray]:
    if crs is None:
        return xs, ys
    if isinstance(crs, dict):
        crs_id = crs.get("id", {})
        if crs_id.get("authority") in {"EPSG", "OGC"} and str(crs_id.get("code")) in {"4326", "CRS84"}:
            return xs, ys
    elif isinstance(crs, str) and crs.upper() in {"EPSG:4326", "OGC:CRS84", "CRS84"}:
        return xs, ys

    try:
        pyproj = importlib.import_module("pyproj")
        transformer = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(xs, ys)
        return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    except ImportError as exc:
        raise ValueError(
            "GeoParquet geometry uses a projected CRS; install `pyproj` to transform coordinates to WGS84."
        ) from exc


def attach_solar_arrow(
    table: Any,
    *,
    valid_time: Any = None,
    time_col: str | None = None,
    geometry_col: str | None = None,
    variables: str | Sequence[str] = _EVENT_VARS,
    depression: float | str = -50.0 / 60.0,
    day_mode: DayMode = "utc_day",
    time_encoding: TimeEncoding = "utc_hours",
    duration_units: DurationUnits = "minutes",
    refraction: bool = True,
    backend: BackendName = "auto",
) -> Any:
    """Attach solar columns to a GeoArrow/PyArrow Table, preserving ``b'geo'`` metadata."""
    import pyarrow as pa

    selected = _normalize_variables(variables)
    meta = dict(table.schema.metadata or {})
    geo_meta: dict[str, Any] = {}
    if b"geo" in meta:
        try:
            geo_meta = json.loads(meta[b"geo"].decode("utf-8"))
        except Exception:
            geo_meta = {}

    if geometry_col is None:
        geometry_col = str(geo_meta.get("primary_column", "geometry"))
    if geometry_col not in table.column_names:
        raise ValueError(f"Geometry column {geometry_col!r} not found in Arrow table")

    xs, ys = _extract_wkb_lonlat(table[geometry_col])
    col_crs = ((geo_meta.get("columns") or {}).get(geometry_col) or {}).get("crs")
    lons, lats = _crs_to_lonlat(xs, ys, col_crs)

    if time_col is not None:
        if time_col not in table.column_names:
            raise ValueError(f"Time column {time_col!r} not found in Arrow table")
        t_list = table[time_col].to_pylist()
        sec_arr = np.array([_to_unix_seconds_one(v) for v in t_list], dtype=np.int64)
        uniq_sec, inv = np.unique(sec_arr, return_inverse=True)
        n = len(lats)
        cols_out: dict[str, np.ndarray] = {}
        for canon in selected:
            if canon in ("sunrise", "sunset") and time_encoding == "datetime64":
                cols_out[canon] = np.full(n, np.datetime64("NaT", "s"), dtype="datetime64[s]")
            elif canon == "solar_regime":
                cols_out[canon] = np.zeros(n, dtype=np.int8)
            elif canon == "is_daylight":
                cols_out[canon] = np.zeros(n, dtype=np.uint8)
            else:
                cols_out[canon] = np.full(n, np.nan, dtype=np.float64)

        for g_idx, u_sec in enumerate(uniq_sec):
            mask = inv == g_idx
            dt_u = datetime.fromtimestamp(float(u_sec), tz=UTC)
            part = _compute_selected_for_points(
                lats[mask],
                lons[mask],
                dt_u,
                selected,
                depression=depression,
                day_mode=day_mode,
                time_encoding=time_encoding,
                duration_units=duration_units,
                refraction=refraction,
                backend=backend,
            )
            for canon, arr in part.items():
                cols_out[canon][mask] = arr
    else:
        if valid_time is None:
            raise ValueError("Provide either valid_time= or time_col= for Arrow/GeoParquet tables")
        cols_out = _compute_selected_for_points(
            lats,
            lons,
            valid_time,
            selected,
            depression=depression,
            day_mode=day_mode,
            time_encoding=time_encoding,
            duration_units=duration_units,
            refraction=refraction,
            backend=backend,
        )

    out_table = table
    for canon, arr in cols_out.items():
        if canon in out_table.column_names:
            idx = out_table.schema.get_field_index(canon)
            out_table = out_table.set_column(idx, canon, pa.array(arr))
        else:
            out_table = out_table.append_column(canon, pa.array(arr))

    if meta:
        out_table = out_table.replace_schema_metadata(meta)
    return out_table


def attach_solar_geoparquet(
    in_path: str | Path,
    out_path: str | Path,
    *,
    valid_time: Any = None,
    time_col: str | None = None,
    geometry_col: str | None = None,
    variables: str | Sequence[str] = _EVENT_VARS,
    depression: float | str = -50.0 / 60.0,
    day_mode: DayMode = "utc_day",
    time_encoding: TimeEncoding = "utc_hours",
    duration_units: DurationUnits = "minutes",
    refraction: bool = True,
    backend: BackendName = "auto",
) -> Path:
    """Read a GeoParquet file, attach solar columns, and write out preserving ``b'geo'`` metadata."""
    import pyarrow.parquet as pq

    src = Path(in_path)
    dst = Path(out_path)
    table = pq.read_table(src)
    out_table = attach_solar_arrow(
        table,
        valid_time=valid_time,
        time_col=time_col,
        geometry_col=geometry_col,
        variables=variables,
        depression=depression,
        day_mode=day_mode,
        time_encoding=time_encoding,
        duration_units=duration_units,
        refraction=refraction,
        backend=backend,
    )
    pq.write_table(out_table, dst)
    return dst
