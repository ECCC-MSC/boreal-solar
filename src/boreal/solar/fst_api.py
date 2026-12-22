"""Direct FST (XDF/RSF) and Pandas/Polars DataFrame integration for ``boreal.solar``."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from boreal.solar.core import (
    BackendName,
    DayMode,
    DurationUnits,
    TimeEncoding,
    _to_unix_seconds_one,
    solar_events,
    solar_position,
)
from boreal.solar.xarray_api import (
    _ALL_VARS,
    _EVENT_VARS,
    _FST_NOMVAR_MAP,
    _POS_VARS,
    _extract_lonlat,
    _normalize_variables,
    attach_solar,
)

_FST_META_NOMVARS = frozenset({"^>", ">>", "^^", "LA", "LO", "!!", "!!SF", "HY", "P0", "PT", "P0LS", "E1"})


def _is_polars_df(df: Any) -> bool:
    return type(df).__module__.startswith("polars")


def _detect_fst_storage(path: Path) -> str:
    try:
        container_mod = importlib.import_module("boreal.io.fst.container")
        kind = container_mod.detect_container(path)
        if kind == container_mod.ContainerKind.RSF_STDF:
            return "rsf"
    except Exception:
        pass
    return "xdf"


def attach_solar_fst(
    in_path: str | Path,
    out_path: str | Path,
    *,
    storage: str = "auto",
    pack: str = "source",
    variables: str | Sequence[str] = _EVENT_VARS,
    depression: float | str = -50.0 / 60.0,
    day_mode: DayMode = "utc_day",
    duration_units: DurationUnits = "hours",
    overwrite: bool = False,
    valid_time: Any = None,
    backend: BackendName = "auto",
) -> int:
    """Read an FST file (XDF or RSF), attach solar fields, and write out via ``boreal.io``."""
    boreal_io = importlib.import_module("boreal.io")
    src = Path(in_path).resolve()
    dst = Path(out_path).resolve()
    out_storage = _detect_fst_storage(src) if storage == "auto" else storage

    selected = _normalize_variables(variables)
    opened = boreal_io.open_fst(src, chunks=False)
    cubes = opened if isinstance(opened, list) else [opened]
    out_cubes = []
    for ds in cubes:
        try:
            sol_ds = attach_solar(
                ds,
                valid_time=valid_time,
                variables=selected,
                depression=depression,
                day_mode=day_mode,
                time_encoding="utc_hours",
                duration_units=duration_units,
                chunks=None,
                backend=backend,
            )
            # Rename variables to <=4-char FST nomvars and ensure float32 for FST packing
            rename_map: dict[str, str] = {}
            for canon in selected:
                nomvar = _FST_NOMVAR_MAP[canon]
                if canon in sol_ds.data_vars and canon != nomvar:
                    rename_map[canon] = nomvar
                if sol_ds[canon].dtype in (np.int8, np.uint8, np.uint16):
                    sol_ds[canon] = sol_ds[canon].astype(np.float32)
            if rename_map:
                sol_ds = sol_ds.rename(rename_map)
            out_cubes.append(sol_ds)
        except ValueError:
            out_cubes.append(ds)

    payload: Any = out_cubes[0] if len(out_cubes) == 1 else out_cubes
    return int(
        boreal_io.write_fst(
            payload,
            dst,
            storage=out_storage,
            pack=pack,
            overwrite=overwrite,
            validate=False,
        )
    )


def _decode_row_datetime(row: dict[str, Any]) -> datetime | None:
    if "date_of_validity" in row and row["date_of_validity"] is not None:
        val = row["date_of_validity"]
        if isinstance(val, datetime):
            return val.astimezone(UTC) if val.tzinfo is not None else val.replace(tzinfo=UTC)
        try:
            ts = pd.to_datetime(val, errors="coerce")
            if not pd.isna(ts):
                dt = ts.to_pydatetime()
                return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        except Exception:
            pass
    if "datev" in row and row["datev"] is not None:
        try:
            dates_mod = importlib.import_module("boreal.io.fst.dates")
            tdate, _ = dates_mod._stamp_to_true(int(row["datev"]))
            return datetime(1980, 1, 1, tzinfo=UTC) + timedelta(seconds=int(tdate) * 5)
        except Exception:
            pass
    return None


def _compute_selected_for_points(
    lat: np.ndarray,
    lon: np.ndarray,
    valid_times: Any,
    selected: tuple[str, ...],
    *,
    depression: float | str,
    day_mode: DayMode,
    time_encoding: TimeEncoding,
    duration_units: DurationUnits,
    refraction: bool,
    backend: BackendName,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    need_events = any(v in selected for v in _EVENT_VARS)
    need_pos = any(v in selected for v in _POS_VARS)
    if need_events:
        ev = solar_events(
            lat,
            lon,
            valid_times,
            depression=depression,
            day_mode=day_mode,
            time_encoding=time_encoding,
            duration_units=duration_units,
            backend=backend,
        )
        out["sunrise"] = ev.sunrise
        out["sunset"] = ev.sunset
        out["daylight_duration"] = ev.daylight_duration
        out["solar_regime"] = ev.solar_regime
        out["is_daylight"] = ev.is_daylight
    if need_pos:
        pos = solar_position(lat, lon, valid_times, refraction=refraction, depression=depression, backend=backend)
        out["solar_elevation"] = pos.elevation
        out["solar_azimuth"] = pos.azimuth
        out["cos_sza"] = pos.cos_sza
        if "is_daylight" not in out:
            out["is_daylight"] = pos.is_daylight
    return {k: out[k] for k in selected}


def _attach_solar_fst_records_df(
    pdf: pd.DataFrame,
    *,
    is_polars: bool,
    valid_time: Any,
    selected: tuple[str, ...],
    depression: float | str,
    day_mode: DayMode,
    duration_units: DurationUnits,
    refraction: bool,
    backend: BackendName,
) -> Any:
    boreal_io = importlib.import_module("boreal.io")

    template_rows = pdf[~pdf["nomvar"].astype(str).str.strip().isin(_FST_META_NOMVARS)]
    if template_rows.empty:
        raise ValueError("No data records found in FST record DataFrame to attach solar fields to")

    grid_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
    new_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    for _, row in template_rows.iterrows():
        row_d = row.to_dict()
        gkey = (row_d.get("grtyp"), row_d.get("ig1"), row_d.get("ig2"), row_d.get("ig3"), row_d.get("ig4"))
        if gkey not in grid_cache:
            if "d" in pdf.columns:
                sub_df = pdf[
                    (pdf["ig1"] == row_d.get("ig1"))
                    & (pdf["ig2"] == row_d.get("ig2"))
                    & (pdf["ig3"] == row_d.get("ig3"))
                    & (pdf["ig4"] == row_d.get("ig4"))
                ]
                sub_ds = boreal_io.from_fst_dataframe(sub_df)
                if isinstance(sub_ds, list):
                    sub_ds = sub_ds[0]
            elif row_d.get("path"):
                sub_ds = boreal_io.open_fst(row_d["path"], chunks=False)
                if isinstance(sub_ds, list):
                    sub_ds = sub_ds[0]
            else:
                raise ValueError("FST record DataFrame requires either 'd' or 'path' column")
            lat_arr, lon_arr, _, _ = _extract_lonlat(sub_ds)
            grid_cache[gkey] = (lat_arr, lon_arr)

        lat_arr, lon_arr = grid_cache[gkey]
        dt_val = valid_time if valid_time is not None else _decode_row_datetime(row_d)
        if dt_val is None:
            raise ValueError("Could not determine valid_time for FST record row; pass valid_time=")

        dedup_key = (gkey, _to_unix_seconds_one(dt_val))
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        vals = _compute_selected_for_points(
            lat_arr,
            lon_arr,
            dt_val,
            selected,
            depression=depression,
            day_mode=day_mode,
            time_encoding="utc_hours",
            duration_units=duration_units,
            refraction=refraction,
            backend=backend,
        )
        for canon in selected:
            new_row = dict(row_d)
            new_row["nomvar"] = _FST_NOMVAR_MAP[canon]
            new_row["etiket"] = "SOLAR"
            new_row["ip1"] = 0
            new_row["d"] = np.asarray(vals[canon], dtype=np.float32)
            new_rows.append(new_row)

    out_pdf = pd.concat([pdf, pd.DataFrame(new_rows)], ignore_index=True)
    if is_polars:
        pl = importlib.import_module("polars")
        if "d" in out_pdf.columns:
            pl_df = pl.from_pandas(out_pdf.drop(columns=["d"]))
            return pl_df.with_columns(pl.Series("d", out_pdf["d"].tolist(), dtype=pl.Object))
        return pl.from_pandas(out_pdf)
    return out_pdf


def attach_solar_dataframe(
    df: Any,
    *,
    valid_time: Any = None,
    time_col: str | None = None,
    lat_col: str = "lat",
    lon_col: str = "lon",
    variables: str | Sequence[str] = _EVENT_VARS,
    depression: float | str = -50.0 / 60.0,
    day_mode: DayMode = "utc_day",
    time_encoding: TimeEncoding = "utc_hours",
    duration_units: DurationUnits = "minutes",
    refraction: bool = True,
    backend: BackendName = "auto",
) -> Any:
    """Attach solar columns to a Pandas/Polars DataFrame (tabular points or ``boreal.io.scan``)."""
    is_polars = _is_polars_df(df)
    selected = _normalize_variables(variables)

    if is_polars:
        cols = set(df.columns)
        if {"nomvar", "grtyp"}.issubset(cols):
            return _attach_solar_fst_records_df(
                df.to_pandas(),
                is_polars=True,
                valid_time=valid_time,
                selected=selected,
                depression=depression,
                day_mode=day_mode,
                duration_units=duration_units,
                refraction=refraction,
                backend=backend,
            )
    elif isinstance(df, pd.DataFrame) and {"nomvar", "grtyp"}.issubset(df.columns):
        return _attach_solar_fst_records_df(
            df,
            is_polars=False,
            valid_time=valid_time,
            selected=selected,
            depression=depression,
            day_mode=day_mode,
            duration_units=duration_units,
            refraction=refraction,
            backend=backend,
        )

    # Point table
    if is_polars:
        pl = importlib.import_module("polars")
        lat_s = df[lat_col].to_numpy()
        lon_s = df[lon_col].to_numpy()
        if time_col is not None:
            t_raw = df[time_col].to_list()
        elif valid_time is not None:
            t_raw = valid_time
        else:
            raise ValueError("Provide either valid_time= or time_col= for tabular DataFrames")
    else:
        lat_s = df[lat_col].to_numpy()
        lon_s = df[lon_col].to_numpy()
        if time_col is not None:
            t_raw = df[time_col].tolist()
        elif valid_time is not None:
            t_raw = valid_time
        else:
            raise ValueError("Provide either valid_time= or time_col= for tabular DataFrames")

    if time_col is None:
        cols_out = _compute_selected_for_points(
            lat_s,
            lon_s,
            t_raw,
            selected,
            depression=depression,
            day_mode=day_mode,
            time_encoding=time_encoding,
            duration_units=duration_units,
            refraction=refraction,
            backend=backend,
        )
    else:
        n = len(lat_s)
        sec_arr = np.array([_to_unix_seconds_one(v) for v in t_raw], dtype=np.int64)
        uniq_sec, inv = np.unique(sec_arr, return_inverse=True)
        cols_out = {}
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
                lat_s[mask],
                lon_s[mask],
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

    if is_polars:
        pl = importlib.import_module("polars")
        return df.with_columns([pl.Series(name=k, values=v) for k, v in cols_out.items()])

    out_df = df.copy()
    for k, v in cols_out.items():
        out_df[k] = v
    return out_df


__all__ = ["_ALL_VARS", "attach_solar_dataframe", "attach_solar_fst"]
