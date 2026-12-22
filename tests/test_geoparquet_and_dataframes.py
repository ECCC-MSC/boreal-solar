"""GeoParquet / PyArrow, Pandas, and Polars (point & boreal.io.scan) tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from shapely.geometry import Point, Polygon

from boreal.solar import attach_solar_arrow, attach_solar_dataframe, attach_solar_geoparquet

pytestmark = [pytest.mark.unit]


def test_geoparquet_wkb_point_and_polygon_fallback(tmp_path: Path) -> None:
    import numpy as np

    geoms = [
        Point(-73.5673, 45.5017),
        Point(-123.1207, 49.2827),
        Polygon([(-96.0, 74.0), (-94.0, 74.0), (-94.0, 75.0), (-96.0, 75.0)]),
        None,
    ]
    wkbs = [shapely.to_wkb(g) if g is not None else None for g in geoms]
    geo_meta = json.dumps(
        {"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": {"encoding": "WKB"}}}
    ).encode("utf-8")
    tbl = pa.table(
        {
            "station": ["MTL", "VAN", "RES", "NONE"],
            "valid_time": ["2026-01-15T12:00Z", "2026-06-21T16:00Z", "2026-06-21T16:00Z", "2026-06-21T16:00Z"],
            "geometry": pa.array(wkbs, type=pa.binary()),
        },
        metadata={b"geo": geo_meta},
    )

    out_tbl = attach_solar_arrow(
        tbl,
        time_col="valid_time",
        variables=("sunrise", "sunset", "daylight_duration", "solar_regime", "is_daylight", "cos_sza"),
    )
    assert out_tbl.schema.metadata[b"geo"] == geo_meta
    assert out_tbl["solar_regime"].to_pylist()[:3] == [0, 0, 1]
    assert np.isnan(out_tbl["daylight_duration"].to_pylist()[3])
    assert out_tbl["is_daylight"].to_pylist()[3] == 0

    in_pq = tmp_path / "in.parquet"
    out_pq = tmp_path / "out.parquet"
    pq.write_table(tbl, in_pq)
    attach_solar_geoparquet(in_pq, out_pq, time_col="valid_time")
    read_back = pq.read_table(out_pq)
    assert read_back.schema.metadata[b"geo"] == geo_meta
    assert "daylight_duration" in read_back.column_names


def test_pandas_and_polars_point_tables() -> None:
    pdf = pd.DataFrame(
        {
            "lat": [45.5, 74.7, -33.9],
            "lon": [-73.6, -95.0, 151.2],
            "valid_time": ["2026-06-21T12:00Z", "2026-06-21T12:00Z", "2026-06-21T12:00Z"],
        }
    )
    out_pdf = attach_solar_dataframe(pdf, time_col="valid_time")
    assert list(out_pdf["solar_regime"]) == [0, 1, 0]

    pl = pytest.importorskip("polars")
    pl_df = pl.from_pandas(pdf)
    out_pl = attach_solar_dataframe(pl_df, valid_time="2026-06-21T12:00Z")
    assert out_pl["solar_regime"].to_list() == [0, 1, 0]


@pytest.mark.io
def test_boreal_io_scan_pandas_and_polars_records(tmp_path: Path) -> None:
    boreal_io = pytest.importorskip("boreal.io")
    pl = pytest.importorskip("polars")
    import numpy as np
    import xarray as xr

    lat = np.linspace(45.0, 50.0, 8, dtype=np.float32)
    lon = np.linspace(-76.0, -70.0, 10, dtype=np.float32)
    ds = xr.Dataset(
        {
            "TT": (
                ("lat", "lon"),
                np.full((8, 10), 20.0, dtype=np.float32),
                {"fst_nomvar": "TT", "fst_typvar": "P", "fst_etiket": "TEST"},
            )
        },
        coords={"lat": lat, "lon": lon},
        attrs={"valid_time": "2026-06-21T16:00:00Z"},
    )
    fst_path = tmp_path / "scan_in.fst"
    boreal_io.write_fst(ds, fst_path, storage="xdf", overwrite=True, validate=False)

    rec_pdf = boreal_io.scan(fst_path, decode="full").to_pandas()
    rec_pdf["path"] = str(fst_path)

    out_pdf = attach_solar_dataframe(rec_pdf, valid_time="2026-06-21T16:00:00Z")
    nomvars_pd = {str(n).strip() for n in out_pdf["nomvar"].tolist()}
    assert {"SUNR", "SUNS", "DAYL", "SLRG", "J_N"}.issubset(nomvars_pd)

    rec_pl = pl.from_pandas(rec_pdf)
    out_pl = attach_solar_dataframe(rec_pl, valid_time="2026-06-21T16:00:00Z")
    nomvars_pl = {str(n).strip() for n in out_pl["nomvar"].to_list()}
    assert {"SUNR", "SUNS", "DAYL", "SLRG", "J_N"}.issubset(nomvars_pl)


def test_dask_chunked_zarr_and_multistage_grid_transforms(tmp_path: Path) -> None:
    pytest.importorskip("dask")
    pytest.importorskip("zarr")
    import numpy as np
    import xarray as xr

    from boreal.solar import attach_solar

    # Stage 1: Raw [0, 360) global grid (Dask-chunked)
    lats = np.linspace(-60.0, 70.0, 14, dtype=np.float32)
    lons_360 = np.linspace(0.0, 350.0, 18, dtype=np.float32)
    times = np.array(
        ["2026-07-15T00:00", "2026-07-15T06:00", "2026-07-15T12:00", "2026-07-15T18:00"],
        dtype="datetime64[ns]",
    )
    ds_raw = xr.Dataset(
        data_vars={
            "AirTemp": (
                ("time", "lat", "lon"),
                np.full((4, 14, 18), 285.0, dtype=np.float32),
                {"units": "K", "grid_mapping": "latitude_longitude_grid"},
            )
        },
        coords={
            "time": times,
            "lat": ("lat", lats),
            "lon": ("lon", lons_360),
            "latitude_longitude_grid": xr.DataArray(np.int8(0)),
        },
    ).chunk({"time": 2, "lat": 7, "lon": 9})

    ds_s1 = attach_solar(ds_raw, variables="all")
    assert ds_s1["cos_sza"].chunks is not None
    assert ds_s1["cos_sza"].attrs["grid_mapping"] == "latitude_longitude_grid"

    # Stage 2: Recenter to [-180, 180) and crop to Canada, recompute solar fields
    lon_180 = ((ds_s1["lon"].values + 180.0) % 360.0) - 180.0
    ds_recentered = ds_s1.assign_coords(lon=("lon", lon_180)).sortby("lon")
    ds_cropped = ds_recentered.sel(lat=slice(42.0, 70.0), lon=slice(-140.0, -50.0))
    ds_s2 = attach_solar(ds_cropped, variables="all")

    # Stage 3: Write Zarr and reopen cleanly
    zarr_path = tmp_path / "stage2.zarr"
    ds_s2.to_zarr(zarr_path)
    reopened = xr.open_zarr(zarr_path)
    for v in ("cos_sza", "daylight_duration", "is_daylight"):
        assert v in reopened.data_vars
        assert not np.any(np.isnan(reopened[v].values))
