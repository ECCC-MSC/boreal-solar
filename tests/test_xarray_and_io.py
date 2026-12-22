"""Xarray, Dask, Zarr, NetCDF, and FST (boreal-io) integration tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from boreal.solar import attach_solar, attach_solar_fst, solar_info

pytestmark = [pytest.mark.unit]


def test_xarray_cf_and_pywings_naming_and_attrs() -> None:
    lat = np.linspace(40.0, 65.0, 12, dtype=np.float32)
    lon = np.linspace(-130.0, -60.0, 16, dtype=np.float32)
    times = np.array(["2026-06-21T12:00", "2026-06-21T18:00"], dtype="datetime64[ns]")
    ds = xr.Dataset(
        {
            "TT": (
                ("time", "rlat", "rlon"),
                np.zeros((2, 12, 16), dtype=np.float32),
                {"grid_mapping": "rotated_pole_grid", "fst_grtyp": "Z", "fst_ig1": 100},
            ),
            "rotated_pole_grid": xr.DataArray(0, attrs={"grid_mapping_name": "rotated_latitude_longitude"}),
        },
        coords={
            "time": times,
            "lat": (("rlat", "rlon"), np.broadcast_to(lat[:, None], (12, 16)).copy()),
            "lon": (("rlat", "rlon"), np.broadcast_to(lon[None, :], (12, 16)).copy()),
        },
    )

    out_cf = attach_solar(ds, variables="all", naming="cf")
    for v in (
        "sunrise",
        "sunset",
        "daylight_duration",
        "solar_regime",
        "is_daylight",
        "solar_elevation",
        "solar_azimuth",
        "cos_sza",
    ):
        assert v in out_cf.data_vars
        assert out_cf[v].attrs["grid_mapping"] == "rotated_pole_grid"
        assert out_cf[v].attrs["coordinates"] == "lat lon"
        assert out_cf[v].attrs["fst_grtyp"] == "Z"
    assert out_cf["cos_sza"].attrs["fst_nomvar"] == "CX"
    assert out_cf["solar_regime"].attrs["fst_nomvar"] == "SLRG"
    assert out_cf["daylight_duration"].attrs["fst_nomvar"] == "DAYL"

    out_pw = solar_info(ds, variables="all", naming="pywings")
    for v in ("SUNR", "SUNS", "DAY_LENGTH", "RC", "J_N", "SELV", "SAZM", "CX"):
        assert v in out_pw.data_vars


def test_lazy_dask_and_zarr_netcdf_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("dask")
    pytest.importorskip("zarr")
    pytest.importorskip("netCDF4")

    lat = np.linspace(45.0, 55.0, 20, dtype=np.float32)
    lon = np.linspace(-80.0, -65.0, 24, dtype=np.float32)
    times = np.array(["2026-06-21T06:00", "2026-06-21T12:00", "2026-06-21T18:00"], dtype="datetime64[ns]")
    ds = xr.Dataset(
        {"TT": (("time", "lat", "lon"), np.zeros((3, 20, 24), dtype=np.float32))},
        coords={"time": times, "lat": lat, "lon": lon},
    ).chunk({"time": 2, "lat": 10, "lon": 12})

    out = attach_solar(ds, variables=("sunrise", "cos_sza"), chunks="auto")
    assert out["sunrise"].chunks is not None
    assert out["cos_sza"].chunks is not None

    z_path = tmp_path / "solar.zarr"
    out.to_zarr(z_path)
    ds_z = xr.open_zarr(z_path)
    np.testing.assert_allclose(ds_z["cos_sza"].values, out["cos_sza"].compute().values, atol=1e-5)

    nc_path = tmp_path / "solar.nc"
    out.compute().to_netcdf(nc_path)
    with xr.open_dataset(nc_path) as ds_nc:
        assert "sunrise" in ds_nc.data_vars


@pytest.mark.io
def test_fst_xdf_and_rsf_roundtrip(tmp_path: Path) -> None:
    boreal_io = pytest.importorskip("boreal.io")

    # Create a minimal lat-lon dataset and write XDF via boreal.io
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
    in_fst = tmp_path / "in.fst"
    out_xdf = tmp_path / "out_xdf.fst"
    out_rsf = tmp_path / "out_rsf.fst"

    boreal_io.write_fst(ds, in_fst, storage="xdf", overwrite=True, validate=False)
    n1 = attach_solar_fst(in_fst, out_xdf, storage="xdf", valid_time="2026-06-21T16:00:00Z", overwrite=True)
    assert n1 > 0 and out_xdf.is_file()

    reopened = boreal_io.open_fst(out_xdf, chunks=False)
    merged = xr.merge(reopened) if isinstance(reopened, list) else reopened
    for nomvar in ("SUNR", "SUNS", "DAYL", "SLRG", "J_N"):
        assert nomvar in merged.data_vars

    n2 = attach_solar_fst(
        in_fst, out_rsf, storage="rsf", pack="ieee", valid_time="2026-06-21T16:00:00Z", overwrite=True
    )
    assert n2 > 0 and out_rsf.is_file()

    rsf_idx = boreal_io.scan(out_rsf)
    rsf_noms = {str(r["nomvar"]).strip() for r in rsf_idx.rows}
    assert {"SUNR", "SUNS", "DAYL", "SLRG", "J_N"}.issubset(rsf_noms)


def test_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    import shapely
    from shapely.geometry import Point

    from boreal.solar.cli import main as cli_main

    assert cli_main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["package"] == "boreal-solar"

    assert (
        cli_main(
            [
                "lookup",
                "--lat",
                "45.5",
                "--lon",
                "-73.57",
                "--time",
                "2026-06-21T16:00:00Z",
                "--twilight",
                "civil",
                "--day-mode",
                "local_day",
            ]
        )
        == 0
    )
    lk = json.loads(capsys.readouterr().out)
    assert lk["solar_regime"] == 0 and lk["is_daylight"] == 1

    in_pq = tmp_path / "cli_in.parquet"
    out_pq = tmp_path / "cli_out.parquet"
    pq.write_table(pa.table({"geometry": pa.array([shapely.to_wkb(Point(-73.57, 45.5))], type=pa.binary())}), in_pq)
    assert cli_main(["geoparquet", str(in_pq), str(out_pq), "--time", "2026-06-21T16:00:00Z"]) == 0
    assert "daylight_duration" in pq.read_table(out_pq).column_names
