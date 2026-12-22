"""Tests for all aether.Grid types (L, G, A, B, N, S, E, Z, U Yin-Yang, Y) and 3D Yin-Yang coords."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from boreal.solar import attach_solar, solar_info

pytestmark = [pytest.mark.unit]


def test_all_aether_grid_types() -> None:
    aether_grid = pytest.importorskip("aether.grid")
    Grid = aether_grid.Grid

    rlon = np.linspace(-20.0, 20.0, 16)
    rlat = np.linspace(-15.0, 15.0, 12)
    e_grid = Grid.from_rpn("E", rlon.size, rlat.size, ax=rlon, ay=rlat, ig1=900, ig2=1800, ig3=43200, ig4=43200)
    yang = Grid.from_rpn("E", rlon.size, rlat.size, ax=rlon, ay=rlat, ig1=900, ig2=1800, ig3=0, ig4=43200)
    lon_y, lat_y = np.meshgrid(np.linspace(-120.0, -60.0, 10), np.linspace(43.0, 62.0, 8))

    grids = [
        ("L", Grid.from_lonlat(lon=np.linspace(-130.0, -52.0, 16), lat=np.linspace(42.0, 55.0, 12), grtyp="L")),
        ("G", Grid.from_lonlat(lon=np.linspace(0.0, 355.0, 24), lat=np.linspace(-88.0, 88.0, 18), grtyp="G")),
        ("A", Grid.from_lonlat(lon=np.linspace(-180.0, 170.0, 18), lat=np.linspace(-85.0, 85.0, 12), grtyp="A")),
        ("B", Grid.from_lonlat(lon=np.linspace(0.0, 360.0, 19), lat=np.linspace(-90.0, 90.0, 13), grtyp="B")),
        ("N", Grid.from_rpn("N", 20, 20, ig1=1000, ig2=1000, ig3=500, ig4=2100)),
        ("S", Grid.from_rpn("S", 20, 20, ig1=1000, ig2=1000, ig3=500, ig4=2100)),
        ("E", e_grid),
        (
            "Z",
            Grid.from_lonlat(
                lon=e_grid.lon, lat=e_grid.lat, grtyp="Z", grref="E", xlat1=0.0, xlon1=180.0, xlat2=45.0, xlon2=260.0
            ),
        ),
        (
            "U",
            Grid(
                np.vstack([e_grid.lon, yang.lon]),
                np.vstack([e_grid.lat, yang.lat]),
                grtyp="U",
                attrs={"yin_ny": e_grid.shape[0]},
            ),
        ),
        ("Y", Grid.from_lonlat(lon=lon_y, lat=lat_y, grtyp="Y")),
    ]

    for gname, g in grids:
        ds = solar_info(g, valid_time="2026-06-21T12:00:00Z", variables=("sunrise", "cos_sza", "is_daylight"))
        assert "cos_sza" in ds.data_vars, gname
        assert not np.any(np.isnan(ds["cos_sza"].values)), gname
        assert np.all((ds["cos_sza"].values >= -1.0) & (ds["cos_sza"].values <= 1.0)), gname


def test_3d_yinyang_panel_y_x_coords() -> None:
    lat3d = np.broadcast_to(np.linspace(-45.0, 45.0, 10, dtype=np.float32)[None, :, None], (2, 10, 14)).copy()
    lon3d = np.broadcast_to(np.linspace(-135.0, 135.0, 14, dtype=np.float32)[None, None, :], (2, 10, 14)).copy()
    ds = xr.Dataset(
        {"TT": (("time", "panel", "y", "x"), np.zeros((2, 2, 10, 14), dtype=np.float32))},
        coords={
            "time": np.array(["2026-06-21T06:00", "2026-06-21T18:00"], dtype="datetime64[ns]"),
            "lat": (("panel", "y", "x"), lat3d),
            "lon": (("panel", "y", "x"), lon3d),
        },
    )
    out = attach_solar(ds, variables=("sunrise", "sunset", "cos_sza"))
    assert out["cos_sza"].dims == ("time", "panel", "y", "x")
    assert out["cos_sza"].shape == (2, 2, 10, 14)


def test_float32_vs_float64_consistency_all_aether_grids() -> None:
    aether_grid = pytest.importorskip("aether.grid")
    from boreal.solar import solar_events, solar_position

    Grid = aether_grid.Grid
    rlon = np.linspace(-20.0, 20.0, 16)
    rlat = np.linspace(-15.0, 15.0, 12)
    e_grid = Grid.from_rpn("E", rlon.size, rlat.size, ax=rlon, ay=rlat, ig1=900, ig2=1800, ig3=43200, ig4=43200)
    yang = Grid.from_rpn("E", rlon.size, rlat.size, ax=rlon, ay=rlat, ig1=900, ig2=1800, ig3=0, ig4=43200)
    lon_y, lat_y = np.meshgrid(np.linspace(-120.0, -60.0, 10), np.linspace(43.0, 62.0, 8))

    grids = [
        ("L", Grid.from_lonlat(lon=np.linspace(-130.0, -52.0, 16), lat=np.linspace(42.0, 55.0, 12), grtyp="L")),
        ("G", Grid.from_lonlat(lon=np.linspace(0.0, 355.0, 24), lat=np.linspace(-88.0, 88.0, 18), grtyp="G")),
        ("A", Grid.from_lonlat(lon=np.linspace(-180.0, 170.0, 18), lat=np.linspace(-85.0, 85.0, 12), grtyp="A")),
        ("B", Grid.from_lonlat(lon=np.linspace(0.0, 360.0, 19), lat=np.linspace(-90.0, 90.0, 13), grtyp="B")),
        ("N", Grid.from_rpn("N", 20, 20, ig1=1000, ig2=1000, ig3=500, ig4=2100)),
        ("S", Grid.from_rpn("S", 20, 20, ig1=1000, ig2=1000, ig3=500, ig4=2100)),
        ("E", e_grid),
        (
            "Z",
            Grid.from_lonlat(
                lon=e_grid.lon, lat=e_grid.lat, grtyp="Z", grref="E", xlat1=0.0, xlon1=180.0, xlat2=45.0, xlon2=260.0
            ),
        ),
        (
            "U",
            Grid(
                np.vstack([e_grid.lon, yang.lon]),
                np.vstack([e_grid.lat, yang.lat]),
                grtyp="U",
                attrs={"yin_ny": e_grid.shape[0]},
            ),
        ),
        ("Y", Grid.from_lonlat(lon=lon_y, lat=lat_y, grtyp="Y")),
    ]

    for gname, g in grids:
        la64 = np.asarray(g.lat, dtype=np.float64)
        lo64 = np.asarray(g.lon, dtype=np.float64)
        la32 = la64.astype(np.float32)
        lo32 = lo64.astype(np.float32)
        t = "2026-06-21T16:00:00Z"

        ev64 = solar_events(la64, lo64, t)
        ev32 = solar_events(la32, lo32, t)
        pos64 = solar_position(la64, lo64, t)
        pos32 = solar_position(la32, lo32, t)

        np.testing.assert_allclose(
            ev32.daylight_duration, ev64.daylight_duration, atol=1e-2, equal_nan=True, err_msg=gname
        )
        np.testing.assert_allclose(pos32.cos_sza, pos64.cos_sza, atol=1e-3, equal_nan=True, err_msg=gname)
        np.testing.assert_allclose(pos32.elevation, pos64.elevation, atol=1e-2, equal_nan=True, err_msg=gname)
        assert float(np.mean(ev32.solar_regime == ev64.solar_regime)) > 0.999, gname
        assert float(np.mean(ev32.is_daylight == ev64.is_daylight)) > 0.999, gname
