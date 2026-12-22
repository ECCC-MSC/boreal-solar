"""HPC benchmark suite for boreal-solar across all 7 weong2zarr-lib grid families & GeoParquet."""

from __future__ import annotations

import os
import time

import numpy as np
import pyarrow as pa
import shapely
from shapely.geometry import Point

from boreal.solar import attach_solar_arrow, available_mojo, solar_events, solar_position

GRID_FAMILIES = [
    ("raqdps", 638, 768, np.float32),
    ("geps_e1", 721, 1440, np.float32),
    ("gdps_g0", 1045, 1140, np.float32),
    ("hrdps_west", 1180, 1330, np.float32),
    ("gdps_g1", 1251, 1801, np.float32),
    ("hrdps_national", 1290, 2540, np.float32),
    ("caps", 1830, 2230, np.float32),
]


def main() -> None:
    print(f"Mojo available: {available_mojo()}")
    # Warmup
    _ = solar_events(np.array([45.5], dtype=np.float32), np.array([-73.5], dtype=np.float32), "2026-07-15T12:00Z")
    _ = solar_position(np.array([45.5], dtype=np.float32), np.array([-73.5], dtype=np.float32), "2026-07-15T12:00Z")

    times_24 = [f"2026-07-15T{h:02d}:00:00Z" for h in range(24)]
    times_145 = [f"2026-07-{15 + (h // 24):02d}T{h % 24:02d}:00:00Z" for h in range(145)]

    print("\n=== Grid Family Matrix (float32, 24 timesteps) ===")
    for name, ny, nx, dt in GRID_FAMILIES:
        lat = np.broadcast_to(np.linspace(25.0, 80.0, ny, dtype=dt)[:, None], (ny, nx)).copy()
        lon = np.broadcast_to(np.linspace(-155.0, -40.0, nx, dtype=dt)[None, :], (ny, nx)).copy()
        t0 = time.perf_counter()
        _ = solar_events(lat, lon, times_24, backend="mojo")
        t1 = time.perf_counter()
        _ = solar_position(lat, lon, times_24, backend="mojo")
        t2 = time.perf_counter()
        print(
            f"  {name:16s} ({ny:4d}x{nx:4d} = {lat.size:9,d} pts): "
            f"events24={(t1 - t0) * 1000:6.1f} ms | pos24={(t2 - t1) * 1000:6.1f} ms | total={(t2 - t0) * 1000:6.1f} ms"
        )

    # 145-step VOF benchmark (HRDPS 1290x2540)
    ny, nx = 1290, 2540
    lat = np.broadcast_to(np.linspace(25.0, 75.0, ny, dtype=np.float32)[:, None], (ny, nx)).copy()
    lon = np.broadcast_to(np.linspace(-150.0, -45.0, nx, dtype=np.float32)[None, :], (ny, nx)).copy()
    t0 = time.perf_counter()
    ev_145 = solar_events(lat, lon, times_145, backend="mojo")
    t1 = time.perf_counter()
    pos_145 = solar_position(lat, lon, times_145, backend="mojo")
    t2 = time.perf_counter()
    gb = (ev_145.sunrise.nbytes + pos_145.cos_sza.nbytes) / 1e9
    print(f"\n=== 145-step VOF (1290x2540, shape={ev_145.sunrise.shape}, ~{gb:.2f} GB/2-vars) ===")
    print(
        f"  events145={(t1 - t0) * 1000:6.1f} ms | pos145={(t2 - t1) * 1000:6.1f} ms | total={(t2 - t0) * 1000:6.1f} ms"
    )

    # Thread scaling on HRDPS events24
    print("\n=== Thread Scaling (HRDPS 1290x2540 float32 events24) ===")
    for w in (1, 4, 8, 16, 32):
        os.environ["BOREAL_SOLAR_WORKERS"] = str(w)
        t0 = time.perf_counter()
        _ = solar_events(lat, lon, times_24, backend="mojo")
        t1 = time.perf_counter()
        print(f"  workers={w:2d}: {(t1 - t0) * 1000:6.1f} ms")
    os.environ.pop("BOREAL_SOLAR_WORKERS", None)

    # 100k GeoParquet point table
    n_pts = 100_000
    rng = np.random.default_rng(0)
    wkbs = [
        shapely.to_wkb(Point(float(lo), float(la)))
        for lo, la in zip(rng.uniform(-140, -55, n_pts), rng.uniform(42, 70, n_pts), strict=True)
    ]
    tbl = pa.table({"geometry": pa.array(wkbs, type=pa.binary())})
    t0 = time.perf_counter()
    _ = attach_solar_arrow(tbl, valid_time="2026-07-15T12:00Z")
    t1 = time.perf_counter()
    print(f"\n=== GeoParquet/Arrow ({n_pts:,d} WKB Points) ===\n  attach_solar_arrow: {(t1 - t0) * 1000:6.1f} ms")


if __name__ == "__main__":
    main()
