# boreal-solar

Mojo-accelerated Python library (`boreal.solar`) for sunrise, sunset, daylight duration, polar day/night regime, day/night mask, twilight, and instantaneous solar geometry (`solar_elevation`, `solar_azimuth`, `cos_sza`) on ECCC HPC.

---

## Scientific Accuracy & Design

- **Meeus / NOAA Ephemeris + 2-Iteration Spatial Refinement**:
  A time-only Meeus (*Astronomical Algorithms*, 2nd ed., Ch. 25) / NOAA `float64` solar ephemeris (with Espenak & Meeus $\Delta T$ for TT-based solar longitude, nutation, obliquity, declination, and right ascension, plus UT1 $\approx$ UTC for GAST) is precomputed at 49 hourly nodes (`[-12h, +36h]`) per calendar day. The Mojo spatial kernel refines solar noon, sunrise, and sunset independently with 2 fixed-point iterations at the actual horizon-crossing times, achieving **`< 1.5 s` geometric elevation error** (`< 0.005°` at `-50/60°`) globally, including high Arctic latitudes (`66°–85°N/S`).
- **Scientifically Exact `is_daylight` (`J_N`)**:
  By default (`daylight_method="elevation"`), `is_daylight` evaluates instantaneous geometric solar elevation $h_{\text{geom}}(\text{lat}, \text{lon}, t) \ge \text{depression}$ rather than a 1-day interval comparison. This is exact at every timestamp, immune to UTC midnight wraparound bugs and polar-transition discontinuities, and agrees with refined sunrise/sunset to `< 1 s` (an optional `daylight_method="interval"` is also provided).
- **Atmospheric Refraction**:
  `solar_elevation` applies the NOAA/Meeus piecewise atmospheric refraction correction by default (`refraction=True`), while `cos_sza` is always geometric $\sin(h_{\text{geom}})$ for radiative-transfer / GEM `CX` consistency.
- **Calendar-Day Modes & Encodings**:
  - `day_mode`: `"utc_day"` (default), `"local_day"` (uses `boreal.tz` when installed, else `round(lon / 15.0)`), `"next_prev"` (exact bracketing rise/set around `valid_time`).
  - `time_encoding`: `"utc_hours"` (default, `[0, 24)` `float32`/`float64`), `"datetime64"` (`datetime64[s]`), `"continuous_hours"`.
  - `duration_units`: `"minutes"` (default, `0..1440`), `"hours"`, `"seconds"`.
  - `twilight_events(..., kind=...)`: `"standard"` (`-50/60°`), `"civil"` (`-6°`), `"nautical"` (`-12°`), `"astronomical"` (`-18°`), or any custom depression angle.

---

## Quick Start

```python
import xarray as xr
from boreal.solar import attach_solar, solar_events, solar_position, twilight_events

# 1. NumPy / scalar solar events & instantaneous position
ev = solar_events(45.5017, -73.5673, "2026-06-21T16:00:00Z")
pos = solar_position(45.5017, -73.5673, "2026-06-21T16:00:00Z")
civ = twilight_events(45.5017, -73.5673, "2026-06-21T16:00:00Z", kind="civil")

# 2. xarray / Dask / aether.Grid / Zarr / NetCDF (CF or pywings naming)
ds = xr.open_zarr("forecast.zarr")
out = attach_solar(ds, variables="all", naming="cf")          # sunrise, sunset, ..., cos_sza
out_pw = attach_solar(ds, variables="events", naming="pywings") # SUNR, SUNS, DAY_LENGTH, RC, J_N
```

Drop-in `pywings.pymeticons.meticons` replacements are also exported: `compute_sunrise_sunset_duration`, `add_solar_info_to_ds`, and `sunrise_sunset_noaa`.

---

## VarCom `opdict` & FST `nomvar` Conventions

Draft dictionary entries are in [`docs/opdict_SOLAR.yaml`](docs/opdict_SOLAR.yaml):
- `SUNR` (`sunrise`), `SUNS` (`sunset`), `DAYL` (`daylight_duration`, `*unit_1_hour_000` in opdict), `SLRG` (`solar_regime`, avoiding existing `RC` convective precipitation rate), `J_N` (`is_daylight`), `SELV` (`solar_elevation`), `SAZM` (`solar_azimuth`), and `CX` (reusing existing operational `CX` for `cos_sza`).

---

## HPC Benchmarks (`x86-64-v3` Mojo, 32 workers)

| Grid Family | Shape | Points | `events` (24 steps) | `position` (24 steps) | Total |
|---|---|---:|---:|---:|---:|
| `raqdps` | `638 x 768` | 489,984 | 23.7 ms | 48.7 ms | 72.4 ms |
| `geps_e1` | `721 x 1440` | 1,038,240 | 48.2 ms | 100.0 ms | 148.2 ms |
| `gdps_g0` | `1045 x 1140` | 1,191,300 | 56.8 ms | 109.6 ms | 166.4 ms |
| `hrdps_west` | `1180 x 1330` | 1,569,400 | 69.2 ms | 144.2 ms | 213.3 ms |
| `gdps_g1` | `1251 x 1801` | 2,253,051 | 98.0 ms | 206.5 ms | 304.5 ms |
| `hrdps_national` | `1290 x 2540` | 3,276,600 | 136.5 ms | 296.4 ms | 433.0 ms |
| `caps` | `1830 x 2230` | 4,080,900 | 162.5 ms | 367.1 ms | 529.6 ms |

- **145-step VOF HRDPS (`1290 x 2540`, 475M point-timesteps)**: `events145 = 822.6 ms`, `pos145 = 1,731.0 ms`, total `2.55 s`.
- **Thread scaling (HRDPS `events24`)**: `1` worker `3,612.2 ms` -> `4` workers `934.4 ms` -> `8` workers `467.2 ms` -> `16` workers `260.8 ms` -> `32` workers `141.3 ms` (**25.6x speedup**).
- **GeoParquet / Arrow (100,000 WKB Points)**: `attach_solar_arrow` in `71.9 ms`.
