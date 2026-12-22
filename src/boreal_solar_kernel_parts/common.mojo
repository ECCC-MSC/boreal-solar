"""Shared constants, worker pool sizing, refraction, and LUT interpolation."""

from std.math import clamp, floor, sin, tan
from std.python import Python

comptime PI: Float64 = 3.14159265358979323846
comptime DEG2RAD: Float64 = PI / 180.0
comptime RAD2DEG: Float64 = 180.0 / PI
comptime TILE_SIZE: Int = 4096
comptime INT64_MIN: Int64 = -9223372036854775808


def _workers(n: Int) raises -> Int:
    var workers: Int = 0
    try:
        var os = Python.import_module("os")
        var py_int = Python.import_module("builtins").int
        var r1 = String(py=os.environ.get("BOREAL_SOLAR_WORKERS", "")).strip()
        var r2 = String(py=os.environ.get("ORD_SOUMET_CPUS", "")).strip()
        var r3 = String(py=os.environ.get("OMP_NUM_THREADS", "")).strip()
        if r1.byte_length() > 0:
            workers = Int(py=py_int(r1))
        elif r2.byte_length() > 0:
            workers = Int(py=py_int(r2))
        elif r3.byte_length() > 0:
            workers = Int(py=py_int(r3))
        if workers <= 0:
            workers = Int(py=os.cpu_count())
            if workers > 32:
                workers = 32
    except:
        workers = 8
    if workers < 1:
        workers = 1
    if workers > n:
        workers = n
    return workers


def _py_nan64() raises -> Float64:
    var py_float = Python.import_module("builtins").float
    return Float64(py=py_float("nan"))


@always_inline
def _wrap_lon180(lon: Float64) -> Float64:
    return lon - 360.0 * floor((lon + 180.0) / 360.0)


@always_inline
def _wrap_24(h: Float64) -> Float64:
    var out = h - 24.0 * floor(h / 24.0)
    if out >= 24.0:
        out -= 24.0
    if out < 0.0:
        out += 24.0
    return out


@always_inline
def _refraction_noaa(elev_deg: Float64) -> Float64:
    """NOAA / Meeus piecewise atmospheric refraction correction (degrees)."""
    if elev_deg > 85.0:
        return 0.0
    if elev_deg > 5.0:
        var t = tan(elev_deg * DEG2RAD)
        return (58.1 / t - 0.07 / (t * t * t) + 0.000086 / (t * t * t * t * t)) / 3600.0
    if elev_deg > -0.575:
        return (
            1735.0
            + elev_deg * (-518.2 + elev_deg * (103.4 + elev_deg * (-12.79 + elev_deg * 0.711)))
        ) / 3600.0
    return (-20.774 / tan(elev_deg * DEG2RAD)) / 3600.0


@always_inline
def _eval_lut(lut: Span[Float64, _], day_idx: Int, hour: Float64) -> Float64:
    """Linearly interpolate a 49-node hourly LUT spanning [-12h, +36h]."""
    var x = clamp(hour + 12.0, 0.0, 48.0)
    var i0 = Int(floor(x))
    if i0 >= 48:
        i0 = 47
    var frac = x - Float64(i0)
    var base = day_idx * 49 + i0
    return lut[base] * (1.0 - frac) + lut[base + 1] * frac


@always_inline
def _sin_h0(depression_deg: Float64, semidiam_deg: Float64, dynamic_sd: Int) -> Float64:
    var h0 = depression_deg
    if dynamic_sd != 0:
        h0 = depression_deg + (0.2665638888888889 - semidiam_deg)
    return sin(h0 * DEG2RAD)
