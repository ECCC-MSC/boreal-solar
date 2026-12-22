"""Cache-tiled parallel instantaneous solar position kernels in Mojo."""

from std.math import asin, atan2, clamp, cos, floor, sin, sqrt
from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from max.algorithm import parallelize

from boreal_solar_kernel_parts.common import (
    DEG2RAD,
    RAD2DEG,
    TILE_SIZE,
    _py_nan64,
    _refraction_noaa,
    _workers,
    _wrap_lon180,
)


@always_inline
def _eval_pos_one(
    sin_lat: Float64,
    cos_lat: Float64,
    lon_deg: Float64,
    sin_dec: Float64,
    cos_dec: Float64,
    gast_ra: Float64,
    sin_dep: Float64,
    refraction: Int,
) -> Tuple[Float64, Float64, Float64, UInt8]:
    var lha_rad = (gast_ra + lon_deg) * DEG2RAD
    var cos_lha = cos(lha_rad)
    var sin_lha = sin(lha_rad)

    var cos_sza = clamp(sin_lat * sin_dec + cos_lat * cos_dec * cos_lha, -1.0, 1.0)
    var elev_geom = asin(cos_sza) * RAD2DEG
    var elev_out = elev_geom
    if refraction != 0:
        elev_out = elev_geom + _refraction_noaa(elev_geom)

    var num = -cos_dec * sin_lha
    var den = cos_lat * sin_dec - sin_lat * cos_dec * cos_lha
    var azim = atan2(num, den) * RAD2DEG
    azim = azim - 360.0 * floor(azim / 360.0)
    if azim >= 360.0:
        azim -= 360.0
    if azim < 0.0:
        azim += 360.0

    var is_day: UInt8 = 1 if cos_sza >= sin_dep else 0
    return (elev_out, azim, cos_sza, is_day)


def solar_position_f64(
    lat_buf: PythonObject,
    lon_buf: PythonObject,
    sin_dec_buf: PythonObject,
    cos_dec_buf: PythonObject,
    gast_ra_buf: PythonObject,
    out_elev_buf: PythonObject,
    out_azim_buf: PythonObject,
    out_csza_buf: PythonObject,
    out_day_buf: PythonObject,
    n_times_obj: PythonObject,
    refraction_obj: PythonObject,
    depression_obj: PythonObject,
) raises -> PythonObject:
    """Compute float64 solar elevation, azimuth, cos_sza, and is_daylight for (T, N)."""
    var lat_span = from_numpy_array[DType.float64](lat_buf)
    var lon_span = from_numpy_array[DType.float64](lon_buf)
    var sdec_span = from_numpy_array[DType.float64](sin_dec_buf)
    var cdec_span = from_numpy_array[DType.float64](cos_dec_buf)
    var gra_span = from_numpy_array[DType.float64](gast_ra_buf)

    var elev_span = from_numpy_array[DType.float64](out_elev_buf)
    var azim_span = from_numpy_array[DType.float64](out_azim_buf)
    var csza_span = from_numpy_array[DType.float64](out_csza_buf)
    var day_span = from_numpy_array[DType.uint8](out_day_buf)

    var n_pts = len(lat_span)
    var n_times = Int(py=n_times_obj)
    var refraction = Int(py=refraction_obj)
    var sin_dep = sin(Float64(py=depression_obj) * DEG2RAD)
    var nan64 = _py_nan64()

    if n_pts < 1 or n_times < 1:
        return Python.none()

    var workers = _workers(n_pts)
    var elev_ptr = elev_span.unsafe_ptr().unsafe_mut_cast[True]()
    var azim_ptr = azim_span.unsafe_ptr().unsafe_mut_cast[True]()
    var csza_ptr = csza_span.unsafe_ptr().unsafe_mut_cast[True]()
    var day_ptr = day_span.unsafe_ptr().unsafe_mut_cast[True]()

    def work(tid: Int) {
        imm elev_ptr,
        imm azim_ptr,
        imm csza_ptr,
        imm day_ptr,
        imm lat_span,
        imm lon_span,
        imm sdec_span,
        imm cdec_span,
        imm gra_span,
        imm n_pts,
        imm n_times,
        imm workers,
        imm refraction,
        imm sin_dep,
        imm nan64,
    }:
        var start = (n_pts * tid) // workers
        var stop = (n_pts * (tid + 1)) // workers
        var b = start
        while b < stop:
            var b_end = b + TILE_SIZE
            if b_end > stop:
                b_end = stop
            for t in range(n_times):
                var sdec = sdec_span[t]
                var cdec = cdec_span[t]
                var gra = gra_span[t]
                var out_base = t * n_pts
                for i in range(b, b_end):
                    var la = lat_span[i]
                    var lo = lon_span[i]
                    if la != la or lo != lo:
                        elev_ptr.unsafe_store(out_base + i, nan64)
                        azim_ptr.unsafe_store(out_base + i, nan64)
                        csza_ptr.unsafe_store(out_base + i, nan64)
                        day_ptr.unsafe_store(out_base + i, UInt8(0))
                        continue
                    var la_c = clamp(la, -90.0, 90.0)
                    var lo_w = _wrap_lon180(lo)
                    var la_rad = la_c * DEG2RAD
                    var res = _eval_pos_one(
                        sin(la_rad),
                        cos(la_rad),
                        lo_w,
                        sdec,
                        cdec,
                        gra,
                        sin_dep,
                        refraction,
                    )
                    elev_ptr.unsafe_store(out_base + i, res[0])
                    azim_ptr.unsafe_store(out_base + i, res[1])
                    csza_ptr.unsafe_store(out_base + i, res[2])
                    day_ptr.unsafe_store(out_base + i, res[3])
            b = b_end

    parallelize(work, workers, workers)
    _ = len(elev_span)
    return Python.none()


def solar_position_f32(
    lat_buf: PythonObject,
    lon_buf: PythonObject,
    sin_dec_buf: PythonObject,
    cos_dec_buf: PythonObject,
    gast_ra_buf: PythonObject,
    out_elev_buf: PythonObject,
    out_azim_buf: PythonObject,
    out_csza_buf: PythonObject,
    out_day_buf: PythonObject,
    n_times_obj: PythonObject,
    refraction_obj: PythonObject,
    depression_obj: PythonObject,
) raises -> PythonObject:
    """Compute float32 solar elevation, azimuth, cos_sza, and is_daylight for (T, N)."""
    var lat_span = from_numpy_array[DType.float32](lat_buf)
    var lon_span = from_numpy_array[DType.float32](lon_buf)
    var sdec_span = from_numpy_array[DType.float64](sin_dec_buf)
    var cdec_span = from_numpy_array[DType.float64](cos_dec_buf)
    var gra_span = from_numpy_array[DType.float64](gast_ra_buf)

    var elev_span = from_numpy_array[DType.float32](out_elev_buf)
    var azim_span = from_numpy_array[DType.float32](out_azim_buf)
    var csza_span = from_numpy_array[DType.float32](out_csza_buf)
    var day_span = from_numpy_array[DType.uint8](out_day_buf)

    var n_pts = len(lat_span)
    var n_times = Int(py=n_times_obj)
    var refraction = Int(py=refraction_obj)
    var sin_dep = sin(Float64(py=depression_obj) * DEG2RAD)
    var nan32 = Float32(_py_nan64())

    if n_pts < 1 or n_times < 1:
        return Python.none()

    var workers = _workers(n_pts)
    var elev_ptr = elev_span.unsafe_ptr().unsafe_mut_cast[True]()
    var azim_ptr = azim_span.unsafe_ptr().unsafe_mut_cast[True]()
    var csza_ptr = csza_span.unsafe_ptr().unsafe_mut_cast[True]()
    var day_ptr = day_span.unsafe_ptr().unsafe_mut_cast[True]()

    def work(tid: Int) {
        imm elev_ptr,
        imm azim_ptr,
        imm csza_ptr,
        imm day_ptr,
        imm lat_span,
        imm lon_span,
        imm sdec_span,
        imm cdec_span,
        imm gra_span,
        imm n_pts,
        imm n_times,
        imm workers,
        imm refraction,
        imm sin_dep,
        imm nan32,
    }:
        var start = (n_pts * tid) // workers
        var stop = (n_pts * (tid + 1)) // workers
        var b = start
        while b < stop:
            var b_end = b + TILE_SIZE
            if b_end > stop:
                b_end = stop
            for t in range(n_times):
                var sdec = sdec_span[t]
                var cdec = cdec_span[t]
                var gra = gra_span[t]
                var out_base = t * n_pts
                for i in range(b, b_end):
                    var la = Float64(lat_span[i])
                    var lo = Float64(lon_span[i])
                    if la != la or lo != lo:
                        elev_ptr.unsafe_store(out_base + i, nan32)
                        azim_ptr.unsafe_store(out_base + i, nan32)
                        csza_ptr.unsafe_store(out_base + i, nan32)
                        day_ptr.unsafe_store(out_base + i, UInt8(0))
                        continue
                    var la_c = clamp(la, -90.0, 90.0)
                    var lo_w = _wrap_lon180(lo)
                    var la_rad = la_c * DEG2RAD
                    var res = _eval_pos_one(
                        sin(la_rad),
                        cos(la_rad),
                        lo_w,
                        sdec,
                        cdec,
                        gra,
                        sin_dep,
                        refraction,
                    )
                    elev_ptr.unsafe_store(out_base + i, Float32(res[0]))
                    azim_ptr.unsafe_store(out_base + i, Float32(res[1]))
                    csza_ptr.unsafe_store(out_base + i, Float32(res[2]))
                    day_ptr.unsafe_store(out_base + i, res[3])
            b = b_end

    parallelize(work, workers, workers)
    _ = len(elev_span)
    return Python.none()
