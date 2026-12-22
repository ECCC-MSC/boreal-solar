"""Parallel refined sunrise, sunset, duration, regime, and daylight mask kernels in Mojo."""

from std.math import acos, clamp, cos, floor, round, sin
from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from max.algorithm import parallelize

from boreal_solar_kernel_parts.common import (
    DEG2RAD,
    INT64_MIN,
    RAD2DEG,
    _eval_lut,
    _py_nan64,
    _sin_h0,
    _workers,
    _wrap_24,
    _wrap_lon180,
)


@always_inline
def _solve_day(
    sin_lat: Float64,
    cos_lat: Float64,
    lon_norm: Float64,
    d_idx: Int,
    lut_sdec: Span[Float64, _],
    lut_cdec: Span[Float64, _],
    lut_eot: Span[Float64, _],
    lut_sd: Span[Float64, _],
    depression_deg: Float64,
    dynamic_sd: Int,
    nan64: Float64,
) -> Tuple[Float64, Float64, Float64, Int8]:
    """Solve refined (t_rise_h, t_set_h, dur_h, regime) for one day in [-12, +36] h."""
    var t_noon = 12.0 - lon_norm / 15.0
    for _ in range(2):
        var eot_n = _eval_lut(lut_eot, d_idx, t_noon)
        t_noon = 12.0 - lon_norm / 15.0 - eot_n

    var sdec_n = _eval_lut(lut_sdec, d_idx, t_noon)
    var cdec_n = _eval_lut(lut_cdec, d_idx, t_noon)
    var sd_n = _eval_lut(lut_sd, d_idx, t_noon)
    var sin_h0_n = _sin_h0(depression_deg, sd_n, dynamic_sd)

    var denom_n = cos_lat * cdec_n
    if denom_n < 1e-12:
        # Exact pole
        if sin_lat * sdec_n >= sin_h0_n:
            return (nan64, nan64, 24.0, Int8(1))
        return (nan64, nan64, 0.0, Int8(-1))

    var cos_ha_n = (sin_h0_n - sin_lat * sdec_n) / denom_n
    if cos_ha_n >= 1.0:
        return (nan64, nan64, 0.0, Int8(-1))

    var t_mid = t_noon - 12.0 if t_noon >= 12.0 else t_noon + 12.0
    var sdec_m = _eval_lut(lut_sdec, d_idx, t_mid)
    var cdec_m = _eval_lut(lut_cdec, d_idx, t_mid)
    var sd_m = _eval_lut(lut_sd, d_idx, t_mid)
    var sin_h0_m = _sin_h0(depression_deg, sd_m, dynamic_sd)
    var denom_m = cos_lat * cdec_m
    if denom_m >= 1e-12:
        var cos_ha_m = (sin_h0_m - sin_lat * sdec_m) / denom_m
        if cos_ha_m <= -1.0:
            return (nan64, nan64, 24.0, Int8(1))

    var cos_ha_0 = clamp(cos_ha_n, -1.0, 1.0)
    var ha_0 = acos(cos_ha_0) * RAD2DEG / 15.0
    var t_rise = t_noon - ha_0
    var t_set = t_noon + ha_0

    # Refine sunrise (2 iterations)
    for _ in range(2):
        var sdec_r = _eval_lut(lut_sdec, d_idx, t_rise)
        var cdec_r = _eval_lut(lut_cdec, d_idx, t_rise)
        var eot_r = _eval_lut(lut_eot, d_idx, t_rise)
        var sd_r = _eval_lut(lut_sd, d_idx, t_rise)
        var sin_h0_r = _sin_h0(depression_deg, sd_r, dynamic_sd)
        var tn_r = 12.0 - lon_norm / 15.0 - eot_r
        var ch_r = (sin_h0_r - sin_lat * sdec_r) / (cos_lat * cdec_r)
        var ha_r: Float64 = 0.0
        if ch_r <= -1.0:
            ha_r = 12.0
        elif ch_r < 1.0:
            ha_r = acos(ch_r) * RAD2DEG / 15.0
        t_rise = tn_r - ha_r

    # Refine sunset (2 iterations)
    for _ in range(2):
        var sdec_s = _eval_lut(lut_sdec, d_idx, t_set)
        var cdec_s = _eval_lut(lut_cdec, d_idx, t_set)
        var eot_s = _eval_lut(lut_eot, d_idx, t_set)
        var sd_s = _eval_lut(lut_sd, d_idx, t_set)
        var sin_h0_s = _sin_h0(depression_deg, sd_s, dynamic_sd)
        var tn_s = 12.0 - lon_norm / 15.0 - eot_s
        var ch_s = (sin_h0_s - sin_lat * sdec_s) / (cos_lat * cdec_s)
        var ha_s: Float64 = 0.0
        if ch_s <= -1.0:
            ha_s = 12.0
        elif ch_s < 1.0:
            ha_s = acos(ch_s) * RAD2DEG / 15.0
        t_set = tn_s + ha_s

    var dur = clamp(t_set - t_rise, 0.0, 24.0)
    return (t_rise, t_set, dur, Int8(0))


@always_inline
def _events_for_timestep(
    sin_lat: Float64,
    cos_lat: Float64,
    lon_norm: Float64,
    tz_off_h: Float64,
    t_sec: Int64,
    d_utc: Int,
    inst_sdec: Float64,
    inst_cdec: Float64,
    inst_gra: Float64,
    lut_sdec: Span[Float64, _],
    lut_cdec: Span[Float64, _],
    lut_eot: Span[Float64, _],
    lut_sd: Span[Float64, _],
    day_mid_sec: Span[Int64, _],
    n_days: Int,
    day_mode: Int,
    daylight_method: Int,
    depression_deg: Float64,
    dynamic_sd: Int,
    sin_dep_const: Float64,
    nan64: Float64,
) -> Tuple[Float64, Float64, Float64, Int8, UInt8, Int64, Int64]:
    """Compute (rise_rel_h, set_rel_h, dur_h, regime, is_day, rise_sec, set_sec)."""
    var lha_rad = (inst_gra + lon_norm) * DEG2RAD
    var cos_sza_inst = sin_lat * inst_sdec + cos_lat * inst_cdec * cos(lha_rad)
    var is_day_elev: UInt8 = 1 if cos_sza_inst >= sin_dep_const else 0

    if day_mode == 0 or day_mode == 1:
        var d_use = d_utc
        if day_mode == 1:
            var local_sec = Float64(t_sec) + tz_off_h * 3600.0
            var local_day = Int(floor(local_sec / 86400.0))
            var day0 = Int(day_mid_sec[0] // 86400)
            d_use = local_day - day0
            if d_use < 0:
                d_use = 0
            elif d_use >= n_days:
                d_use = n_days - 1

        var sol = _solve_day(
            sin_lat,
            cos_lat,
            lon_norm,
            d_use,
            lut_sdec,
            lut_cdec,
            lut_eot,
            lut_sd,
            depression_deg,
            dynamic_sd,
            nan64,
        )
        var t_rise = sol[0]
        var t_set = sol[1]
        var dur_h = sol[2]
        var reg = sol[3]

        var is_day = is_day_elev
        if daylight_method == 1:
            if reg == 1:
                is_day = UInt8(1)
            elif reg == -1:
                is_day = UInt8(0)
            else:
                var h_now = Float64(t_sec - day_mid_sec[d_use]) / 3600.0
                var tr_w = _wrap_24(t_rise)
                var ts_w = _wrap_24(t_set)
                var hn_w = _wrap_24(h_now)
                if ts_w < tr_w:
                    ts_w += 24.0
                if hn_w < tr_w:
                    hn_w += 24.0
                is_day = UInt8(1) if (hn_w >= tr_w and hn_w < ts_w) else UInt8(0)

        if reg != 0:
            return (nan64, nan64, dur_h, reg, is_day, INT64_MIN, INT64_MIN)

        var mid_s = day_mid_sec[d_use]
        var rise_s = mid_s + Int64(round(t_rise * 3600.0))
        var set_s = mid_s + Int64(round(t_set * 3600.0))
        return (t_rise, t_set, dur_h, reg, is_day, rise_s, set_s)

    # day_mode == 2 (next_prev): scan d_utc - 1, d_utc, d_utc + 1
    var d_lo = d_utc - 1 if d_utc > 0 else 0
    var d_hi = d_utc + 1 if d_utc + 1 < n_days else n_days - 1

    var prev_rise = INT64_MIN
    var next_rise = INT64_MIN
    var prev_set = INT64_MIN
    var next_set = INT64_MIN
    var dur_center: Float64 = 0.0
    var reg_center: Int8 = 0

    for d_cand in range(d_lo, d_hi + 1):
        var sol_c = _solve_day(
            sin_lat,
            cos_lat,
            lon_norm,
            d_cand,
            lut_sdec,
            lut_cdec,
            lut_eot,
            lut_sd,
            depression_deg,
            dynamic_sd,
            nan64,
        )
        if d_cand == d_utc:
            dur_center = sol_c[2]
            reg_center = sol_c[3]
        if sol_c[3] == 0:
            var mid_c = day_mid_sec[d_cand]
            var r_s = mid_c + Int64(round(sol_c[0] * 3600.0))
            var s_s = mid_c + Int64(round(sol_c[1] * 3600.0))
            if r_s <= t_sec:
                if prev_rise == INT64_MIN or r_s > prev_rise:
                    prev_rise = r_s
            else:
                if next_rise == INT64_MIN or r_s < next_rise:
                    next_rise = r_s
            if s_s <= t_sec:
                if prev_set == INT64_MIN or s_s > prev_set:
                    prev_set = s_s
            else:
                if next_set == INT64_MIN or s_s < next_set:
                    next_set = s_s

    var sel_rise = prev_rise if is_day_elev != 0 else next_rise
    var sel_set = next_set if is_day_elev != 0 else prev_set
    var mid_u = day_mid_sec[d_utc]
    var r_h = Float64(sel_rise - mid_u) / 3600.0 if sel_rise != INT64_MIN else nan64
    var s_h = Float64(sel_set - mid_u) / 3600.0 if sel_set != INT64_MIN else nan64
    return (r_h, s_h, dur_center, reg_center, is_day_elev, sel_rise, sel_set)


def solar_events_f64(
    lat_buf: PythonObject,
    lon_buf: PythonObject,
    tz_off_buf: PythonObject,
    lut_sdec_buf: PythonObject,
    lut_cdec_buf: PythonObject,
    lut_eot_buf: PythonObject,
    lut_sd_buf: PythonObject,
    day_mid_sec_buf: PythonObject,
    t_utc_sec_buf: PythonObject,
    t_day_idx_buf: PythonObject,
    inst_sdec_buf: PythonObject,
    inst_cdec_buf: PythonObject,
    inst_gra_buf: PythonObject,
    out_rise_f_buf: PythonObject,
    out_set_f_buf: PythonObject,
    out_rise_i_buf: PythonObject,
    out_set_i_buf: PythonObject,
    out_dur_buf: PythonObject,
    out_regime_buf: PythonObject,
    out_daylight_buf: PythonObject,
    n_pts_obj: PythonObject,
    n_times_obj: PythonObject,
    n_days_obj: PythonObject,
    day_mode_obj: PythonObject,
    time_encoding_obj: PythonObject,
    daylight_method_obj: PythonObject,
    depression_obj: PythonObject,
    dynamic_sd_obj: PythonObject,
    duration_scale_obj: PythonObject,
    ref_midnight_sec_obj: PythonObject,
) raises -> PythonObject:
    """Solve float64 solar events in parallel across spatial points."""
    var lat_span = from_numpy_array[DType.float64](lat_buf)
    var lon_span = from_numpy_array[DType.float64](lon_buf)
    var tz_span = from_numpy_array[DType.float64](tz_off_buf)
    var lut_sdec = from_numpy_array[DType.float64](lut_sdec_buf)
    var lut_cdec = from_numpy_array[DType.float64](lut_cdec_buf)
    var lut_eot = from_numpy_array[DType.float64](lut_eot_buf)
    var lut_sd = from_numpy_array[DType.float64](lut_sd_buf)
    var day_mid_sec = from_numpy_array[DType.int64](day_mid_sec_buf)
    var t_utc_sec = from_numpy_array[DType.int64](t_utc_sec_buf)
    var t_day_idx = from_numpy_array[DType.int32](t_day_idx_buf)
    var inst_sdec = from_numpy_array[DType.float64](inst_sdec_buf)
    var inst_cdec = from_numpy_array[DType.float64](inst_cdec_buf)
    var inst_gra = from_numpy_array[DType.float64](inst_gra_buf)

    var out_rf = from_numpy_array[DType.float64](out_rise_f_buf)
    var out_sf = from_numpy_array[DType.float64](out_set_f_buf)
    var out_ri = from_numpy_array[DType.int64](out_rise_i_buf)
    var out_si = from_numpy_array[DType.int64](out_set_i_buf)
    var out_dur = from_numpy_array[DType.float64](out_dur_buf)
    var out_reg = from_numpy_array[DType.int8](out_regime_buf)
    var out_day = from_numpy_array[DType.uint8](out_daylight_buf)

    var n_pts = Int(py=n_pts_obj)
    var n_times = Int(py=n_times_obj)
    var n_days = Int(py=n_days_obj)
    var day_mode = Int(py=day_mode_obj)
    var time_encoding = Int(py=time_encoding_obj)
    var daylight_method = Int(py=daylight_method_obj)
    var depression_deg = Float64(py=depression_obj)
    var dynamic_sd = Int(py=dynamic_sd_obj)
    var duration_scale = Float64(py=duration_scale_obj)
    var ref_midnight_sec = Int64(Int(py=ref_midnight_sec_obj))
    var sin_dep_const = sin(depression_deg * DEG2RAD)
    var nan64 = _py_nan64()

    if n_pts < 1 or n_times < 1:
        return Python.none()

    var workers = _workers(n_pts)
    var rf_ptr = out_rf.unsafe_ptr().unsafe_mut_cast[True]()
    var sf_ptr = out_sf.unsafe_ptr().unsafe_mut_cast[True]()
    var ri_ptr = out_ri.unsafe_ptr().unsafe_mut_cast[True]()
    var si_ptr = out_si.unsafe_ptr().unsafe_mut_cast[True]()
    var dur_ptr = out_dur.unsafe_ptr().unsafe_mut_cast[True]()
    var reg_ptr = out_reg.unsafe_ptr().unsafe_mut_cast[True]()
    var day_ptr = out_day.unsafe_ptr().unsafe_mut_cast[True]()

    def work(tid: Int) {
        imm rf_ptr,
        imm sf_ptr,
        imm ri_ptr,
        imm si_ptr,
        imm dur_ptr,
        imm reg_ptr,
        imm day_ptr,
        imm lat_span,
        imm lon_span,
        imm tz_span,
        imm lut_sdec,
        imm lut_cdec,
        imm lut_eot,
        imm lut_sd,
        imm day_mid_sec,
        imm t_utc_sec,
        imm t_day_idx,
        imm inst_sdec,
        imm inst_cdec,
        imm inst_gra,
        imm n_pts,
        imm n_times,
        imm n_days,
        imm workers,
        imm day_mode,
        imm time_encoding,
        imm daylight_method,
        imm depression_deg,
        imm dynamic_sd,
        imm duration_scale,
        imm ref_midnight_sec,
        imm sin_dep_const,
        imm nan64,
    }:
        var start = (n_pts * tid) // workers
        var stop = (n_pts * (tid + 1)) // workers
        for i in range(start, stop):
            var la = lat_span[i]
            var lo = lon_span[i]
            if la != la or lo != lo:
                for t in range(n_times):
                    var idx = t * n_pts + i
                    if time_encoding == 2:
                        ri_ptr.unsafe_store(idx, INT64_MIN)
                        si_ptr.unsafe_store(idx, INT64_MIN)
                    else:
                        rf_ptr.unsafe_store(idx, nan64)
                        sf_ptr.unsafe_store(idx, nan64)
                    dur_ptr.unsafe_store(idx, nan64)
                    reg_ptr.unsafe_store(idx, Int8(-1))
                    day_ptr.unsafe_store(idx, UInt8(0))
                continue

            var la_c = clamp(la, -90.0, 90.0)
            var lo_w = _wrap_lon180(lo)
            var la_rad = la_c * DEG2RAD
            var sin_lat = sin(la_rad)
            var cos_lat = cos(la_rad)
            var tz_h = tz_span[i] if day_mode == 1 else 0.0
            var cached_d: Int = -1
            var cached_rise: Float64 = nan64
            var cached_set: Float64 = nan64
            var cached_dur: Float64 = 0.0
            var cached_reg: Int8 = Int8(0)
            var cached_rise_s: Int64 = INT64_MIN
            var cached_set_s: Int64 = INT64_MIN

            for t in range(n_times):
                var idx = t * n_pts + i
                var d_utc = Int(t_day_idx[t])
                var res: Tuple[Float64, Float64, Float64, Int8, UInt8, Int64, Int64]
                if day_mode == 0 or day_mode == 1:
                    var d_use = d_utc
                    if day_mode == 1:
                        var local_sec = Float64(t_utc_sec[t]) + tz_h * 3600.0
                        var local_day = Int(floor(local_sec / 86400.0))
                        var day0 = Int(day_mid_sec[0] // 86400)
                        d_use = local_day - day0
                        if d_use < 0:
                            d_use = 0
                        elif d_use >= n_days:
                            d_use = n_days - 1

                    if d_use != cached_d:
                        var sol = _solve_day(
                            sin_lat,
                            cos_lat,
                            lo_w,
                            d_use,
                            lut_sdec,
                            lut_cdec,
                            lut_eot,
                            lut_sd,
                            depression_deg,
                            dynamic_sd,
                            nan64,
                        )
                        cached_d = d_use
                        cached_rise = sol[0]
                        cached_set = sol[1]
                        cached_dur = sol[2]
                        cached_reg = sol[3]
                        if cached_reg == 0:
                            var mid_s = day_mid_sec[d_use]
                            cached_rise_s = mid_s + Int64(round(cached_rise * 3600.0))
                            cached_set_s = mid_s + Int64(round(cached_set * 3600.0))
                        else:
                            cached_rise_s = INT64_MIN
                            cached_set_s = INT64_MIN

                    var is_day: UInt8
                    if daylight_method == 1:
                        if cached_reg == 1:
                            is_day = UInt8(1)
                        elif cached_reg == -1:
                            is_day = UInt8(0)
                        else:
                            var h_now = Float64(t_utc_sec[t] - day_mid_sec[d_use]) / 3600.0
                            var tr_w = _wrap_24(cached_rise)
                            var ts_w = _wrap_24(cached_set)
                            var hn_w = _wrap_24(h_now)
                            if ts_w < tr_w:
                                ts_w += 24.0
                            if hn_w < tr_w:
                                hn_w += 24.0
                            is_day = UInt8(1) if (hn_w >= tr_w and hn_w < ts_w) else UInt8(0)
                    else:
                        var lha_rad = (inst_gra[t] + lo_w) * DEG2RAD
                        var cos_sza_inst = sin_lat * inst_sdec[t] + cos_lat * inst_cdec[t] * cos(lha_rad)
                        is_day = UInt8(1) if cos_sza_inst >= sin_dep_const else UInt8(0)

                    res = (cached_rise, cached_set, cached_dur, cached_reg, is_day, cached_rise_s, cached_set_s)
                else:
                    res = _events_for_timestep(
                        sin_lat,
                        cos_lat,
                        lo_w,
                        tz_h,
                        t_utc_sec[t],
                        d_utc,
                        inst_sdec[t],
                        inst_cdec[t],
                        inst_gra[t],
                        lut_sdec,
                        lut_cdec,
                        lut_eot,
                        lut_sd,
                        day_mid_sec,
                        n_days,
                        day_mode,
                        daylight_method,
                        depression_deg,
                        dynamic_sd,
                        sin_dep_const,
                        nan64,
                    )
                if time_encoding == 2:
                    ri_ptr.unsafe_store(idx, res[5])
                    si_ptr.unsafe_store(idx, res[6])
                elif time_encoding == 1:
                    if res[5] == INT64_MIN:
                        rf_ptr.unsafe_store(idx, nan64)
                    else:
                        rf_ptr.unsafe_store(idx, Float64(res[5] - ref_midnight_sec) / 3600.0)
                    if res[6] == INT64_MIN:
                        sf_ptr.unsafe_store(idx, nan64)
                    else:
                        sf_ptr.unsafe_store(idx, Float64(res[6] - ref_midnight_sec) / 3600.0)
                else:
                    rf_ptr.unsafe_store(idx, _wrap_24(res[0]) if res[0] == res[0] else nan64)
                    sf_ptr.unsafe_store(idx, _wrap_24(res[1]) if res[1] == res[1] else nan64)

                dur_ptr.unsafe_store(idx, res[2] * duration_scale)
                reg_ptr.unsafe_store(idx, res[3])
                day_ptr.unsafe_store(idx, res[4])

    parallelize(work, workers, workers)
    _ = len(out_dur)
    return Python.none()


def solar_events_f32(
    lat_buf: PythonObject,
    lon_buf: PythonObject,
    tz_off_buf: PythonObject,
    lut_sdec_buf: PythonObject,
    lut_cdec_buf: PythonObject,
    lut_eot_buf: PythonObject,
    lut_sd_buf: PythonObject,
    day_mid_sec_buf: PythonObject,
    t_utc_sec_buf: PythonObject,
    t_day_idx_buf: PythonObject,
    inst_sdec_buf: PythonObject,
    inst_cdec_buf: PythonObject,
    inst_gra_buf: PythonObject,
    out_rise_f_buf: PythonObject,
    out_set_f_buf: PythonObject,
    out_rise_i_buf: PythonObject,
    out_set_i_buf: PythonObject,
    out_dur_buf: PythonObject,
    out_regime_buf: PythonObject,
    out_daylight_buf: PythonObject,
    n_pts_obj: PythonObject,
    n_times_obj: PythonObject,
    n_days_obj: PythonObject,
    day_mode_obj: PythonObject,
    time_encoding_obj: PythonObject,
    daylight_method_obj: PythonObject,
    depression_obj: PythonObject,
    dynamic_sd_obj: PythonObject,
    duration_scale_obj: PythonObject,
    ref_midnight_sec_obj: PythonObject,
) raises -> PythonObject:
    """Solve float32 solar events in parallel across spatial points (float64 internal math)."""
    var lat_span = from_numpy_array[DType.float32](lat_buf)
    var lon_span = from_numpy_array[DType.float32](lon_buf)
    var tz_span = from_numpy_array[DType.float64](tz_off_buf)
    var lut_sdec = from_numpy_array[DType.float64](lut_sdec_buf)
    var lut_cdec = from_numpy_array[DType.float64](lut_cdec_buf)
    var lut_eot = from_numpy_array[DType.float64](lut_eot_buf)
    var lut_sd = from_numpy_array[DType.float64](lut_sd_buf)
    var day_mid_sec = from_numpy_array[DType.int64](day_mid_sec_buf)
    var t_utc_sec = from_numpy_array[DType.int64](t_utc_sec_buf)
    var t_day_idx = from_numpy_array[DType.int32](t_day_idx_buf)
    var inst_sdec = from_numpy_array[DType.float64](inst_sdec_buf)
    var inst_cdec = from_numpy_array[DType.float64](inst_cdec_buf)
    var inst_gra = from_numpy_array[DType.float64](inst_gra_buf)

    var out_rf = from_numpy_array[DType.float32](out_rise_f_buf)
    var out_sf = from_numpy_array[DType.float32](out_set_f_buf)
    var out_ri = from_numpy_array[DType.int64](out_rise_i_buf)
    var out_si = from_numpy_array[DType.int64](out_set_i_buf)
    var out_dur = from_numpy_array[DType.float32](out_dur_buf)
    var out_reg = from_numpy_array[DType.int8](out_regime_buf)
    var out_day = from_numpy_array[DType.uint8](out_daylight_buf)

    var n_pts = Int(py=n_pts_obj)
    var n_times = Int(py=n_times_obj)
    var n_days = Int(py=n_days_obj)
    var day_mode = Int(py=day_mode_obj)
    var time_encoding = Int(py=time_encoding_obj)
    var daylight_method = Int(py=daylight_method_obj)
    var depression_deg = Float64(py=depression_obj)
    var dynamic_sd = Int(py=dynamic_sd_obj)
    var duration_scale = Float64(py=duration_scale_obj)
    var ref_midnight_sec = Int64(Int(py=ref_midnight_sec_obj))
    var sin_dep_const = sin(depression_deg * DEG2RAD)
    var nan64 = _py_nan64()
    var nan32 = Float32(nan64)

    if n_pts < 1 or n_times < 1:
        return Python.none()

    var workers = _workers(n_pts)
    var rf_ptr = out_rf.unsafe_ptr().unsafe_mut_cast[True]()
    var sf_ptr = out_sf.unsafe_ptr().unsafe_mut_cast[True]()
    var ri_ptr = out_ri.unsafe_ptr().unsafe_mut_cast[True]()
    var si_ptr = out_si.unsafe_ptr().unsafe_mut_cast[True]()
    var dur_ptr = out_dur.unsafe_ptr().unsafe_mut_cast[True]()
    var reg_ptr = out_reg.unsafe_ptr().unsafe_mut_cast[True]()
    var day_ptr = out_day.unsafe_ptr().unsafe_mut_cast[True]()

    def work(tid: Int) {
        imm rf_ptr,
        imm sf_ptr,
        imm ri_ptr,
        imm si_ptr,
        imm dur_ptr,
        imm reg_ptr,
        imm day_ptr,
        imm lat_span,
        imm lon_span,
        imm tz_span,
        imm lut_sdec,
        imm lut_cdec,
        imm lut_eot,
        imm lut_sd,
        imm day_mid_sec,
        imm t_utc_sec,
        imm t_day_idx,
        imm inst_sdec,
        imm inst_cdec,
        imm inst_gra,
        imm n_pts,
        imm n_times,
        imm n_days,
        imm workers,
        imm day_mode,
        imm time_encoding,
        imm daylight_method,
        imm depression_deg,
        imm dynamic_sd,
        imm duration_scale,
        imm ref_midnight_sec,
        imm sin_dep_const,
        imm nan64,
        imm nan32,
    }:
        var start = (n_pts * tid) // workers
        var stop = (n_pts * (tid + 1)) // workers
        for i in range(start, stop):
            var la = Float64(lat_span[i])
            var lo = Float64(lon_span[i])
            if la != la or lo != lo:
                for t in range(n_times):
                    var idx = t * n_pts + i
                    if time_encoding == 2:
                        ri_ptr.unsafe_store(idx, INT64_MIN)
                        si_ptr.unsafe_store(idx, INT64_MIN)
                    else:
                        rf_ptr.unsafe_store(idx, nan32)
                        sf_ptr.unsafe_store(idx, nan32)
                    dur_ptr.unsafe_store(idx, nan32)
                    reg_ptr.unsafe_store(idx, Int8(-1))
                    day_ptr.unsafe_store(idx, UInt8(0))
                continue

            var la_c = clamp(la, -90.0, 90.0)
            var lo_w = _wrap_lon180(lo)
            var la_rad = la_c * DEG2RAD
            var sin_lat = sin(la_rad)
            var cos_lat = cos(la_rad)
            var tz_h = tz_span[i] if day_mode == 1 else 0.0
            var cached_d: Int = -1
            var cached_rise: Float64 = nan64
            var cached_set: Float64 = nan64
            var cached_dur: Float64 = 0.0
            var cached_reg: Int8 = Int8(0)
            var cached_rise_s: Int64 = INT64_MIN
            var cached_set_s: Int64 = INT64_MIN

            for t in range(n_times):
                var idx = t * n_pts + i
                var d_utc = Int(t_day_idx[t])
                var res: Tuple[Float64, Float64, Float64, Int8, UInt8, Int64, Int64]
                if day_mode == 0 or day_mode == 1:
                    var d_use = d_utc
                    if day_mode == 1:
                        var local_sec = Float64(t_utc_sec[t]) + tz_h * 3600.0
                        var local_day = Int(floor(local_sec / 86400.0))
                        var day0 = Int(day_mid_sec[0] // 86400)
                        d_use = local_day - day0
                        if d_use < 0:
                            d_use = 0
                        elif d_use >= n_days:
                            d_use = n_days - 1

                    if d_use != cached_d:
                        var sol = _solve_day(
                            sin_lat,
                            cos_lat,
                            lo_w,
                            d_use,
                            lut_sdec,
                            lut_cdec,
                            lut_eot,
                            lut_sd,
                            depression_deg,
                            dynamic_sd,
                            nan64,
                        )
                        cached_d = d_use
                        cached_rise = sol[0]
                        cached_set = sol[1]
                        cached_dur = sol[2]
                        cached_reg = sol[3]
                        if cached_reg == 0:
                            var mid_s = day_mid_sec[d_use]
                            cached_rise_s = mid_s + Int64(round(cached_rise * 3600.0))
                            cached_set_s = mid_s + Int64(round(cached_set * 3600.0))
                        else:
                            cached_rise_s = INT64_MIN
                            cached_set_s = INT64_MIN

                    var is_day: UInt8
                    if daylight_method == 1:
                        if cached_reg == 1:
                            is_day = UInt8(1)
                        elif cached_reg == -1:
                            is_day = UInt8(0)
                        else:
                            var h_now = Float64(t_utc_sec[t] - day_mid_sec[d_use]) / 3600.0
                            var tr_w = _wrap_24(cached_rise)
                            var ts_w = _wrap_24(cached_set)
                            var hn_w = _wrap_24(h_now)
                            if ts_w < tr_w:
                                ts_w += 24.0
                            if hn_w < tr_w:
                                hn_w += 24.0
                            is_day = UInt8(1) if (hn_w >= tr_w and hn_w < ts_w) else UInt8(0)
                    else:
                        var lha_rad = (inst_gra[t] + lo_w) * DEG2RAD
                        var cos_sza_inst = sin_lat * inst_sdec[t] + cos_lat * inst_cdec[t] * cos(lha_rad)
                        is_day = UInt8(1) if cos_sza_inst >= sin_dep_const else UInt8(0)

                    res = (cached_rise, cached_set, cached_dur, cached_reg, is_day, cached_rise_s, cached_set_s)
                else:
                    res = _events_for_timestep(
                        sin_lat,
                        cos_lat,
                        lo_w,
                        tz_h,
                        t_utc_sec[t],
                        d_utc,
                        inst_sdec[t],
                        inst_cdec[t],
                        inst_gra[t],
                        lut_sdec,
                        lut_cdec,
                        lut_eot,
                        lut_sd,
                        day_mid_sec,
                        n_days,
                        day_mode,
                        daylight_method,
                        depression_deg,
                        dynamic_sd,
                        sin_dep_const,
                        nan64,
                    )
                if time_encoding == 2:
                    ri_ptr.unsafe_store(idx, res[5])
                    si_ptr.unsafe_store(idx, res[6])
                elif time_encoding == 1:
                    if res[5] == INT64_MIN:
                        rf_ptr.unsafe_store(idx, nan32)
                    else:
                        rf_ptr.unsafe_store(idx, Float32(Float64(res[5] - ref_midnight_sec) / 3600.0))
                    if res[6] == INT64_MIN:
                        sf_ptr.unsafe_store(idx, nan32)
                    else:
                        sf_ptr.unsafe_store(idx, Float32(Float64(res[6] - ref_midnight_sec) / 3600.0))
                else:
                    rf_ptr.unsafe_store(idx, Float32(_wrap_24(res[0])) if res[0] == res[0] else nan32)
                    sf_ptr.unsafe_store(idx, Float32(_wrap_24(res[1])) if res[1] == res[1] else nan32)

                dur_ptr.unsafe_store(idx, Float32(res[2] * duration_scale))
                reg_ptr.unsafe_store(idx, res[3])
                day_ptr.unsafe_store(idx, res[4])

    parallelize(work, workers, workers)
    _ = len(out_dur)
    return Python.none()
