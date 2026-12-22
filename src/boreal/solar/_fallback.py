"""Pure-NumPy fallback kernels matching Mojo solar_position and solar_events."""

from __future__ import annotations

import numpy as np

_DEG2RAD = np.pi / 180.0
_RAD2DEG = 180.0 / np.pi
_INT64_MIN = np.iinfo(np.int64).min


def _refraction_noaa_np(elev_deg: np.ndarray) -> np.ndarray:
    """NOAA / Meeus piecewise atmospheric refraction correction (degrees)."""
    out = np.zeros_like(elev_deg, dtype=np.float64)
    m_hi = elev_deg > 85.0
    m_mid = (~m_hi) & (elev_deg > 5.0)
    m_low = (~m_hi) & (~m_mid) & (elev_deg > -0.575)
    m_vlow = (~m_hi) & (~m_mid) & (~m_low)

    if np.any(m_mid):
        t = np.tan(elev_deg[m_mid] * _DEG2RAD)
        out[m_mid] = (58.1 / t - 0.07 / (t**3) + 0.000086 / (t**5)) / 3600.0
    if np.any(m_low):
        e = elev_deg[m_low]
        out[m_low] = (1735.0 + e * (-518.2 + e * (103.4 + e * (-12.79 + e * 0.711)))) / 3600.0
    if np.any(m_vlow):
        e = elev_deg[m_vlow]
        # Avoid tan(0) or tan(-90) blow-up
        t = np.tan(np.clip(e, -89.9, -0.575) * _DEG2RAD)
        out[m_vlow] = (-20.774 / t) / 3600.0
    return out


def solar_position_py(
    lat_1d: np.ndarray,
    lon_1d: np.ndarray,
    sin_dec: np.ndarray,
    cos_dec: np.ndarray,
    gast_ra: np.ndarray,
    *,
    refraction: bool,
    depression_deg: float,
    out_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (elevation, azimuth, cos_sza, is_daylight) of shape (T, N)."""
    n_pts = lat_1d.size
    n_times = sin_dec.size
    lat64 = np.asarray(lat_1d, dtype=np.float64)
    lon64 = np.asarray(lon_1d, dtype=np.float64)
    invalid = np.isnan(lat64) | np.isnan(lon64)

    la_c = np.clip(np.where(invalid, 0.0, lat64), -90.0, 90.0)
    lo_w = np.where(invalid, 0.0, lon64)
    lo_w = lo_w - 360.0 * np.floor((lo_w + 180.0) / 360.0)

    la_rad = la_c * _DEG2RAD
    sin_lat = np.sin(la_rad)[None, :]
    cos_lat = np.cos(la_rad)[None, :]
    lha_rad = (gast_ra[:, None] + lo_w[None, :]) * _DEG2RAD

    cos_sza = np.clip(sin_lat * sin_dec[:, None] + cos_lat * cos_dec[:, None] * np.cos(lha_rad), -1.0, 1.0)
    elev_geom = np.arcsin(cos_sza) * _RAD2DEG
    elev = elev_geom + _refraction_noaa_np(elev_geom) if refraction else elev_geom

    num = -cos_dec[:, None] * np.sin(lha_rad)
    den = cos_lat * sin_dec[:, None] - sin_lat * cos_dec[:, None] * np.cos(lha_rad)
    azim = np.mod(np.arctan2(num, den) * _RAD2DEG, 360.0)

    sin_dep = np.sin(depression_deg * _DEG2RAD)
    is_day = (cos_sza >= sin_dep).astype(np.uint8)

    if np.any(invalid):
        elev[:, invalid] = np.nan
        azim[:, invalid] = np.nan
        cos_sza[:, invalid] = np.nan
        is_day[:, invalid] = 0

    if n_pts == 0 or n_times == 0:
        return (
            np.empty((n_times, n_pts), dtype=out_dtype),
            np.empty((n_times, n_pts), dtype=out_dtype),
            np.empty((n_times, n_pts), dtype=out_dtype),
            np.empty((n_times, n_pts), dtype=np.uint8),
        )

    return (
        elev.astype(out_dtype, copy=False),
        azim.astype(out_dtype, copy=False),
        cos_sza.astype(out_dtype, copy=False),
        is_day,
    )


def _eval_lut_vec(lut_day: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """Linearly interpolate a 49-node LUT row (or per-element rows) at `hour` in [-12, 36]."""
    x = np.clip(hour + 12.0, 0.0, 48.0)
    i0 = np.minimum(np.floor(x).astype(np.int64), 47)
    frac = x - i0
    if lut_day.ndim == 1:
        return lut_day[i0] * (1.0 - frac) + lut_day[i0 + 1] * frac
    idx = np.arange(hour.size)
    return lut_day[idx, i0] * (1.0 - frac) + lut_day[idx, i0 + 1] * frac


def _solve_day_vec(
    sin_lat: np.ndarray,
    cos_lat: np.ndarray,
    lon_norm: np.ndarray,
    d_idx: np.ndarray | int,
    lut_sdec: np.ndarray,
    lut_cdec: np.ndarray,
    lut_eot: np.ndarray,
    lut_sd: np.ndarray,
    depression_deg: float,
    dynamic_sd: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 2-iteration refined rise/set/duration/regime for N points."""
    n = lon_norm.size
    ls = lut_sdec[d_idx]
    lc = lut_cdec[d_idx]
    le = lut_eot[d_idx]
    ld = lut_sd[d_idx]

    t_noon = 12.0 - lon_norm / 15.0
    for _ in range(2):
        t_noon = 12.0 - lon_norm / 15.0 - _eval_lut_vec(le, t_noon)

    sdec_n = _eval_lut_vec(ls, t_noon)
    cdec_n = _eval_lut_vec(lc, t_noon)
    sd_n = _eval_lut_vec(ld, t_noon)
    h0_n = depression_deg + (0.2665638888888889 - sd_n) if dynamic_sd else depression_deg
    sin_h0_n = np.sin(h0_n * _DEG2RAD)

    denom_n = cos_lat * cdec_n
    pole = denom_n < 1e-12
    safe_denom_n = np.where(pole, 1.0, denom_n)
    cos_ha_n = (sin_h0_n - sin_lat * sdec_n) / safe_denom_n

    t_mid = np.where(t_noon >= 12.0, t_noon - 12.0, t_noon + 12.0)
    sdec_m = _eval_lut_vec(ls, t_mid)
    cdec_m = _eval_lut_vec(lc, t_mid)
    sd_m = _eval_lut_vec(ld, t_mid)
    h0_m = depression_deg + (0.2665638888888889 - sd_m) if dynamic_sd else depression_deg
    sin_h0_m = np.sin(h0_m * _DEG2RAD)
    denom_m = cos_lat * cdec_m
    safe_denom_m = np.where(denom_m < 1e-12, 1.0, denom_m)
    cos_ha_m = (sin_h0_m - sin_lat * sdec_m) / safe_denom_m

    regime = np.zeros(n, dtype=np.int8)
    polar_night = (pole & (sin_lat * sdec_n < sin_h0_n)) | (~pole & (cos_ha_n >= 1.0))
    polar_day = (pole & (sin_lat * sdec_n >= sin_h0_n)) | (
        ~pole & (~polar_night) & (denom_m >= 1e-12) & (cos_ha_m <= -1.0)
    )
    regime[polar_night] = -1
    regime[polar_day] = 1

    normal = regime == 0
    t_rise = np.full(n, np.nan, dtype=np.float64)
    t_set = np.full(n, np.nan, dtype=np.float64)
    dur = np.zeros(n, dtype=np.float64)
    dur[polar_day] = 24.0

    if np.any(normal):
        ha_0 = np.arccos(np.clip(cos_ha_n, -1.0, 1.0)) * _RAD2DEG / 15.0
        tr = t_noon - ha_0
        ts = t_noon + ha_0

        for _ in range(2):
            sdec_r = _eval_lut_vec(ls, tr)
            cdec_r = _eval_lut_vec(lc, tr)
            eot_r = _eval_lut_vec(le, tr)
            sd_r = _eval_lut_vec(ld, tr)
            h0_r = depression_deg + (0.2665638888888889 - sd_r) if dynamic_sd else depression_deg
            sin_h0_r = np.sin(h0_r * _DEG2RAD)
            tn_r = 12.0 - lon_norm / 15.0 - eot_r
            ch_r = (sin_h0_r - sin_lat * sdec_r) / np.where(pole, 1.0, cos_lat * cdec_r)
            ha_r = np.where(
                ch_r <= -1.0, 12.0, np.where(ch_r >= 1.0, 0.0, np.arccos(np.clip(ch_r, -1.0, 1.0)) * _RAD2DEG / 15.0)
            )
            tr = tn_r - ha_r

        for _ in range(2):
            sdec_s = _eval_lut_vec(ls, ts)
            cdec_s = _eval_lut_vec(lc, ts)
            eot_s = _eval_lut_vec(le, ts)
            sd_s = _eval_lut_vec(ld, ts)
            h0_s = depression_deg + (0.2665638888888889 - sd_s) if dynamic_sd else depression_deg
            sin_h0_s = np.sin(h0_s * _DEG2RAD)
            tn_s = 12.0 - lon_norm / 15.0 - eot_s
            ch_s = (sin_h0_s - sin_lat * sdec_s) / np.where(pole, 1.0, cos_lat * cdec_s)
            ha_s = np.where(
                ch_s <= -1.0, 12.0, np.where(ch_s >= 1.0, 0.0, np.arccos(np.clip(ch_s, -1.0, 1.0)) * _RAD2DEG / 15.0)
            )
            ts = tn_s + ha_s

        t_rise[normal] = tr[normal]
        t_set[normal] = ts[normal]
        dur[normal] = np.clip(ts[normal] - tr[normal], 0.0, 24.0)

    return t_rise, t_set, dur, regime


def solar_events_py(
    lat_1d: np.ndarray,
    lon_1d: np.ndarray,
    tz_off_1d: np.ndarray,
    lut_sdec: np.ndarray,
    lut_cdec: np.ndarray,
    lut_eot: np.ndarray,
    lut_sd: np.ndarray,
    day_mid_sec: np.ndarray,
    t_utc_sec: np.ndarray,
    t_day_idx: np.ndarray,
    inst_sdec: np.ndarray,
    inst_cdec: np.ndarray,
    inst_gra: np.ndarray,
    *,
    day_mode: int,
    time_encoding: int,
    daylight_method: int,
    depression_deg: float,
    dynamic_sd: bool,
    duration_scale: float,
    ref_midnight_sec: int,
    out_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy fallback matching Mojo solar_events."""
    n_pts = lat_1d.size
    n_times = t_utc_sec.size
    n_days = day_mid_sec.size

    lat64 = np.asarray(lat_1d, dtype=np.float64)
    lon64 = np.asarray(lon_1d, dtype=np.float64)
    invalid = np.isnan(lat64) | np.isnan(lon64)
    la_c = np.clip(np.where(invalid, 0.0, lat64), -90.0, 90.0)
    lo_w = np.where(invalid, 0.0, lon64)
    lo_w = lo_w - 360.0 * np.floor((lo_w + 180.0) / 360.0)

    la_rad = la_c * _DEG2RAD
    sin_lat = np.sin(la_rad)
    cos_lat = np.cos(la_rad)
    sin_dep_const = np.sin(depression_deg * _DEG2RAD)

    if time_encoding == 2:
        out_rise = np.full((n_times, n_pts), _INT64_MIN, dtype=np.int64)
        out_set = np.full((n_times, n_pts), _INT64_MIN, dtype=np.int64)
    else:
        out_rise = np.full((n_times, n_pts), np.nan, dtype=out_dtype)
        out_set = np.full((n_times, n_pts), np.nan, dtype=out_dtype)

    out_dur = np.full((n_times, n_pts), np.nan, dtype=out_dtype)
    out_reg = np.full((n_times, n_pts), -1, dtype=np.int8)
    out_day = np.zeros((n_times, n_pts), dtype=np.uint8)

    day0 = int(day_mid_sec[0] // 86400)

    for t in range(n_times):
        t_sec = int(t_utc_sec[t])
        d_utc = int(t_day_idx[t])
        lha_rad = (inst_gra[t] + lo_w) * _DEG2RAD
        cos_sza_inst = sin_lat * inst_sdec[t] + cos_lat * inst_cdec[t] * np.cos(lha_rad)
        is_day_elev = (cos_sza_inst >= sin_dep_const).astype(np.uint8)

        if day_mode in (0, 1):
            if day_mode == 1:
                local_day = np.floor((float(t_sec) + tz_off_1d * 3600.0) / 86400.0).astype(np.int64)
                d_use: np.ndarray | int = np.clip(local_day - day0, 0, n_days - 1)
            else:
                d_use = d_utc

            tr, ts, dur_h, reg = _solve_day_vec(
                sin_lat, cos_lat, lo_w, d_use, lut_sdec, lut_cdec, lut_eot, lut_sd, depression_deg, dynamic_sd
            )

            is_day = is_day_elev.copy()
            if daylight_method == 1:
                is_day[reg == 1] = 1
                is_day[reg == -1] = 0
                norm = reg == 0
                if np.any(norm):
                    mid_s_arr = (
                        day_mid_sec[d_use] if isinstance(d_use, np.ndarray) else np.full(n_pts, day_mid_sec[d_use])
                    )
                    h_now = (t_sec - mid_s_arr[norm]) / 3600.0
                    tr_w = np.mod(tr[norm], 24.0)
                    ts_w = np.mod(ts[norm], 24.0)
                    hn_w = np.mod(h_now, 24.0)
                    ts_w = np.where(ts_w < tr_w, ts_w + 24.0, ts_w)
                    hn_w = np.where(hn_w < tr_w, hn_w + 24.0, hn_w)
                    is_day[norm] = ((hn_w >= tr_w) & (hn_w < ts_w)).astype(np.uint8)

            mid_s = day_mid_sec[d_use] if isinstance(d_use, np.ndarray) else np.full(n_pts, day_mid_sec[d_use])
            norm = reg == 0
            rise_s = np.full(n_pts, _INT64_MIN, dtype=np.int64)
            set_s = np.full(n_pts, _INT64_MIN, dtype=np.int64)
            rise_s[norm] = mid_s[norm] + np.round(tr[norm] * 3600.0).astype(np.int64)
            set_s[norm] = mid_s[norm] + np.round(ts[norm] * 3600.0).astype(np.int64)

            if time_encoding == 2:
                out_rise[t] = rise_s
                out_set[t] = set_s
            elif time_encoding == 1:
                r_cont = np.where(norm, (rise_s - ref_midnight_sec) / 3600.0, np.nan)
                s_cont = np.where(norm, (set_s - ref_midnight_sec) / 3600.0, np.nan)
                out_rise[t] = r_cont.astype(out_dtype)
                out_set[t] = s_cont.astype(out_dtype)
            else:
                out_rise[t] = np.where(norm, np.mod(tr, 24.0), np.nan).astype(out_dtype)
                out_set[t] = np.where(norm, np.mod(ts, 24.0), np.nan).astype(out_dtype)

            out_dur[t] = (dur_h * duration_scale).astype(out_dtype)
            out_reg[t] = reg
            out_day[t] = is_day
        else:
            # day_mode == 2 (next_prev)
            d_lo = max(0, d_utc - 1)
            d_hi = min(n_days - 1, d_utc + 1)
            prev_rise = np.full(n_pts, _INT64_MIN, dtype=np.int64)
            next_rise = np.full(n_pts, _INT64_MIN, dtype=np.int64)
            prev_set = np.full(n_pts, _INT64_MIN, dtype=np.int64)
            next_set = np.full(n_pts, _INT64_MIN, dtype=np.int64)
            dur_c = np.zeros(n_pts, dtype=np.float64)
            reg_c = np.zeros(n_pts, dtype=np.int8)

            for d_cand in range(d_lo, d_hi + 1):
                tr_c, ts_c, du_c, rg_c = _solve_day_vec(
                    sin_lat, cos_lat, lo_w, d_cand, lut_sdec, lut_cdec, lut_eot, lut_sd, depression_deg, dynamic_sd
                )
                if d_cand == d_utc:
                    dur_c = du_c
                    reg_c = rg_c
                norm_c = rg_c == 0
                if np.any(norm_c):
                    mid_c = int(day_mid_sec[d_cand])
                    r_s = np.full(n_pts, _INT64_MIN, dtype=np.int64)
                    s_s = np.full(n_pts, _INT64_MIN, dtype=np.int64)
                    r_s[norm_c] = mid_c + np.round(tr_c[norm_c] * 3600.0).astype(np.int64)
                    s_s[norm_c] = mid_c + np.round(ts_c[norm_c] * 3600.0).astype(np.int64)

                    m_pr = norm_c & (r_s <= t_sec) & ((prev_rise == _INT64_MIN) | (r_s > prev_rise))
                    prev_rise[m_pr] = r_s[m_pr]
                    m_nr = norm_c & (r_s > t_sec) & ((next_rise == _INT64_MIN) | (r_s < next_rise))
                    next_rise[m_nr] = r_s[m_nr]

                    m_ps = norm_c & (s_s <= t_sec) & ((prev_set == _INT64_MIN) | (s_s > prev_set))
                    prev_set[m_ps] = s_s[m_ps]
                    m_ns = norm_c & (s_s > t_sec) & ((next_set == _INT64_MIN) | (s_s < next_set))
                    next_set[m_ns] = s_s[m_ns]

            day_b = is_day_elev != 0
            sel_rise = np.where(day_b, prev_rise, next_rise)
            sel_set = np.where(day_b, next_set, prev_set)
            mid_u = int(day_mid_sec[d_utc])

            if time_encoding == 2:
                out_rise[t] = sel_rise
                out_set[t] = sel_set
            elif time_encoding == 1:
                out_rise[t] = np.where(sel_rise != _INT64_MIN, (sel_rise - ref_midnight_sec) / 3600.0, np.nan).astype(
                    out_dtype
                )
                out_set[t] = np.where(sel_set != _INT64_MIN, (sel_set - ref_midnight_sec) / 3600.0, np.nan).astype(
                    out_dtype
                )
            else:
                r_h = np.where(sel_rise != _INT64_MIN, np.mod((sel_rise - mid_u) / 3600.0, 24.0), np.nan)
                s_h = np.where(sel_set != _INT64_MIN, np.mod((sel_set - mid_u) / 3600.0, 24.0), np.nan)
                out_rise[t] = r_h.astype(out_dtype)
                out_set[t] = s_h.astype(out_dtype)

            out_dur[t] = (dur_c * duration_scale).astype(out_dtype)
            out_reg[t] = reg_c
            out_day[t] = is_day_elev

        if np.any(invalid):
            if time_encoding == 2:
                out_rise[t, invalid] = _INT64_MIN
                out_set[t, invalid] = _INT64_MIN
            else:
                out_rise[t, invalid] = np.nan
                out_set[t, invalid] = np.nan
            out_dur[t, invalid] = np.nan
            out_reg[t, invalid] = -1
            out_day[t, invalid] = 0

    return out_rise, out_set, out_dur, out_reg, out_day
