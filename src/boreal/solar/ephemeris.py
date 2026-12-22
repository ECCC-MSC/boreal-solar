"""High-accuracy vectorized Meeus / NOAA solar ephemeris (time-only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_UNIX_EPOCH_JD = 2440587.5
_J2000_JD = 2451545.0
_DEG2RAD = np.pi / 180.0
_RAD2DEG = 180.0 / np.pi


@dataclass(frozen=True, slots=True)
class SolarEphemeris:
    """Time-only solar ephemeris evaluated at UTC timestamps."""

    unix_seconds: np.ndarray
    jd_utc: np.ndarray
    declination_deg: np.ndarray
    sin_dec: np.ndarray
    cos_dec: np.ndarray
    ra_deg: np.ndarray
    eot_hours: np.ndarray
    eot_min: np.ndarray
    radius_au: np.ndarray
    semidiameter_deg: np.ndarray
    gast_deg: np.ndarray


def delta_t_seconds(decimal_year: np.ndarray) -> np.ndarray:
    """Espenak & Meeus (2006) polynomial approximation for ΔT = TT - UT1 (seconds)."""
    y = np.asarray(decimal_year, dtype=np.float64)
    dt = np.empty_like(y, dtype=np.float64)

    m_2005_2050 = (y >= 2005.0) & (y < 2050.0)
    t1 = y[m_2005_2050] - 2000.0
    dt[m_2005_2050] = 62.92 + 0.32217 * t1 + 0.005589 * t1 * t1

    m_1986_2005 = (y >= 1986.0) & (y < 2005.0)
    t2 = y[m_1986_2005] - 2000.0
    dt[m_1986_2005] = (
        63.86 + 0.3345 * t2 - 0.060374 * t2 * t2 + 0.0017275 * t2**3 + 0.000651814 * t2**4 + 0.00002373599 * t2**5
    )

    m_2050_2150 = (y >= 2050.0) & (y <= 2150.0)
    u = (y[m_2050_2150] - 1820.0) / 100.0
    dt[m_2050_2150] = -20.0 + 32.0 * u * u - 0.5628 * (2150.0 - y[m_2050_2150])

    m_other = ~(m_2005_2050 | m_1986_2005 | m_2050_2150)
    if np.any(m_other):
        u_o = (y[m_other] - 1820.0) / 100.0
        dt[m_other] = -20.0 + 32.0 * u_o * u_o

    return dt


def compute_ephemeris(unix_seconds: np.ndarray) -> SolarEphemeris:
    """Compute Meeus Ch. 25 / NOAA solar ephemeris for 1D float64 UTC unix seconds."""
    sec = np.ascontiguousarray(unix_seconds, dtype=np.float64)
    jd_utc = _UNIX_EPOCH_JD + sec / 86400.0
    dec_year = 2000.0 + (jd_utc - _J2000_JD) / 365.25
    dt = delta_t_seconds(dec_year)
    jd_tt = jd_utc + dt / 86400.0

    jc = (jd_tt - _J2000_JD) / 36525.0

    # Geometric mean longitude & mean anomaly (degrees)
    l0 = np.mod(280.46646 + jc * (36000.76983 + jc * 0.0003032), 360.0)
    m_deg = np.mod(357.52911 + jc * (35999.05029 - jc * 0.0001537), 360.0)
    m_rad = m_deg * _DEG2RAD

    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)

    # Equation of center (degrees)
    eq_center = (
        np.sin(m_rad) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + np.sin(2.0 * m_rad) * (0.019993 - 0.000101 * jc)
        + np.sin(3.0 * m_rad) * 0.000289
    )

    true_lon_deg = l0 + eq_center
    true_anom_rad = (m_deg + eq_center) * _DEG2RAD

    # Sun-Earth distance (AU) and apparent angular semidiameter (degrees)
    radius_au = (1.000001018 * (1.0 - ecc * ecc)) / (1.0 + ecc * np.cos(true_anom_rad))
    semidiameter_deg = (959.63 / 3600.0) / radius_au

    # Apparent ecliptic longitude & nutation/aberration
    omega_rad = (125.04 - 1934.136 * jc) * _DEG2RAD
    app_lon_rad = (true_lon_deg - 0.00569 - 0.00478 * np.sin(omega_rad)) * _DEG2RAD

    # Mean & apparent obliquity of the ecliptic
    mean_obliq = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0
    obliq_rad = (mean_obliq + 0.00256 * np.cos(omega_rad)) * _DEG2RAD

    sin_obliq = np.sin(obliq_rad)
    cos_obliq = np.cos(obliq_rad)
    sin_app = np.sin(app_lon_rad)
    cos_app = np.cos(app_lon_rad)

    sin_dec = sin_obliq * sin_app
    cos_dec = np.sqrt(np.maximum(0.0, 1.0 - sin_dec * sin_dec))
    declination_deg = np.arcsin(np.clip(sin_dec, -1.0, 1.0)) * _RAD2DEG

    ra_deg = np.mod(np.arctan2(cos_obliq * sin_app, cos_app) * _RAD2DEG, 360.0)

    # Greenwich Apparent Sidereal Time (GAST) from UT1 ~= UTC
    d_ut = jd_utc - _J2000_JD
    t_ut = d_ut / 36525.0
    gmst_deg = np.mod(
        280.46061837 + 360.98564736629 * d_ut + 0.000387933 * t_ut * t_ut - (t_ut * t_ut * t_ut) / 38710000.0,
        360.0,
    )
    dpsi_deg = -0.00478 * np.sin(omega_rad)
    gast_deg = np.mod(gmst_deg + dpsi_deg * cos_obliq, 360.0)

    # Equation of time consistent with GAST - RA
    gha_deg = np.mod(gast_deg - ra_deg, 360.0)
    apparent_greenwich_h = np.mod(gha_deg / 15.0 + 12.0, 24.0)
    utc_h = np.mod(sec, 86400.0) / 3600.0
    eot_hours = np.mod(apparent_greenwich_h - utc_h + 12.0, 24.0) - 12.0
    eot_min = eot_hours * 60.0

    return SolarEphemeris(
        unix_seconds=sec,
        jd_utc=jd_utc,
        declination_deg=declination_deg,
        sin_dec=sin_dec,
        cos_dec=cos_dec,
        ra_deg=ra_deg,
        eot_hours=eot_hours,
        eot_min=eot_min,
        radius_au=radius_au,
        semidiameter_deg=semidiameter_deg,
        gast_deg=gast_deg,
    )


def build_daily_ephemeris_lut(
    day_unix_midnight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 49-node hourly ephemeris LUTs spanning [-12h, +36h] around each UTC day midnight."""
    mids = np.ascontiguousarray(day_unix_midnight, dtype=np.float64)
    n_days = mids.size
    hours = np.arange(-12, 37, dtype=np.float64)  # 49 nodes
    grid_sec = (mids[:, None] + hours[None, :] * 3600.0).reshape(-1)
    eph = compute_ephemeris(grid_sec)
    return (
        np.ascontiguousarray(eph.sin_dec.reshape(n_days, 49), dtype=np.float64),
        np.ascontiguousarray(eph.cos_dec.reshape(n_days, 49), dtype=np.float64),
        np.ascontiguousarray(eph.eot_hours.reshape(n_days, 49), dtype=np.float64),
        np.ascontiguousarray(eph.semidiameter_deg.reshape(n_days, 49), dtype=np.float64),
    )
