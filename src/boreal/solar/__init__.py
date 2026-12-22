"""Boreal-solar: Mojo-accelerated solar geometry, sunrise/sunset, twilight, and daylight library."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from boreal.solar._mojo import available as available_mojo
from boreal.solar.core import (
    TWILIGHT_DEPRESSIONS,
    SolarEvents,
    SolarPosition,
    compute_sunrise_sunset_duration,
    solar_ephemeris,
    solar_events,
    solar_position,
    sunrise_sunset_noaa,
    twilight_events,
)
from boreal.solar.ephemeris import SolarEphemeris
from boreal.solar.fst_api import attach_solar_dataframe, attach_solar_fst
from boreal.solar.geoparquet import attach_solar_arrow, attach_solar_geoparquet
from boreal.solar.xarray_api import add_solar_info_to_ds, attach_solar, solar_info

try:
    __version__ = version("boreal-solar")
except PackageNotFoundError:
    __version__ = "2026.12.0.dev0"

__all__ = [
    "TWILIGHT_DEPRESSIONS",
    "SolarEphemeris",
    "SolarEvents",
    "SolarPosition",
    "__version__",
    "add_solar_info_to_ds",
    "attach_solar",
    "attach_solar_arrow",
    "attach_solar_dataframe",
    "attach_solar_fst",
    "attach_solar_geoparquet",
    "available_mojo",
    "compute_sunrise_sunset_duration",
    "solar_ephemeris",
    "solar_events",
    "solar_info",
    "solar_position",
    "sunrise_sunset_noaa",
    "twilight_events",
]
