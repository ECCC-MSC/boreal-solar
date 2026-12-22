"""Command-line interface for ``boreal-solar``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

from boreal.solar._mojo import available as available_mojo
from boreal.solar.core import TWILIGHT_DEPRESSIONS, solar_events, solar_position
from boreal.solar.fst_api import attach_solar_fst
from boreal.solar.geoparquet import attach_solar_geoparquet


def _cmd_info(_args: argparse.Namespace) -> int:
    from boreal.solar import __version__

    payload = {
        "package": "boreal-solar",
        "version": __version__,
        "mojo_available": available_mojo(),
        "twilight_depressions_deg": TWILIGHT_DEPRESSIONS,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_lookup(args: argparse.Namespace) -> int:
    t_val = args.time or datetime.now(UTC).isoformat()
    dep: float | str = args.twilight if args.twilight is not None else -50.0 / 60.0
    ev = solar_events(
        [args.lat],
        [args.lon],
        t_val,
        depression=dep,
        day_mode=args.day_mode,
        time_encoding="utc_hours",
        duration_units=args.duration_units,
    )
    pos = solar_position([args.lat], [args.lon], t_val, depression=dep)
    sr = float(ev.sunrise[0])
    ss = float(ev.sunset[0])
    payload = {
        "lat": args.lat,
        "lon": args.lon,
        "valid_time": t_val,
        "day_mode": args.day_mode,
        "depression": dep,
        "sunrise_utc_h": None if sr != sr else sr,
        "sunset_utc_h": None if ss != ss else ss,
        "daylight_duration": float(ev.daylight_duration[0]),
        "duration_units": args.duration_units,
        "solar_regime": int(ev.solar_regime[0]),
        "is_daylight": int(ev.is_daylight[0]),
        "solar_elevation_deg": float(pos.elevation[0]),
        "solar_azimuth_deg": float(pos.azimuth[0]),
        "cos_sza": float(pos.cos_sza[0]),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_fst(args: argparse.Namespace) -> int:
    n_recs = attach_solar_fst(
        args.input,
        args.output,
        storage=args.storage,
        variables=args.variables if args.variables in ("all", "events", "position") else args.variables.split(","),
        day_mode=args.day_mode,
        duration_units=args.duration_units,
        overwrite=args.overwrite,
        valid_time=args.time,
    )
    print(f"Wrote {n_recs} FST records -> {args.output}")
    return 0


def _cmd_geoparquet(args: argparse.Namespace) -> int:
    out = attach_solar_geoparquet(
        args.input,
        args.output,
        valid_time=args.time,
        time_col=args.time_col,
        geometry_col=args.geometry_col,
        variables=args.variables if args.variables in ("all", "events", "position") else args.variables.split(","),
        day_mode=args.day_mode,
        duration_units=args.duration_units,
    )
    print(f"Wrote GeoParquet -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="boreal-solar", description="Mojo-accelerated solar geometry & events CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Show package and Mojo backend status")
    p_info.set_defaults(func=_cmd_info)

    p_lookup = sub.add_parser("lookup", help="Evaluate solar events & position at a point")
    p_lookup.add_argument("--lat", type=float, required=True)
    p_lookup.add_argument("--lon", type=float, required=True)
    p_lookup.add_argument("--time", default=None, help="ISO-8601 UTC timestamp (default: now)")
    p_lookup.add_argument("--twilight", default=None, help="standard|civil|nautical|astronomical")
    p_lookup.add_argument("--day-mode", default="utc_day", choices=["utc_day", "local_day", "next_prev"])
    p_lookup.add_argument("--duration-units", default="minutes", choices=["minutes", "hours", "seconds"])
    p_lookup.set_defaults(func=_cmd_lookup)

    p_fst = sub.add_parser("fst", help="Attach solar variables to an FST file (XDF or RSF)")
    p_fst.add_argument("input")
    p_fst.add_argument("output")
    p_fst.add_argument("--storage", default="auto", choices=["auto", "xdf", "rsf"])
    p_fst.add_argument("--variables", default="events")
    p_fst.add_argument("--day-mode", default="utc_day", choices=["utc_day", "local_day", "next_prev"])
    p_fst.add_argument("--duration-units", default="hours", choices=["minutes", "hours", "seconds"])
    p_fst.add_argument("--time", default=None)
    p_fst.add_argument("--overwrite", action="store_true")
    p_fst.set_defaults(func=_cmd_fst)

    p_gp = sub.add_parser("geoparquet", help="Attach solar columns to a GeoParquet file")
    p_gp.add_argument("input")
    p_gp.add_argument("output")
    p_gp.add_argument("--time", default=None)
    p_gp.add_argument("--time-col", default=None)
    p_gp.add_argument("--geometry-col", default=None)
    p_gp.add_argument("--variables", default="events")
    p_gp.add_argument("--day-mode", default="utc_day", choices=["utc_day", "local_day", "next_prev"])
    p_gp.add_argument("--duration-units", default="minutes", choices=["minutes", "hours", "seconds"])
    p_gp.set_defaults(func=_cmd_geoparquet)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
