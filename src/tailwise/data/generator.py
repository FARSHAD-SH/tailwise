"""Synthetic scenario generator.

The schedule is built backwards from aircraft rotations so that it is flyable by
construction. For each aircraft type the generator creates ``n_lines`` daily *lines of
flying*: chains of hub-spoke-hub round trips between ``day_start`` and ``day_end``.
Some lines night-stop at a spoke: they open the day with a spoke-to-hub leg and close it
with a hub-to-spoke leg. Every line ends where it started, so a daily line can repeat
day after day. The weekly schedule is the union of all lines, with some weekend round
trips removed. The published flights table carries no line identity: deciding which
aircraft flies what is the planner's job.

All randomness comes from one ``numpy.random.Generator`` seeded from the config.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tailwise.config import AircraftTypeConfig, Config
from tailwise.data.schema import (
    CAPACITY_COLUMNS,
    FLEET_COLUMNS,
    FLIGHTS_COLUMNS,
    LINES_COLUMNS,
    MIN_PER_DAY,
    STATIONS_COLUMNS,
    Scenario,
)

_WEEKEND = (5, 6)
_STEP = 5  # schedule granularity in minutes


@dataclass(frozen=True)
class _Leg:
    """One flight of a daily line template (times are minutes after midnight)."""

    flight_no: str
    dep_station: str
    arr_station: str
    dep_min: int
    arr_min: int
    round_trip: int | None
    """Index of the hub round trip this leg belongs to; ``None`` for night-stop legs."""


@dataclass(frozen=True)
class _Line:
    line_id: str
    ac_type: str
    legs: tuple[_Leg, ...]

    @property
    def start_station(self) -> str:
        return self.legs[0].dep_station


def _round_up(minutes: float) -> int:
    return int(math.ceil(minutes / _STEP) * _STEP)


def block_minutes(distance_km: float, cruise_kmh: float, taxi_min: int) -> int:
    """Block time in minutes: taxi plus air time at block speed, rounded up to 5 minutes."""
    return _round_up(taxi_min + 60.0 * distance_km / cruise_kmh)


def _make_stations(cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    net = cfg.network
    dist = rng.uniform(net.min_distance_km, net.max_distance_km, size=net.n_spokes)
    rows = [{"station": net.hub, "is_hub": True, "distance_km": 0.0}]
    rows += [
        {"station": f"S{i + 1:02d}", "is_hub": False, "distance_km": round(float(d), 0)}
        for i, d in enumerate(sorted(dist))
    ]
    return pd.DataFrame(rows, columns=STATIONS_COLUMNS)


class _FlightNumbers:
    """Hands out sequential flight numbers: odd away from the hub, even towards it."""

    def __init__(self) -> None:
        self._next = 101

    def pair(self) -> tuple[str, str]:
        out, back = self._next, self._next + 1
        self._next += 2
        return f"TW{out:04d}", f"TW{back:04d}"


def _turn(rng: np.random.Generator, ac: AircraftTypeConfig, slack_max: int) -> int:
    return ac.min_turn_min + _STEP * int(rng.integers(0, slack_max // _STEP + 1))


def _build_line(
    line_id: str,
    ac: AircraftTypeConfig,
    cfg: Config,
    rng: np.random.Generator,
    blocks: dict[str, int],
    numbers: _FlightNumbers,
) -> _Line:
    """Build one daily line of flying for aircraft type ``ac``."""
    sch, hub = cfg.schedule, cfg.network.hub
    spokes = list(blocks)
    night_stop = rng.random() < cfg.network.spoke_overnight_share
    t = sch.day_start_min + _STEP * int(rng.integers(0, sch.start_jitter_max_min // _STEP + 1))
    legs: list[_Leg] = []

    base: str | None = None
    if night_stop:
        base = spokes[int(rng.integers(len(spokes)))]
        close_no, open_no = numbers.pair()  # hub->base closes the day, base->hub opens it
        legs.append(_Leg(open_no, base, hub, t, t + blocks[base], None))
        t = legs[-1].arr_min + _turn(rng, ac, sch.turn_slack_max_min)

    def closing_need(turn_at_hub: int) -> int:
        return turn_at_hub + blocks[base] if base else 0

    last: str | None = None
    trip = 0
    while True:
        turn_out = _turn(rng, ac, sch.turn_slack_max_min)
        turn_hub = _turn(rng, ac, sch.turn_slack_max_min)
        fits = [
            s
            for s in spokes
            if s != last
            and t + 2 * blocks[s] + turn_out + closing_need(turn_hub) <= sch.day_end_min
        ]
        if not fits:
            break
        s = fits[int(rng.integers(len(fits)))]
        out_no, back_no = numbers.pair()
        legs.append(_Leg(out_no, hub, s, t, t + blocks[s], trip))
        dep_back = legs[-1].arr_min + turn_out
        legs.append(_Leg(back_no, s, hub, dep_back, dep_back + blocks[s], trip))
        t = legs[-1].arr_min + turn_hub
        last, trip = s, trip + 1

    if base:
        # ``t`` already includes a hub turn after the last arrival.
        legs.append(_Leg(close_no, hub, base, t, t + blocks[base], None))
        if legs[-1].arr_min > sch.day_end_min:
            raise ValueError(f"line {line_id}: night-stop legs do not fit in the operating day")
    if not legs:
        raise ValueError(f"line {line_id}: no round trip fits in the operating day")
    return _Line(line_id, ac.name, tuple(legs))


def _type_prefix(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", name).upper()


def _make_lines(cfg: Config, rng: np.random.Generator, stations: pd.DataFrame) -> list[_Line]:
    spokes = stations[~stations["is_hub"]]
    numbers = _FlightNumbers()
    lines: list[_Line] = []
    for ac in cfg.fleet.types:
        eligible = spokes[spokes["distance_km"] <= ac.max_range_km]
        if eligible.empty:
            raise ValueError(f"type {ac.name}: no spoke within {ac.max_range_km} km")
        blocks = {
            r.station: block_minutes(r.distance_km, ac.cruise_kmh, cfg.schedule.taxi_min)
            for r in eligible.itertuples()
        }
        prefix = _type_prefix(ac.name)
        for i in range(ac.n_lines):
            lines.append(_build_line(f"{prefix}-L{i + 1:02d}", ac, cfg, rng, blocks, numbers))
    return lines


def _weekly_drops(
    cfg: Config, rng: np.random.Generator, lines: list[_Line]
) -> set[tuple[str, int, int]]:
    """Return ``(line_id, weekday, round_trip)`` triples that do not operate."""
    drops: set[tuple[str, int, int]] = set()
    for line in lines:
        trips = sorted({leg.round_trip for leg in line.legs if leg.round_trip is not None})
        for wd in _WEEKEND:
            for trip in trips:
                if rng.random() < cfg.schedule.weekend_drop_prob:
                    drops.add((line.line_id, wd, trip))
    return drops


def _expand(
    cfg: Config, lines: list[_Line], drops: set[tuple[str, int, int]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeat the weekly pattern over ``cfg.schedule_days`` dated days."""
    rows, line_rows = [], []
    for day in range(cfg.schedule_days):
        wd = day % 7
        offset = day * MIN_PER_DAY
        for line in lines:
            for leg in line.legs:
                if leg.round_trip is not None and (line.line_id, wd, leg.round_trip) in drops:
                    continue
                rows.append(
                    {
                        "flight_no": leg.flight_no,
                        "day": day,
                        "weekday": wd,
                        "dep_station": leg.dep_station,
                        "arr_station": leg.arr_station,
                        "dep_min": offset + leg.dep_min,
                        "arr_min": offset + leg.arr_min,
                        "block_min": leg.arr_min - leg.dep_min,
                        "ac_type": line.ac_type,
                    }
                )
                line_rows.append((line.line_id, line.ac_type))
    flights = pd.DataFrame(rows)
    flights["line_id"] = [lid for lid, _ in line_rows]
    flights = flights.sort_values(["dep_min", "flight_no"], kind="stable").reset_index(drop=True)
    flights.insert(0, "flight_id", np.arange(len(flights), dtype=np.int64))
    reference = flights[LINES_COLUMNS].copy()
    return flights[FLIGHTS_COLUMNS].copy(), reference


def _make_fleet(cfg: Config, rng: np.random.Generator, lines: list[_Line]) -> pd.DataFrame:
    a, c = cfg.maintenance.a_check, cfg.maintenance.c_check
    lo, hi = cfg.fleet.initial_usage_frac
    rows = []
    for ac in cfg.fleet.types:
        starts = [ln.start_station for ln in lines if ln.ac_type == ac.name]
        starts += [cfg.network.hub] * (ac.n_tails - len(starts))
        order = rng.permutation(len(starts))
        prefix = _type_prefix(ac.name)
        for i in range(ac.n_tails):
            fh = float(rng.uniform(lo, hi)) * a.fh_limit
            cycles = fh / ac.avg_sector_h * float(rng.lognormal(0.0, 0.1))
            cycles = min(cycles, hi * a.cycle_limit)
            age_years = float(rng.uniform(1.0, 15.0))
            total_fh = age_years * 365 * 9.0 * float(rng.uniform(0.85, 1.15))
            rows.append(
                {
                    "tail": f"{prefix}{i + 1:02d}",
                    "ac_type": ac.name,
                    "location": starts[order[i]],
                    "fh_since_a": round(fh, 1),
                    "cycles_since_a": int(cycles),
                    "days_since_c": int(float(rng.uniform(lo, hi)) * c.day_limit),
                    "total_fh": round(total_fh, 0),
                    "total_cycles": int(total_fh / ac.avg_sector_h),
                }
            )
    return pd.DataFrame(rows, columns=FLEET_COLUMNS)


def _make_capacity(cfg: Config) -> pd.DataFrame:
    a, c = cfg.maintenance.a_check, cfg.maintenance.c_check
    rows = [
        {
            "day": d,
            "weekday": d % 7,
            "a_slots": 0 if d % 7 in a.closed_weekdays else a.slots_per_night,
            "c_slots": c.slots,
        }
        for d in range(cfg.schedule_days)
    ]
    return pd.DataFrame(rows, columns=CAPACITY_COLUMNS)


def generate(cfg: Config) -> Scenario:
    """Generate a complete synthetic scenario from ``cfg``. Same config, same output."""
    rng = np.random.default_rng(cfg.seed)
    stations = _make_stations(cfg, rng)
    lines = _make_lines(cfg, rng, stations)
    drops = _weekly_drops(cfg, rng, lines)
    flights, reference = _expand(cfg, lines, drops)
    fleet = _make_fleet(cfg, rng, lines)
    capacity = _make_capacity(cfg)
    return Scenario(
        config=cfg,
        stations=stations,
        flights=flights,
        fleet=fleet,
        capacity=capacity,
        reference_lines=reference,
    )
