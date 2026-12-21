"""Scenario container: the tables every other module reads.

Times are integer minutes from the start of day 0 (00:00, hub local time). Day ``d``
covers minutes ``[1440 d, 1440 (d + 1))``. Weekday 0 is Monday; day 0 is a Monday.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tailwise.config import Config

MIN_PER_DAY = 1440

STATIONS_COLUMNS = ["station", "is_hub", "distance_km"]
FLIGHTS_COLUMNS = [
    "flight_id",
    "flight_no",
    "day",
    "weekday",
    "dep_station",
    "arr_station",
    "dep_min",
    "arr_min",
    "block_min",
    "ac_type",
]
FLEET_COLUMNS = [
    "tail",
    "ac_type",
    "location",
    "fh_since_a",
    "cycles_since_a",
    "days_since_c",
    "total_fh",
    "total_cycles",
]
CAPACITY_COLUMNS = ["day", "weekday", "a_slots", "c_slots"]
LINES_COLUMNS = ["flight_id", "line_id", "ac_type"]

_TABLES = ("stations", "flights", "fleet", "capacity", "reference_lines")


@dataclass
class Scenario:
    """All input data for one planning problem.

    Attributes:
        config: The config the scenario was generated from.
        stations: One row per airport, see ``STATIONS_COLUMNS``.
        flights: One row per dated flight, sorted by departure, see ``FLIGHTS_COLUMNS``.
        fleet: One row per tail with its state at minute 0, see ``FLEET_COLUMNS``.
        capacity: Maintenance slots per day, see ``CAPACITY_COLUMNS``.
        reference_lines: The lines of flying the generator built the schedule from.
            They prove the schedule can be flown with ``n_lines`` aircraft per type and
            are used only by tests. Planners must not read this table.

    """

    config: Config
    stations: pd.DataFrame
    flights: pd.DataFrame
    fleet: pd.DataFrame
    capacity: pd.DataFrame
    reference_lines: pd.DataFrame

    def save(self, directory: str | Path) -> Path:
        """Write all tables as Parquet files to ``directory`` and return it."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        for name in _TABLES:
            getattr(self, name).to_parquet(out / f"{name}.parquet", index=False)
        return out

    @classmethod
    def load(cls, config: Config, directory: str | Path) -> Scenario:
        """Read tables written by :meth:`save`."""
        src = Path(directory)
        tables = {name: pd.read_parquet(src / f"{name}.parquet") for name in _TABLES}
        return cls(config=config, **tables)
