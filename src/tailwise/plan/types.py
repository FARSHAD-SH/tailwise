"""Plan and fleet-state data structures shared by all planners."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd

from tailwise.data.schema import Scenario

ASSIGNMENT_COLUMNS = ["flight_id", "tail"]
CHECK_COLUMNS = ["tail", "check", "day", "start_min", "end_min"]


@dataclass(frozen=True)
class TailState:
    """State of one aircraft at a point in time.

    Attributes:
        tail: Registration.
        ac_type: Aircraft type.
        location: Station where the aircraft is (or will be once ``ready_min`` passes).
        ready_min: Earliest minute the aircraft can start its next activity. After a
            flight this already includes the minimum turn time.
        fh: Flight hours since the last A-check.
        cycles: Cycles (flights) since the last A-check.
        c_reset_day: Day on which the last C-check finished. The aircraft may fly on
            day ``d`` only if ``d - c_reset_day < c_check.day_limit``.

    """

    tail: str
    ac_type: str
    location: str
    ready_min: int
    fh: float
    cycles: int
    c_reset_day: int

    def days_since_c(self, day: int) -> int:
        """Calendar days since the last C-check, as of the start of ``day``."""
        return day - self.c_reset_day

    def evolve(self, **changes: Any) -> TailState:
        """Return a copy with some fields changed."""
        return replace(self, **changes)


FleetState = dict[str, TailState]


def initial_state(scenario: Scenario) -> FleetState:
    """Fleet state at minute 0 from the scenario's fleet table."""
    return {
        r.tail: TailState(
            tail=r.tail,
            ac_type=r.ac_type,
            location=r.location,
            ready_min=0,
            fh=float(r.fh_since_a),
            cycles=int(r.cycles_since_a),
            c_reset_day=-int(r.days_since_c),
        )
        for r in scenario.fleet.itertuples()
    }


@dataclass
class Plan:
    """A tail assignment and maintenance plan for days ``[start_day, end_day)``.

    Attributes:
        start_day: First day covered (inclusive).
        end_day: Last day covered (exclusive).
        assignments: ``flight_id -> tail``. Flights of the covered days that are missing
            here are cancelled.
        checks: One row per check, see ``CHECK_COLUMNS``. ``check`` is ``"A"`` or
            ``"C"``. For a C-check ``day`` is the day it starts (at 00:00). For an
            A-check it is the *night* (see :func:`tailwise.data.schema.night_of`).
        planner: Name of the planner that made the plan.
        info: Free-form solver information (solve time, gap, status, ...).

    """

    start_day: int
    end_day: int
    assignments: pd.DataFrame
    checks: pd.DataFrame
    planner: str
    info: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def empty_checks() -> pd.DataFrame:
        """Return an empty checks table with the right columns and dtypes."""
        return pd.DataFrame(
            {
                "tail": pd.Series(dtype=str),
                "check": pd.Series(dtype=str),
                "day": pd.Series(dtype="int64"),
                "start_min": pd.Series(dtype="int64"),
                "end_min": pd.Series(dtype="int64"),
            }
        )

    @classmethod
    def from_records(
        cls,
        start_day: int,
        end_day: int,
        assignments: dict[int, str],
        checks: list[dict[str, Any]],
        planner: str,
        info: dict[str, Any] | None = None,
    ) -> Plan:
        """Build a plan from a ``flight_id -> tail`` dict and a list of check dicts."""
        a = pd.DataFrame(
            {"flight_id": list(assignments), "tail": list(assignments.values())},
            columns=ASSIGNMENT_COLUMNS,
        ).astype({"flight_id": "int64"})
        c = pd.DataFrame(checks, columns=CHECK_COLUMNS) if checks else cls.empty_checks()
        c = c.astype({"day": "int64", "start_min": "int64", "end_min": "int64"})
        return cls(
            start_day=start_day,
            end_day=end_day,
            assignments=a.sort_values("flight_id").reset_index(drop=True),
            checks=c.sort_values(["start_min", "tail"]).reset_index(drop=True),
            planner=planner,
            info=dict(info or {}),
        )
