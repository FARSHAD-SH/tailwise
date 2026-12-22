"""Typed configuration loaded from YAML.

Every tunable number lives in a config file under ``configs/``. The dataclasses below
document each field and its default; a YAML file only needs to override what differs.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AircraftTypeConfig:
    """One aircraft type in the fleet.

    Attributes:
        name: Type code, e.g. ``"NB-L"``. Synthetic; not a real model designation.
        n_tails: Number of aircraft (tails) of this type.
        n_lines: Number of daily lines of flying the generator builds for this type.
            ``n_tails - n_lines`` aircraft are spare capacity for maintenance and recovery.
        cruise_kmh: Average block speed used to derive block times from distance.
        max_range_km: Spokes farther than this are not served by this type.
        min_turn_min: Minimum turnaround time between two consecutive flights.
        avg_sector_h: Typical sector length, used only to make initial cycle counts
            consistent with initial flight hours.

    """

    name: str
    n_tails: int
    n_lines: int
    cruise_kmh: float
    max_range_km: float
    min_turn_min: int
    avg_sector_h: float = 1.5


@dataclass(frozen=True)
class NetworkConfig:
    """Hub-and-spoke network shape."""

    hub: str = "HUB"
    n_spokes: int = 15
    min_distance_km: float = 250.0
    max_distance_km: float = 1800.0
    spoke_overnight_share: float = 0.3
    """Share of lines that start and end the day at a spoke instead of the hub."""


@dataclass(frozen=True)
class ScheduleConfig:
    """Rules for building the repeating weekly schedule (times in minutes after midnight)."""

    day_start_min: int = 360
    """Earliest first departure of a line (06:00)."""
    start_jitter_max_min: int = 90
    """Lines start at a random offset of up to this many minutes after ``day_start_min``."""
    day_end_min: int = 1380
    """Latest last arrival of a line (23:00)."""
    taxi_min: int = 25
    """Taxi-out + taxi-in time added to air time to get block time."""
    turn_slack_max_min: int = 30
    """Scheduled turns are ``min_turn_min`` plus a random slack of up to this much."""
    weekend_drop_prob: float = 0.15
    """Chance that a given hub round trip does not operate on Saturday/Sunday."""


@dataclass(frozen=True)
class FleetConfig:
    """Fleet composition and initial maintenance clocks."""

    types: list[AircraftTypeConfig] = field(default_factory=list)
    initial_usage_frac: tuple[float, float] = (0.05, 0.95)
    """Initial usage of each check interval is drawn uniformly from this range."""


@dataclass(frozen=True)
class ACheckConfig:
    """A-check: short check done overnight in a line hangar at the hub."""

    fh_limit: float = 600.0
    cycle_limit: int = 450
    duration_min: int = 480
    """Continuous ground time at the hub needed for the check."""
    slots_per_night: int = 1
    closed_weekdays: list[int] = field(default_factory=list)
    """Weekdays (0 = Monday) on which the line hangar does not work."""
    cost: float = 15_000.0


@dataclass(frozen=True)
class CCheckConfig:
    """C-check: heavy check by calendar time, done in a heavy-maintenance hangar."""

    day_limit: int = 730
    duration_days: int = 7
    slots: int = 1
    """Number of aircraft the heavy hangar can hold at the same time."""
    cost: float = 250_000.0


@dataclass(frozen=True)
class MaintenanceConfig:
    """Maintenance programme."""

    a_check: ACheckConfig = field(default_factory=ACheckConfig)
    c_check: CCheckConfig = field(default_factory=CCheckConfig)


@dataclass(frozen=True)
class PlanningConfig:
    """Planning horizon."""

    n_days: int = 28
    """Days simulated by the rolling horizon."""
    window_days: int = 7
    """Days covered by each optimisation window."""
    milp_time_limit_s: float = 120.0
    """Time limit for each MILP window solve."""
    milp_rel_gap: float = 0.005
    """Relative MIP gap at which a window solve stops early."""
    robust_reserve_per_type: int = 1
    """Robust variant: aircraft of each type to keep on the ground at the hub at every
    hub departure time (a standby that can cover a disrupted round trip)."""
    robust_shortfall_cost: float = 300.0
    """Robust variant: penalty per missing standby aircraft per hub departure time."""


@dataclass(frozen=True)
class CostConfig:
    """Cost weights shared by every planner and by the KPIs (unitless cost units).

    Maintenance is valued by the check interval it uses up: an A-check costing
    ``a_check.cost`` buys ``a_check.fh_limit`` flight hours, so every flight hour flown
    and every hour thrown away by checking early costs ``cost / fh_limit``. The same
    holds for C-checks per calendar day. This way, pushing a check past the end of
    the horizon does not look cheaper than doing it on time.
    """

    cancel_flight: float = 20_000.0
    """Penalty for each flight left without an aircraft."""
    tail_swap: float = 1_000.0
    """Cost of moving a flight to a different tail than in the previous plan."""
    terminal_a_buffer_fh: float = 30.0
    """MILP only: tails ending a window with less A-interval than this are penalised."""
    terminal_c_buffer_days: int = 7
    """MILP only: tails whose C-check falls due this soon after a window are penalised."""
    terminal_penalty: float = 10_000.0
    """MILP only: penalty for a tail fully inside one of the terminal buffers."""


@dataclass(frozen=True)
class BaselineConfig:
    """Rules of the greedy baseline planner."""

    a_due_fh_buffer: float = 25.0
    """A tail counts as A-check due when it has fewer flight hours than this left."""
    a_due_cycle_buffer: int = 16
    """... or fewer cycles than this left."""
    c_due_day_buffer: int = 3
    """A tail counts as C-check due when this many days or fewer are left."""


@dataclass(frozen=True)
class SimulationConfig:
    """Monte Carlo disruption model (see docs/assumptions.md)."""

    n_runs: int = 300
    seed: int = 2026
    delay_prob: float = 0.30
    """Chance that a flight gets a primary (non-propagated) departure delay."""
    delay_median_min: float = 20.0
    """Median of the lognormal primary delay, given that there is one."""
    delay_sigma: float = 0.9
    """Lognormal shape of primary delays (larger = heavier tail)."""
    aog_prob_per_tail_day: float = 0.01
    """Chance that an aircraft is grounded by an unplanned defect on a given day."""
    aog_median_h: float = 6.0
    aog_sigma: float = 0.8
    cancel_threshold_min: int = 180
    """A flight that would leave later than this is not flown by its tail."""
    otp_threshold_min: int = 15
    """A flight arriving within this many minutes of schedule counts as on time."""


@dataclass(frozen=True)
class MCDACriterionConfig:
    """One MCDA criterion with PROMETHEE thresholds in its own units."""

    name: str
    maximise: bool
    q: float
    """Indifference threshold: differences up to this count as no preference."""
    p: float
    """Preference threshold: differences of at least this count as full preference."""


def _default_criteria() -> list[MCDACriterionConfig]:
    return [
        MCDACriterionConfig("cost", False, q=5_000.0, p=150_000.0),
        MCDACriterionConfig("availability", True, q=0.001, p=0.01),
        MCDACriterionConfig("stability", True, q=0.001, p=0.01),
        MCDACriterionConfig("utilisation", True, q=0.02, p=0.2),
    ]


@dataclass(frozen=True)
class MCDAConfig:
    """Criteria, thresholds and BWM judgements used to rank plan variants.

    The default judgements are an *illustrative* decision-maker profile (stability
    first, utilisation last), not elicited from a real airline.
    """

    criteria: list[MCDACriterionConfig] = field(default_factory=_default_criteria)
    best: str = "stability"
    worst: str = "utilisation"
    best_to_others: dict[str, float] = field(
        default_factory=lambda: {"cost": 2, "availability": 3, "stability": 1, "utilisation": 6}
    )
    others_to_worst: dict[str, float] = field(
        default_factory=lambda: {"cost": 4, "availability": 2, "stability": 6, "utilisation": 1}
    )
    dirichlet_concentration: float = 50.0
    n_weight_samples: int = 2000


@dataclass(frozen=True)
class PathsConfig:
    """Where generated data and outputs go, relative to the working directory."""

    data_dir: str = "data"
    output_dir: str = "outputs"


@dataclass(frozen=True)
class Config:
    """Top-level scenario configuration."""

    name: str
    seed: int = 42
    network: NetworkConfig = field(default_factory=NetworkConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    fleet: FleetConfig = field(default_factory=FleetConfig)
    maintenance: MaintenanceConfig = field(default_factory=MaintenanceConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    mcda: MCDAConfig = field(default_factory=MCDAConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    @property
    def schedule_days(self) -> int:
        """Days of schedule needed: the simulated days plus one look-ahead window."""
        return self.planning.n_days + self.planning.window_days

    def data_path(self) -> Path:
        """Directory holding this scenario's generated data."""
        return Path(self.paths.data_dir) / self.name

    def output_path(self) -> Path:
        """Directory holding this scenario's outputs."""
        return Path(self.paths.output_dir) / self.name


def _build(tp: Any, value: Any, where: str) -> Any:
    """Convert a parsed YAML value into the annotated type ``tp``."""
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{where}: expected a mapping, got {type(value).__name__}")
        hints = typing.get_type_hints(tp)
        known = {f.name for f in dataclasses.fields(tp)}
        unknown = set(value) - known
        if unknown:
            raise KeyError(f"{where}: unknown keys {sorted(unknown)}")
        return tp(**{k: _build(hints[k], v, f"{where}.{k}") for k, v in value.items()})
    if origin is dict:
        return {k: _build(typing.get_args(tp)[1], v, f"{where}.{k}") for k, v in value.items()}
    if origin is list:
        (inner,) = typing.get_args(tp)
        return [_build(inner, v, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is tuple:
        return tuple(_build(a, v, where) for a, v in zip(typing.get_args(tp), value, strict=True))
    if origin in (typing.Union, types.UnionType):
        return value
    if tp is float and isinstance(value, int):
        return float(value)
    return value


def config_from_dict(raw: dict[str, Any]) -> Config:
    """Build a :class:`Config` from a plain dictionary, rejecting unknown keys."""
    cfg = _build(Config, raw, "config")
    _validate(cfg)
    return cfg


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML scenario config."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return config_from_dict(raw)


def _validate(cfg: Config) -> None:
    """Raise ``ValueError`` on inconsistent settings."""
    if not cfg.fleet.types:
        raise ValueError("fleet.types must list at least one aircraft type")
    names = [t.name for t in cfg.fleet.types]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate aircraft type names: {names}")
    for t in cfg.fleet.types:
        if not 0 < t.n_lines <= t.n_tails:
            raise ValueError(f"type {t.name}: need 0 < n_lines <= n_tails")
    lo, hi = cfg.fleet.initial_usage_frac
    if not 0 <= lo <= hi < 1:
        raise ValueError("fleet.initial_usage_frac must satisfy 0 <= lo <= hi < 1")
    if cfg.network.min_distance_km > cfg.network.max_distance_km:
        raise ValueError("network.min_distance_km > network.max_distance_km")
    if cfg.schedule.day_start_min >= cfg.schedule.day_end_min:
        raise ValueError("schedule.day_start_min must be before day_end_min")
    if any(not 0 <= d <= 6 for d in cfg.maintenance.a_check.closed_weekdays):
        raise ValueError("maintenance.a_check.closed_weekdays must be in 0..6")
