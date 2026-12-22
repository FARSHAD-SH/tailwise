"""Monte Carlo disruption simulation: how well does a plan survive bad days.

Each run draws random primary delays and aircraft-on-ground (AOG) events, then flies
the plan with a simple, fixed recovery policy:

* A flight leaves at ``max(scheduled + primary delay, tail ready)``. Delays
  propagate along a tail's day through its turnaround time.
* If the tail is grounded at departure time, or the flight would leave more than
  ``cancel_threshold_min`` late, the flight is not flown by its planned tail:
    - At the hub, an idle spare of the same type takes over the rest of that tail's
      day, if one is free and legal. Otherwise the round trip is cancelled and the
      planned tail stays at the hub.
    - At a spoke there are no spares, so the flight is cancelled. The tail is then
      out of position, and later hub departures of its day need a spare.
* Overnight reset: each day starts with every tail where the plan expects it (we
  assume overnight recovery, e.g. ferry flights, which are not modelled). Tails still
  grounded stay grounded.
* A planned A-check is *missed* if its tail is grounded during it, is not back at the
  hub, or comes back too late to finish before its next planned departure.

Every plan variant sees the same random draws in the same run (common random
numbers), so differences between variants come from the plans, not from luck.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tailwise.data.schema import MIN_PER_DAY, NIGHT_OFFSET_MIN, Scenario
from tailwise.plan.types import FleetState, Plan
from tailwise.plan.validator import replay

METRICS = [
    "n_flights",
    "cancelled",
    "cancel_rate",
    "otp",
    "avg_arr_delay_min",
    "swapped_flights",
    "stability",
    "missed_checks",
    "n_aog",
]


@dataclass(frozen=True)
class _Flight:
    fid: int
    idx: int
    """Position in the per-run random arrays."""
    dep: int
    arr: int
    block: int
    dep_station: str
    arr_station: str
    ac_type: str
    chain: tuple[str, int]
    """(planned tail, day)."""
    pos: int
    """Position within the chain."""


class PlanSimulator:
    """Precomputes the plan's structure once, then runs many random days on it."""

    def __init__(self, scenario: Scenario, plan: Plan, state0: FleetState) -> None:
        self.sc = scenario
        cfg = scenario.config
        self.cfg = cfg
        self.hub = cfg.network.hub
        self.turn = {t.name: t.min_turn_min for t in cfg.fleet.types}
        res = replay(scenario, plan, state0)
        if not res.ok:
            raise ValueError(f"plan is not valid: {res.violations[:3]}")
        self.days = list(range(plan.start_day, plan.end_day))
        self.tails = sorted(state0)
        self.tail_idx = {t: i for i, t in enumerate(self.tails)}
        self.ac_type = {t: st.ac_type for t, st in state0.items()}

        window = scenario.flights[
            (scenario.flights["day"] >= plan.start_day) & (scenario.flights["day"] < plan.end_day)
        ].sort_values("flight_id")
        self.n_flights_total = len(window)
        self.rand_idx = {int(f): i for i, f in enumerate(window["flight_id"])}
        flown = res.flown.sort_values(["dep_min", "flight_id"])

        self.by_day: dict[int, list[_Flight]] = defaultdict(list)
        self.chains: dict[tuple[str, int], list[_Flight]] = defaultdict(list)
        for r in flown.itertuples():
            key = (r.tail, int(r.day))
            f = _Flight(
                int(r.flight_id),
                self.rand_idx[int(r.flight_id)],
                int(r.dep_min),
                int(r.arr_min),
                int(r.block_min),
                r.dep_station,
                r.arr_station,
                r.ac_type,
                key,
                len(self.chains[key]),
            )
            self.chains[key].append(f)
            self.by_day[int(r.day)].append(f)

        # Day-start positions and clocks under the plan.
        self.start_loc = {
            (t, s.day): s.state.location for t, sn in res.snapshots.items() for s in sn
        }
        self.start_ready = {
            (t, s.day): s.state.ready_min for t, sn in res.snapshots.items() for s in sn
        }
        self.start_fh = {(t, s.day): s.state.fh for t, sn in res.snapshots.items() for s in sn}
        self.start_cyc = {(t, s.day): s.state.cycles for t, sn in res.snapshots.items() for s in sn}

        # Tails busy with maintenance on a day cannot be spares.
        maint: set[tuple[str, int]] = set()
        a_checks = []
        for r in plan.checks.itertuples():
            first = r.start_min // MIN_PER_DAY
            last = (r.end_min - 1) // MIN_PER_DAY
            for d in range(first, last + 1):
                maint.add((r.tail, d))
            if r.check == "A":
                a_checks.append((r.tail, int(r.start_min), int(r.end_min)))
        self.spares: dict[int, dict[str, list[str]]] = {}
        for d in self.days:
            pool: dict[str, list[str]] = defaultdict(list)
            for t in self.tails:
                if (
                    (t, d) not in self.chains
                    and (t, d) not in maint
                    and self.start_loc.get((t, d)) == self.hub
                    and self.start_ready.get((t, d), 0) <= d * MIN_PER_DAY
                ):
                    pool[self.ac_type[t]].append(t)
            self.spares[d] = dict(pool)

        # A-checks with the slack before the tail's next planned departure.
        deps_by_tail: dict[str, list[int]] = defaultdict(list)
        for r in flown.itertuples():
            deps_by_tail[r.tail].append(int(r.dep_min))
        self.a_checks: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
        for tail, start, end in a_checks:
            nxt = [d for d in deps_by_tail[tail] if d >= end]
            slack = (min(nxt) - end) if nxt else 120
            night = (start - NIGHT_OFFSET_MIN) // MIN_PER_DAY
            self.a_checks[night].append((tail, start, end, slack))

    # ------------------------------------------------------------------------------
    def _draws(self, run: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sim = self.cfg.simulation
        rng = np.random.default_rng([sim.seed, run])
        n, n_t, n_d = self.n_flights_total, len(self.tails), len(self.days)
        has = rng.random(n) < sim.delay_prob
        size = rng.lognormal(np.log(sim.delay_median_min), sim.delay_sigma, n)
        delay = np.where(has, np.rint(size), 0).astype(np.int64)
        aog = rng.random((n_t, n_d)) < sim.aog_prob_per_tail_day
        sch = self.cfg.schedule
        at = rng.uniform(sch.day_start_min, sch.day_end_min, (n_t, n_d)).astype(np.int64)
        dur = np.rint(rng.lognormal(np.log(sim.aog_median_h * 60), sim.aog_sigma, (n_t, n_d)))
        return delay, aog, at, dur.astype(np.int64)

    def _take_spare(
        self,
        f: _Flight,
        dep: int,
        day: int,
        free: dict[str, list[str]],
        aog_iv: dict[str, list[tuple[int, int]]],
    ) -> str | None:
        """Pick a free, legal spare at the hub to take over the rest of ``f``'s chain."""
        a_cfg = self.cfg.maintenance.a_check
        chain = self.chains[f.chain][f.pos :]
        need_fh = sum(x.block for x in chain) / 60.0
        cands = [
            s
            for s in free.get(f.ac_type, [])
            if not _grounded(aog_iv, s, dep)
            and self.start_fh[(s, day)] + need_fh <= a_cfg.fh_limit
            and self.start_cyc[(s, day)] + len(chain) <= a_cfg.cycle_limit
        ]
        if not cands:
            return None
        best = min(cands, key=lambda s: (self.start_fh[(s, day)], s))
        free[f.ac_type].remove(best)
        return best

    def _return_leg(self, f: _Flight) -> int | None:
        """Flight id of the return leg of hub departure ``f`` in its chain, if any."""
        chain = self.chains[f.chain]
        if f.dep_station == self.hub and f.pos + 1 < len(chain):
            nxt = chain[f.pos + 1]
            if nxt.dep_station == f.arr_station and nxt.arr_station == f.dep_station:
                return nxt.fid
        return None

    def run(self, run: int) -> dict[str, float]:
        """Simulate one random realisation and return its metrics."""
        sim, hub = self.cfg.simulation, self.hub
        a_dur = self.cfg.maintenance.a_check.duration_min
        delay, aog, aog_at, aog_dur = self._draws(run)
        aog_iv: dict[str, list[tuple[int, int]]] = defaultdict(list)
        n_aog = 0
        for ti, t in enumerate(self.tails):
            for di, d in enumerate(self.days):
                if aog[ti, di]:
                    s = d * MIN_PER_DAY + int(aog_at[ti, di])
                    aog_iv[t].append((s, s + int(aog_dur[ti, di])))
                    n_aog += 1

        swapped = on_time = missed = operated = delay_sum = 0
        for tail, start, end, _ in self.a_checks.get(self.days[0] - 1, []):
            missed += _grounded(aog_iv, tail, start, end)

        for d in self.days:
            day0 = d * MIN_PER_DAY
            loc = {t: self.start_loc.get((t, d)) for t in self.tails}
            ready = {t: max(self.start_ready.get((t, d), day0), day0) for t in self.tails}
            op = {key: key[0] for key in self.chains if key[1] == d}
            dead: set[int] = set()
            free = {k: list(v) for k, v in self.spares.get(d, {}).items()}

            for f in self.by_day.get(d, []):
                if f.fid in dead:
                    continue
                t = op[f.chain]
                sched_dep = f.dep + int(delay[f.idx])
                dep = max(sched_dep, ready[t])
                blocked = (
                    loc[t] != f.dep_station
                    or _grounded(aog_iv, t, dep)
                    or dep - f.dep > sim.cancel_threshold_min
                )
                if blocked:
                    s = None
                    if f.dep_station == hub:
                        s = self._take_spare(f, sched_dep, d, free, aog_iv)
                    if s is None:
                        back = self._return_leg(f)
                        if back is not None:
                            dead.add(back)
                        continue
                    op[f.chain] = t = s
                    dep = max(sched_dep, ready[t])
                arr = dep + f.block
                loc[t] = f.arr_station
                ready[t] = arr + self.turn[f.ac_type]
                operated += 1
                late = arr - f.arr
                delay_sum += max(late, 0)
                on_time += late <= sim.otp_threshold_min
                swapped += t != f.chain[0]

            for tail, start, end, slack in self.a_checks.get(d, []):
                if (
                    _grounded(aog_iv, tail, start, end)
                    or loc[tail] != hub
                    or ready[tail] + a_dur > end + slack
                ):
                    missed += 1

        n = self.n_flights_total
        return {
            "n_flights": n,
            "cancelled": n - operated,
            "cancel_rate": (n - operated) / n if n else 0.0,
            "otp": on_time / operated if operated else 0.0,
            "avg_arr_delay_min": delay_sum / operated if operated else 0.0,
            "swapped_flights": swapped,
            "stability": (operated - swapped) / n if n else 0.0,
            "missed_checks": missed,
            "n_aog": n_aog,
        }


def _grounded(
    aog_iv: dict[str, list[tuple[int, int]]], tail: str, lo: int, hi: int | None = None
) -> bool:
    """Return True if ``tail`` is AOG at any time in ``[lo, hi)`` (default: at ``lo``)."""
    hi = lo + 1 if hi is None else hi
    return any(s < hi and lo < e for s, e in aog_iv.get(tail, ()))


def simulate(
    scenario: Scenario, plan: Plan, state0: FleetState, n_runs: int | None = None
) -> pd.DataFrame:
    """Run the Monte Carlo simulation and return one row of metrics per run."""
    sim = PlanSimulator(scenario, plan, state0)
    n = n_runs or scenario.config.simulation.n_runs
    rows = [sim.run(r) | {"run": r} for r in range(n)]
    return pd.DataFrame(rows)[["run", *METRICS]]


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard deviation and 5th/50th/95th percentiles of each metric."""
    q = runs[METRICS].quantile([0.05, 0.5, 0.95]).T
    q.columns = ["p05", "p50", "p95"]
    return pd.concat(
        [runs[METRICS].mean().rename("mean"), runs[METRICS].std().rename("std"), q], axis=1
    )
