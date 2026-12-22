"""End-to-end evaluation: simulate each plan variant and rank them with MCDA.

Expects the rolling-horizon results written by ``tailwise plan`` for each variant in
``<output_dir>/<scenario>/<variant>/``. Writes everything to
``<output_dir>/<scenario>/evaluation/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tailwise.data.schema import Scenario
from tailwise.mcda.bwm import BWMResult, bwm_weights
from tailwise.mcda.promethee import Criterion, promethee_ii
from tailwise.mcda.sensitivity import dirichlet_rank_acceptability, one_at_a_time
from tailwise.plan.types import Plan, initial_state
from tailwise.sim.montecarlo import simulate, summarise

VARIANTS = ("baseline", "optimised", "robust")


@dataclass
class Evaluation:
    """All evaluation outputs."""

    kpis: pd.DataFrame
    """Rolling-horizon KPIs per variant."""
    mc_runs: pd.DataFrame
    """Monte Carlo metrics per run and variant."""
    mc_summary: pd.DataFrame
    """Mean, std and percentiles per variant and metric."""
    criteria: pd.DataFrame
    """MCDA decision table: variant x criterion."""
    bwm: BWMResult
    ranking: pd.DataFrame
    one_at_a_time: pd.DataFrame
    acceptability: pd.DataFrame


def load_plan(directory: Path, planner: str, n_days: int) -> tuple[Plan, dict]:
    """Load a saved rolling-horizon plan and its KPIs."""
    d = directory / planner
    kpis = json.loads((d / "kpis.json").read_text())
    plan = Plan(
        start_day=0,
        end_day=int(kpis.get("n_days", n_days)),
        assignments=pd.read_parquet(d / "assignments.parquet"),
        checks=pd.read_parquet(d / "checks.parquet"),
        planner=planner,
    )
    return plan, kpis


def evaluate(scenario: Scenario, directory: Path, n_runs: int | None = None) -> Evaluation:
    """Simulate every available variant and rank the variants."""
    cfg = scenario.config
    s0 = initial_state(scenario)
    kpi_rows, runs = [], []
    for v in VARIANTS:
        if not (directory / v / "kpis.json").exists():
            continue
        plan, kp = load_plan(directory, v, cfg.planning.n_days)
        kpi_rows.append(kp)
        r = simulate(scenario, plan, s0, n_runs=n_runs)
        r.insert(0, "variant", v)
        runs.append(r)
    if len(kpi_rows) < 2:
        raise FileNotFoundError(f"need at least two variants in {directory}")
    kpis = pd.DataFrame(kpi_rows).set_index("planner")
    if kpis["n_days"].nunique() != 1:
        raise ValueError(f"variants cover different horizons: {kpis['n_days'].to_dict()}")
    mc_runs = pd.concat(runs, ignore_index=True)
    mc_summary = pd.concat(
        {v: summarise(g) for v, g in mc_runs.groupby("variant")}, names=["variant", "metric"]
    )

    mean = mc_runs.groupby("variant")[["stability", "cancelled", "otp"]].mean()
    criteria = pd.DataFrame(
        {
            "cost": kpis["cost_total"],
            "availability": kpis["availability"],
            "stability": mean["stability"],
            "utilisation": kpis["block_h_per_tail_day"],
        }
    ).rename_axis("variant")

    m = cfg.mcda
    crit = [Criterion(c.name, c.maximise, c.q, c.p) for c in m.criteria]
    names = [c.name for c in crit]
    bwm = bwm_weights(names, m.best, m.worst, m.best_to_others, m.others_to_worst)
    ranking = promethee_ii(criteria, crit, bwm.weights)
    oat = one_at_a_time(criteria, crit, bwm.weights)
    acc = dirichlet_rank_acceptability(
        criteria,
        crit,
        bwm.weights,
        m.dirichlet_concentration,
        m.n_weight_samples,
        seed=cfg.seed,
    )
    return Evaluation(kpis, mc_runs, mc_summary, criteria, bwm, ranking, oat, acc)


def save(ev: Evaluation, directory: Path) -> Path:
    """Write an :class:`Evaluation` to ``directory/evaluation``."""
    out = directory / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    ev.kpis.to_parquet(out / "kpis.parquet")
    ev.mc_runs.to_parquet(out / "mc_runs.parquet", index=False)
    ev.mc_summary.to_parquet(out / "mc_summary.parquet")
    ev.criteria.to_parquet(out / "criteria.parquet")
    ev.ranking.to_parquet(out / "ranking.parquet")
    ev.one_at_a_time.to_parquet(out / "one_at_a_time.parquet", index=False)
    ev.acceptability.to_parquet(out / "acceptability.parquet")
    (out / "bwm.json").write_text(
        json.dumps(
            {
                "weights": ev.bwm.weights,
                "xi": ev.bwm.xi,
                "consistency_ratio": ev.bwm.consistency_ratio,
            },
            indent=2,
        )
    )
    return out
