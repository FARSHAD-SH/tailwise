"""Command-line entry point: ``tailwise <command> --config configs/<name>.yaml``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from tailwise.config import load_config
from tailwise.data.generator import generate


def _cmd_generate(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    scenario = generate(cfg)
    out = scenario.save(args.out or cfg.data_path())
    f = scenario.flights
    print(f"scenario '{cfg.name}' written to {out}")
    print(f"  stations: {len(scenario.stations)}  tails: {len(scenario.fleet)}")
    print(
        f"  flights: {len(f)} over {cfg.schedule_days} days ({len(f) / cfg.schedule_days:.1f}/day)"
    )


def _load_scenario(config_path: str):
    from tailwise.data.schema import Scenario

    cfg = load_config(config_path)
    path = cfg.data_path()
    if (path / "flights.parquet").exists():
        return Scenario.load(cfg, path)
    return generate(cfg)


def _cmd_plan(args: argparse.Namespace) -> None:
    from tailwise.plan.rolling import run_rolling

    scenario = _load_scenario(args.config)
    cfg = scenario.config
    res = run_rolling(
        scenario, args.planner, n_days=args.days, time_limit_s=args.time_limit, progress=True
    )
    out = Path(args.out or cfg.output_path()) / args.planner
    out.mkdir(parents=True, exist_ok=True)
    res.plan.assignments.to_parquet(out / "assignments.parquet", index=False)
    res.plan.checks.to_parquet(out / "checks.parquet", index=False)
    res.windows.to_parquet(out / "windows.parquet", index=False)
    kp = res.kpis.as_dict() | {"wall_s": res.wall_s, "n_days": len(res.windows)}
    (out / "kpis.json").write_text(json.dumps(kp, indent=2, default=float))
    print(
        f"feasible={res.kpis.feasible} cancelled={res.kpis.n_cancelled} "
        f"cost={res.kpis.cost_total:,.0f} wall={res.wall_s:.0f}s -> {out}"
    )


def _cmd_compare(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    rows = []
    for f in sorted(Path(args.out or cfg.output_path()).glob("*/kpis.json")):
        rows.append(json.loads(f.read_text()))
    if not rows:
        print("no results yet: run `tailwise plan` first")
        return
    df = pd.DataFrame(rows).set_index("planner")
    cols = [
        "feasible",
        "n_cancelled",
        "n_a_checks",
        "n_c_checks",
        "a_waste_fh",
        "tail_days_grounded",
        "availability",
        "block_h_per_tail_day",
        "tail_swaps",
        "cost_cancel",
        "cost_maintenance",
        "cost_swaps",
        "cost_total",
        "wall_s",
    ]
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(df[[c for c in cols if c in df]].T)


def _cmd_evaluate(args: argparse.Namespace) -> None:
    from tailwise.evaluate import evaluate, save

    scenario = _load_scenario(args.config)
    directory = Path(args.out or scenario.config.output_path())
    ev = evaluate(scenario, directory, n_runs=args.runs)
    out = save(ev, directory)
    with pd.option_context("display.width", 200, "display.float_format", "{:,.4f}".format):
        print("Decision table:\n", ev.criteria, "\n")
        print(
            "BWM weights:",
            {k: round(v, 3) for k, v in ev.bwm.weights.items()},
            f"xi={ev.bwm.xi:.4f} CR={ev.bwm.consistency_ratio:.3f}\n",
        )
        print("PROMETHEE II:\n", ev.ranking, "\n")
        print("Rank acceptability (Dirichlet weights):\n", ev.acceptability)
    print(f"-> {out}")


def _cmd_figures(args: argparse.Namespace) -> None:
    import json as _json

    from tailwise.viz import mc_distributions, weight_sensitivity

    cfg = load_config(args.config)
    ev_dir = Path(args.out or cfg.output_path()) / "evaluation"
    runs = pd.read_parquet(ev_dir / "mc_runs.parquet")
    oat = pd.read_parquet(ev_dir / "one_at_a_time.parquet")
    weights = _json.loads((ev_dir / "bwm.json").read_text())["weights"]
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for fname, fig in (
        (f"{cfg.name}_simulation.png", mc_distributions(runs, ["cancelled", "otp", "stability"])),
        (f"{cfg.name}_sensitivity.png", weight_sensitivity(oat, weights)),
    ):
        fig.savefig(dest / fname, dpi=130, bbox_inches="tight", facecolor="white")
        print(f"-> {dest / fname}")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="tailwise", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate a synthetic scenario")
    gen.add_argument("--config", required=True, help="path to a scenario YAML file")
    gen.add_argument("--out", help="output directory (default: <data_dir>/<name>)")
    gen.set_defaults(func=_cmd_generate)

    pl = sub.add_parser("plan", help="run the rolling horizon with one planner")
    pl.add_argument("--config", required=True)
    pl.add_argument("--planner", choices=["baseline", "optimised", "robust"], required=True)
    pl.add_argument("--days", type=int, help="days to plan (default: planning.n_days)")
    pl.add_argument("--time-limit", type=float, help="MILP seconds per window")
    pl.add_argument("--out", help="output directory (default: <output_dir>/<name>)")
    pl.set_defaults(func=_cmd_plan)

    cmp_ = sub.add_parser("compare", help="compare saved planner results")
    cmp_.add_argument("--config", required=True)
    cmp_.add_argument("--out", help="output directory (default: <output_dir>/<name>)")
    cmp_.set_defaults(func=_cmd_compare)

    ev = sub.add_parser("evaluate", help="simulate saved plans and rank them (MCDA)")
    ev.add_argument("--config", required=True)
    ev.add_argument("--runs", type=int, help="Monte Carlo runs (default: simulation.n_runs)")
    ev.add_argument("--out", help="output directory (default: <output_dir>/<name>)")
    ev.set_defaults(func=_cmd_evaluate)

    fg = sub.add_parser("figures", help="export README figures from saved evaluation results")
    fg.add_argument("--config", required=True)
    fg.add_argument("--dest", default="docs/figures", help="where to write PNG files")
    fg.add_argument("--out", help="output directory (default: <output_dir>/<name>)")
    fg.set_defaults(func=_cmd_figures)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the CLI."""
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
