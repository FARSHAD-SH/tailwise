"""Command-line entry point: ``tailwise <command> --config configs/<name>.yaml``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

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


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="tailwise", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate a synthetic scenario")
    gen.add_argument("--config", required=True, help="path to a scenario YAML file")
    gen.add_argument("--out", help="output directory (default: <data_dir>/<name>)")
    gen.set_defaults(func=_cmd_generate)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the CLI."""
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
