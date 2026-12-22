# tailwise

**Which aircraft should fly which flight, and when should each one go in for maintenance?**

tailwise is a decision-support tool for that question. It runs entirely on synthetic
data, uses only open-source solvers, and is a portfolio project in operations research.

> **Status: work in progress.** The data generator, the rule-based planner, the plan
> checker and the optimisation model are built and tested. The optimisation model is
> correct, but it is still too slow on the full-size case (see [Results so far](#results-so-far)).
> The rolling horizon, disruption simulation, multi-criteria ranking and app are next.

## The problem in plain language

An airline publishes a timetable of flights between its hub and the cities it serves.
Each flight has to be flown by a specific aircraft (a "tail", after the
registration painted on it). Deciding which tail flies which flight is called **tail
assignment**.

Aircraft also need regular maintenance checks:

- a short **A-check** after a set number of flight hours or take-offs, done overnight
  in a hangar at the hub;
- a long **C-check** after a set number of calendar days, which takes the aircraft out
  of service for days.

An aircraft that goes past its limit is not allowed to fly. Hangars only have room for
a few aircraft at a time.

The two decisions are linked. To get its check, an aircraft has to end its day at the
hub with enough hours left before its next flight, so the planner has to route it there
in time. Check too early and you throw away paid-for flying hours. Check too late, or
with no free hangar slot, and the aircraft is grounded and flights get cancelled.

tailwise makes both decisions together. It also compares plans on more than cost: how
available the fleet is, how stable the plan stays when things go wrong, and how hard the
aircraft are worked.

## What is in the box

| Part | What it does | Status |
|---|---|---|
| Synthetic data | Hub-and-spoke network, weekly timetable, fleet of 9 to 36 aircraft with maintenance clocks, hangar capacity | Done |
| Plan checker | Replays any plan and lists every broken rule; computes all KPIs | Done |
| Rule-based planner | Greedy, day by day, "what a planner with a spreadsheet might do". The benchmark | Done |
| Optimisation model | Mixed-integer program (Pyomo + HiGHS): assigns tails and schedules checks together | Built, too slow at full size |
| Rolling horizon | Plan 7 days, commit 1, move on a day, repeat | Next |
| Disruption simulation | Monte Carlo delays and aircraft breakdowns to test robustness | Planned |
| Multi-criteria ranking | BWM weights + PROMETHEE II to rank plan variants, with sensitivity analysis | Planned |
| Streamlit app | Pick a scenario, change hangar capacity, see KPIs and the ranking | Planned |

## How it fits together

```mermaid
flowchart LR
    CFG[YAML config] --> GEN[Synthetic data generator]
    GEN --> SC[(Scenario:<br/>flights, fleet,<br/>hangar capacity)]
    SC --> BASE[Rule-based planner]
    SC --> MILP[Optimisation model<br/>Pyomo + HiGHS]
    BASE -. starting solution .-> MILP
    BASE --> VAL[Plan checker + KPIs]
    MILP --> VAL
    VAL --> ROLL[Rolling horizon]:::todo
    ROLL --> SIM[Monte Carlo<br/>disruptions]:::todo
    SIM --> MCDA[BWM + PROMETHEE II]:::todo
    MCDA --> APP[Streamlit app]:::todo
    classDef todo stroke-dasharray: 5 5
```

Every plan, whichever planner made it, is scored by the same independent plan checker.
No planner grades its own work.

## Results so far

All numbers below come from runs of the code in this repository on a laptop (WSL2).
Costs are in unitless "cost units": a cancelled flight costs 20,000, and maintenance is
valued by the check interval it uses up (see [docs/assumptions.md](docs/assumptions.md)).

### Scenarios

| Scenario | Aircraft (types) | Spokes | Flights per day | What it represents |
|---|---|---|---|---|
| `small` | 9 (2) | 5 | 44 | Test case |
| `medium` | 36 (3) | 15 | 174 | A fleet in steady state |
| `medium_tight` | 36 (3) | 15 | 174 | Same fleet, but aircraft start 30 to 98% through their check intervals, so checks fall due together |

### Rule-based planner, whole horizon

| Scenario | Days | Flights | Cancelled | A / C checks | Tail-days grounded | Availability | Block h per aircraft-day | Total cost |
|---|---|---|---|---|---|---|---|---|
| `small` | 14 | 616 | 0 | 0 / 0 | 0 | 1.000 | 7.08 | 22,317 |
| `medium` | 28 | 4,864 | 0 | 8 / 0 | 0 | 0.997 | 8.42 | 216,671 |
| `medium_tight` | 28 | 4,864 | 16 | 12 / 1 | 3 | 0.987 | 8.39 | 539,799 |

On `medium_tight` the rule-based planner cancels 16 flights (320,000 of its 539,799
cost) because aircraft hit their limits before they reach a free hangar slot. That gap
is what the optimiser is meant to close.

### Optimisation model, one 7-day window

| Scenario | Variables (binary) | Started from rule-based plan | Solve time | Result |
|---|---|---|---|---|
| `small` | 5,437 (2,710) | yes | 6.2 s | Proven optimal, cost 11,158.33 |
| `small` | 5,437 (2,710) | no | 59.8 s | Same optimum |
| `medium_tight` | 52,406 (25,234) | yes | 600 s (time limit) | No improvement on the starting plan (57,328); gap to lower bound 7.5% |

On `small` the rule-based plan is already optimal for this window. The optimiser proves
that, and its objective equals the plan checker's independently computed cost exactly.
On `medium_tight` the model is too big to solve in reasonable time. The next step is a
reformulation that pools the aircraft that cannot reach a maintenance limit in the
window (26 to 28 of the 36), and keeps individual tracking only for the rest.

Solve times vary between runs on the same machine. Treat them as rough.

## How to run

Requires Python 3.11 or 3.12. On a fresh clone:

```bash
uv venv --python 3.12 .venv          # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt

tailwise generate --config configs/medium.yaml   # writes data/medium/*.parquet
pytest                                           # 24 tests
ruff check . && ruff format --check .
```

Generated data goes to `data/` and outputs to `outputs/`. Both are git-ignored and can
be rebuilt from the config and its fixed random seed.

## Repository layout

```
configs/            scenario configs (small, medium, medium_tight)
docs/assumptions.md every modelling assumption and why
src/tailwise/
  config.py         typed config loaded from YAML
  data/             synthetic scenario generator
  plan/             plan types, plan checker, KPIs, rule-based planner, MILP
tests/              pytest suite
```

## Limitations

- **Synthetic data only.** The network, timetable, fleet and maintenance programme are
  invented. They look plausible, but they are not calibrated to any real airline.
- **Simplified maintenance.** Two check types, each resetting its clocks to zero. No
  task-level packaging, deferred defects or out-station maintenance.
- **One aircraft type per flight.** No swapping in a different type.
- **No crew, passengers, fuel or slots.** Only aircraft and hangars are planned.
- **The optimiser does not scale yet** (see above).

## License

MIT, see [LICENSE](LICENSE).
