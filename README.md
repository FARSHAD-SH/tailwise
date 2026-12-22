# tailwise

**Which aircraft should fly which flight, and when should each one go in for maintenance?**

tailwise is a decision-support tool for that question. It plans the flights and the
maintenance checks together, tests how well the plans survive delays and breakdowns,
and ranks the plans on more than cost. It runs entirely on synthetic data, uses only
open-source solvers, and is a portfolio project in operations research.

## The problem in plain language

An airline publishes a timetable of flights between its hub and the cities it serves.
Each flight has to be flown by a specific aircraft (a "tail", after the registration
painted on it). Deciding which tail flies which flight is called **tail assignment**.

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

On top of that, real days go wrong: flights are delayed and aircraft break down. A
plan that is cheap on paper may fall apart. So tailwise compares plans on four things
at once: **cost, fleet availability, schedule stability and aircraft utilisation**.

## What is in the box

| Part | What it does |
|---|---|
| Synthetic data | Hub-and-spoke network, weekly timetable, fleet of 9 to 36 aircraft with maintenance clocks, hangar capacity |
| Plan checker | Replays any plan, lists every broken rule and computes all KPIs. No planner grades its own work |
| Rule-based planner | Greedy, day by day: "what a planner with a spreadsheet might do". The benchmark |
| Optimisation model | Mixed-integer program (Pyomo + HiGHS) that assigns tails and schedules checks together ([formulation](docs/formulation.md)) |
| Rolling horizon | Plan 7 days, commit 1, move on a day, repeat for 28 days |
| Disruption simulation | Monte Carlo delays and aircraft breakdowns, with a simple recovery rule |
| Multi-criteria ranking | BWM weights + PROMETHEE II, with weight sensitivity analysis |
| Streamlit app | Pick a scenario, change hangar capacity, see KPIs, simulation results and the ranking |

Every assumption, with its numbers, is in [docs/assumptions.md](docs/assumptions.md).

## How it fits together

```mermaid
flowchart LR
    CFG[YAML config] --> GEN[Synthetic data generator]
    GEN --> SC[(Scenario:<br/>flights, fleet,<br/>hangar capacity)]
    SC --> ROLL[Rolling horizon]
    BASE[Rule-based planner] --> ROLL
    MILP[Optimisation model<br/>Pyomo + HiGHS] --> ROLL
    BASE -. starting plan .-> MILP
    ROLL --> VAL[Plan checker + KPIs]
    VAL --> SIM[Monte Carlo<br/>disruptions]
    VAL --> MCDA[BWM + PROMETHEE II]
    SIM --> MCDA
    MCDA --> APP[Streamlit app]
```

The three plan variants are:

- **Baseline:** the rule-based planner.
- **Optimised:** the MILP.
- **Robust:** the MILP plus a soft target to keep one standby aircraft per type on the
  ground at the hub at all times.

## Results

All numbers below come from runs of the code in this repository on one laptop (WSL2,
12 threads). The MILP runs were run two at a time, so they shared the CPU. Costs are in unitless "cost units". A cancelled flight costs 20,000, and
maintenance is valued by the check interval it uses up: each flight hour flown or
thrown away by an early check costs 25.

### Scenarios

| Scenario | Aircraft (types) | Spokes | Flights per day | What it represents |
|---|---|---|---|---|
| `medium` | 36 (3) | 15 | 174 | A fleet in steady state: check due dates spread out |
| `medium_tight` | 36 (3) | 15 | 174 | Same fleet, but aircraft start 30 to 98% through their check intervals, so checks fall due together |
| `small` | 9 (2) | 5 | 44 | Test case |

### 1. Planning: 28-day rolling horizon

**`medium_tight`** (maintenance under pressure)

| | Baseline | Optimised | Robust |
|---|---|---|---|
| Cancelled flights (of 4,864) | 16 | **0** | **0** |
| A-checks / C-checks | 12 / 1 | 20 / 1 | 18 / 1 |
| Flight hours wasted by early checks | 293 | 433 | 463 |
| Aircraft-days grounded at a limit | 3 | 0 | 0 |
| Availability | 0.987 | 0.987 | 0.988 |
| Block hours per aircraft per day | 8.39 | 8.42 | 8.42 |
| Flights moved between re-plans | 0 | 10 | 49 |
| **Total cost** | 539,799 | **233,688** | 274,123 |

Under the rule-based plan, aircraft sit grounded at a maintenance limit for 3
aircraft-days, and 16 flights are cancelled. The optimiser books checks
earlier and in the right order. It throws away 140 more flight hours of interval, but
loses no flights, and total cost falls by 57%.

**`medium`** (steady state)

| | Baseline | Optimised | Robust |
|---|---|---|---|
| Cancelled flights (of 4,864) | 0 | 0 | 0 |
| A-checks / C-checks | 8 / 0 | 11 / 0 | 13 / 0 |
| Flight hours wasted by early checks | 180 | 239 | 312 |
| Aircraft-days grounded at a limit | 0 | 4 | 6 |
| Availability | **0.997** | 0.992 | 0.990 |
| **Total cost** | **216,671** | 219,159 | 230,990 |

With no maintenance pressure, the simple rules are already enough, and the optimiser
is **1.1% more expensive**. It checks more often and earlier than it needs to. The
likely causes are the end-of-window penalty, which pushes checks forward, and
re-planning one 7-day window at a time. This result is reported as it came out. The
model was not retuned afterwards to win here.

**Solver performance** (HiGHS, 120 s limit per window, 28 windows per run)

| Run | Windows proven optimal | Median gap | Worst gap | Median solve time | Total run time |
|---|---|---|---|---|---|
| `medium_tight`, optimised | 16 / 28 | 0.49% | 27.8% | 84 s | 41 min |
| `medium_tight`, robust | 10 / 28 | 2.5% | 54.9% | 122 s | 52 min |
| `medium`, optimised | 19 / 28 | 0.40% | 18.0% | 74 s | 35 min |
| `medium`, robust | 19 / 28 | 0.37% | 6.8% | 80 s | 38 min |

The reported gaps overstate how far plans are from optimal. The LP relaxation is weak
on check timing, so the lower bound is loose. In a 20-minute test solve of the first
`medium_tight` window, the plan found after about 100 s improved by only 48 cost units
(0.09%), and the lower bound never moved.

What made the model solvable at this size:

- **Pooling:** aircraft that cannot reach a maintenance limit within the window are
  modelled as one shared flow per type. This cut the first `medium_tight` window from
  52k to 17k variables, and a test confirms it does not change the optimum.
- **Warm starts:** each window starts from the previous window's plan.

### 2. Robustness: 300 simulated 28-day periods per plan

Each run draws random delays (30% of flights, median 20 min, long tail) and
breakdowns (1% per aircraft per day, median 6 h). A disrupted round trip from the hub
is covered by an idle aircraft at the hub if there is one, otherwise it is cancelled.
All three plans see exactly the same random draws in each run.

**`medium_tight`**

| Mean over 300 runs | Baseline | Optimised | Robust |
|---|---|---|---|
| Cancelled flights (incl. planned) | 37.4 | 26.2 | **25.0** |
| On-time performance (≤ 15 min) | 71.6% | **74.0%** | 73.0% |
| Average arrival delay (min) | 14.0 | **12.8** | 13.3 |
| Schedule stability (flown by planned aircraft) | 0.9856 | **0.9893** | 0.9890 |
| Missed A-checks | **0.15** | 1.32 | 0.73 |

![medium_tight simulation](docs/figures/medium_tight_simulation.png)

The optimised plan cancels fewer flights than the baseline in 93% of the runs.
Read the cancellation figures carefully, though. The baseline's 37.4 includes the 16
flights its plan already cancelled, so disruptions cost it about 21 flights against 26
for the optimised plan. The optimised plan flies every flight and keeps less slack,
and it misses more A-checks when things go wrong because its checks are timed more
tightly. The robust variant halves that gap against optimised (0.73 missed checks
against 1.32) and cancels the fewest flights overall.

**`medium`**

| Mean over 300 runs | Baseline | Optimised | Robust |
|---|---|---|---|
| Cancelled flights | **17.2** | 20.1 | 22.0 |
| On-time performance (≤ 15 min) | 71.2% | **72.9%** | 72.8% |
| Average arrival delay (min) | 14.3 | **13.4** | 13.4 |
| Schedule stability | 0.9889 | 0.9890 | 0.9891 |
| Missed A-checks | 0.18 | **0.16** | 1.20 |

In steady state the optimised plan cancels more flights than the baseline in 67% of
runs, and the robust variant's standby target does not pay off: it has the most
cancellations and missed checks. In both scenarios, the optimised plans arrive on time
more often. The model has no delay term, so this is a side effect of which aircraft it
pairs with which flights, not something it aimed for.

### 3. Ranking the plans (BWM + PROMETHEE II)

- **Criteria:** planning cost (minimise), availability, schedule stability (from the
  simulation) and utilisation (maximise).
- **Weights:** from the Best-Worst Method, using an *illustrative* decision-maker
  profile set in `config.mcda` (stability most important, utilisation least): stability
  0.49, cost 0.26, availability 0.18, utilisation 0.08. Consistency ratio 0.067.
- **PROMETHEE II:** uses indifference and preference thresholds in each criterion's own
  units, so negligible differences stay negligible.

| Scenario | 1st | 2nd | 3rd | Same order in 2,000 sampled weight vectors |
|---|---|---|---|---|
| `medium_tight` | Optimised (φ = 0.24) | Robust (0.16) | Baseline (−0.40) | 100% |
| `medium` | Baseline (φ = 0.11) | Optimised (−0.02) | Robust (−0.09) | 100% |

The ranking is robust to the weights. Sweeping any one weight from 0 to 1 never changes
the winner. The only exceptions are the extremes, where all the weight sits on one
criterion on which the plans are within the indifference threshold, so they tie.

![medium_tight sensitivity](docs/figures/medium_tight_sensitivity.png)

### What this shows

1. **Optimisation pays off when maintenance is the bottleneck.** With clustered due
   dates, planning flights and checks together avoids every cancellation the rules
   caused, and cuts total cost by 57%.
2. **When nothing is tight, simple rules are hard to beat.** The optimiser was slightly
   worse there. A real deployment would use it where it adds value, or tune its
   end-of-window terms on historical data.
3. **Paper cost and robustness pull apart.** Plans that fly every flight with tight
   check timing miss more checks under disruption. The robust variant helps when
   maintenance is tight, and hurts when it is not.

## How to run

Requires Python 3.11 or 3.12.

```bash
uv venv --python 3.12 .venv          # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt

pytest                                # 36 tests, about 15-30 s
ruff check . && ruff format --check .

# Reproduce one scenario (the MILP runs take 35-60 minutes each)
tailwise generate --config configs/medium_tight.yaml
tailwise plan     --config configs/medium_tight.yaml --planner baseline
tailwise plan     --config configs/medium_tight.yaml --planner optimised
tailwise plan     --config configs/medium_tight.yaml --planner robust
tailwise compare  --config configs/medium_tight.yaml
tailwise evaluate --config configs/medium_tight.yaml   # simulation + MCDA, ~30 s
tailwise figures  --config configs/medium_tight.yaml   # writes docs/figures/*.png

# Interactive app (fast on `small`; the MILP is slow on the 36-aircraft scenarios)
streamlit run app/streamlit_app.py
```

Generated data goes to `data/` and results to `outputs/`. Both are git-ignored and can
be rebuilt from the configs and their fixed random seeds. Solve times will differ on
other machines, and MILP results can differ slightly where a window stops at its time
limit.

## Repository layout

```
app/streamlit_app.py   interactive app
configs/               scenario configs (small, medium, medium_tight)
docs/                  assumptions, MILP formulation, figures
src/tailwise/
  config.py            typed config loaded from YAML
  data/                synthetic scenario generator
  plan/                plan checker, KPIs, rule-based planner, MILP, rolling horizon
  sim/                 Monte Carlo disruption simulation
  mcda/                BWM, PROMETHEE II, sensitivity analysis
  evaluate.py          simulation + MCDA pipeline
  viz.py               figures
tests/                 pytest suite
```

## Limitations

- **Synthetic data only.** The network, timetable, fleet, maintenance programme and
  disruption rates are invented. They look plausible, but they are not calibrated to
  any real airline. Results show how the methods behave, not what an airline would save.
- **Simplified maintenance.** Two check types, each resetting its clocks to zero. No
  task-level packaging, deferred defects or out-station maintenance.
- **One aircraft type per flight.** No crew, passengers, fuel or airport slots.
- **Simple recovery in the simulation.** Round-trip swaps and cancellations only, with
  a fresh start each morning. Real operations control has many more options.
- **Weak LP bound.** The MIP gaps are loose, and some windows stop at the time limit.
- **Illustrative MCDA judgements.** The BWM inputs are not elicited from real decision
  makers. The app lets you change them.
- **The optimiser is not uniformly better.** On the steady-state scenario it was
  slightly worse than the rules (see above).

## License

MIT, see [LICENSE](LICENSE).
