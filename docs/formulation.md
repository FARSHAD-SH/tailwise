# Optimisation model

This page describes the mixed-integer program in `src/tailwise/plan/milp.py`. It
covers one planning window of `W` days (default 7). The rolling horizon calls it once
per day.

## Sets and data

| Symbol | Meaning |
|---|---|
| `F` | flights departing in the window; each has type, stations, times, block hours `b_f` |
| `T` | tails; each has type, location, ready time, FH `h⁰_t`, cycles `k⁰_t`, C-check expiry day |
| `D` | days of the window, `n = s, …, s+W−1` |
| `L`, `K` | A-check limits: flight hours and cycles |
| `capA_n`, `capC_n` | line-hangar slots on night `n`, heavy-hangar places on day `n` |

## Critical tails and pools

A tail is **critical** if, under a worst-case bound on what one aircraft can fly per
day, it could reach an A-check limit (or its terminal buffer) or its C-check expiry
within the window. With the default data, a tail flies at most 17 block hours a day
(06:00 to 23:00), so a tail more than 149 FH from its limit cannot get there in 7
days.

Healthy tails of the same type are interchangeable for the window. They form one
**pool** commodity with one unit of supply at each tail's start position. Critical
tails are commodities of their own. After solving, each pool's flow is split back
into individual routes, preferring the tail that had each flight in the previous
plan. Flow conservation guarantees this always works.

Pooling is exact for coverage, location, turnarounds, hangar capacity and
airworthiness. A test checks that the pooled and unpooled models give the same
optimum. It does lose tail identity inside each pool, so swaps between healthy tails
are kept low when the pool is split back into routes, but not optimised directly.

## Time-space network

Each commodity `c` has its own network. A node is `(station, time)`, where the times
are departures of `c`'s type at that station, and arrivals plus minimum turn time.
Critical tails also get a hub node at every 00:00.

| Arc | Variable | Domain |
|---|---|---|
| flight `f` | `x[c,f]` | binary |
| wait at a station between consecutive nodes | `g` | ≥ 0 |
| leave the network at a station's last node | `sink` | ≥ 0 |
| A-check (critical tails) from a hub node `τ` to the first hub node ≥ `τ + 8 h` | `a[t,n,τ]` | binary |
| C-check (critical tails) from hub 00:00 on day `d` to hub 00:00 on day `d + D` | `c[t,d]` | binary |

An A-check arc may start at a hub node between 12:00 on day `n` and 00:00 on day
`n+1` (night `n`), or at 00:00 on the window's first day (night `s−1`, in the slots
the previous commits left free).

## Constraints

**Flow conservation.** At every node, supply + inflow = outflow. This one family of
constraints gives location continuity, no overlapping activities and minimum turn
times.

**Coverage.** For every flight: `Σ_c x[c,f] + u_f = 1`, where `u_f` = 1 means
cancelled.

**Hangar capacity.**
`Σ_{t,τ} a[t,n,τ] ≤ capA_n` for every night, and
`Σ_t Σ_{d ≤ n < d+D} c[t,d] + (C-checks already running) ≤ capC_n` for every day.

**A-check clocks** (critical tails). `FH_{t,n} = Σ_{f on day n} b_f x[t,f]`, and
`A_{t,n}` = 1 if tail `t` has an A-check on night `n`:

```
h_{t,n} ≥ h_{t,n−1} + FH_{t,n} − L · A_{t,n−1}
h_{t,n} ≥ FH_{t,n}
0 ≤ h_{t,n} ≤ L                      (h_{t,s−1} = h⁰_t)
```

Cycles work the same way with `K`. Every flight leaves after 06:00, so all of day
`n`'s flights come after any check on night `n−1`. A flight on day `n` that leaves
after an *evening* check on night `n` is still counted before the reset. That
over-counts hours, so it is conservative and never lets a tail fly past its limit.

**C-check limit** (critical tails). A flight on a day past the tail's C-check expiry
needs a finished C-check: `x[t,f] ≤ Σ_{d : d+D ≤ day(f)} c[t,d]`.

## Objective

```
min   cancel_cost · Σ u_f
    + A_cost · Σ a  +  A_rate · Σ_{critical t} (h_end_t − h⁰_t)  +  A_rate · Σ_{pool flights} b_f x
    + C_cost · Σ c  −  C_rate · (calendar days added by C-checks, capped at one interval)
    + terminal penalties
    + swap_cost · (flights moved away from their tail in the previous plan)
    + shortfall_cost · (missing standby aircraft at the hub)        [robust variant]
```

`A_rate = A_cost / L` and `C_rate = C_cost / C_limit`. With these rates, an A-check
done when the clock is at `h` costs `A_rate · (L − h)`: exactly the interval it throws
away. A check done at the limit costs nothing extra, and leaving a check until after
the window saves nothing. Up to a constant, the objective is the same cost the plan
checker reports (cancellations + interval used up). A test checks that the two agree.

**Terminal penalties** stop the model from leaving problems just past the end of the
window:

- a penalty that rises linearly as a tail ends the window within 30 FH of its A-check
  limit;
- a fixed penalty for each tail whose C-check expires within 7 days of the window end
  without being scheduled.

## Robust variant

The same model, plus a soft target. For every hub departure time `τ` of type `k`,
the number of type-`k` aircraft on the ground at the hub just after `τ` (flow on the
hub ground or sink arcs covering `τ`), plus a shortfall variable, must be at least
`R` (default 1). The shortfall is penalised. The aim is a standby aircraft that can
cover a disrupted round trip, which is exactly the recovery the Monte Carlo
simulation uses.

## Solving

- **Solver:** HiGHS through Pyomo's APPSI interface, with a time limit and relative
  gap per window.
- **Starting solution:** each window starts from the previous window's plan for the
  overlapping days, plus the greedy plan for the new last day (the greedy plan alone
  in the first window).
- **What gets reported:** solve time, MIP gap, objective and bound for every window.

The LP relaxation is weak on check timing. The big-M clock reset lets fractional
checks pretend there is no early-check waste. So the lower bound often equals
"flight hours flown with zero waste", and the reported MIP gap overstates how far the
plan is from optimal. The gap is still reported as HiGHS computes it.
