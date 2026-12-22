# Assumptions

Everything in tailwise runs on synthetic data. This page lists each modelling
assumption and the reason for it. Numbers in brackets are the defaults in
`configs/medium.yaml`; every one of them can be changed in the config.


## Time and geography

- **One time zone.** All times are minutes from 00:00 on day 0 at the hub. Day 0 is a
  Monday. Real networks cross time zones, but planning in a single reference clock
  (often UTC) is standard practice and changes nothing in the model.
- **Hub and spoke.** One hub and N spokes [15]. Every flight touches the hub. There
  are no spoke-to-spoke flights.
- **Distances** from the hub are drawn uniformly at random [250–1800 km]. Stations are
  named `S01`, `S02`, … in order of distance.

## Block times

- Block time = taxi time [25 min] + distance / block speed of the aircraft type,
  rounded up to 5 minutes.
- Both directions take the same time. There is no wind, no seasonal variation and no
  airport congestion in the *planned* schedule. Delays are added later, in the
  Monte Carlo simulation.

## Schedule

- **Flyable by construction.** For each aircraft type the generator builds `n_lines`
  daily lines of flying: a sequence of hub → spoke → hub round trips between
  06:00 (+ up to 90 min random offset) and 23:00. The weekly schedule is the union of
  all lines. Because each line is a valid rotation, the schedule can be flown with
  `n_lines` aircraft per type. That leaves `n_tails − n_lines` aircraft spare for
  maintenance [6 of 36, about 17%].
- **Night-stops.** A share of lines [30%] start and end the day at a spoke. They open
  with a spoke → hub flight in the morning and close with a hub → spoke flight in the
  evening. This means not every aircraft is at the hub every night, so the planner has
  to bring aircraft back to the hub for checks.
- **Turnarounds.** Scheduled turns are the type's minimum turn time plus a random
  slack of 0–30 min, in 5-minute steps. The planner may then pair any two flights at
  the same station whose gap is at least the minimum turn. It does not have to keep
  the scheduled pairing.
- **Weekly pattern.** The same daily lines run every day. On Saturday and Sunday each
  hub round trip is cancelled from the timetable with probability [15%], the same way
  every week. The pattern repeats for as many days as the run needs: the simulated
  days plus one look-ahead window [28 + 7 = 35 days].
- **Fixed aircraft type per flight.** Each flight must be flown by the type it was
  scheduled for. Swapping in a different type (up/down-gauging) is not modelled.
- Flight numbers are synthetic (`TW0101`, …). Odd numbers fly away from the hub, even
  numbers fly towards it.

## Fleet

- Three types [NB-L, NB-S, RJ] with synthetic names and specs. They differ in block
  speed, range (the regional type cannot reach far spokes) and minimum turn time.
- **Initial maintenance clocks.** For each tail, the share of the A-check interval
  already used and the share of the C-check interval already used are each drawn
  uniformly from [5%–95%]. Different tails therefore fall due at different times,
  as they would in a real fleet. Cycles since the last A-check are derived from flight
  hours using the type's typical sector length, with ±10% noise.
- **Initial location.** At minute 0 each line's first departure station has a tail of
  the right type. Spare tails start at the hub.
- Lifetime hours and cycles (age 1–15 years at about 9 FH/day) are included for
  realism. No model uses them.

## Maintenance

- **A-check** (line maintenance):
  - Due when flight hours since the last A-check reach [600 FH] *or* cycles reach
    [450], whichever comes first.
  - Done overnight in the hub line hangar. It needs [8 h] of continuous ground time
    at the hub, and the hangar has [1] slot per night.
  - Real A-check intervals vary by type and operator, from about 400 to 1000 FH. The
    values here are in that range.
- **C-check** (heavy maintenance):
  - Due by calendar time [730 days].
  - Takes [7 days] in a heavy hangar that holds [1] aircraft at a time.
  - Real C-checks take one to four weeks. The duration is shortened so that a
    7-day planning window can contain a whole check.
- **Airworthiness.** An aircraft that has reached any limit may not fly until the
  check is done. The planner treats this as a hard constraint.
- **Checks reset clocks to zero.** Partial checks, task-level packaging and
  deferred defects are not modelled.
- Check costs [A: 15,000, C: 250,000] are stylised, unitless "cost units". They are
  only meaningful relative to the other penalty weights in the objective.
- **Hangar slots are counted per night.** An A-check on night `n` starts between
  12:00 on day `n` and 12:00 on day `n+1`. Each night has [1] line-hangar slot, and
  the heavy hangar has [1] place on every day.

## Costs

- **Cancelled flight:** [20,000] cost units. No passenger re-accommodation or
  revenue is modelled.
- **Maintenance is valued by the interval it uses up.** An A-check buys [600] flight
  hours for [15,000], so each flight hour flown and each hour thrown away by checking
  early costs 15,000 / 600 = 25. The same goes for C-checks per calendar day
  (250,000 / 730 ≈ 342). Charging the cash cost of each check would make any plan that
  pushes checks past the end of the horizon look cheaper. This way, it does not.
- Early-check waste is measured in flight hours, even when cycles were the limit
  that triggered the check.
- **Tail swap:** [1,000] for each flight that moves to a different tail between
  consecutive re-plans. It stands for the coordination cost of changing a published
  plan (crew, ground handling, maintenance control).

## Planning

- **Rolling horizon:** plan [7] days, commit every activity that starts on the first
  day, move on one day, repeat for [28] days. Each window starts from the committed
  state, replayed through the plan checker.
- **Rule-based baseline:** see `src/tailwise/plan/baseline.py`. Its A-check trigger is
  fewer than [25] FH or [16] cycles left. Its C-check trigger is [3] or fewer days
  left.
- **Optimiser:** [120 s] time limit and [0.5%] relative gap per window, using HiGHS
  defaults otherwise. A window that runs out of time keeps the best plan found, and
  its gap is reported.
- **Robust variant:** the optimiser plus a soft target of [1] standby aircraft per
  type on the ground at the hub at every hub departure time, with a penalty of [300]
  per missing aircraft per departure time.

## Disruption simulation

- **Primary delays:** each flight independently gets a delay with probability [30%].
  The size is lognormal, with median [20 min] and shape [0.9], which gives a long tail
  of occasional multi-hour delays. These numbers are illustrative and not fitted to
  real data.
- **Delay propagation:** a flight cannot leave before its aircraft has landed and
  turned around (minimum turn time).
- **Unplanned groundings (AOG):** each aircraft has a [1%] chance per day of an
  unplanned defect at a random time in the operating day. It lasts a lognormal time
  with median [6 h] and shape [0.8], and can run into the next day.
- **Recovery rule:**
  - A flight is not flown by its planned aircraft if that aircraft is grounded, out of
    position, or would leave more than [3 h] late.
  - For a hub departure, another aircraft of the same type that is at the hub, ready,
    not grounded, within its maintenance limits, and back before its own next flight
    or check flies the round trip in that gap. Otherwise the round trip is cancelled.
  - Spoke departures cannot be rescued.
- **Overnight reset:** each day starts with every aircraft where the plan expects it.
  Overnight recovery (ferry flights, maintenance moves) is assumed, but not
  modelled or costed. Aircraft still grounded stay grounded.
- **Missed A-check:** the aircraft is grounded during the check, is not back at the
  hub, or comes back too late to finish before its next planned departure.
- **Common random numbers:** run `i` uses the same delays and groundings for every
  plan variant, so the variants are compared under identical conditions.
- **Metrics:**
  - *On-time:* arrival within [15 min] of schedule.
  - *Schedule stability:* the share of all scheduled flights flown by their planned
    aircraft.

## Multi-criteria ranking

- **Criteria:**
  - *cost:* planning cost over the horizon, minimise;
  - *availability:* share of aircraft-days not in maintenance or grounded by limits,
    maximise;
  - *schedule stability:* the mean from the Monte Carlo runs, maximise;
  - *utilisation:* block hours per aircraft per day, maximise.
- **BWM judgements are illustrative,** not elicited from a real decision maker. The
  default profile ranks stability first and utilisation last. They are set in
  `config.mcda` and are easy to change.
- **PROMETHEE II thresholds** are in natural units, so negligible differences stay
  negligible: cost q = 5,000 and p = 150,000; availability and stability q = 0.001 and
  p = 0.01; utilisation q = 0.02 and p = 0.2 block hours.
- **Sensitivity:**
  - each weight is swept from 0 to 1, with the others rescaled proportionally;
  - [2,000] weight vectors are drawn from a Dirichlet distribution centred on the BWM
    weights (concentration [50]), to see how often each variant takes each rank.

## What the data does not contain

No passengers, fares, crew, fuel, slots at outstations, curfews beyond the
06:00–23:00 operating day, or real airline, airport or aircraft identifiers.
