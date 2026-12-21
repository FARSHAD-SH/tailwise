# Assumptions

Everything in tailwise runs on synthetic data. This page lists each modelling
assumption and the reason for it. Numbers in brackets are the defaults in
`configs/medium.yaml`; every one of them can be changed in the config.

Sections for the planner, the simulation and the MCDA layer are added as those
modules are built.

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

## What the data does not contain

No passengers, fares, crew, fuel, slots at outstations, curfews beyond the
06:00–23:00 operating day, or real airline, airport or aircraft identifiers.
