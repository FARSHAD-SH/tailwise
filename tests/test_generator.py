import pandas as pd

from tailwise.data.generator import block_minutes, generate
from tailwise.data.schema import FLEET_COLUMNS, FLIGHTS_COLUMNS, MIN_PER_DAY, Scenario


def test_deterministic(small_config):
    a, b = generate(small_config), generate(small_config)
    pd.testing.assert_frame_equal(a.flights, b.flights)
    pd.testing.assert_frame_equal(a.fleet, b.fleet)


def test_columns_and_ids(small_scenario: Scenario):
    f = small_scenario.flights
    assert list(f.columns) == FLIGHTS_COLUMNS
    assert list(small_scenario.fleet.columns) == FLEET_COLUMNS
    assert f["flight_id"].tolist() == list(range(len(f)))
    assert f["dep_min"].is_monotonic_increasing
    assert (f["arr_min"] - f["dep_min"] == f["block_min"]).all()
    assert (f["dep_min"] // MIN_PER_DAY == f["day"]).all()
    assert (f["day"].max() + 1) == small_scenario.config.schedule_days


def test_every_flight_touches_hub_and_respects_range(small_scenario: Scenario):
    cfg = small_scenario.config
    f = small_scenario.flights
    hub = cfg.network.hub
    assert ((f["dep_station"] == hub) ^ (f["arr_station"] == hub)).all()
    dist = small_scenario.stations.set_index("station")["distance_km"]
    rng = {t.name: t.max_range_km for t in cfg.fleet.types}
    spoke = f["dep_station"].where(f["dep_station"] != hub, f["arr_station"])
    assert (spoke.map(dist) <= f["ac_type"].map(rng)).all()


def test_reference_lines_are_flyable(small_scenario: Scenario):
    """Each generator line is a continuous chain with valid turns, so the schedule
    can be covered by n_lines aircraft per type."""
    cfg = small_scenario.config
    turn = {t.name: t.min_turn_min for t in cfg.fleet.types}
    f = small_scenario.flights.merge(small_scenario.reference_lines, on=["flight_id", "ac_type"])
    assert len(f) == len(small_scenario.flights)
    for _, g in f.sort_values("dep_min").groupby("line_id"):
        g = g.reset_index(drop=True)
        assert (g["arr_station"].iloc[:-1].to_numpy() == g["dep_station"].iloc[1:].to_numpy()).all()
        gaps = g["dep_min"].iloc[1:].to_numpy() - g["arr_min"].iloc[:-1].to_numpy()
        assert (gaps >= turn[g["ac_type"].iloc[0]]).all()
    n_lines = f.groupby("ac_type")["line_id"].nunique().to_dict()
    assert n_lines == {t.name: t.n_lines for t in cfg.fleet.types}


def test_initial_fleet_state(small_scenario: Scenario):
    cfg = small_scenario.config
    fl = small_scenario.fleet
    a, c = cfg.maintenance.a_check, cfg.maintenance.c_check
    assert fl["tail"].is_unique
    assert (fl["fh_since_a"] < a.fh_limit).all()
    assert (fl["cycles_since_a"] < a.cycle_limit).all()
    assert (fl["days_since_c"] < c.day_limit).all()
    assert fl.groupby("ac_type").size().to_dict() == {t.name: t.n_tails for t in cfg.fleet.types}
    # Every line's first day-0 departure station has a tail of the right type waiting.
    f = small_scenario.flights.merge(small_scenario.reference_lines, on=["flight_id", "ac_type"])
    first = f[f["day"] == 0].sort_values("dep_min").groupby("line_id").first()
    need = first.groupby(["ac_type", "dep_station"]).size()
    have = fl.groupby(["ac_type", "location"]).size()
    for key, n in need.items():
        assert have.get(key, 0) >= n


def test_block_minutes_rounding():
    assert block_minutes(760, 760, 25) == 85
    assert block_minutes(761, 760, 25) % 5 == 0


def test_save_load_roundtrip(small_scenario: Scenario, tmp_path):
    small_scenario.save(tmp_path)
    back = Scenario.load(small_scenario.config, tmp_path)
    pd.testing.assert_frame_equal(back.flights, small_scenario.flights)
    pd.testing.assert_frame_equal(back.fleet, small_scenario.fleet)
