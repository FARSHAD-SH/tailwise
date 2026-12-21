import pytest

from tailwise.config import config_from_dict

BASE = {
    "name": "t",
    "fleet": {
        "types": [
            {
                "name": "X",
                "n_tails": 3,
                "n_lines": 2,
                "cruise_kmh": 700,
                "max_range_km": 2000,
                "min_turn_min": 40,
            }
        ]
    },
}


def test_defaults_fill_missing_sections():
    cfg = config_from_dict(BASE)
    assert cfg.maintenance.a_check.fh_limit == 600.0
    assert cfg.schedule_days == cfg.planning.n_days + cfg.planning.window_days
    assert isinstance(cfg.fleet.types[0].cruise_kmh, float)


def test_unknown_key_rejected():
    with pytest.raises(KeyError, match="unknown keys"):
        config_from_dict({**BASE, "netwrok": {}})


def test_more_lines_than_tails_rejected():
    bad = {**BASE, "fleet": {"types": [{**BASE["fleet"]["types"][0], "n_lines": 4}]}}
    with pytest.raises(ValueError, match="n_lines"):
        config_from_dict(bad)
