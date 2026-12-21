from pathlib import Path

import pytest

from tailwise.config import Config, load_config
from tailwise.data.generator import generate
from tailwise.data.schema import Scenario

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="session")
def small_config() -> Config:
    return load_config(CONFIGS / "small.yaml")


@pytest.fixture(scope="session")
def small_scenario(small_config: Config) -> Scenario:
    return generate(small_config)
