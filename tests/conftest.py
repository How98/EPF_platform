"""Suite-wide isolation: no test may write the real configs/best_params.yaml.

The LightGBM/XGBoost tests tune on synthetic data and save through the default
store path, which kept planting seeded test params (region "default", winter)
into the real store — where a real run would reuse them with zero search.
"""

import pytest

import epf.models.param_store as param_store


@pytest.fixture(autouse=True)
def _isolated_param_store(tmp_path, monkeypatch):
    monkeypatch.setattr(param_store, "STORE_PATH", tmp_path / "best_params.yaml")
