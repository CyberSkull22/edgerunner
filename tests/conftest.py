from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgerunner.config import load_config
from edgerunner.collector import SyntheticSource
from edgerunner.pipeline import Pipeline

SYMBOLS = ["RW_A", "RW_B", "MOM_A", "MR_A", "FAIL_X"]


def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true", help="Régénère tests/golden/*.json")


@pytest.fixture
def update_golden(request) -> bool:
    return bool(request.config.getoption("--update-golden"))


def make_ohlcv(n: int = 1500, seed: int = 0, phi: float = 0.0, vol: float = 0.01,
               start: str = "2015-01-01", freq: str = "B") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    eps = rng.normal(0, vol, n)
    r = np.empty(n)
    r[0] = eps[0]
    for i in range(1, n):
        r[i] = phi * r[i - 1] + eps[i]
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.r_[100.0, close[:-1]]
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    df = pd.DataFrame({
        "open": open_, "close": close,
        "high": np.maximum(open_, close) * 1.002, "low": np.minimum(open_, close) * 0.998,
        "volume": 1000.0,
    }, index=idx)
    df["ret"] = df["close"].pct_change().fillna(0.0)
    return df


@pytest.fixture
def ohlcv():
    return make_ohlcv


@pytest.fixture
def make_config(tmp_path):
    def _make(symbols=None, timeframes=("1d",), **settings):
        base = {
            "data_dir": str(tmp_path / "data"), "seed": 7, "hypotheses_per_cycle": 120,
            "retry_base_delay": 0.0, "fetch_retries": 2, "min_bars": 500, "idle_sleep_seconds": 0.01,
            "claim_chunk": 10, "eval_batch": 1000, "workers": 1, "power_refresh_hours": 0, "explore": True,
        }
        base.update(settings)
        uni = [{"source": "synthetic", "asset_class": "equity", "timeframes": list(timeframes),
                "symbols": list(symbols or SYMBOLS)}]
        return load_config(overrides={"settings": base, "sources": {"synthetic": {}}, "universe": uni})
    return _make


@pytest.fixture
def make_pipeline(make_config):
    created = []

    def _make(config=None, source=None, **kw):
        cfg = config or make_config(**kw)
        src = source or SyntheticSource(end="2024-12-31", n_max=3000)
        p = Pipeline(cfg, sources={"synthetic": src}, sleep=lambda s: None)
        created.append(p)
        return p

    yield _make
    for p in created:
        p.store.close()
