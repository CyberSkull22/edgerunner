"""Tests de non-régression (« golden ») : la moindre modification de la logique
de backtest / évaluation / signaux qui change les chiffres fait échouer ce test.

Si le changement est VOULU : `pytest tests/test_regression.py --update-golden`
puis committer tests/golden/metrics.json avec une explication.
"""

import json
from pathlib import Path

import pytest

from edgerunner.backtest import run_backtest
from edgerunner.config import Thresholds
from edgerunner.evaluation import evaluate
from edgerunner.signals import FAMILIES, generate_signal

from .conftest import make_ohlcv

GOLDEN = Path(__file__).with_name("golden") / "metrics.json"
KEYS = [("is", "sharpe"), ("oos", "sharpe"), ("is", "max_dd"), ("is", "n_trades"), ("dsr",), ("alpha_t",),
        ("consistency",)]


GOLDEN_PARAMS = {
    "tsmom": {"lookback": 5, "mode": "long_short"},
    "sma_cross": {"fast": 10, "slow": 50, "mode": "long_short"},
    "zscore_reversion": {"window": 20, "entry": 1.5, "mode": "long_short"},
    "donchian_breakout": {"window": 20, "mode": "long_short"},
    "rsi_reversion": {"window": 3, "low": 20, "mode": "long_short"},
    "short_term_reversal": {"lookback": 1, "mode": "long_only"},
    "day_of_week": {"day": 0, "direction": 1},
    "turn_of_month": {"before": 2, "after": 3},
    "vol_regime": {"window": 20, "regime": "long_low_vol"},
    "trend_low_vol": {"lookback": 20, "window": 20},
    "lead_lag": {"lookback": 1, "direction": 1},
    "feature_regime": {"window": 60, "when": "above", "action": 1},
    "feature_zscore": {"window": 60, "entry": 1.0, "direction": -1},
    "feature_trend": {"lookback": 5, "direction": 1},
}


def _first_params(fam):
    if fam.name in GOLDEN_PARAMS:
        return GOLDEN_PARAMS[fam.name]
    return fam.sample_params(__import__("numpy").random.default_rng(0))  # nouvelle famille


def _basket():
    from edgerunner.processing import Dataset, periods_per_year
    from edgerunner.xsection import build_basket
    members = {}
    for i in range(6):
        m = make_ohlcv(2500, seed=200 + i, phi=0.05 * (i - 2))
        m["carry"] = 0.005 * (i - 3)
        members[f"m{i}"] = Dataset(f"m{i}", m, periods_per_year(m.index), {})
    return build_basket("basket:golden:1d", members, {f"m{i}": "equity_etf" for i in range(6)})


def compute() -> dict:
    out = {}
    df = make_ohlcv(2500, seed=99, phi=0.1)
    leader = make_ohlcv(2500, seed=98)
    basket = _basket()
    for name, fam in sorted(FAMILIES.items()):
        params = _first_params(fam)
        if fam.basket:  # cross-section : panier synthétique de 6 membres (dont du carry)
            from edgerunner.signals import basket_weights
            from edgerunner.xsection import backtest_weights
            bt = backtest_weights(basket, basket_weights(name, basket, params), lambda c: 3.0, lambda c: 0.0)
        else:
            sig = generate_signal(name, df, params, leader=leader if fam.needs_leader else None)
            bt = run_backtest(df["close"], sig, 3)
        ev = evaluate(bt, 252, 25, None, Thresholds(), 0.3, 500)
        vals = {}
        for path in KEYS:
            v = ev.metrics
            for k in path:
                v = v[k]
            vals[".".join(path)] = round(float(v), 8)
        out[name] = {"params": params, "verdict": ev.verdict, "score": round(ev.score, 8), **vals}
    return out


def test_golden_metrics(update_golden):
    current = compute()
    if update_golden or not GOLDEN.exists():
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
        if not update_golden:
            pytest.skip("golden créé — relancer les tests")
        return
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert set(current) == set(expected), "familles ajoutées/supprimées : --update-golden"
    for name in expected:
        for k, v in expected[name].items():
            if isinstance(v, float):
                assert current[name][k] == pytest.approx(v, rel=1e-6, abs=1e-9), f"{name}.{k}"
            else:
                assert current[name][k] == v, f"{name}.{k}"
