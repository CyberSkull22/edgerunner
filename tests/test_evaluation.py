import math

import numpy as np
import pandas as pd
import pytest

from edgerunner.backtest import run_backtest
from edgerunner.config import Thresholds
from edgerunner.evaluation import (alpha_tstat, ann_sharpe, deflated_sharpe, evaluate, expected_max_sharpe,
                                   forward_metrics, max_drawdown, null_trial_variance, probabilistic_sharpe,
                                   robust_trial_variance, sharpe_pp, subperiod_consistency)
from edgerunner.signals import generate_signal

from .conftest import make_ohlcv

TH = Thresholds()


def test_sharpe_basic():
    r = np.array([0.01, -0.005, 0.02, 0.0])
    assert math.isclose(sharpe_pp(r), r.mean() / r.std(ddof=1))
    assert math.isclose(ann_sharpe(r, 252), sharpe_pp(r) * math.sqrt(252))
    assert sharpe_pp(np.zeros(10)) == 0.0


def test_max_drawdown():
    r = np.array([0.1, -0.5, 0.2])
    assert math.isclose(max_drawdown(r), 0.5)
    assert max_drawdown(np.array([0.01, 0.01])) == 0.0


def test_psr_monotonic():
    a = probabilistic_sharpe(0.05, 1000, 0, 3)
    b = probabilistic_sharpe(0.10, 1000, 0, 3)
    c = probabilistic_sharpe(0.05, 4000, 0, 3)
    assert 0.5 < a < b and a < c
    assert math.isclose(probabilistic_sharpe(0.0, 1000, 0, 3), 0.5)


def test_expected_max_sharpe_grows_with_trials():
    v = 0.0004
    vals = [expected_max_sharpe(n, v) for n in (1, 10, 100, 10_000)]
    assert vals[0] == 0 and vals == sorted(vals) and vals[-1] > 3.5 * math.sqrt(v)


def test_deflated_sharpe_penalises_multiple_testing():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0008, 0.01, 2000)
    d1 = deflated_sharpe(r, 1, 1 / 2000)
    d1000 = deflated_sharpe(r, 1000, 1 / 2000)
    assert d1 > 0.95 > d1000


def test_robust_variance_ignores_planted_outliers():
    rng = np.random.default_rng(0)
    noise = list(rng.normal(0, 0.02, 200))
    with_edges = noise + [0.3, -0.3, 0.25, -0.25] * 5
    v_noise = robust_trial_variance(noise, 2000)
    v_edges = robust_trial_variance(with_edges, 2000)
    assert v_edges < 1.5 * v_noise
    assert robust_trial_variance([0.1], 2000) == null_trial_variance(2000)


def test_alpha_tstat_detects_pure_beta():
    rng = np.random.default_rng(1)
    a = rng.normal(0.0005, 0.01, 3000)
    assert abs(alpha_tstat(a, a)) < 1e-3 or abs(alpha_tstat(a, a)) < 1  # beta=1, alpha=0
    alpha = a * 0.2 + rng.normal(0.001, 0.005, 3000)
    assert alpha_tstat(alpha, a) > 5


def test_subperiod_consistency():
    r = np.r_[np.full(100, 0.01), np.full(100, -0.01), np.full(200, 0.01)]
    assert subperiod_consistency(r, np.ones(400), k=4) == 0.75


def _eval(symbol_phi, family, params, seed=0, n=3000, n_trials=1):
    df = make_ohlcv(n, seed=seed, phi=symbol_phi)
    sig = generate_signal(family, df, params)
    bt = run_backtest(df["close"], sig, 2)
    return evaluate(bt, 252, n_trials, None, TH, 0.3, 500)


def test_planted_momentum_edge_is_validated():
    ev = _eval(0.2, "tsmom", {"lookback": 1, "mode": "long_short"})
    assert ev.verdict == "validated", ev.metrics["checks"]
    assert ev.score > 0 and ev.metrics["oos"]["sharpe"] > 1


def test_planted_reversion_edge_is_validated():
    ev = _eval(-0.2, "short_term_reversal", {"lookback": 1, "mode": "long_short"})
    assert ev.verdict == "validated", ev.metrics["checks"]


def test_random_walk_false_positive_rate_is_low():
    """Sur 40 marches aléatoires x 4 stratégies, (quasi) aucun faux edge validé."""
    strategies = [("tsmom", {"lookback": 20, "mode": "long_short"}),
                  ("sma_cross", {"fast": 10, "slow": 50, "mode": "long_short"}),
                  ("zscore_reversion", {"window": 20, "entry": 1.5, "mode": "long_short"}),
                  ("rsi_reversion", {"window": 2, "low": 10, "mode": "long_short"})]
    validated = sum(
        _eval(0.0, f, p, seed=s).verdict == "validated"
        for s in range(40) for f, p in strategies
    )
    assert validated <= 2, f"{validated} faux positifs sur 160"


def test_insufficient_data_and_trades():
    ev = _eval(0.2, "tsmom", {"lookback": 1, "mode": "long_short"}, n=300)
    assert ev.verdict == "insufficient"
    df = make_ohlcv(1000)
    bt = run_backtest(df["close"], pd.Series(0.0, index=df.index), 0)
    assert evaluate(bt, 252, 1, None, TH).verdict == "insufficient"


def test_pure_beta_is_rejected():
    """Être long d'un actif qui monte n'est pas un edge (alpha nul)."""
    df = make_ohlcv(3000, seed=5)
    df["close"] = df["close"] * np.exp(np.arange(3000) * 0.0008)
    bt = run_backtest(df["close"], pd.Series(1.0, index=df.index), 0)
    ev = evaluate(bt, 252, 1, None, Thresholds(min_trades=0))
    assert ev.verdict != "validated"
    assert ev.metrics["checks"]["alpha"] is False


def test_oos_failure_is_flagged():
    """Edge présent seulement dans la partie IS -> rejected_oos."""
    a = make_ohlcv(2100, seed=2, phi=0.25)
    b = make_ohlcv(900, seed=3, phi=-0.25)
    rets = np.r_[a["close"].pct_change().fillna(0).to_numpy(), b["close"].pct_change().fillna(0).to_numpy()[1:]]
    idx = pd.bdate_range("2010-01-01", periods=len(rets), tz="UTC")
    close = pd.Series(100 * np.cumprod(1 + rets), index=idx)
    df = pd.DataFrame({"close": close, "open": close, "high": close, "low": close})
    bt = run_backtest(close, generate_signal("tsmom", df, {"lookback": 1, "mode": "long_short"}), 2)
    assert evaluate(bt, 252, 1, None, TH, 0.3).verdict == "rejected_oos"


def test_forward_metrics():
    df = make_ohlcv(500, phi=0.2)
    bt = run_backtest(df["close"], generate_signal("tsmom", df, {"lookback": 1, "mode": "long_short"}), 0)
    fw = forward_metrics(bt, df.index[399], 252)
    assert fw["fwd_bars"] == 100 and fw["fwd_sharpe"] is not None
    assert forward_metrics(bt, df.index[-1], 252)["fwd_bars"] == 0
