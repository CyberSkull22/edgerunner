"""Paniers cross-section, carry FX et comptage des trades.

Garanties : pour CHAQUE famille de panier × CHAQUE jeu de paramètres, poids bornés, sans NaN,
sans look-ahead (tronquer ou bruiter le futur ne change pas le passé) ; un vrai momentum
relatif planté est capté ; le carry est crédité au prorata des jours ; un dimensionnement à
vol cible ne fabrique pas de trades.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from edgerunner.backtest import run_backtest, trade_events
from edgerunner.config import Settings
from edgerunner.engine import backtest_hypothesis
from edgerunner.processing import Dataset, periods_per_year
from edgerunner.signals import FAMILIES, basket_weights, generate_signal
from edgerunner.xsection import build_basket

from .conftest import make_ohlcv

BASKET_FAMS = [n for n, f in FAMILIES.items() if f.basket]


def _ds(key, df):
    return Dataset(key=key, df=df, ppy=periods_per_year(df.index), quality={})


def make_basket(n=900, k=6, seed=1, carry=False, drift=None):
    members = {}
    for i in range(k):
        df = make_ohlcv(n, seed=seed * 100 + i, start="2018-01-01")
        if drift is not None:  # actifs à tendance persistante (momentum relatif planté)
            r = np.random.default_rng(seed + i).normal(drift[i], 0.01, n)
            close = 100 * np.exp(np.cumsum(r))
            df["close"] = close
            df["open"] = np.r_[100.0, close[:-1]] * np.exp(np.random.default_rng(i).normal(0, 0.002, n))
            df["ret"] = df["close"].pct_change().fillna(0.0)
        if i == k - 1:  # un membre arrivé tard : non classé avant sa création
            df = df.iloc[200:]
        if carry:
            df = df.copy()
            df["carry"] = 0.01 * (i - k / 2)
        members[f"m{i}"] = _ds(f"m{i}", df)
    return build_basket("basket:test:1d", members, {f"m{i}": "equity_etf" for i in range(k)})


def all_params(fam):
    keys = list(fam.grid)
    for combo in itertools.product(*(fam.grid[k] for k in keys)):
        p = dict(zip(keys, combo))
        if fam.valid(p):
            yield p


BASKET = make_basket(carry=True)
CASES = [(n, p) for n in BASKET_FAMS for p in all_params(FAMILIES[n])]


def _truncate(ds, k):
    idx = ds.closes.index[: k + 1]
    members = {}
    for c in ds.closes.columns:
        df = pd.DataFrame({"open": ds.opens[c], "close": ds.closes[c]}).loc[idx].dropna()
        df["high"], df["low"], df["volume"] = df["close"], df["close"], 0.0
        df["carry"] = ds.carry[c].loc[df.index]
        df["ret"] = df["close"].pct_change().fillna(0.0)
        members[c] = _ds(c, df)
    return build_basket(ds.key, members, ds.classes)


@pytest.mark.parametrize("name,params", CASES, ids=[f"{n}-{p}" for n, p in CASES])
def test_basket_weights_contract_and_no_lookahead(name, params):
    w = basket_weights(name, BASKET, params)
    assert w.index.equals(BASKET.closes.index)
    assert not w.isna().any().any()
    assert (w.abs() <= 1 + 1e-12).all().all()
    assert (w.abs().sum(axis=1) <= 1 + 1e-9).all()  # exposition brute <= 1
    for k in (400, 650):
        trunc = basket_weights(name, _truncate(BASKET, k), params)
        pd.testing.assert_frame_equal(w.iloc[: k + 1], trunc.reindex(columns=w.columns).fillna(0.0),
                                      check_freq=False, check_names=False)


@pytest.mark.parametrize("name", BASKET_FAMS)
def test_every_basket_family_trades(name):
    active = [(basket_weights(name, BASKET, p).abs().sum(axis=1) > 0).mean()
              for p in all_params(FAMILIES[name])]
    assert max(active) > 0.3


def test_late_member_not_ranked_before_listing():
    w = basket_weights("xs_momentum", BASKET, {"lookback": 21, "skip": 0, "top": 0.5, "mode": "long_short",
                                               "rebalance": 5})
    first = BASKET.closes["m5"].first_valid_index()
    assert (w.loc[w.index < first, "m5"] == 0).all()


def test_planted_cross_sectional_momentum_is_profitable():
    ds = make_basket(n=1500, k=8, seed=3, drift=[0.0012, 0.0008, 0.0004, 0.0, 0.0, -0.0004, -0.0008, -0.0012])
    s = Settings(data_dir=".", costs_bps={"default": 2}, slippage_bps=1)
    hyp = {"family": "xs_momentum", "params": {"lookback": 126, "skip": 0, "top": 0.34, "mode": "long_short",
                                               "rebalance": 21}}
    bt = backtest_hypothesis(hyp, ds, None, s, "basket")
    sr = bt.returns.mean() / bt.returns.std() * np.sqrt(252)
    assert sr > 1.0
    assert 30 < bt.n_trades < 80  # un trade par rééquilibrage effectif, pas un par barre


def test_basket_costs_scale_with_turnover():
    s0 = Settings(data_dir=".", costs_bps={"default": 0}, slippage_bps=0)
    s1 = Settings(data_dir=".", costs_bps={"default": 10}, slippage_bps=0)
    hyp = {"family": "xs_reversal", "params": {"lookback": 1, "top": 0.2, "mode": "long_short", "rebalance": 1}}
    a = backtest_hypothesis(hyp, BASKET, None, s0, "basket")
    b = backtest_hypothesis(hyp, BASKET, None, s1, "basket")
    np.testing.assert_allclose((a.returns - b.returns).to_numpy(), (a.turnover * 10 / 1e4).to_numpy(), atol=1e-12)


def test_carry_accrues_on_calendar_days():
    idx = pd.date_range("2024-01-01", periods=10, freq="B", tz="UTC")
    close = pd.Series(100.0, index=idx)
    carry = pd.Series(0.0365, index=idx)  # 3,65 %/an -> 0,01 %/jour calendaire
    bt = run_backtest(close, pd.Series(1.0, index=idx), carry=carry)
    days = np.r_[0, (idx[1:] - idx[:-1]).total_seconds().to_numpy() / 86400.0]
    expected = np.r_[0.0, np.ones(9)] * 0.0365 * days / 365
    np.testing.assert_allclose(bt.returns.to_numpy(), expected, atol=1e-12)
    assert bt.returns.iloc[5] == pytest.approx(3 * 0.0001)  # lundi : vendredi -> lundi = 3 jours


def test_carry_family_goes_long_high_yield():
    w = basket_weights("xs_carry", BASKET, {"top": 0.34, "mode": "long_short", "rebalance": 5, "smooth": 1})
    last = w.iloc[-1]
    assert last["m5"] > 0 and last["m0"] < 0  # carry croissant avec l'indice du membre


def test_voltarget_does_not_inflate_trades():
    df = make_ohlcv(1200, seed=9)
    base = generate_signal("tsmom", df, {"lookback": 60, "mode": "long_short"})
    vt = generate_signal("tsmom", df, {"lookback": 60, "mode": "long_short", "sizing": "voltarget"})
    a = run_backtest(df["close"], base)
    b = run_backtest(df["close"], vt)
    assert (b.turnover > 1e-12).sum() > 3 * (a.turnover > 1e-12).sum()  # la taille bouge sans cesse…
    assert abs(b.n_trades - a.n_trades) <= 0.1 * a.n_trades + 2         # …mais les trades restent les mêmes


def test_trade_events_counts_entries_and_flips():
    pos = np.array([0, 0.5, 0.7, 0.2, 0, -0.3, -1, 1, 1, 0])
    assert trade_events(pos).tolist() == [False, True, False, False, False, True, False, True, False, False]
