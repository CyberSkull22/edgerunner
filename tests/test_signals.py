import itertools

import numpy as np
import pandas as pd
import pytest

from edgerunner.signals import FAMILIES, align_leader, generate_signal

from .conftest import make_ohlcv


def all_params(fam):
    keys = list(fam.grid)
    for combo in itertools.product(*(fam.grid[k] for k in keys)):
        p = dict(zip(keys, combo))
        if fam.valid(p):
            yield p


DF = make_ohlcv(700, seed=3, start="2019-01-01")
# gaps de nuit (open != clôture précédente) : sinon gap_reversion ne serait jamais exercé
DF["open"] *= np.exp(np.random.default_rng(7).normal(0, 0.01, len(DF)))
DF["high"] = np.maximum(DF["open"], DF["close"]) * 1.002
DF["low"] = np.minimum(DF["open"], DF["close"]) * 0.998
LEADER = make_ohlcv(720, seed=4, start="2018-12-20")
CASES = [(name, p) for name, fam in FAMILIES.items() if not fam.basket for p in all_params(fam)]
# familles cross-section (paniers) : mêmes garanties, testées dans test_xsection.py


def _sig(name, df, p, leader=None):
    return generate_signal(name, df, p, leader=leader if FAMILIES[name].needs_leader else None)


@pytest.mark.parametrize("name,params", CASES, ids=[f"{n}-{p}" for n, p in CASES])
def test_signal_contract_and_no_lookahead(name, params):
    """Pour CHAQUE famille et CHAQUE jeu de paramètres :
    - sortie bornée [-1, 1], sans NaN, même index ;
    - la valeur à t ne dépend pas des prix futurs (modifier/tronquer le futur ne change pas le passé)."""
    full = _sig(name, DF, params, LEADER)
    assert full.index.equals(DF.index)
    assert full.notna().all()
    assert full.between(-1, 1).all()

    rng = np.random.default_rng(0)
    for k in (300, 520):
        cut = DF.index[k]
        trunc = _sig(name, DF.iloc[: k + 1], params, LEADER[LEADER.index <= cut])
        pd.testing.assert_series_equal(full.iloc[: k + 1], trunc, check_freq=False, check_names=False)

        future = DF.copy()
        noise = np.exp(rng.normal(0, 0.05, len(DF) - k - 1))
        for c in ("open", "high", "low", "close"):
            future.iloc[k + 1:, future.columns.get_loc(c)] *= noise
        future["ret"] = future["close"].pct_change().fillna(0.0)
        lead_future = LEADER.copy()
        lead_future.loc[lead_future.index > cut, "close"] *= 3.0
        pert = _sig(name, future, params, lead_future)
        pd.testing.assert_series_equal(full.iloc[: k + 1], pert.iloc[: k + 1], check_freq=False, check_names=False)


@pytest.mark.parametrize("name", [n for n, f in FAMILIES.items() if not f.basket])
def test_every_family_trades_sometimes(name):
    fam = FAMILIES[name]
    df = make_ohlcv(1500, seed=11, start="2015-01-01", freq="D") if name == "day_of_week" else make_ohlcv(1500, seed=11)
    if name == "gap_reversion":  # le jeu synthétique n'a pas de gaps de nuit (open = clôture précédente)
        df["open"] *= np.exp(np.random.default_rng(5).normal(0, 0.01, len(df)))
    active = [
        (_sig(name, df, p, make_ohlcv(1500, seed=12)).abs() > 0).mean()
        for p in all_params(fam)
    ]
    assert max(active) > 0.05, f"{name} ne prend jamais de position"


def test_long_only_mode_never_short():
    s = generate_signal("tsmom", DF, {"lookback": 5, "mode": "long_only"})
    assert (s >= 0).all() and (s > 0).any()


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        generate_signal("sma_cross", DF, {"fast": 50, "slow": 50, "mode": "long_short"})


def test_day_of_week_targets_next_bar():
    s = generate_signal("day_of_week", DF, {"day": 0, "direction": 1})
    # position prise à la clôture du vendredi pour être détenue le lundi
    on = s[s > 0].index
    assert len(on) > 0 and (on.weekday == 4).all()


def test_turn_of_month_window():
    s = generate_signal("turn_of_month", DF, {"before": 1, "after": 1})
    nxt = DF.index[1:][s.iloc[:-1].to_numpy() > 0]
    # la barre détenue est le dernier ou le premier jour ouvré du mois
    first = nxt.day <= 4
    last = (nxt + pd.offsets.BDay(1)).month != nxt.month
    assert (first | last).all()


def test_align_leader_is_strictly_before():
    tgt = pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]), tz="UTC")
    lead = pd.Series([1.0, 2.0, 3.0], index=tgt)
    out = align_leader(tgt, lead)
    assert np.isnan(out.iloc[0])
    assert list(out.iloc[1:]) == [1.0, 2.0]


def test_lead_lag_without_leader_is_flat():
    s = generate_signal("lead_lag", DF, {"lookback": 1, "direction": 1}, leader=None)
    assert (s == 0).all()


def test_sample_params_respects_constraints():
    rng = np.random.default_rng(0)
    fam = FAMILIES["sma_cross"]
    for _ in range(200):
        p = fam.sample_params(rng)
        assert p["fast"] * 2 <= p["slow"]
