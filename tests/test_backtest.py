import numpy as np
import pandas as pd
import pytest

from edgerunner.backtest import run_backtest

from .conftest import make_ohlcv


def test_always_long_equals_buy_and_hold_minus_entry_cost():
    df = make_ohlcv(300)
    sig = pd.Series(1.0, index=df.index)
    bt = run_backtest(df["close"], sig, cost_bps=10)
    # position effective à partir de la 2e barre, 1 seul trade
    assert bt.positions.iloc[0] == 0 and (bt.positions.iloc[1:] == 1).all()
    assert bt.n_trades == 1
    c = df["close"]
    # coût prélevé additivement sur le rendement de la barre d'entrée
    expected = (c.iloc[1] / c.iloc[0] - 10 / 1e4) * c.iloc[-1] / c.iloc[1]
    assert np.isclose(bt.equity.iloc[-1], expected, rtol=1e-9)


def test_signal_is_lagged_one_bar_no_lookahead():
    """Un signal 'parfait' (signe du rendement de la MÊME barre) ne doit rien rapporter
    d'anormal une fois décalé : s'il était utilisé sans décalage, le Sharpe serait énorme."""
    df = make_ohlcv(2000, seed=1)
    cheat = np.sign(df["close"].pct_change().fillna(0))
    bt = run_backtest(df["close"], cheat, 0)
    sr = bt.returns.mean() / bt.returns.std() * np.sqrt(252)
    assert abs(sr) < 1.0
    assert (bt.positions.iloc[1:].to_numpy() == cheat.iloc[:-1].to_numpy()).all()


def test_costs_scale_with_turnover():
    df = make_ohlcv(400)
    flip = pd.Series(np.where(np.arange(400) % 2 == 0, 1.0, -1.0), index=df.index)
    a = run_backtest(df["close"], flip, 0)
    b = run_backtest(df["close"], flip, 5)
    diff = (a.returns - b.returns).sum()
    assert np.isclose(diff, b.turnover.sum() * 5 / 1e4)
    assert np.isclose(b.turnover.iloc[2:].mean(), 2.0)  # -1 -> +1


def test_flat_signal_zero_returns():
    df = make_ohlcv(100)
    bt = run_backtest(df["close"], pd.Series(0.0, index=df.index), 5)
    assert (bt.returns == 0).all() and bt.n_trades == 0 and bt.exposure == 0


def test_signal_clipped_and_reindexed():
    df = make_ohlcv(50)
    sig = pd.Series(5.0, index=df.index[10:20])
    bt = run_backtest(df["close"], sig, 0)
    assert bt.positions.max() == 1.0
    assert (bt.positions.iloc[:11] == 0).all() and (bt.positions.iloc[21:] == 0).all()


def test_short_profits_when_price_falls():
    idx = pd.date_range("2020-01-01", periods=5, freq="D", tz="UTC")
    close = pd.Series([100, 90, 80, 70, 60], index=idx, dtype=float)
    bt = run_backtest(close, pd.Series(-1.0, index=idx), 0)
    assert bt.equity.iloc[-1] > 1.3


def test_empty_series_raises():
    with pytest.raises(ValueError):
        run_backtest(pd.Series(dtype=float), pd.Series(dtype=float))
