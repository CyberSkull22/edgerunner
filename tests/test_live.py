"""Smoke tests réseau (exclus par défaut). Lancer : `pytest -m live`."""

import pandas as pd
import pytest

from edgerunner.collector import CcxtSource, CftcCotSource, FredSource, FundingSource, YahooSource

pytestmark = pytest.mark.live


def test_yahoo_live():
    df = YahooSource().fetch("SPY", "1d", pd.Timestamp("2024-01-01"))
    assert len(df) > 100 and (df["close"] > 0).all()


def test_ccxt_live():
    df = CcxtSource().fetch("BTC/USDT", "1d", pd.Timestamp("2024-01-01", tz="UTC"))
    assert len(df) > 100 and df.index.is_unique


def test_fred_live():
    df = FredSource().fetch("T10Y2Y", "1d", pd.Timestamp("2024-01-01", tz="UTC"))
    assert len(df) > 100 and df.index.is_unique and (df["close"] < 0).any()  # courbe inversée en 2024


def test_cftc_cot_live():
    df = CftcCotSource().fetch("088691", "1d", pd.Timestamp("2024-01-01", tz="UTC"))
    assert len(df) > 50 and (df.index.weekday == 5).all() and df["close"].between(-100, 100).all()


def test_funding_live():
    df = FundingSource().fetch("BTC/USDT", "1d", pd.Timestamp("2024-01-01", tz="UTC"))
    assert len(df) > 300 and df.index.is_unique and df["close"].abs().max() < 500
