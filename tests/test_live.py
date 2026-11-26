"""Smoke tests réseau (exclus par défaut). Lancer : `pytest -m live`."""

import pandas as pd
import pytest

from edgerunner.collector import CcxtSource, YahooSource

pytestmark = pytest.mark.live


def test_yahoo_live():
    df = YahooSource().fetch("SPY", "1d", pd.Timestamp("2024-01-01"))
    assert len(df) > 100 and (df["close"] > 0).all()


def test_ccxt_live():
    df = CcxtSource().fetch("BTC/USDT", "1d", pd.Timestamp("2024-01-01", tz="UTC"))
    assert len(df) > 100 and df.index.is_unique
