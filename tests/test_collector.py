import numpy as np
import pandas as pd
import pytest

from edgerunner.collector import (CcxtSource, Collector, NoDataError, SyntheticSource, YahooSource,
                                  merge_bars, normalize_ohlcv)
from edgerunner.storage import Store


def test_normalize_handles_case_tz_dupes_order():
    idx = pd.DatetimeIndex(["2024-01-03", "2024-01-02", "2024-01-02"])
    df = pd.DataFrame({"Open": [1, 2, 3], "High": [1, 2, 3], "Low": [1, 2, 3], "Close": [1, 2, 3]}, index=idx)
    out = normalize_ohlcv(df)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert str(out.index.tz) == "UTC"
    assert out.index.is_monotonic_increasing and out.index.is_unique
    assert out.loc["2024-01-02", "close"] == 3  # le dernier doublon gagne
    assert (out["volume"] == 0).all()


def test_normalize_rejects_missing_columns():
    with pytest.raises(ValueError):
        normalize_ohlcv(pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"])))


def test_normalize_empty():
    assert len(normalize_ohlcv(None)) == 0


def test_merge_bars_overwrites_overlap(ohlcv):
    a = ohlcv(10)[["open", "high", "low", "close", "volume"]]
    b = a.iloc[-3:].copy()
    b["close"] = 999.0
    m = merge_bars(a, b)
    assert len(m) == 10
    assert (m["close"].iloc[-3:] == 999).all()


def test_synthetic_source_is_deterministic_and_incremental():
    s1 = SyntheticSource(end="2020-01-01")
    s2 = SyntheticSource(end="2021-01-01")
    a = s1.fetch("RW_A", "1d", None)
    b = s2.fetch("RW_A", "1d", None)
    pd.testing.assert_frame_equal(a, b.loc[a.index], check_freq=False)  # le passé ne change pas
    assert len(b) > len(a)
    with pytest.raises(ConnectionError):
        s1.fetch("FAIL_X", "1d", None)


def _collector(tmp_path, make_config, source, **kw):
    cfg = make_config(**kw)
    st = Store(tmp_path / "db")
    clock = {"t": 1_000_000.0}
    col = Collector(st, {"synthetic": source}, cfg.settings, clock=lambda: clock["t"], sleep=lambda s: None)
    return cfg, st, col, clock


def test_collect_isolates_failures_and_backs_off(tmp_path, make_config):
    src = SyntheticSource(end="2020-12-31")
    cfg, st, col, clock = _collector(tmp_path, make_config, src)
    stats = col.collect(cfg.assets)
    assert stats["ok"] == 4 and stats["failed"] == 1
    fail = st.get_asset("synthetic:FAIL_X:1d")
    assert fail["fail_count"] == 1 and fail["next_retry"] > clock["t"] and "ConnectionError" in fail["last_error"]
    # immédiatement après : rien n'est dû (refresh pas écoulé, backoff en cours)
    assert col.collect(cfg.assets)["due"] == 0
    st.close()


def test_collect_incremental_appends_without_duplicates(tmp_path, make_config):
    src = SyntheticSource(end="2020-12-31")
    cfg, st, col, clock = _collector(tmp_path, make_config, src, )
    col.collect(cfg.assets)
    n1 = st.get_asset("synthetic:RW_A:1d")["n_bars"]
    src.end = pd.Timestamp("2021-06-30", tz="UTC")
    clock["t"] += 13 * 3600  # > refresh 1d (12h)
    stats = col.collect(cfg.assets)
    n2 = st.get_asset("synthetic:RW_A:1d")["n_bars"]
    bars = st.read_bars("synthetic:RW_A:1d")
    assert n2 > n1 and stats["new_bars"] > 0
    assert bars.index.is_unique and bars.index.is_monotonic_increasing
    full = SyntheticSource(end="2021-06-30").fetch("RW_A", "1d", None)
    pd.testing.assert_frame_equal(bars, full, check_freq=False)
    st.close()


def test_retry_recovers_from_transient_error(tmp_path, make_config):
    class Flaky(SyntheticSource):
        def fetch(self, symbol, timeframe, start):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("transient")
            return super().fetch(symbol, timeframe, start)

    src = Flaky(end="2020-12-31")
    cfg, st, col, _ = _collector(tmp_path, make_config, src, symbols=["RW_A"])
    assert col.collect(cfg.assets)["ok"] == 1
    st.close()


def test_stop_interrupts_collection(tmp_path, make_config):
    src = SyntheticSource(end="2020-12-31")
    cfg, st, col, _ = _collector(tmp_path, make_config, src)
    stats = col.collect(cfg.assets, should_stop=lambda: True)
    assert stats["ok"] == 0
    st.close()


class FakeExchange:
    """Client ccxt factice : pagination + bougie en cours."""

    def __init__(self, n=2500, tf_ms=86_400_000, start_ms=1_600_000_000_000):
        self.tf_ms, self.start_ms, self.n = tf_ms, start_ms, n
        self.now = start_ms + n * tf_ms + tf_ms // 2  # la dernière bougie est en cours
        self.calls = 0

    def parse_timeframe(self, tf):
        return self.tf_ms // 1000

    def milliseconds(self):
        return self.now

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=1000):
        self.calls += 1
        out = []
        t = max(since, self.start_ms)
        t = self.start_ms + ((t - self.start_ms + self.tf_ms - 1) // self.tf_ms) * self.tf_ms
        while t <= self.now and len(out) < limit:
            p = 100 + (t - self.start_ms) / self.tf_ms
            out.append([t, p, p + 1, p - 1, p + 0.5, 10.0])
            t += self.tf_ms
        return out


def test_ccxt_paginates_labels_close_time_and_drops_open_candle():
    ex = FakeExchange()
    src = CcxtSource(client=ex, history_start="2020-09-13")
    df = src.fetch("BTC/USDT", "1d", None)
    assert ex.calls >= 3  # pagination
    assert df.index.is_unique and df.index.is_monotonic_increasing
    now = pd.Timestamp(ex.now, unit="ms", tz="UTC")
    assert df.index[-1] <= now  # aucune bougie non clôturée
    first_open = pd.Timestamp(ex.start_ms, unit="ms", tz="UTC")
    assert df.index[0] == first_open + pd.Timedelta(days=1)  # étiquette = clôture
    assert np.all(np.diff(df.index.asi8) == ex.tf_ms * 1_000_000)


def test_yahoo_daily_normalization(monkeypatch):
    import sys
    import types

    idx = pd.DatetimeIndex(pd.date_range("2024-01-02", periods=3, freq="B", tz="America/New_York"))
    hist = pd.DataFrame({"Open": [1.0, 2, 3], "High": [1.0, 2, 3], "Low": [1.0, 2, 3], "Close": [1.0, 2, 3],
                         "Volume": [1, 2, 3]}, index=idx)

    class T:
        def __init__(self, s):
            pass

        def history(self, **kw):
            return hist

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=T))
    df = YahooSource().fetch("SPY", "1d", None)
    assert list(df.index.strftime("%Y-%m-%d %H:%M")) == ["2024-01-02 00:00", "2024-01-03 00:00", "2024-01-04 00:00"]
    assert str(df.index.tz) == "UTC"

    class Empty(T):
        def history(self, **kw):
            return pd.DataFrame()

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=Empty))
    with pytest.raises(NoDataError):
        YahooSource().fetch("XXX", "1d", None)
    assert len(YahooSource().fetch("XXX", "1d", pd.Timestamp("2024-01-01"))) == 0
