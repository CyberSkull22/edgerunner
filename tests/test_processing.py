import numpy as np
import pandas as pd

from edgerunner.processing import DatasetCache, clean_bars, periods_per_year, prepare_dataset
from edgerunner.storage import Store
from edgerunner.config import AssetSpec


def _raw(ohlcv, n=300):
    return ohlcv(n)[["open", "high", "low", "close", "volume"]].copy()


def test_clean_removes_bad_rows(ohlcv):
    df = _raw(ohlcv)
    df.iloc[10, df.columns.get_loc("close")] = np.nan
    df.iloc[20, df.columns.get_loc("close")] = -1
    df.iloc[30, df.columns.get_loc("close")] = 0
    out, rep = clean_bars(df)
    assert rep["nan"] == 1 and rep["nonpos"] == 2
    assert (out["close"] > 0).all() and out["close"].notna().all()


def test_clean_fixes_ohlc_consistency(ohlcv):
    df = _raw(ohlcv)
    df["high"] = df["close"] * 0.5  # incohérent
    out, _ = clean_bars(df)
    assert (out["high"] >= out[["open", "close"]].max(axis=1) - 1e-12).all()
    assert (out["low"] <= out[["open", "close"]].min(axis=1) + 1e-12).all()


def test_clean_removes_isolated_spike_but_keeps_real_jump(ohlcv):
    df = _raw(ohlcv)
    spike_ts = df.index[150]
    df.loc[spike_ts, "close"] *= 10  # erreur de donnée : aller-retour
    jump_ts = df.index[200]
    df.loc[jump_ts:, "close"] *= 1.5  # vrai saut persistant
    out, rep = clean_bars(df)
    assert rep["spikes"] == 1
    assert spike_ts not in out.index
    assert jump_ts in out.index


def test_clean_sorts_and_dedupes(ohlcv):
    df = _raw(ohlcv, 50)
    shuffled = pd.concat([df.iloc[::-1], df.iloc[:5]])
    out, rep = clean_bars(shuffled)
    assert out.index.is_monotonic_increasing and out.index.is_unique
    assert rep["dupes"] == 5


def test_periods_per_year():
    daily = pd.bdate_range("2015-01-01", "2020-01-01", tz="UTC")
    assert 245 < periods_per_year(daily) < 265
    crypto = pd.date_range("2018-01-01", "2020-01-01", freq="D", tz="UTC")
    assert 360 < periods_per_year(crypto) < 370
    h4 = pd.date_range("2022-01-01", "2023-01-01", freq="4h", tz="UTC")
    assert 2150 < periods_per_year(h4) < 2200


def test_prepare_dataset_has_returns(ohlcv):
    ds = prepare_dataset("k", _raw(ohlcv))
    assert "ret" in ds.df and ds.df["ret"].iloc[0] == 0
    assert np.isclose(ds.df["ret"].iloc[5], ds.df["close"].iloc[5] / ds.df["close"].iloc[4] - 1)


def test_dataset_cache_invalidates_on_new_data(tmp_path, ohlcv):
    with Store(tmp_path) as st:
        spec = AssetSpec("A", "s", "1d", "equity")
        st.upsert_asset(spec)
        raw = _raw(ohlcv, 200)
        st.write_bars(spec.key, raw.iloc[:100])
        st.update_asset(spec.key, n_bars=100, last_bar="a")
        cache = DatasetCache(st)
        assert len(cache.get(spec.key)) == 100
        assert len(cache.get(spec.key)) == 100 and cache.hits == 1
        st.write_bars(spec.key, raw)
        st.update_asset(spec.key, n_bars=200, last_bar="b")
        assert len(cache.get(spec.key)) == 200
        assert cache.get("unknown") is None
