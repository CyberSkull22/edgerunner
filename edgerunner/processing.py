"""Stage 2 — Data processing : nettoyage, contrôle qualité, préparation et cache."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .storage import OHLCV, Store


@dataclass
class Dataset:
    key: str
    df: pd.DataFrame          # OHLCV nettoyé + colonne 'ret'
    ppy: float                # périodes par an (annualisation)
    quality: dict

    @property
    def close(self) -> pd.Series:
        return self.df["close"]

    def __len__(self) -> int:
        return len(self.df)


def periods_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 3:
        return 252.0
    span_years = (index[-1] - index[0]).total_seconds() / (365.25 * 86400)
    if span_years <= 0:
        return 252.0
    return float((len(index) - 1) / span_years)


def _robust_scale(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0
    return float(np.median(np.abs(x - np.median(x))) * 1.4826)


def clean_bars(raw: pd.DataFrame, spike_k: float = 12.0) -> tuple[pd.DataFrame, dict]:
    """Nettoie les barres et retourne (df, rapport).

    - tri + dédoublonnage de l'index
    - suppression des clôtures NaN / <= 0
    - cohérence OHLC (high >= max(open, close), low <= min(open, close))
    - suppression des pics isolés (aller-retour > spike_k * MAD) = erreurs de données
    """
    rep = {"n_raw": int(len(raw)), "dupes": 0, "nan": 0, "nonpos": 0, "spikes": 0}
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=OHLCV, dtype=float), rep
    df = raw.copy()
    df = df.sort_index()
    dup = df.index.duplicated(keep="last")
    rep["dupes"] = int(dup.sum())
    df = df[~dup]
    nan = df["close"].isna()
    rep["nan"] = int(nan.sum())
    df = df[~nan]
    nonpos = df["close"] <= 0
    rep["nonpos"] = int(nonpos.sum())
    df = df[~nonpos]
    for c in ("open", "high", "low"):
        df[c] = df[c].where(df[c] > 0, df["close"]).fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)

    if len(df) > 20:
        lr = np.log(df["close"]).diff().to_numpy()
        scale = _robust_scale(lr)
        if scale > 0:
            thr = spike_k * scale
            nxt = np.r_[lr[1:], np.nan]
            spike = (
                (np.abs(lr) > thr) & (np.abs(nxt) > thr) & (np.sign(lr) != np.sign(nxt))
                & (np.abs(lr + nxt) < 0.5 * np.abs(lr))
            )
            spike = np.nan_to_num(spike, nan=False).astype(bool)
            rep["spikes"] = int(spike.sum())
            df = df[~spike]
    rep["n_clean"] = int(len(df))
    return df, rep


def quality_report(df: pd.DataFrame) -> dict:
    if df is None or len(df) < 2:
        return {"n_bars": 0 if df is None else int(len(df))}
    close = df["close"]
    ret = close.pct_change().dropna()
    gaps = df.index.to_series().diff().dropna()
    med_gap = gaps.median()
    return {
        "n_bars": int(len(df)),
        "first": df.index[0].isoformat(),
        "last": df.index[-1].isoformat(),
        "max_gap_bars": float(gaps.max() / med_gap) if med_gap.total_seconds() > 0 else 0.0,
        "zero_ret_ratio": float((ret == 0).mean()) if len(ret) else 0.0,
        "nan_close": int(close.isna().sum()),
        "max_abs_ret": float(ret.abs().max()) if len(ret) else 0.0,
    }


def prepare_dataset(key: str, raw: pd.DataFrame) -> Dataset:
    df, rep = clean_bars(raw)
    df = df.copy()
    df["ret"] = df["close"].pct_change().fillna(0.0)
    rep.update(quality_report(df))
    return Dataset(key=key, df=df, ppy=periods_per_year(df.index), quality=rep)


class DatasetCache:
    """Cache LRU des datasets préparés, invalidé quand les barres changent."""

    def __init__(self, store: Store, maxsize: int = 64):
        self.store = store
        self.maxsize = maxsize
        self._cache: OrderedDict[str, tuple[tuple, Dataset]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Dataset | None:
        asset = self.store.get_asset(key)
        if not asset or not asset.get("n_bars"):
            return None
        version = (asset.get("last_bar"), asset.get("n_bars"), asset.get("last_fetch"))
        hit = self._cache.get(key)
        if hit and hit[0] == version:
            self._cache.move_to_end(key)
            self.hits += 1
            return hit[1]
        self.misses += 1
        raw = self.store.read_bars(key)
        if raw is None or len(raw) == 0:
            return None
        ds = prepare_dataset(key, raw)
        self._cache[key] = (version, ds)
        self._cache.move_to_end(key)
        while len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return ds
