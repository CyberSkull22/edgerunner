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
    - suppression des pics isolés (aller-retour > spike_k * échelle) = erreurs de données.
      L'échelle est CAUSALE (médiane glissante des |rendements| PASSÉS) : un krach réel
      n'est jamais jugé à l'aune de la volatilité future. La confirmation « aller-retour »
      regarde forcément la barre suivante : c'est voulu, et conservateur (retirer un mauvais
      tick ne fait que supprimer des gains fictifs de retour à la moyenne).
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
        lr_s = np.log(df["close"]).diff()
        lr = lr_s.to_numpy()
        # échelle robuste causale : 1.4826 x médiane des |rendements| des 250 barres précédentes
        scale = (lr_s.abs().rolling(250, min_periods=20).median().shift(1) * 1.4826).to_numpy()
        with np.errstate(invalid="ignore"):
            thr = spike_k * scale
            nxt = np.r_[lr[1:], np.nan]
            spike = (
                (scale > 0) & (np.abs(lr) > thr) & (np.abs(nxt) > thr) & (np.sign(lr) != np.sign(nxt))
                & (np.abs(lr + nxt) < 0.5 * np.abs(lr))
            )
        spike = np.nan_to_num(spike, nan=False).astype(bool)
        rep["spikes"] = int(spike.sum())
        if spike.any():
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


def clean_series(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Nettoyage d'une série de valeurs (taux, spread, funding, positionnement) :
    tri, dédoublonnage, suppression des NaN. Les valeurs nulles ou négatives sont
    légitimes et les variations brutales aussi (pas de filtre de pics)."""
    rep = {"n_raw": int(len(raw)) if raw is not None else 0, "dupes": 0, "nan": 0, "nonpos": 0, "spikes": 0}
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=OHLCV, dtype=float), rep
    df = raw.sort_index()
    dup = df.index.duplicated(keep="last")
    rep["dupes"] = int(dup.sum())
    df = df[~dup]
    nan = df["close"].isna()
    rep["nan"] = int(nan.sum())
    df = df[~nan].copy()
    for c in ("open", "high", "low"):
        df[c] = df["close"]
    df["volume"] = df["volume"].fillna(0.0)
    rep["n_clean"] = int(len(df))
    return df, rep


def prepare_dataset(key: str, raw: pd.DataFrame, kind: str = "price") -> Dataset:
    if kind == "series":
        df, rep = clean_series(raw)
        df = df.copy()
        df["ret"] = df["close"].diff().fillna(0.0)  # variation absolue (valeurs possiblement <= 0)
        rep.update({"n_bars": int(len(df))})
        return Dataset(key=key, df=df, ppy=periods_per_year(df.index), quality=rep)
    df, rep = clean_bars(raw)
    df = df.copy()
    df["ret"] = df["close"].pct_change().fillna(0.0)
    rep.update(quality_report(df))
    return Dataset(key=key, df=df, ppy=periods_per_year(df.index), quality=rep)


class DatasetCache:
    """Cache LRU des datasets préparés, invalidé quand les barres changent."""

    def __init__(self, store: Store, maxsize: int = 64, baskets: dict | None = None):
        self.store = store
        self.maxsize = maxsize
        self.baskets = baskets or {}  # Settings.baskets : paniers cross-section construits à la volée
        self._cache: OrderedDict[str, tuple[tuple, Dataset]] = OrderedDict()
        self._assets: dict[str, dict] | None = None
        self.hits = 0
        self.misses = 0

    def refresh(self) -> None:
        """Charge les versions de TOUS les actifs en une requête. Tant que `refresh` n'est
        pas rappelé, `get` ne relit plus la table assets à chaque appel (gros gain en
        évaluation). Le pipeline l'appelle après chaque collecte."""
        self._assets = {r["key"]: r for r in self.store.list_assets()}

    def invalidate(self) -> None:
        self._assets = None

    def _asset_row(self, key: str) -> dict | None:
        if self._assets is not None:
            return self._assets.get(key)
        return self.store.get_asset(key)

    def aux_keys(self, key: str, spec: dict) -> dict[str, dict[str, str]]:
        """{nom aux: {membre: clé de la série}} d'après les gabarits du panier."""
        tf = key.rsplit(":", 1)[-1]
        syms = spec.get("symbols") or {}
        return {name: {m: tpl.format(symbol=syms.get(m, m.split(":", 1)[-1].rsplit(":", 1)[0]), timeframe=tf)
                       for m in spec["members"]}
                for name, tpl in (spec.get("aux") or {}).items()}

    def _basket_aux(self, key: str, spec: dict, ds) -> dict:
        from .xsection import align_aux
        out = {}
        for name, keys in self.aux_keys(key, spec).items():
            series = {}
            for m, k in keys.items():
                d = self.get(k)
                if d is not None and len(d) and m in ds.closes.columns:
                    series[m] = d.df["close"]
            if series:
                out[name] = align_aux(ds.closes.index, series).reindex(columns=ds.closes.columns)
        return out

    def get(self, key: str) -> Dataset | None:
        asset = self._asset_row(key)
        if not asset or not asset.get("n_bars"):
            return None
        version = (asset.get("last_bar"), asset.get("n_bars"), asset.get("last_fetch"))
        hit = self._cache.get(key)
        if hit and hit[0] == version:
            self._cache.move_to_end(key)
            self.hits += 1
            return hit[1]
        self.misses += 1
        if key in self.baskets:
            from .xsection import (
                build_basket,  # import local : xsection dépend de ce module
            )
            spec = self.baskets[key]
            ds = build_basket(key, {k: self.get(k) for k in spec["members"]}, spec.get("classes"))
            if ds is None:
                return None
            if spec.get("aux"):
                ds.aux = self._basket_aux(key, spec, ds)
            self._cache[key] = (version, ds)
            self._cache.move_to_end(key)
            return ds
        raw = self.store.read_bars(key)
        if raw is None or len(raw) == 0:
            return None
        ds = prepare_dataset(key, raw, asset.get("kind") or "price")
        self._cache[key] = (version, ds)
        self._cache.move_to_end(key)
        while len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return ds
