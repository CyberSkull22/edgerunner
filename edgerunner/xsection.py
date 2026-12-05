"""Stratégies cross-section : un panier d'actifs (secteurs, pays, obligations, FX…) traité
comme UN instrument dont on choisit les poids.

Pourquoi : les primes de risque documentées (momentum relatif, carry, low-vol, trend
diversifié) se jouent ENTRE actifs, pas sur un actif isolé. Un pari isolé sur un ETF a un
Sharpe trop faible pour passer les contrôles de multiple testing ; un portefeuille
cross-section diversifié peut, lui, atteindre la puissance nécessaire.

Conventions (identiques au backtest mono-actif, cf. `backtest.py`) :
- les poids calculés à la clôture de t sont détenus pendant t+1 (aucun look-ahead) ;
- exécution à l'ouverture de t+1 en mode `next_open` (le gap reste à l'ancien poids) ;
- coûts par membre (classe d'actifs du membre) sur le turnover, portage des shorts,
  carry FX si la colonne `carry` existe ;
- un membre sans prix à t (avant sa création, jour férié) a un rendement nul et n'est
  pas classé ;
- benchmark de l'alpha = panier équipondéré des membres disponibles.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backtest import BacktestResult, calendar_days
from .processing import Dataset, periods_per_year

PREFIX = "basket:"
MIN_MEMBERS = 3


def is_basket(key: str | None) -> bool:
    return bool(key) and str(key).startswith(PREFIX)


def basket_key(name: str, timeframe: str = "1d") -> str:
    return f"{PREFIX}{name}:{timeframe}"


@dataclass
class BasketDataset(Dataset):
    """Panier : `df` = indice équipondéré (sert d'index temporel et de benchmark),
    `closes` / `opens` / `carry` = panneaux membres × temps."""
    closes: pd.DataFrame = field(default_factory=pd.DataFrame)
    opens: pd.DataFrame = field(default_factory=pd.DataFrame)
    carry: pd.DataFrame | None = None
    classes: dict = field(default_factory=dict)
    # séries auxiliaires par membre (ex. funding des perpétuels), alignées sur l'index du panier
    # avec des valeurs publiées au plus tard à la barre (cf. `align_aux`)
    aux: dict = field(default_factory=dict)


def build_basket(key: str, members: dict[str, Dataset], classes: dict[str, str] | None = None) -> BasketDataset | None:
    members = {k: d for k, d in members.items() if d is not None and len(d) > 1}
    if len(members) < MIN_MEMBERS:
        return None
    closes = pd.concat({k: d.df["close"] for k, d in members.items()}, axis=1).sort_index()
    opens = pd.concat({k: d.df["open"] for k, d in members.items()}, axis=1).reindex(closes.index)
    carry = None
    if any("carry" in d.df.columns for d in members.values()):
        carry = pd.concat({k: (d.df["carry"] if "carry" in d.df.columns else pd.Series(0.0, index=d.df.index))
                           for k, d in members.items()}, axis=1).reindex(closes.index)
    c = closes.ffill(limit=5)
    ret = (c / c.shift(1) - 1.0)
    ret = ret.where(closes.notna() & c.shift(1).notna())
    n_avail = ret.notna().sum(axis=1)
    ew = ret.mean(axis=1, skipna=True).where(n_avail >= MIN_MEMBERS, 0.0).fillna(0.0)
    level = (1.0 + ew).cumprod() * 100.0
    df = pd.DataFrame({"open": level, "high": level, "low": level, "close": level,
                       "volume": 0.0, "ret": ew}, index=closes.index)
    quality = {"members": len(members), "n_bars": int(len(df))}
    return BasketDataset(key=key, df=df, ppy=periods_per_year(df.index), quality=quality,
                         closes=closes, opens=opens, carry=carry, classes=dict(classes or {}))


def align_aux(index: pd.DatetimeIndex, series: dict[str, pd.Series]) -> pd.DataFrame:
    """Panneau membres × temps d'une série auxiliaire : à chaque barre, dernière valeur dont
    l'horodatage (= date de PUBLICATION) est <= celui de la barre. Aucune valeur future."""
    cols = {}
    for k, s in series.items():
        s = s.dropna().sort_index()
        s = s[~s.index.duplicated(keep="last")]
        cols[k] = s.reindex(s.index.union(index)).ffill().reindex(index)
    return pd.DataFrame(cols, index=index)


# ----------------------------------------------------------------- poids
def _filled(ds: BasketDataset) -> pd.DataFrame:
    return ds.closes.ffill(limit=5)


def _returns(ds: BasketDataset) -> pd.DataFrame:
    c = _filled(ds)
    return (c / c.shift(1) - 1.0).where(ds.closes.notna())


def _select(score: pd.DataFrame, top: float, mode: str) -> pd.DataFrame:
    """Long les `top` meilleurs scores (et short les `top` pires en long_short).
    Long-only : poids 1/k ; long-short : ±0.5/k (exposition brute 1, nette 0)."""
    n = score.notna().sum(axis=1)
    k = np.maximum(1, np.floor(top * n)).where(n >= MIN_MEMBERS, 0)
    r_hi = score.rank(axis=1, method="first", ascending=False)
    longs = r_hi.le(k, axis=0) & score.notna()
    if mode == "long_only":
        w = longs.astype(float).div(k.replace(0, np.nan), axis=0)
    else:
        shorts = r_hi.gt(n - k, axis=0) & score.notna() & ~longs
        w = (longs.astype(float) - shorts.astype(float)).div(2 * k.replace(0, np.nan), axis=0)
    return w.fillna(0.0)


def _rebalance(w: pd.DataFrame, every: int) -> pd.DataFrame:
    """Ne change les poids qu'une barre sur `every` (calendrier fixé par le rang de la barre)."""
    if every <= 1:
        return w
    mask = (np.arange(len(w)) % int(every)) == 0
    return w.where(pd.Series(mask, index=w.index), np.nan).ffill().fillna(0.0)


def xs_momentum(ds: BasketDataset, lookback: int, skip: int, top: float, mode: str, rebalance: int, **_):
    c = _filled(ds)
    score = c.shift(skip) / c.shift(lookback) - 1.0
    return _rebalance(_select(score.where(ds.closes.notna()), top, mode), rebalance)


def xs_reversal(ds: BasketDataset, lookback: int, top: float, mode: str, rebalance: int, **_):
    c = _filled(ds)
    score = -(c / c.shift(lookback) - 1.0)
    return _rebalance(_select(score.where(ds.closes.notna()), top, mode), rebalance)


def xs_lowvol(ds: BasketDataset, window: int, top: float, mode: str, rebalance: int, **_):
    vol = _returns(ds).rolling(window, min_periods=window).std()
    return _rebalance(_select(-vol, top, mode), rebalance)


def xs_trend(ds: BasketDataset, lookback: int, mode: str, weighting: str, rebalance: int, **_):
    """Trend diversifié (TSMOM de portefeuille) : chaque membre long/short selon le signe de
    son propre rendement sur `lookback`, poids égaux ou inverses de la vol 63 barres."""
    c = _filled(ds)
    sgn = np.sign(c / c.shift(lookback) - 1.0).where(ds.closes.notna())
    if mode == "long_only":
        sgn = sgn.clip(lower=0.0)
    if weighting == "inv_vol":
        iv = 1.0 / _returns(ds).rolling(63, min_periods=63).std().replace(0, np.nan)
        iv = iv.where(sgn.notna())
        base = iv.div(iv.sum(axis=1), axis=0)
    else:
        valid = sgn.notna()
        base = valid.astype(float).div(valid.sum(axis=1).replace(0, np.nan), axis=0)
    n = sgn.notna().sum(axis=1)
    w = (sgn * base).where(n >= MIN_MEMBERS, 0.0).fillna(0.0)
    return _rebalance(w, rebalance)


def xs_carry(ds: BasketDataset, top: float, mode: str, rebalance: int, smooth: int, **_):
    """Carry : long les membres au portage le plus élevé (différentiel de taux FX), short les plus bas."""
    if ds.carry is None:
        return pd.DataFrame(0.0, index=ds.closes.index, columns=ds.closes.columns)
    score = ds.carry.ffill().rolling(smooth, min_periods=1).mean().where(ds.closes.notna())
    return _rebalance(_select(score, top, mode), rebalance)


# ----------------------------------------------------------------- backtest
def backtest_weights(ds: BasketDataset, weights: pd.DataFrame, cost_for, short_cost_for,
                     execution_open: bool = True) -> BacktestResult:
    idx = ds.closes.index
    cols = list(ds.closes.columns)
    w = weights.reindex(index=idx, columns=cols).fillna(0.0).clip(-1.0, 1.0).to_numpy(float)
    pos = np.vstack([np.zeros((1, len(cols))), w[:-1]])             # détenu pendant la barre t
    prev_pos = np.vstack([np.zeros((1, len(cols))), pos[:-1]])
    c = ds.closes.ffill(limit=5).to_numpy(float)
    prev_c = np.vstack([np.full((1, len(cols)), np.nan), c[:-1]])
    okr = np.isfinite(c) & np.isfinite(prev_c) & (prev_c > 0) & np.isfinite(ds.closes.to_numpy(float))
    asset_ret = np.where(okr, c / np.where(okr, prev_c, 1.0) - 1.0, 0.0)
    if execution_open:
        o = ds.opens.to_numpy(float)
        ok = okr & np.isfinite(o) & (o > 0)
        gap = np.where(ok, o / np.where(ok, prev_c, 1.0) - 1.0, 0.0)
        intra = np.where(ok, c / np.where(ok, o, 1.0) - 1.0, asset_ret)
        contrib = (1.0 + prev_pos * gap) * (1.0 + pos * intra) - 1.0
    else:
        contrib = pos * asset_ret
    turn = np.abs(pos - prev_pos)
    costs = np.array([cost_for(ds.classes.get(k, "default")) for k in cols]) / 1e4
    shorts = np.array([short_cost_for(ds.classes.get(k, "default")) for k in cols]) / 1e4 / max(ds.ppy, 1.0)
    gross = np.nan_to_num(contrib, nan=0.0).sum(axis=1)
    net = gross - (turn * costs).sum(axis=1) - (np.maximum(-pos, 0.0) * shorts).sum(axis=1)
    if ds.carry is not None:
        carry = np.nan_to_num(ds.carry.reindex(index=idx, columns=cols).ffill().to_numpy(float), nan=0.0)
        net = net + (pos * carry).sum(axis=1) * calendar_days(idx) / 365.0
    net = np.nan_to_num(net, nan=0.0, posinf=0.0, neginf=0.0)
    to = turn.sum(axis=1)
    events = to > 1e-9

    def s(a):
        return pd.Series(a, index=idx)

    return BacktestResult(returns=s(net), gross=s(gross), positions=s(np.abs(pos).sum(axis=1)),
                          turnover=s(to), asset_returns=ds.df["ret"].reindex(idx).fillna(0.0),
                          events=s(events))


# ------------------------------------------- familles réservées à la piste pré-enregistrée
def xs_trend_blend(ds: BasketDataset, lookbacks, weighting: str, mode: str, rebalance: int, **_):
    """Trend multi-vitesses (Goulding, Harvey & Mazzoleni 2023) : moyenne des signes des
    rendements sur plusieurs horizons (ex. 1, 3 et 12 mois). Aux points de retournement, les
    horizons divergent et l'exposition baisse au lieu de rester pleine dans le mauvais sens."""
    c = _filled(ds)
    lbs = [int(x) for x in lookbacks]
    sgn = sum(np.sign(c / c.shift(lb) - 1.0) for lb in lbs) / len(lbs)
    ready = c.shift(max(lbs)).notna()  # tous les horizons disponibles (le plus long suffit)
    sgn = sgn.where(ds.closes.notna() & ready)
    if mode == "long_only":
        sgn = sgn.clip(lower=0.0)
    if weighting == "inv_vol":
        iv = 1.0 / _returns(ds).rolling(63, min_periods=63).std().replace(0, np.nan)
        iv = iv.where(sgn.notna())
        base = iv.div(iv.sum(axis=1), axis=0)
    else:
        valid = sgn.notna()
        base = valid.astype(float).div(valid.sum(axis=1).replace(0, np.nan), axis=0)
    n = sgn.notna().sum(axis=1)
    w = (sgn * base).where(n >= MIN_MEMBERS, 0.0).fillna(0.0)
    return _rebalance(w, rebalance)


def _xs_rank(score: pd.DataFrame) -> pd.DataFrame:
    """Rang centré dans [-0,5 ; 0,5] (NaN conservés) : comparable d'un score à l'autre."""
    n = score.notna().sum(axis=1)
    r = score.rank(axis=1, method="average")
    return r.sub(1).div((n - 1).replace(0, np.nan), axis=0) - 0.5


def xs_valmom(ds: BasketDataset, lookback: int, skip: int, value_lag: int, value_window: int, top: float,
              mode: str, rebalance: int, **_):
    """Value + momentum combinés, poids égaux FIXÉS d'avance (Asness, Moskowitz & Pedersen 2013 ;
    corrélation value / momentum ≈ -0,5 dans chaque classe). Momentum = rendement lookback-skip ;
    value = log(prix moyen entre value_lag - value_window/2 et value_lag + value_window/2 barres plus
    tôt / prix actuel) : la mesure de value d'AMP pour les matières premières (renversement 5 ans)."""
    c = _filled(ds)
    mom = c.shift(skip) / c.shift(lookback) - 1.0
    half = int(value_window) // 2
    past = c.shift(int(value_lag) - half).rolling(int(value_window), min_periods=int(value_window) // 2).mean()
    val = np.log(past / c)
    ok = ds.closes.notna() & mom.notna() & val.notna()
    score = (0.5 * _xs_rank(mom.where(ok)) + 0.5 * _xs_rank(val.where(ok))).where(ok)
    return _rebalance(_select(score, top, mode), rebalance)


def xs_funding_carry(ds: BasketDataset, top: float, mode: str, rebalance: int, smooth: int, **_):
    """Crypto : long les jetons au funding des perpétuels le plus FAIBLE, short les plus élevés
    (spot). Un funding élevé = demande de levier acheteuse ; la prime de « crypto carry »
    (Schmeling, Schrimpf & Todorov, BIS WP 1087) se paie par une sous-performance du spot.
    Exige la série auxiliaire `funding` du panier."""
    f = ds.aux.get("funding") if ds.aux else None
    if f is None or f.empty:
        return pd.DataFrame(0.0, index=ds.closes.index, columns=ds.closes.columns)
    f = f.reindex(index=ds.closes.index, columns=ds.closes.columns)
    score = -f.rolling(int(smooth), min_periods=1).mean().where(ds.closes.notna() & f.notna())
    return _rebalance(_select(score, top, mode), rebalance)
