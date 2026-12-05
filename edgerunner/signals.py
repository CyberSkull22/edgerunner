"""Bibliothèque de familles de signaux.

Contrat (vérifié par les tests) :
- une fonction de signal reçoit un DataFrame OHLCV(+ret) et des paramètres ;
- elle retourne une Series de positions dans [-1, 1], même index, sans NaN ;
- la valeur à t n'utilise QUE l'information disponible à la clôture de t
  (le moteur de backtest décale ensuite d'une barre : on trade à t+1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from . import xsection

SignalFn = Callable[..., pd.Series]


@dataclass(frozen=True)
class Family:
    name: str
    fn: SignalFn
    grid: dict[str, list]
    description: str
    needs_leader: bool = False
    # D'où vient le leader : "price" = n'importe quel actif à prix positifs (lead_lag) ;
    # "signal" = une série « signal seulement » autorisée pour la cible (features).
    leader_pool: str = "price"
    timeframes: tuple[str, ...] | None = None  # None = tous
    constraint: Callable[[dict], bool] | None = None
    asset_constraint: Callable[[dict, dict], bool] | None = None  # (params, asset_row) -> ok
    # Signal purement calendaire (aucune information de prix) : connu à l'avance, donc
    # exécutable au close de t (ordre MOC) même en mode d'exécution next_open.
    calendar: bool = False
    # Famille cross-section : s'applique à un PANIER (cf. xsection.py), renvoie des poids par membre.
    basket: bool = False
    overlays: bool = True             # filtres / dimensionnement (trend200, voltarget…) applicables
    requires: tuple[str, ...] = ()    # données requises de l'actif (ex. "carry")
    # Catégorie d'a priori économique (pondération du FDR global, cf. Settings.priors)
    prior: str = "medium"

    def applies_to(self, asset: dict) -> bool:
        """La famille peut-elle viser cet actif (panier ou non, timeframe, données requises) ?"""
        if self.basket != (asset.get("asset_class") == "basket"):
            return False
        if not self.supports(asset.get("timeframe") or "1d"):
            return False
        return all(asset.get(f"has_{r}") for r in self.requires)

    def valid(self, params: dict) -> bool:
        return self.constraint is None or self.constraint(params)

    def valid_for_asset(self, params: dict, asset: dict) -> bool:
        return self.asset_constraint is None or self.asset_constraint(params, asset)

    def sample_params(self, rng: np.random.Generator, max_tries: int = 50) -> dict | None:
        for _ in range(max_tries):
            p = {k: v[int(rng.integers(len(v)))] for k, v in self.grid.items()}
            p = {k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()}
            if self.valid(p) and not self.overlays:
                return p
            if self.valid(p):
                # overlays : clé omise quand None -> les hypothèses « nues » gardent leur ID historique
                for k, choices in OVERLAYS.items():
                    o = choices[int(rng.integers(len(choices)))]
                    if o is not None:
                        p[k] = o
                return p
        return None

    def base_grid_size(self) -> int:
        n = 1
        for v in self.grid.values():
            n *= len(v)
        return n

    def grid_size(self) -> int:
        """Taille de l'espace de paramètres, overlays compris (borne supérieure : les
        contraintes de validité ne sont pas décomptées)."""
        return self.base_grid_size() * (overlay_count() if self.overlays else 1)

    def supports(self, timeframe: str) -> bool:
        return self.timeframes is None or timeframe in self.timeframes


# ----------------------------------------------------------------- helpers
def _out(values, index) -> pd.Series:
    # en numpy : Series.clip / replace / fillna coûtent ~1 ms chacun, et _out est appelé à chaque
    # signal (des milliers de fois par cycle avec la mesure du N effectif d'essais)
    v = np.array(values, dtype=float)
    v[~np.isfinite(v)] = 0.0
    return pd.Series(np.clip(v, -1.0, 1.0), index=index)


def _apply_mode(s: pd.Series, mode: str) -> pd.Series:
    if mode == "long_only":
        return pd.Series(np.clip(s.to_numpy(dtype=float), 0.0, None), index=s.index)
    if mode == "short_only":
        return pd.Series(np.clip(s.to_numpy(dtype=float), None, 0.0), index=s.index)
    return s


def _hysteresis(enter_long, exit_long, enter_short, exit_short) -> np.ndarray:
    el, xl = np.asarray(enter_long, bool), np.asarray(exit_long, bool)
    es, xs = np.asarray(enter_short, bool), np.asarray(exit_short, bool)
    pos = np.zeros(len(el))
    cur = 0.0
    for i in range(len(el)):
        if cur == 0:
            if el[i]:
                cur = 1.0
            elif es[i]:
                cur = -1.0
        elif cur > 0:
            if es[i]:
                cur = -1.0
            elif xl[i]:
                cur = 0.0
        else:
            if el[i]:
                cur = 1.0
            elif xs[i]:
                cur = 0.0
        pos[i] = cur
    return pos


def _is_247(index: pd.DatetimeIndex) -> bool:
    return len(index) > 0 and float(np.mean(index.weekday >= 5)) > 0.05


def _next_bar_ts(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Timestamp calendaire de la barre suivante (connu à l'avance, pas de look-ahead prix)."""
    if len(index) < 2:
        return index
    delta = pd.Series(index).diff().median()
    if delta >= pd.Timedelta(hours=23) and not _is_247(index):
        return index + BDay(1)
    return index + delta


def _rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


# ----------------------------------------------------------------- familles
def tsmom(df: pd.DataFrame, lookback: int, mode: str = "long_short", **_) -> pd.Series:
    r = df["close"].pct_change(lookback, fill_method=None)
    return _apply_mode(_out(np.sign(r), df.index), mode)


def sma_cross(df: pd.DataFrame, fast: int, slow: int, mode: str = "long_short", **_) -> pd.Series:
    c = df["close"]
    f = c.rolling(fast, min_periods=fast).mean()
    s = c.rolling(slow, min_periods=slow).mean()
    return _apply_mode(_out(np.sign(f - s), df.index), mode)


def zscore_reversion(df: pd.DataFrame, window: int, entry: float, mode: str = "long_short", **_) -> pd.Series:
    c = df["close"]
    z = (c - c.rolling(window).mean()) / c.rolling(window).std()
    z = z.to_numpy()
    pos = _hysteresis(z < -entry, z >= 0, z > entry, z <= 0)
    return _apply_mode(_out(pos, df.index), mode)


def donchian_breakout(df: pd.DataFrame, window: int, mode: str = "long_short", **_) -> pd.Series:
    c = df["close"]
    upper = df["high"].rolling(window).max().shift(1)
    lower = df["low"].rolling(window).min().shift(1)
    exit_w = max(2, window // 2)
    exit_low = df["low"].rolling(exit_w).min().shift(1)
    exit_high = df["high"].rolling(exit_w).max().shift(1)
    pos = _hysteresis(c > upper, c < exit_low, c < lower, c > exit_high)
    return _apply_mode(_out(pos, df.index), mode)


def rsi_reversion(df: pd.DataFrame, window: int, low: float, mode: str = "long_short", **_) -> pd.Series:
    rsi = _rsi(df["close"], window).to_numpy()
    high = 100 - low
    pos = _hysteresis(rsi < low, rsi > 50, rsi > high, rsi < 50)
    return _apply_mode(_out(pos, df.index), mode)


def short_term_reversal(df: pd.DataFrame, lookback: int, mode: str = "long_short", **_) -> pd.Series:
    r = df["close"].pct_change(lookback, fill_method=None)
    return _apply_mode(_out(-np.sign(r), df.index), mode)


def day_of_week(df: pd.DataFrame, day: int, direction: int = 1, **_) -> pd.Series:
    nxt = _next_bar_ts(df.index)
    return _out(np.where(nxt.weekday == day, float(direction), 0.0), df.index)


def turn_of_month(df: pd.DataFrame, before: int, after: int, **_) -> pd.Series:
    """Long des `before` derniers jours ouvrés du mois aux `after` premiers jours du mois suivant."""
    nxt = _next_bar_ts(df.index).tz_localize(None).normalize()
    d = nxt.values.astype("datetime64[D]")
    month_start = nxt.to_period("M").to_timestamp().values.astype("datetime64[D]")
    month_end = (nxt.to_period("M").to_timestamp(how="end")).normalize().values.astype("datetime64[D]")
    dom = np.busday_count(month_start, d) + 1            # rang ouvré dans le mois (1 = premier)
    to_end = np.busday_count(d, month_end + 1)           # jours ouvrés restants (1 = dernier)
    return _out(np.where((dom <= after) | (to_end <= before), 1.0, 0.0), df.index)


def vol_regime(df: pd.DataFrame, window: int, regime: str, lookback: int = 250, **_) -> pd.Series:
    rv = df["ret"].rolling(window).std() if "ret" in df else df["close"].pct_change().rolling(window).std()
    med = rv.rolling(lookback, min_periods=lookback // 2).median()
    low_vol = (rv < med).to_numpy()
    valid = med.notna().to_numpy()
    on = low_vol if regime == "long_low_vol" else ~low_vol
    return _out(np.where(valid & on, 1.0, 0.0), df.index)


def trend_low_vol(df: pd.DataFrame, lookback: int, window: int, **_) -> pd.Series:
    """Momentum filtré : suit la tendance uniquement en régime de volatilité basse."""
    trend = np.sign(df["close"].pct_change(lookback, fill_method=None))
    rv = df["close"].pct_change().rolling(window).std()
    med = rv.rolling(250, min_periods=125).median()
    return _out(np.where(rv < med, trend, 0.0), df.index)


def gap_reversion(df: pd.DataFrame, k: float, hold: int, mode: str = "long_short", **_) -> pd.Series:
    """Fade des gaps de nuit : si l'ouverture de t s'écarte de la clôture de t-1 de plus de
    k écarts-types (vol des rendements 20 barres, connue à t-1), on prend la position
    inverse du gap à la clôture de t, tenue `hold` barres."""
    prev = df["close"].shift(1)
    gap = df["open"] / prev - 1.0
    vol = df["close"].pct_change(fill_method=None).rolling(20, min_periods=20).std().shift(1)
    trig = np.where(gap.abs() > k * vol, -np.sign(gap), np.nan)
    pos = pd.Series(trig, index=df.index).ffill(limit=max(hold - 1, 0)) if hold > 1 else pd.Series(trig, index=df.index)
    return _apply_mode(_out(pos.fillna(0.0), df.index), mode)


def high_proximity(df: pd.DataFrame, window: int, threshold: float, mode: str = "long_short", **_) -> pd.Series:
    """Proximité du plus haut (George & Hwang) : long quand la clôture est à moins de
    (1 - threshold) du plus haut des `window` barres, short quand elle est aussi près du plus bas."""
    c = df["close"]
    hi = df["high"].rolling(window, min_periods=window).max()
    lo = df["low"].rolling(window, min_periods=window).min()
    near_hi = (c >= threshold * hi).to_numpy()
    near_lo = (c * threshold <= lo).to_numpy()
    return _apply_mode(_out(np.where(near_hi, 1.0, np.where(near_lo, -1.0, 0.0)), df.index), mode)


def atr_breakout(df: pd.DataFrame, window: int, k: float, mode: str = "long_short", **_) -> pd.Series:
    """Canal de Keltner : entrée quand la clôture sort de EMA ± k·ATR (de la barre précédente),
    sortie au retour sur l'EMA."""
    c = df["close"]
    prev = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(span=window, adjust=False, min_periods=window).mean().shift(1)
    mid = c.ewm(span=window, adjust=False, min_periods=window).mean().shift(1)
    up, dn = mid + k * atr, mid - k * atr
    pos = _hysteresis(c > up, c < mid, c < dn, c > mid)
    return _apply_mode(_out(pos, df.index), mode)


def month_of_year(df: pd.DataFrame, month: int, direction: int = 1, **_) -> pd.Series:
    """Saisonnalité mensuelle : exposé (direction) pendant le mois `month` de la barre suivante."""
    nxt = _next_bar_ts(df.index)
    return _out(np.where(nxt.month == month, float(direction), 0.0), df.index)


def align_leader(target_index: pd.DatetimeIndex, leader_close: pd.Series) -> pd.Series:
    """Aligne la série du leader sur l'index cible en n'utilisant que des barres
    STRICTEMENT antérieures (évite le look-ahead entre fuseaux / heures de clôture)."""
    left = pd.DataFrame({"ts": target_index})
    right = pd.DataFrame({"ts": leader_close.index, "v": leader_close.to_numpy()})
    left["ts"] = left["ts"].astype("datetime64[ns, UTC]")
    right["ts"] = right["ts"].astype("datetime64[ns, UTC]")
    m = pd.merge_asof(left, right, on="ts", direction="backward", allow_exact_matches=False)
    return pd.Series(m["v"].to_numpy(), index=target_index)


def lead_lag(df: pd.DataFrame, lookback: int, direction: int = 1, leader: pd.DataFrame | None = None, **_) -> pd.Series:
    if leader is None or len(leader) == 0:
        return _out(np.zeros(len(df)), df.index)
    lc = align_leader(df.index, leader["close"])
    r = lc.pct_change(lookback, fill_method=None)
    return _out(np.sign(r) * direction, df.index)


def _feature(df: pd.DataFrame, leader: pd.DataFrame | None) -> pd.Series | None:
    """Valeur de la feature alignée sur la cible (strictement antérieure), ou None."""
    if leader is None or len(leader) == 0:
        return None
    return align_leader(df.index, leader["close"])


def feature_regime(df: pd.DataFrame, window: int, when: str, action: int,
                   leader: pd.DataFrame | None = None, **_) -> pd.Series:
    """Exposition conditionnée au régime d'une série externe : position `action` quand la
    feature est au-dessus (ou en dessous) de sa médiane glissante, à plat sinon.
    Ex. long SPY quand le spread de crédit est sous sa médiane 1 an."""
    lv = _feature(df, leader)
    if lv is None:
        return _out(np.zeros(len(df)), df.index)
    med = lv.rolling(window, min_periods=max(2, window // 2)).median()
    cond = (lv > med) if when == "above" else (lv < med)
    ok = (cond & med.notna() & lv.notna()).to_numpy()
    return _out(np.where(ok, float(action), 0.0), df.index)


def feature_zscore(df: pd.DataFrame, window: int, entry: float, direction: int,
                   leader: pd.DataFrame | None = None, **_) -> pd.Series:
    """Extrêmes d'une série externe : z-score de son niveau ; position direction·signe(z)
    quand |z| > entry, conservée jusqu'au retour de z à 0 (hystérésis).
    Ex. positionnement COT extrême, funding extrême, courbe très inversée."""
    lv = _feature(df, leader)
    if lv is None:
        return _out(np.zeros(len(df)), df.index)
    mean = lv.rolling(window, min_periods=max(2, window // 2)).mean()
    std = lv.rolling(window, min_periods=max(2, window // 2)).std()
    z = ((lv - mean) / std.replace(0, np.nan)).to_numpy()
    pos = _hysteresis(z > entry, z <= 0, z < -entry, z >= 0)
    return _out(pos * float(direction), df.index)


def feature_trend(df: pd.DataFrame, lookback: int, direction: int,
                  leader: pd.DataFrame | None = None, **_) -> pd.Series:
    """Variation absolue d'une série externe sur N barres (valable pour des séries
    négatives, contrairement à lead_lag qui utilise des rendements)."""
    lv = _feature(df, leader)
    if lv is None:
        return _out(np.zeros(len(df)), df.index)
    return _out(np.sign(lv.diff(lookback)) * float(direction), df.index)


# ----------------------------------------------------------------- overlays
# Transformations génériques appliquées APRÈS n'importe quelle famille. Elles multiplient
# l'espace de recherche par des combinaisons « signal × filtre × dimensionnement ».
OVERLAYS: dict[str, list] = {
    "filter": [None, "trend200", "low_vol", "high_vol"],
    "sizing": [None, "voltarget"],
}


def overlay_count() -> int:
    n = 1
    for v in OVERLAYS.values():
        n *= len(v)
    return n


def _realized_vol(df: pd.DataFrame, window: int = 20) -> pd.Series:
    r = df["ret"] if "ret" in df else df["close"].pct_change(fill_method=None)
    return r.rolling(window, min_periods=window).std()


_VOL_CACHE: dict[int, tuple[pd.DataFrame, pd.Series, pd.Series]] = {}


def _vol_and_median(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Vol réalisée 20 barres et sa médiane glissante 1 an, mémorisées par DataFrame : les
    overlays les redemandent pour chaque variante d'une même série (la médiane glissante est
    l'opération la plus chère). Le cache garde une référence au DataFrame, donc son id ne
    peut pas être réutilisé par un autre objet tant que l'entrée existe."""
    hit = _VOL_CACHE.get(id(df))
    if hit is not None and hit[0] is df:
        return hit[1], hit[2]
    rv = _realized_vol(df)
    med = rv.rolling(250, min_periods=125).median()
    if len(_VOL_CACHE) >= 16:
        _VOL_CACHE.pop(next(iter(_VOL_CACHE)))
    _VOL_CACHE[id(df)] = (df, rv, med)
    return rv, med


def apply_overlays(df: pd.DataFrame, pos: pd.Series, params: dict) -> pd.Series:
    """Applique filtre et dimensionnement (causaux : n'utilisent que l'info jusqu'à t)."""
    flt, sizing = params.get("filter"), params.get("sizing")
    if flt is None and sizing is None:
        return pos
    v = pos.to_numpy(dtype=float).copy()
    if flt == "trend200":
        # dans le sens de la tendance longue seulement : longs au-dessus de la SMA200, shorts en dessous
        c = df["close"]
        sma = c.rolling(200, min_periods=200).mean()
        up = (c > sma).to_numpy()
        dn = (c < sma).to_numpy()
        v = np.where(v > 0, np.where(up, v, 0.0), np.where(v < 0, np.where(dn, v, 0.0), 0.0))
    elif flt in ("low_vol", "high_vol"):
        rv, med = _vol_and_median(df)
        low = (rv < med).to_numpy()
        ok = med.notna().to_numpy() & (low if flt == "low_vol" else ~low)
        v = np.where(ok, v, 0.0)
    elif flt is not None:
        raise ValueError(f"filtre inconnu: {flt}")
    if sizing == "voltarget":
        # exposition inversement proportionnelle à la vol réalisée, cible = sa médiane 1 an, plafond 1
        rv, med = _vol_and_median(df)
        scale = (med / rv.replace(0, np.nan)).clip(upper=1.0).to_numpy()
        v = v * np.nan_to_num(scale, nan=0.0)
    elif sizing is not None:
        raise ValueError(f"dimensionnement inconnu: {sizing}")
    return _out(v, df.index)


MODES = ["long_short", "long_only"]

FAMILIES: dict[str, Family] = {
    f.name: f
    for f in [
        Family("tsmom", tsmom, {"lookback": [1, 3, 5, 10, 20, 40, 60, 120, 250], "mode": MODES},
               "Momentum série temporelle : signe du rendement sur N barres", prior="strong"),
        Family("sma_cross", sma_cross, {"fast": [5, 10, 20, 50], "slow": [30, 50, 100, 200], "mode": MODES},
               "Croisement de moyennes mobiles", constraint=lambda p: p["fast"] * 2 <= p["slow"]),
        Family("zscore_reversion", zscore_reversion,
               {"window": [5, 10, 20, 50], "entry": [1.0, 1.5, 2.0, 2.5], "mode": MODES},
               "Retour à la moyenne sur z-score (entrée ±k, sortie à 0)", prior="weak"),
        Family("donchian_breakout", donchian_breakout, {"window": [10, 20, 55, 100, 200], "mode": MODES},
               "Cassure de canal de Donchian (sortie sur demi-canal)"),
        Family("rsi_reversion", rsi_reversion, {"window": [2, 3, 5, 14], "low": [5, 10, 20, 30], "mode": MODES},
               "Retour à la moyenne RSI (sortie à 50)", prior="weak"),
        Family("short_term_reversal", short_term_reversal, {"lookback": [1, 2, 3, 5], "mode": MODES},
               "Retournement court terme"),
        Family("day_of_week", day_of_week, {"day": [0, 1, 2, 3, 4, 5, 6], "direction": [1, -1]},
               "Saisonnalité jour de la semaine", timeframes=("1d",),
               asset_constraint=lambda p, a: p["day"] <= 4 or a.get("asset_class") == "crypto",
               calendar=True, prior="weak"),
        Family("turn_of_month", turn_of_month, {"before": [1, 2, 3, 4], "after": [1, 2, 3, 4]},
               "Effet tournant du mois", timeframes=("1d",), calendar=True),
        Family("vol_regime", vol_regime, {"window": [10, 20, 60], "regime": ["long_low_vol", "long_high_vol"]},
               "Exposition conditionnée au régime de volatilité", prior="weak"),
        Family("trend_low_vol", trend_low_vol, {"lookback": [10, 20, 60, 120], "window": [10, 20, 60]},
               "Momentum actif seulement en volatilité basse", prior="strong"),
        Family("gap_reversion", gap_reversion,
               {"k": [0.5, 1.0, 1.5, 2.0], "hold": [1, 3, 5], "mode": MODES},
               "Fade des gaps de nuit (ouverture vs clôture précédente, en écarts-types)",
               timeframes=("1d",), asset_constraint=lambda p, a: a.get("asset_class") != "crypto", prior="weak"),
        Family("high_proximity", high_proximity,
               {"window": [60, 120, 250], "threshold": [0.9, 0.95, 0.98], "mode": MODES},
               "Proximité du plus haut / plus bas sur N barres (ancrage, George & Hwang)"),
        Family("atr_breakout", atr_breakout,
               {"window": [10, 20, 50], "k": [1.0, 1.5, 2.0, 3.0], "mode": MODES},
               "Cassure de canal de Keltner (EMA ± k·ATR), sortie sur l'EMA"),
        Family("month_of_year", month_of_year, {"month": list(range(1, 13)), "direction": [1, -1]},
               "Saisonnalité mois de l'année", timeframes=("1d",), calendar=True, prior="weak"),
        Family("lead_lag", lead_lag, {"lookback": [1, 2, 5, 20], "direction": [1, -1]},
               "Signal issu d'un autre actif (leader) décalé", needs_leader=True),
        Family("feature_regime", feature_regime,
               {"window": [20, 60, 120, 250], "when": ["above", "below"], "action": [1, -1]},
               "Régime d'une série externe (macro, vol, funding, COT) vs sa médiane",
               needs_leader=True, leader_pool="signal"),
        Family("feature_zscore", feature_zscore,
               {"window": [20, 60, 250], "entry": [1.0, 1.5, 2.0], "direction": [1, -1]},
               "Extrême (z-score) d'une série externe, sortie au retour à la moyenne",
               needs_leader=True, leader_pool="signal"),
        Family("feature_trend", feature_trend, {"lookback": [1, 5, 20, 60], "direction": [1, -1]},
               "Variation d'une série externe sur N barres",
               needs_leader=True, leader_pool="signal"),
        # ---- cross-section : un panier d'actifs, poids par membre (cf. xsection.py)
        Family("xs_momentum", xsection.xs_momentum,
               {"lookback": [21, 63, 126, 252], "skip": [0, 21], "top": [0.2, 0.34, 0.5], "mode": MODES,
                "rebalance": [5, 21]},
               "Momentum relatif : long les gagnants du panier (short les perdants)", timeframes=("1d",),
               constraint=lambda p: p["skip"] < p["lookback"], basket=True, overlays=False, prior="strong"),
        Family("xs_trend", xsection.xs_trend,
               {"lookback": [21, 63, 126, 252], "mode": MODES, "weighting": ["equal", "inv_vol"],
                "rebalance": [5, 21]},
               "Trend diversifié : chaque membre selon le signe de son rendement, poids égaux ou 1/vol",
               timeframes=("1d",), basket=True, overlays=False, prior="strong"),
        Family("xs_lowvol", xsection.xs_lowvol,
               {"window": [21, 63, 126, 252], "top": [0.2, 0.34, 0.5], "mode": MODES, "rebalance": [5, 21]},
               "Anomalie low-vol : long les membres les moins volatils", timeframes=("1d",),
               basket=True, overlays=False, prior="strong"),
        Family("xs_carry", xsection.xs_carry,
               {"top": [0.2, 0.34, 0.5], "mode": MODES, "rebalance": [5, 21], "smooth": [1, 21]},
               "Carry : long les portages élevés (différentiel de taux), short les faibles",
               timeframes=("1d",), basket=True, overlays=False, requires=("carry",), prior="strong"),
        Family("xs_reversal", xsection.xs_reversal,
               {"lookback": [1, 5, 10, 21], "top": [0.2, 0.34, 0.5], "mode": MODES, "rebalance": [1, 5]},
               "Retournement relatif court terme : long les perdants récents du panier",
               timeframes=("1d",), basket=True, overlays=False),
    ]
}


# Familles de panier RÉSERVÉES à la piste pré-enregistrée : hors de FAMILIES, donc invisibles de la
# recherche exploratoire, du FDR global (m des cellules inchangé) et du golden master.
PREREG_FAMILIES: dict[str, Family] = {
    f.name: f
    for f in [
        Family("xs_trend_blend", xsection.xs_trend_blend,
               {"lookbacks": [[21, 63, 252]], "weighting": ["inv_vol"], "mode": MODES, "rebalance": [5]},
               "Trend multi-vitesses : moyenne des signes sur plusieurs horizons", timeframes=("1d",),
               constraint=lambda p: isinstance(p.get("lookbacks"), (list, tuple)) and len(p["lookbacks"]) >= 1
               and all(int(x) > 0 for x in p["lookbacks"]),
               basket=True, overlays=False, prior="strong"),
        Family("xs_valmom", xsection.xs_valmom,
               {"lookback": [252], "skip": [21], "value_lag": [1260], "value_window": [252], "top": [0.34],
                "mode": MODES, "rebalance": [21]},
               "Value (renversement 5 ans) + momentum 12-1, poids égaux", timeframes=("1d",),
               constraint=lambda p: p["skip"] < p["lookback"] and p["value_window"] < p["value_lag"],
               basket=True, overlays=False, prior="strong"),
        Family("xs_funding_carry", xsection.xs_funding_carry,
               {"top": [0.34], "mode": MODES, "rebalance": [7], "smooth": [7]},
               "Crypto carry : long funding faible, short funding élevé", timeframes=("1d",),
               basket=True, overlays=False, prior="medium"),
    ]
}


def is_basket_family(family: str) -> bool:
    return family == POOLED or family in PREREG_FAMILIES or (family in FAMILIES and FAMILIES[family].basket)


def weights_for(family: str, ds, params: dict) -> pd.DataFrame:
    """Poids par membre de n'importe quelle famille de panier (exploratoire, groupée ou réservée)."""
    if family == POOLED:
        return pooled_weights(ds, params)
    if family in PREREG_FAMILIES:
        fam = PREREG_FAMILIES[family]
        if not fam.valid(params):
            raise ValueError(f"Paramètres invalides pour {family}: {params}")
        return fam.fn(ds, **params)
    return basket_weights(family, ds, params)


def basket_weights(family: str, ds, params: dict) -> pd.DataFrame:
    """Poids par membre d'une famille cross-section (à la clôture de t, détenus en t+1)."""
    fam = FAMILIES[family]
    if not fam.basket:
        raise ValueError(f"{family} n'est pas une famille de panier")
    if not fam.valid(params):
        raise ValueError(f"Paramètres invalides pour {family}: {params}")
    return fam.fn(ds, **params)


def generate_signal(family: str, df: pd.DataFrame, params: dict, leader: pd.DataFrame | None = None) -> pd.Series:
    fam = FAMILIES[family]
    if fam.basket:
        raise ValueError(f"{family} est une famille de panier : utiliser basket_weights")
    if not fam.valid(params):
        raise ValueError(f"Paramètres invalides pour {family}: {params}")
    base = {k: v for k, v in params.items() if k not in OVERLAYS}
    sig = fam.fn(df, leader=leader, **base) if fam.needs_leader else fam.fn(df, **base)
    return apply_overlays(df, sig, params)


def uses_close_execution(family: str, params: dict) -> bool:
    """Vrai si le signal peut être exécuté au close de t même en mode next_open : signal
    calendaire SANS overlay dépendant des prix."""
    fam = FAMILIES[family]
    return fam.calendar and params.get("filter") is None and params.get("sizing") is None


# ------------------------------------------------------------ familles groupées (pooling)
# Une famille MONO-ACTIF appliquée à tous les membres d'un panier, à poids égaux : on teste
# « la famille marche-t-elle en moyenne sur ces actifs ? » en UN seul test, au lieu d'un test par
# cellule (actif × famille). Réservée à la piste pré-enregistrée : elle n'est pas dans FAMILIES,
# donc ni la recherche exploratoire, ni le FDR global, ni le golden master ne la voient.
POOLED = "xs_pooled"
# familles qui n'utilisent que close / open (le panier ne garde pas les plus hauts / plus bas)
POOLABLE = ("tsmom", "sma_cross", "zscore_reversion", "rsi_reversion", "short_term_reversal",
            "day_of_week", "turn_of_month", "month_of_year", "vol_regime", "trend_low_vol")


def pooled_spec_error(params: dict) -> str | None:
    """None si `params` = {"base": famille, **paramètres de la famille} est valide."""
    base = params.get("base")
    if base not in POOLABLE:
        return f"base doit être l'une de {POOLABLE}"
    fam = FAMILIES[base]
    sub = {k: v for k, v in params.items() if k != "base"}
    missing = set(fam.grid) - set(sub)
    if missing:
        return f"paramètres manquants pour {base}: {sorted(missing)}"
    if not fam.valid(sub):
        return f"paramètres invalides pour {base}"
    return None


def _member_frame(ds, key: str) -> pd.DataFrame:
    c = ds.closes[key].dropna()
    o = ds.opens[key].reindex(c.index).fillna(c)
    return pd.DataFrame({"open": o, "close": c, "high": np.maximum(o, c), "low": np.minimum(o, c),
                         "ret": c.pct_change(fill_method=None).fillna(0.0)})


def pooled_weights(ds, params: dict) -> pd.DataFrame:
    """Poids d'une famille groupée : signal de la famille de base sur chaque membre (sur ses
    seules dates de cotation), divisé par le nombre de membres cotés ce jour-là."""
    err = pooled_spec_error(params)
    if err:
        raise ValueError(f"{POOLED}: {err}")
    sub = {k: v for k, v in params.items() if k != "base"}
    sigs = {}
    for k in ds.closes.columns:
        m = _member_frame(ds, k)
        if len(m) > 1:
            sigs[k] = generate_signal(params["base"], m, sub).reindex(ds.closes.index)
    sig = pd.DataFrame(sigs, index=ds.closes.index).reindex(columns=ds.closes.columns)
    n = ds.closes.notna().sum(axis=1).replace(0, np.nan)
    return sig.div(n, axis=0).where(ds.closes.notna()).fillna(0.0).clip(-1.0, 1.0)
