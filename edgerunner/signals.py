"""Bibliothèque de familles de signaux.

Contrat (vérifié par les tests) :
- une fonction de signal reçoit un DataFrame OHLCV(+ret) et des paramètres ;
- elle retourne une Series de positions dans [-1, 1], même index, sans NaN ;
- la valeur à t n'utilise QUE l'information disponible à la clôture de t
  (le moteur de backtest décale ensuite d'une barre : on trade à t+1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

SignalFn = Callable[..., pd.Series]


@dataclass(frozen=True)
class Family:
    name: str
    fn: SignalFn
    grid: dict[str, list]
    description: str
    needs_leader: bool = False
    timeframes: tuple[str, ...] | None = None  # None = tous
    constraint: Callable[[dict], bool] | None = None
    asset_constraint: Callable[[dict, dict], bool] | None = None  # (params, asset_row) -> ok

    def valid(self, params: dict) -> bool:
        return self.constraint is None or self.constraint(params)

    def valid_for_asset(self, params: dict, asset: dict) -> bool:
        return self.asset_constraint is None or self.asset_constraint(params, asset)

    def sample_params(self, rng: np.random.Generator, max_tries: int = 50) -> dict | None:
        for _ in range(max_tries):
            p = {k: v[int(rng.integers(len(v)))] for k, v in self.grid.items()}
            p = {k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()}
            if self.valid(p):
                return p
        return None

    def grid_size(self) -> int:
        n = 1
        for v in self.grid.values():
            n *= len(v)
        return n

    def supports(self, timeframe: str) -> bool:
        return self.timeframes is None or timeframe in self.timeframes


# ----------------------------------------------------------------- helpers
def _out(values, index) -> pd.Series:
    s = pd.Series(np.asarray(values, dtype=float), index=index)
    return s.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 1.0)


def _apply_mode(s: pd.Series, mode: str) -> pd.Series:
    if mode == "long_only":
        return s.clip(lower=0)
    if mode == "short_only":
        return s.clip(upper=0)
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


MODES = ["long_short", "long_only"]

FAMILIES: dict[str, Family] = {
    f.name: f
    for f in [
        Family("tsmom", tsmom, {"lookback": [1, 3, 5, 10, 20, 40, 60, 120, 250], "mode": MODES},
               "Momentum série temporelle : signe du rendement sur N barres"),
        Family("sma_cross", sma_cross, {"fast": [5, 10, 20, 50], "slow": [30, 50, 100, 200], "mode": MODES},
               "Croisement de moyennes mobiles", constraint=lambda p: p["fast"] * 2 <= p["slow"]),
        Family("zscore_reversion", zscore_reversion,
               {"window": [5, 10, 20, 50], "entry": [1.0, 1.5, 2.0, 2.5], "mode": MODES},
               "Retour à la moyenne sur z-score (entrée ±k, sortie à 0)"),
        Family("donchian_breakout", donchian_breakout, {"window": [10, 20, 55, 100, 200], "mode": MODES},
               "Cassure de canal de Donchian (sortie sur demi-canal)"),
        Family("rsi_reversion", rsi_reversion, {"window": [2, 3, 5, 14], "low": [5, 10, 20, 30], "mode": MODES},
               "Retour à la moyenne RSI (sortie à 50)"),
        Family("short_term_reversal", short_term_reversal, {"lookback": [1, 2, 3, 5], "mode": MODES},
               "Retournement court terme"),
        Family("day_of_week", day_of_week, {"day": [0, 1, 2, 3, 4, 5, 6], "direction": [1, -1]},
               "Saisonnalité jour de la semaine", timeframes=("1d",),
               asset_constraint=lambda p, a: p["day"] <= 4 or a.get("asset_class") == "crypto"),
        Family("turn_of_month", turn_of_month, {"before": [1, 2, 3, 4], "after": [1, 2, 3, 4]},
               "Effet tournant du mois", timeframes=("1d",)),
        Family("vol_regime", vol_regime, {"window": [10, 20, 60], "regime": ["long_low_vol", "long_high_vol"]},
               "Exposition conditionnée au régime de volatilité"),
        Family("trend_low_vol", trend_low_vol, {"lookback": [10, 20, 60, 120], "window": [10, 20, 60]},
               "Momentum actif seulement en volatilité basse"),
        Family("lead_lag", lead_lag, {"lookback": [1, 2, 5, 20], "direction": [1, -1]},
               "Signal issu d'un autre actif (leader) décalé", needs_leader=True),
    ]
}


def generate_signal(family: str, df: pd.DataFrame, params: dict, leader: pd.DataFrame | None = None) -> pd.Series:
    fam = FAMILIES[family]
    if not fam.valid(params):
        raise ValueError(f"Paramètres invalides pour {family}: {params}")
    if fam.needs_leader:
        return fam.fn(df, leader=leader, **params)
    return fam.fn(df, **params)
