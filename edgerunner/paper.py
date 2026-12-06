"""Stage 6 — Paper trading des edges validés.

Le forward test de la revalidation recalcule tout le backtest à chaque passage : il
dépend des données telles qu'elles sont *aujourd'hui* (révisions, nettoyage, barre
partielle). Le paper trading, lui, enregistre les décisions au fil de l'eau :

- chaque edge vivant du registre reçoit un portefeuille fictif ouvert sur la dernière
  barre CLÔTURÉE au moment de son entrée (pas de rétro-remplissage) ;
- à chaque cycle, les nouvelles barres clôturées sont jouées une par une : P&L de la
  position détenue, puis nouvelle position = signal à la clôture (coûts sur le turnover) ;
- chaque barre jouée est écrite (journal `paper_marks`) et n'est jamais recalculée,
  même si la source révise ensuite ses prix ;
- un portefeuille est coupé si l'edge meurt au registre ou si son drawdown dépasse
  `paper.kill_drawdown`. Un edge ressuscité reçoit un nouveau portefeuille.

Le verdict paper (warming / passing / inconclusive / failing) est informatif : il ne
modifie pas le cycle de vie de l'edge au registre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from .config import PaperSettings

VERDICTS = ("warming", "passing", "inconclusive", "failing")


def closed_bars(df: pd.DataFrame, bar_delta: pd.Timedelta | None, now: float) -> pd.DataFrame:
    """Ne garde que les barres terminées : une barre horodatée t couvre [t, t + durée[."""
    if bar_delta is None or len(df) == 0:
        return df
    cutoff = pd.Timestamp(now, unit="s", tz="UTC") - bar_delta
    idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    return df[idx <= cutoff]


@dataclass
class BookState:
    last_bar: pd.Timestamp
    last_close: float
    position: float
    equity: float = 1.0
    peak: float = 1.0
    max_dd: float = 0.0
    n_bars: int = 0
    n_trades: int = 0
    sum_r: float = 0.0
    sum_r2: float = 0.0
    marks: list[dict] = field(default_factory=list)
    # position détenue avant la dernière décision (porte le gap de nuit en exécution next_open) ;
    # None = identique à `position` (livres ouverts avant l'exécution next_open)
    prev_position: float | None = None


def step_book(state: BookState, close: pd.Series, signal: pd.Series, cost_bps: float,
              kill_drawdown: float = 1.0, open_: pd.Series | None = None,
              short_cost_annual_bps: float = 0.0, ppy: float = 252.0,
              fx_carry: pd.Series | None = None) -> BookState:
    """Joue les barres de `close` postérieures à `state.last_bar`, dans l'ordre.

    Convention identique au backtest : la position décidée à la clôture de t est
    détenue pendant t+1 ; le coût du changement de position est imputé à la barre où
    la décision est prise. Avec `open_` (exécution next_open), le gap clôture -> ouverture
    reste porté par la position précédente. S'arrête net si le drawdown dépasse `kill_drawdown`.
    """
    new = close[close.index > state.last_bar]
    sig = signal.reindex(new.index).astype(float).fillna(0.0).clip(-1.0, 1.0)
    opens = open_.reindex(new.index).astype(float) if open_ is not None else None
    carry = short_cost_annual_bps / 1e4 / max(ppy, 1.0)
    fxc = fx_carry.reindex(new.index).ffill().fillna(0.0) if fx_carry is not None else None
    for ts, px in new.items():
        px = float(px)
        if not math.isfinite(px) or px <= 0:
            continue
        asset_ret = px / state.last_close - 1 if state.last_close > 0 else 0.0
        target = float(sig.loc[ts])
        turnover = abs(target - state.position)
        cost = turnover * cost_bps / 1e4
        prev = state.position if state.prev_position is None else state.prev_position
        o = float(opens.loc[ts]) if opens is not None else float("nan")
        if opens is not None and math.isfinite(o) and o > 0 and state.last_close > 0:
            gross = (1 + prev * (o / state.last_close - 1)) * (1 + state.position * (px / o - 1)) - 1
        else:
            gross = state.position * asset_ret
        r = gross - cost - max(-state.position, 0.0) * carry
        if fxc is not None:  # carry FX crédité au prorata des jours calendaires, comme le backtest
            days = min(max((ts - state.last_bar).total_seconds() / 86400.0, 0.0), 10.0)
            r += state.position * float(fxc.loc[ts]) * days / 365.0
        state.equity *= 1 + r
        state.peak = max(state.peak, state.equity)
        state.max_dd = max(state.max_dd, 1 - state.equity / state.peak if state.peak > 0 else 0.0)
        state.n_bars += 1
        # un trade = une entrée en position ou un retournement (pas un ajustement de taille)
        sg_new = 0 if abs(target) <= 1e-9 else (1 if target > 0 else -1)
        sg_old = 0 if abs(state.position) <= 1e-9 else (1 if state.position > 0 else -1)
        state.n_trades += int(sg_new != 0 and sg_new != sg_old)
        state.sum_r += r
        state.sum_r2 += r * r
        state.marks.append({"bar_ts": ts.isoformat(), "close": px, "position": state.position,
                            "new_position": target, "ret": r, "cost": cost, "equity": state.equity})
        state.prev_position = state.position
        state.last_bar, state.last_close, state.position = ts, px, target
        if state.max_dd >= kill_drawdown:
            break
    return state


def paper_sharpe(n: int, sum_r: float, sum_r2: float, ppy: float) -> float | None:
    if n < 6:
        return None
    mean = sum_r / n
    var = max(sum_r2 - n * mean * mean, 0.0) / (n - 1)
    if var < 1e-18:
        return 0.0
    return mean / math.sqrt(var) * math.sqrt(ppy)


def paper_verdict(n: int, sharpe: float | None, cfg: PaperSettings) -> str:
    if n < cfg.min_bars or sharpe is None:
        return "warming"
    if sharpe >= cfg.pass_sharpe:
        return "passing"
    if sharpe < cfg.fail_sharpe:
        return "failing"
    return "inconclusive"
