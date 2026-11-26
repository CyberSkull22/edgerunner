"""Stage 4 — Backtest engine (vectorisé).

Convention anti look-ahead : le signal calculé à la clôture de t détermine la
position détenue pendant la barre t+1. Les coûts sont prélevés sur le turnover
(|Δposition|) au moment du changement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series        # rendements nets de la stratégie par barre
    gross: pd.Series          # rendements bruts
    positions: pd.Series      # position effectivement détenue pendant la barre
    turnover: pd.Series
    asset_returns: pd.Series

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod()

    @property
    def n_trades(self) -> int:
        return int((self.turnover > 1e-12).sum())

    @property
    def exposure(self) -> float:
        return float((self.positions.abs() > 1e-12).mean()) if len(self.positions) else 0.0


def run_backtest(close: pd.Series, signal: pd.Series, cost_bps: float = 0.0) -> BacktestResult:
    if len(close) == 0:
        raise ValueError("Série de prix vide")
    asset_ret = close.pct_change().fillna(0.0)
    sig = signal.reindex(close.index).astype(float).fillna(0.0).clip(-1.0, 1.0)
    pos = sig.shift(1).fillna(0.0)
    turnover = pos.diff().abs()
    turnover.iloc[0] = abs(pos.iloc[0])
    gross = pos * asset_ret
    net = gross - turnover * (cost_bps / 1e4)
    net = net.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return BacktestResult(returns=net, gross=gross, positions=pos, turnover=turnover, asset_returns=asset_ret)
