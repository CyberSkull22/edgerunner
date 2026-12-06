"""Stage 4 — Backtest engine (vectorisé, numpy).

Convention anti look-ahead : le signal calculé à la clôture de t détermine la
position détenue pendant la barre t+1.

Deux modes d'exécution :
- ``open_`` absent  : exécution au cours de clôture de t (celui qui a servi au calcul).
- ``open_`` fourni  : exécution à l'ouverture de t+1. Le gap clôture(t) -> ouverture(t+1)
  reste porté par l'ANCIENNE position ; seule la partie ouverture -> clôture de t+1
  profite de la nouvelle. C'est le mode réaliste pour un signal calculé sur la clôture.

Coûts : prélevés sur le turnover (|Δposition|) à la barre où la position change, plus un
coût de portage annuel sur l'exposition courte (emprunt de titres / funding). Le carry FX
(différentiel de taux, colonne `carry` annualisée) est crédité au prorata des jours calendaires.

Un « trade » est une ENTRÉE en position (passage à une exposition non nulle ou changement de
sens), pas un simple ajustement de taille : avec un dimensionnement à volatilité cible la
position bouge à chaque barre, ce qui gonflait le nombre de trades et faisait croire à une
détention d'une barre (donc trop peu de retards Newey-West et un t-stat d'alpha surestimé).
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
    events: pd.Series | None = None   # barres où un trade est ouvert (défaut : entrées en position)

    def trade_events(self) -> np.ndarray:
        if self.events is not None:
            return self.events.to_numpy(dtype=bool)
        return trade_events(self.positions.to_numpy())

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod()

    @property
    def n_trades(self) -> int:
        return int(self.trade_events().sum())

    @property
    def exposure(self) -> float:
        p = self.positions.to_numpy()
        return float((np.abs(p) > 1e-12).mean()) if len(p) else 0.0


def trade_events(pos: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Vrai à la barre où une position est ouverte ou retournée (pas aux ajustements de taille)."""
    p = np.asarray(pos, dtype=float)
    sgn = np.where(np.abs(p) > eps, np.sign(p), 0.0)
    prev = np.r_[0.0, sgn[:-1]]
    return (sgn != 0) & (sgn != prev)


def calendar_days(index) -> np.ndarray:
    """Jours calendaires écoulés depuis la barre précédente (portage)."""
    if len(index) == 0:
        return np.zeros(0)
    ix = pd.DatetimeIndex(index)
    d = np.r_[0.0, (ix[1:] - ix[:-1]).total_seconds().to_numpy() / 86400.0]  # asi8 n'est pas toujours en ns
    return np.clip(d, 0.0, 10.0)


def run_backtest(close: pd.Series, signal: pd.Series, cost_bps: float = 0.0, open_: pd.Series | None = None,
                 short_cost_annual_bps: float = 0.0, ppy: float = 252.0,
                 carry: pd.Series | None = None) -> BacktestResult:
    if len(close) == 0:
        raise ValueError("Série de prix vide")
    idx = close.index
    c = close.to_numpy(dtype=float)
    prev_c = np.r_[np.nan, c[:-1]]
    asset_ret = np.nan_to_num(c / prev_c - 1.0, nan=0.0, posinf=0.0, neginf=0.0)
    asset_ret[0] = 0.0

    sig = signal.reindex(idx).to_numpy(dtype=float)
    sig = np.clip(np.nan_to_num(sig, nan=0.0), -1.0, 1.0)
    pos = np.r_[0.0, sig[:-1]]                       # position détenue pendant la barre t
    turnover = np.abs(np.diff(pos, prepend=0.0))

    if open_ is None:
        gross = pos * asset_ret
    else:
        o = open_.reindex(idx).to_numpy(dtype=float)
        ok = np.isfinite(o) & (o > 0) & np.isfinite(prev_c) & (prev_c > 0)
        gap = np.where(ok, o / np.where(ok, prev_c, 1.0) - 1.0, 0.0)
        intra = np.where(ok, c / np.where(ok, o, 1.0) - 1.0, asset_ret)
        prev_pos = np.r_[0.0, pos[:-1]]              # position encore détenue pendant le gap
        gross = (1.0 + prev_pos * gap) * (1.0 + pos * intra) - 1.0

    net = gross - turnover * (cost_bps / 1e4)
    if short_cost_annual_bps:
        net = net - np.maximum(-pos, 0.0) * (short_cost_annual_bps / 1e4 / max(ppy, 1.0))
    if carry is not None:
        cy = np.nan_to_num(carry.reindex(idx).ffill().to_numpy(dtype=float), nan=0.0)
        net = net + pos * cy * calendar_days(idx) / 365.0
    net = np.nan_to_num(net, nan=0.0, posinf=0.0, neginf=0.0)

    def s(a):
        return pd.Series(a, index=idx)

    return BacktestResult(returns=s(net), gross=s(gross), positions=s(pos), turnover=s(turnover),
                          asset_returns=s(asset_ret))
