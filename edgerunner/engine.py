"""Cœur de calcul d'une hypothèse, sans état ni base de données.

Partagé par le pipeline (évaluation séquentielle et revalidation), les process
d'évaluation parallèle (`worker.py`) et le dashboard : un même edge est donc toujours
backtesté avec exactement les mêmes conventions (exécution, coûts, portage des shorts).
"""

from __future__ import annotations

import numpy as np

from .backtest import BacktestResult, run_backtest
from .config import Settings
from .evaluation import effective_trials, evaluate
from .processing import Dataset
from .signals import FAMILIES, POOLED, basket_weights, generate_signal, pooled_weights, uses_close_execution
from .xsection import backtest_weights

# Champs de `metrics` conservés pour un résultat non retenu : seulement ce que relisent la
# re-notation (psr, var_trials, checks), la watchlist (checks) et le dashboard (alpha_t,
# consistency). Le reste est recalculable ; Sharpe IS/OOS, DSR, trades, drawdown ont leur colonne.
_COMPACT_KEYS = ("checks", "psr", "alpha_t", "consistency", "n_trials", "var_trials", "reason", "split_ts")
_KEEP_FULL = {"validated", "probation", "rejected_oos", "decayed"}


def backtest_hypothesis(hyp: dict, ds: Dataset, leader_df, s: Settings, asset_class: str) -> BacktestResult:
    if hyp["family"] == POOLED or FAMILIES[hyp["family"]].basket:  # panier : coûts et carry par membre
        w = (pooled_weights(ds, hyp["params"]) if hyp["family"] == POOLED
             else basket_weights(hyp["family"], ds, hyp["params"]))
        return backtest_weights(ds, w, s.cost_for, s.short_cost_for, execution_open=s.execution == "next_open")
    sig = generate_signal(hyp["family"], ds.df, hyp["params"], leader=leader_df)
    open_ = None
    if s.execution == "next_open" and not uses_close_execution(hyp["family"], hyp["params"]):
        open_ = ds.df["open"]
    carry = ds.df["carry"] if "carry" in ds.df.columns else None
    return run_backtest(ds.close, sig, s.cost_for(asset_class), open_=open_,
                        short_cost_annual_bps=s.short_cost_for(asset_class), ppy=ds.ppy, carry=carry)


def insufficient_result(hyp: dict, ds: Dataset | None, s: Settings, now: float) -> dict:
    n = 0 if ds is None else len(ds)
    return {"asset_key": hyp["asset_key"], "family": hyp["family"], "evaluated_at": now,
            "verdict": "insufficient", "score": 0.0, "metrics": {"reason": f"{n} barres < {s.min_bars}"},
            "data_end": None if ds is None or n == 0 else ds.df.index[-1].isoformat()}


def score_backtest(hyp: dict, ds: Dataset, bt: BacktestResult, s: Settings, n_trials: int, var: float,
                   now: float) -> dict:
    """Évaluation statistique (IS/OOS, DSR, alpha…) hors contrôle FDR global."""
    ev = evaluate(bt, ds.ppy, n_trials, var, s.thresholds, s.oos_fraction, s.min_bars)
    m = ev.metrics
    data_end = ds.df.index[-1].isoformat()
    return {
        "asset_key": hyp["asset_key"], "family": hyp["family"], "evaluated_at": now,
        "verdict": ev.verdict,
        "score": ev.score,
        "is_sharpe": m.get("is", {}).get("sharpe"),
        "is_sr_pp": m.get("is", {}).get("sr_pp"),
        "oos_sharpe": m.get("oos", {}).get("sharpe"),
        "dsr": m.get("dsr"),
        "n_trades": m.get("is", {}).get("n_trades"),
        "max_dd": m.get("is", {}).get("max_dd"),
        "metrics": m,
        "data_end": data_end,
    }


def evaluate_hypothesis(hyp: dict, ds: Dataset | None, leader_df, s: Settings, asset_class: str,
                        n_trials: int, var: float, now: float) -> tuple[dict, BacktestResult | None]:
    if ds is None or len(ds) < s.min_bars:
        return insufficient_result(hyp, ds, s, now), None
    bt = backtest_hypothesis(hyp, ds, leader_df, s, asset_class)
    return score_backtest(hyp, ds, bt, s, n_trials, var, now), bt


def compact_metrics(res: dict) -> dict:
    """Allège `metrics` pour les verdicts sans intérêt de suivi (rejected / insufficient)."""
    m = res.get("metrics")
    if res.get("verdict") in _KEEP_FULL or not isinstance(m, dict):
        return res
    small = {k: (round(m[k], 6) if isinstance(m[k], float) else m[k]) for k in _COMPACT_KEYS if k in m}
    return {**res, "metrics": small}


def cell_effective_trials(asset_key: str, family: str, samples: list[dict], get_ds, s: Settings,
                          asset_class: str, n_total: int, seed: int) -> dict:
    """N effectif d'une cellule (actif, famille) : backteste un échantillon de variantes
    (`samples` = [{"params", "leader_key"}]) et mesure la corrélation de leurs rendements IS.
    `get_ds(key)` renvoie le Dataset d'un actif (ou None)."""
    ds = get_ds(asset_key)
    if ds is None or len(ds) < s.min_bars:
        return {"n_eff": float(n_total), "n_total": int(n_total), "sample": 0}
    split = int(len(ds) * (1 - s.oos_fraction))
    cols = []
    for h in samples:
        leader = None
        if h.get("leader_key"):
            lds = get_ds(h["leader_key"])
            if lds is None:
                continue
            leader = lds.df
        try:
            bt = backtest_hypothesis({"family": family, "params": h["params"]}, ds, leader, s, asset_class)
        except Exception:
            continue
        cols.append(bt.returns.to_numpy()[:split])
    if not cols:
        return {"n_eff": float(n_total), "n_total": int(n_total), "sample": 0}
    n_eff = effective_trials(np.column_stack(cols), n_total, np.random.default_rng(seed))
    return {"n_eff": float(n_eff), "n_total": int(n_total), "sample": len(cols)}
