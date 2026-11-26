"""Cœur de calcul d'une hypothèse, sans état ni base de données.

Partagé par le pipeline (évaluation séquentielle et revalidation), les process
d'évaluation parallèle (`worker.py`) et le dashboard : un même edge est donc toujours
backtesté avec exactement les mêmes conventions (exécution, coûts, portage des shorts).
"""

from __future__ import annotations

from .backtest import BacktestResult, run_backtest
from .config import Settings
from .evaluation import evaluate
from .processing import Dataset
from .signals import generate_signal, uses_close_execution

# Champs de `metrics` conservés pour un résultat non retenu (le reste est recalculable et
# pèserait ~1,5 Ko par ligne sur des centaines de milliers de rejets).
_COMPACT_KEYS = ("checks", "dsr", "psr", "alpha_t", "consistency", "n_trials", "var_trials",
                 "split_ts", "reason", "bh_cutoff")
_KEEP_FULL = {"validated", "rejected_oos", "decayed"}


def backtest_hypothesis(hyp: dict, ds: Dataset, leader_df, s: Settings, asset_class: str) -> BacktestResult:
    sig = generate_signal(hyp["family"], ds.df, hyp["params"], leader=leader_df)
    open_ = None
    if s.execution == "next_open" and not uses_close_execution(hyp["family"], hyp["params"]):
        open_ = ds.df["open"]
    return run_backtest(ds.close, sig, s.cost_for(asset_class), open_=open_,
                        short_cost_annual_bps=s.short_cost_for(asset_class), ppy=ds.ppy)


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
    small = {k: m[k] for k in _COMPACT_KEYS if k in m}
    if isinstance(m.get("is"), dict):
        small["is"] = {k: m["is"].get(k) for k in ("sharpe", "n_trades", "max_dd")}
    if isinstance(m.get("oos"), dict):
        small["oos"] = {"sharpe": m["oos"].get("sharpe")}
    return {**res, "metrics": small}
