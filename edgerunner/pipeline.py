"""Orchestration d'un cycle : collect > process > research > backtest > evaluate > revalidate.

Chaque unité de travail est commitée individuellement : on peut couper le
processus à n'importe quel moment et reprendre sans perte ni doublon.
"""

from __future__ import annotations

import logging
import time
import traceback
from typing import Callable

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .collector import Collector, build_sources
from .config import Config
from .evaluation import evaluate, forward_metrics, robust_trial_variance
from .processing import DatasetCache
from .research import ResearchEngine
from .signals import FAMILIES, generate_signal
from .storage import Store

log = logging.getLogger(__name__)

StopFn = Callable[[], bool]


def _never() -> bool:
    return False


class Pipeline:
    def __init__(self, config: Config, store: Store | None = None, sources: dict | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self.config = config
        self.s = config.settings
        self.store = store or Store(self.s.data_dir)
        self.clock = clock
        self.sources = sources if sources is not None else build_sources(config.sources, self.s.history_start)
        self.collector = Collector(self.store, self.sources, self.s, clock=clock, sleep=sleep)
        self.cache = DatasetCache(self.store)
        self.rng = np.random.default_rng(self.s.seed)
        self.research = ResearchEngine(self.store, self.rng, exploration=self.s.exploration)
        self.heartbeat: Callable[[str], None] = lambda stage: None
        self._asset_classes = {a.key: a.asset_class for a in config.assets}
        self._trials: dict[str, list[float]] = {}
        self._last_proposed = 0

    # ------------------------------------------------------------ evaluation
    def _trial_srs(self, key: str) -> list[float]:
        """Cache des Sharpe des essais par actif (pour le Deflated Sharpe)."""
        if key not in self._trials:
            self._trials[key] = self.store.trial_srs(key)
        return self._trials[key]

    def _asset_class(self, key: str) -> str:
        if key in self._asset_classes:
            return self._asset_classes[key]
        row = self.store.get_asset(key)
        return row["asset_class"] if row else "default"

    def backtest_hypothesis(self, hyp: dict):
        """Retourne (dataset, backtest) ou (dataset|None, None) si données insuffisantes."""
        ds = self.cache.get(hyp["asset_key"])
        if ds is None or len(ds) < self.s.min_bars:
            return ds, None
        leader = None
        if hyp.get("leader_key"):
            lds = self.cache.get(hyp["leader_key"])
            leader = lds.df if lds is not None else None
        sig = generate_signal(hyp["family"], ds.df, hyp["params"], leader=leader)
        bt = run_backtest(ds.close, sig, self.s.cost_for(self._asset_class(hyp["asset_key"])))
        return ds, bt

    def evaluate_hypothesis(self, hyp: dict) -> dict:
        return self._evaluate(hyp)[0]

    def _evaluate(self, hyp: dict):
        """Retourne (résultat, dataset, backtest) — évite de recalculer le backtest en revalidation."""
        ds, bt = self.backtest_hypothesis(hyp)
        res = self._score(hyp, ds, bt)
        return res, ds, bt

    def _score(self, hyp: dict, ds, bt) -> dict:
        now = self.clock()
        base = {"asset_key": hyp["asset_key"], "family": hyp["family"], "evaluated_at": now}
        if bt is None:
            n = 0 if ds is None else len(ds)
            return {**base, "verdict": "insufficient", "score": 0.0,
                    "metrics": {"reason": f"{n} barres < {self.s.min_bars}"},
                    "data_end": None if ds is None or n == 0 else ds.df.index[-1].isoformat()}
        srs = self._trial_srs(hyp["asset_key"])
        n_is = int(len(ds) * (1 - self.s.oos_fraction))
        var = robust_trial_variance(srs, n_is)
        ev = evaluate(bt, ds.ppy, len(srs) + 1, var, self.s.thresholds, self.s.oos_fraction, self.s.min_bars)
        m = ev.metrics
        data_end = ds.df.index[-1].isoformat()
        return {
            **base,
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
            "frozen_end": data_end if ev.verdict == "validated" else None,
            "fwd_bars": 0 if ev.verdict == "validated" else None,
        }

    def evaluate_pending(self, should_stop: StopFn = _never) -> dict:
        stats = {"evaluated": 0, "errors": 0, "verdicts": {}}
        self._trials.clear()
        while stats["evaluated"] + stats["errors"] < self.s.eval_batch and not should_stop():
            chunk = min(self.s.claim_chunk, self.s.eval_batch - stats["evaluated"] - stats["errors"])
            batch = self.store.claim_hypotheses(chunk, self.s.lease_seconds, self.clock())
            if not batch:
                break
            for i, hyp in enumerate(batch):
                if should_stop():
                    self.store.release_hypotheses(h["id"] for h in batch[i:])
                    return stats
                try:
                    res = self.evaluate_hypothesis(hyp)
                except Exception as e:
                    stats["errors"] += 1
                    status = self.store.fail_hypothesis(
                        hyp["id"], f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}",
                        self.s.max_attempts, self.clock())
                    if status == "error":
                        self.store.log_event("error", "evaluate", f"{hyp['id']} abandonnée: {type(e).__name__}: {e}")
                    continue
                # Hors du try : une erreur d'écriture en base doit faire échouer le cycle (la
                # location expirera et l'hypothèse sera reprise), pas être comptée comme un
                # échec de l'hypothèse — un edge validé n'est donc jamais perdu silencieusement.
                event = self.store.complete_hypothesis(hyp["id"], res, self.clock())
                if res.get("is_sr_pp") is not None:
                    self._trial_srs(hyp["asset_key"]).append(res["is_sr_pp"])
                stats["evaluated"] += 1
                stats["verdicts"][res["verdict"]] = stats["verdicts"].get(res["verdict"], 0) + 1
                self._log_lifecycle(event, hyp, res)
            self.heartbeat("evaluate")
        return stats

    # ---------------------------------------------------------- revalidation
    def revalidate(self, should_stop: StopFn = _never) -> dict:
        """Ré-évalue les edges validés sur les nouvelles données (décroissance / forward test)."""
        stats = {"revalidated": 0, "decayed": 0, "demoted": 0}
        self._trials.clear()
        older = self.clock() - self.s.revalidate_hours * 3600
        th = self.s.thresholds
        for row in self.store.results_for_revalidation(older):
            if should_stop():
                break
            hyp = self.store.get_hypothesis(row["hyp_id"])
            if hyp is None:
                continue
            try:
                res, ds, bt = self._evaluate(hyp)
            except Exception as e:
                self.store.log_event("warning", "revalidate", f"{row['hyp_id']}: {e}")
                continue
            reg = self.store.get_registry_entry(hyp["id"]) or {}
            frozen = reg.get("frozen_end") or row.get("frozen_end") or row.get("data_end")
            res["frozen_end"] = frozen
            if bt is not None and frozen:
                fwd = forward_metrics(bt, pd.Timestamp(frozen), ds.ppy)
                res["fwd_bars"] = fwd["fwd_bars"]
                res["fwd_sharpe"] = fwd["fwd_sharpe"]
                res["metrics"]["forward"] = fwd
                if fwd["fwd_bars"] >= th.decay_min_bars and (fwd["fwd_sharpe"] or 0) < 0:
                    res["verdict"] = "decayed"
                    stats["decayed"] += 1
            if res["verdict"] not in ("validated", "decayed"):
                stats["demoted"] += 1
            event = self.store.complete_hypothesis(hyp["id"], res, self.clock())
            self._log_lifecycle(event, hyp, res)
            stats["revalidated"] += 1
        return stats

    def _log_lifecycle(self, event: str | None, hyp: dict, res: dict) -> None:
        if not event:
            return
        desc = f"{hyp['asset_key']} {hyp['family']} {hyp['params']}"
        if hyp.get("leader_key"):
            desc += f" <- {hyp['leader_key']}"
        f = lambda k: f"{res[k]:.2f}" if res.get(k) is not None else "—"
        if event == "validated":
            self.store.log_event("info", "edge", f"EDGE validé: {desc} IS={f('is_sharpe')} "
                                                 f"OOS={f('oos_sharpe')} DSR={f('dsr')}")
        elif event == "revived":
            self.store.log_event("info", "edge", f"Edge ressuscité: {desc}")
        elif event == "died":
            self.store.log_event("warning", "graveyard",
                                 f"Edge mort ({res['verdict']}): {desc} fwd={f('fwd_sharpe')} -> cimetière")

    # ------------------------------------------------------------------ cycle
    def run_cycle(self, should_stop: StopFn = _never) -> dict:
        t0 = self.clock()
        out: dict = {"started_at": t0}
        self.heartbeat("collect")
        out["collect"] = self.collector.collect(self.config.assets, should_stop, on_progress=self.heartbeat)
        if should_stop():
            return out

        self.heartbeat("research")
        pending = self.store.hypothesis_counts().get("pending", 0)
        inserted = 0
        if pending < self.s.max_pending:
            eligible = self.store.eligible_assets(self.s.min_bars, keys=[a.key for a in self.config.assets])
            proposals = self.research.propose(eligible, self.s.hypotheses_per_cycle)
            inserted = self.store.insert_hypotheses(proposals, self.clock())
        out["research"] = {"proposed": inserted, "pending_before": pending}
        self._last_proposed = inserted
        if should_stop():
            return out

        out["evaluate"] = self.evaluate_pending(should_stop)
        if should_stop():
            return out
        self.heartbeat("revalidate")
        out["revalidate"] = self.revalidate(should_stop)
        out["duration_s"] = round(self.clock() - t0, 3)
        out["cache"] = {"hits": self.cache.hits, "misses": self.cache.misses}
        self.store.set_kv("last_cycle", out)
        return out

    def has_more_work(self) -> bool:
        """Vrai s'il faut enchaîner un cycle tout de suite :
        - des hypothèses sont réclamables maintenant (pas celles en attente de retry), ou
        - le dernier cycle a encore trouvé des hypothèses nouvelles (espace non épuisé).
        Avant ce correctif, le runner dormait idle_sleep (120 s) entre chaque lot de 400
        hypothèses alors que l'espace de recherche était loin d'être épuisé."""
        if self.store.claimable_count(self.clock()) > 0:
            return True
        return self._last_proposed > 0

    has_backlog = has_more_work  # compat


def family_catalog() -> list[dict]:
    return [{"name": f.name, "description": f.description, "grid_size": f.grid_size(),
             "needs_leader": f.needs_leader, "timeframes": f.timeframes} for f in FAMILIES.values()]
