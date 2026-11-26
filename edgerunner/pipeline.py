"""Orchestration d'un cycle : collect > process > research > backtest > evaluate > revalidate > paper.

Chaque unité de travail est commitée individuellement : on peut couper le
processus à n'importe quel moment et reprendre sans perte ni doublon.
"""

from __future__ import annotations

import logging
import multiprocessing
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Callable

import numpy as np
import pandas as pd

from . import engine
from .collector import TF_DELTA, Collector, build_sources
from .config import Config
from .evaluation import bh_cutoff, forward_metrics, robust_trial_variance
from .paper import BookState, closed_bars, paper_sharpe, paper_verdict, step_book
from .processing import DatasetCache
from .research import ResearchEngine
from .signals import FAMILIES, generate_signal, uses_close_execution
from .storage import Store
from .worker import init_worker, run_tasks

log = logging.getLogger(__name__)

StopFn = Callable[[], bool]

# Nombre minimal de points d'une série « signal seulement » pour servir de feature
# (~5 ans de COT hebdomadaire, ~1 an de série quotidienne).
SIGNAL_MIN_BARS = 250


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
        self._cache_size = self.s.dataset_cache_size or (len(config.assets) + 16)
        self.cache = DatasetCache(self.store, maxsize=self._cache_size)
        self.rng = np.random.default_rng(self.s.seed)
        self.research = ResearchEngine(self.store, self.rng, exploration=self.s.exploration)
        self.heartbeat: Callable[[str], None] = lambda stage: None
        self._specs = {a.key: a for a in config.assets}
        self._asset_classes = {a.key: a.asset_class for a in config.assets}
        self._cell_srs: dict[tuple[str, str], list[float]] = {}
        self._cell_p: dict[tuple[str, str], float] | None = None
        self._pool_sizes: dict[tuple[str, str], int] = {}
        self._n_cells = self._count_cells()
        self._n_workers = self.s.n_workers()
        self._executor: ProcessPoolExecutor | None = None
        self._last_proposed = 0

    def close(self) -> None:
        """Arrête les process d'évaluation (le Store reste à fermer par l'appelant)."""
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    # ------------------------------------------------- univers & essais a priori
    def _asset_class(self, key: str) -> str:
        if key in self._asset_classes:
            return self._asset_classes[key]
        row = self.store.get_asset(key)
        return row["asset_class"] if row else "default"

    def _tradable(self, key: str) -> bool:
        spec = self._specs.get(key)
        return spec is None or spec.tradable  # actif retiré de la config : on ne le condamne pas

    def _pool_size(self, key: str, pool: str) -> int:
        """Nombre de leaders possibles pour une cible, d'après la CONFIG (stable dans le temps)."""
        ck = (key, pool)
        if ck not in self._pool_sizes:
            spec = self._specs.get(key)
            if spec is None:
                n = max(len(self._specs) - 1, 1)
            elif pool == "price":
                n = sum(1 for a in self._specs.values() if a.key != key and a.kind == "price")
            else:
                row = {"asset_class": spec.asset_class, "grp": spec.group, "symbol": spec.symbol, "key": spec.key}
                n = sum(1 for a in self._specs.values()
                        if a.key != key and a.role == "signal" and a.can_inform(row))
            self._pool_sizes[ck] = n
        return self._pool_sizes[ck]

    def n_trials(self, asset_key: str, family: str) -> int:
        """Nombre d'essais de la cellule (actif, famille) fixé A PRIORI = taille de l'espace de
        recherche de la cellule, et non le nombre d'essais déjà faits : le verdict d'une
        hypothèse ne dépend plus de l'ordre dans lequel elle a été tirée."""
        fam = FAMILIES[family]
        n = fam.grid_size()
        if fam.needs_leader:
            n *= max(1, self._pool_size(asset_key, fam.leader_pool))
        return int(n)

    def _count_cells(self) -> int:
        """Nombre total de cellules testables (actif tradable × famille applicable) = m du BH."""
        m = 0
        for spec in self._specs.values():
            if not spec.tradable:
                continue
            for fam in FAMILIES.values():
                if not fam.supports(spec.timeframe):
                    continue
                if fam.needs_leader and self._pool_size(spec.key, fam.leader_pool) == 0:
                    continue
                m += 1
        return max(m, 1)

    def _cell_trials(self, key: str, family: str) -> list[float]:
        ck = (key, family)
        if ck not in self._cell_srs:
            self._cell_srs[ck] = self.store.trial_srs(key, family)
        return self._cell_srs[ck]

    # ------------------------------------------------------------- FDR global
    def _load_cells(self) -> dict[tuple[str, str], float]:
        if self._cell_p is None:
            self._cell_p = {c: 1.0 - d for c, d in self.store.cell_best_dsr().items() if self._tradable(c[0])}
        return self._cell_p

    def _record_cell(self, res: dict) -> None:
        if res.get("dsr") is None or not self._tradable(res["asset_key"]):
            return
        cells = self._load_cells()
        ck = (res["asset_key"], res["family"])
        cells[ck] = min(cells.get(ck, 1.0), 1.0 - float(res["dsr"]))

    def _apply_fdr(self, res: dict) -> None:
        """Benjamini-Hochberg entre cellules sur p = 1 - DSR (le DSR a déjà corrigé la sélection
        DANS la cellule). Un candidat qui ne passe pas le seuil global est rejeté."""
        if res["verdict"] not in ("validated", "rejected_oos") or res.get("dsr") is None:
            return
        p = 1.0 - float(res["dsr"])
        cells = dict(self._load_cells())
        ck = (res["asset_key"], res["family"])
        cells[ck] = min(cells.get(ck, 1.0), p)
        cut = bh_cutoff(cells.values(), self.s.thresholds.fdr_q, max(self._n_cells, len(cells)))
        m = res["metrics"]
        m["bh_cutoff"] = cut
        m.setdefault("checks", {})["fdr"] = p <= cut
        if p > cut:
            res["verdict"] = "rejected"
            res["score"] = (max(0.0, res.get("is_sharpe") or 0.0) * float(res["dsr"])
                            * float(m.get("consistency") or 0.0) * 0.1)

    def _finalize(self, hyp: dict, res: dict) -> dict:
        """Contrôles qui dépendent de l'état global : tradabilité, FDR, gel de la fenêtre."""
        if res["verdict"] != "insufficient" and not self._tradable(hyp["asset_key"]):
            res["metrics"].setdefault("checks", {})["tradable"] = False
            res["metrics"]["reason"] = "actif role=signal : information seulement, non tradable"
            res["verdict"] = "rejected"
            res["score"] = 0.0
        self._apply_fdr(res)
        validated = res["verdict"] == "validated"
        res["frozen_end"] = res.get("data_end") if validated else None
        res["fwd_bars"] = 0 if validated else None
        return res

    # ------------------------------------------------------------ evaluation
    def _var_for(self, hyp: dict) -> float:
        row = self.cache._asset_row(hyp["asset_key"]) or {}
        n_is = int((row.get("n_bars") or 0) * (1 - self.s.oos_fraction))
        return robust_trial_variance(self._cell_trials(hyp["asset_key"], hyp["family"]), max(n_is, 2))

    def _meta(self, key: str | None) -> dict | None:
        row = self.cache._asset_row(key) if key else None
        if not row or not row.get("n_bars"):
            return None
        return {"version": (row.get("last_bar"), row.get("n_bars"), row.get("last_fetch")),
                "kind": row.get("kind") or "price"}

    def _task(self, hyp: dict, now: float) -> dict:
        return {"hyp": hyp, "asset_class": self._asset_class(hyp["asset_key"]),
                "n_trials": self.n_trials(hyp["asset_key"], hyp["family"]), "var": self._var_for(hyp),
                "now": now, "asset_meta": self._meta(hyp["asset_key"]),
                "leader_meta": self._meta(hyp.get("leader_key"))}

    def _run_local(self, task: dict) -> dict:
        hyp = task["hyp"]
        try:
            ds = self.cache.get(hyp["asset_key"])
            leader = None
            if hyp.get("leader_key"):
                lds = self.cache.get(hyp["leader_key"])
                leader = lds.df if lds is not None else None
            res, _ = engine.evaluate_hypothesis(hyp, ds, leader, self.s, task["asset_class"],
                                                task["n_trials"], task["var"], task["now"])
            return {"id": hyp["id"], "ok": True, "result": res}
        except Exception as e:
            return {"id": hyp["id"], "ok": False,
                    "error": f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"}

    def _pool(self) -> ProcessPoolExecutor:
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self._n_workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=init_worker, initargs=(self.s, str(self.store.bars_dir), self._cache_size))
        return self._executor

    def _run_parallel(self, tasks: list[dict]) -> list[dict]:
        """Découpe le lot (trié par actif) en blocs contigus : chaque worker garde ses
        datasets en cache. Retourne les sorties dans l'ordre des tâches."""
        n = min(self._n_workers, len(tasks))
        blocks = [b for b in np.array_split(np.arange(len(tasks)), n) if len(b)]
        futures = [self._pool().submit(run_tasks, [tasks[i] for i in b]) for b in blocks]
        out: list[dict] = []
        for f in futures:
            out.extend(f.result())
        return out

    def _handle(self, hyp: dict, out: dict, stats: dict) -> None:
        if not out["ok"]:
            stats["errors"] += 1
            status = self.store.fail_hypothesis(hyp["id"], out["error"], self.s.max_attempts, self.clock())
            if status == "error":
                self.store.log_event("error", "evaluate",
                                     f"{hyp['id']} abandonnée: {out['error'].splitlines()[0]}")
            return
        res = self._finalize(hyp, out["result"])
        # Hors de tout try : une erreur d'écriture en base doit faire échouer le cycle (la
        # location expirera et l'hypothèse sera reprise), pas être comptée comme un échec de
        # l'hypothèse — un edge validé n'est donc jamais perdu silencieusement.
        event = self.store.complete_hypothesis(hyp["id"], engine.compact_metrics(res), self.clock())
        self._record_cell(res)
        if res.get("is_sr_pp") is not None:
            self._cell_trials(hyp["asset_key"], hyp["family"]).append(res["is_sr_pp"])
        stats["evaluated"] += 1
        stats["verdicts"][res["verdict"]] = stats["verdicts"].get(res["verdict"], 0) + 1
        self._log_lifecycle(event, hyp, res)

    def evaluate_pending(self, should_stop: StopFn = _never) -> dict:
        """Évalue la file. Les variances d'essais sont figées par lot réservé : le résultat est
        identique en séquentiel (workers=1) et en parallèle."""
        stats = {"evaluated": 0, "errors": 0, "verdicts": {}}
        self._cell_srs.clear()
        self._cell_p = None
        self.cache.refresh()
        parallel = self._n_workers > 1
        # en parallèle, des lots plus gros amortissent la synchronisation (arrêt < 1 s quand même)
        size = max(self.s.claim_chunk, 16 * self._n_workers) if parallel else self.s.claim_chunk
        while stats["evaluated"] + stats["errors"] < self.s.eval_batch and not should_stop():
            chunk = min(size, self.s.eval_batch - stats["evaluated"] - stats["errors"])
            batch = self.store.claim_hypotheses(chunk, self.s.lease_seconds, self.clock())
            if not batch:
                break
            now = self.clock()
            tasks = [self._task(h, now) for h in batch]
            if parallel:
                try:
                    outs = self._run_parallel(tasks)
                except BrokenProcessPool:
                    self._executor = None
                    self.store.release_hypotheses(h["id"] for h in batch)
                    raise
                for hyp, out in zip(batch, outs):
                    self._handle(hyp, out, stats)
            else:
                for i, (hyp, task) in enumerate(zip(batch, tasks)):
                    if should_stop():
                        self.store.release_hypotheses(h["id"] for h in batch[i:])
                        return stats
                    self._handle(hyp, self._run_local(task), stats)
            self.heartbeat("evaluate")
        return stats

    def backtest_hypothesis(self, hyp: dict):
        """Retourne (dataset, backtest) ou (dataset|None, None) si données insuffisantes."""
        ds = self.cache.get(hyp["asset_key"])
        if ds is None or len(ds) < self.s.min_bars:
            return ds, None
        leader = None
        if hyp.get("leader_key"):
            lds = self.cache.get(hyp["leader_key"])
            leader = lds.df if lds is not None else None
        return ds, engine.backtest_hypothesis(hyp, ds, leader, self.s, self._asset_class(hyp["asset_key"]))

    def _evaluate(self, hyp: dict):
        """(résultat finalisé, dataset, backtest) — utilisé par la revalidation."""
        ds, bt = self.backtest_hypothesis(hyp)
        now = self.clock()
        if bt is None:
            res = engine.insufficient_result(hyp, ds, self.s, now)
        else:
            res = engine.score_backtest(hyp, ds, bt, self.s, self.n_trials(hyp["asset_key"], hyp["family"]),
                                        self._var_for(hyp), now)
        return self._finalize(hyp, res), ds, bt

    def evaluate_hypothesis(self, hyp: dict) -> dict:
        return self._evaluate(hyp)[0]

    # ---------------------------------------------------------- revalidation
    def revalidate(self, should_stop: StopFn = _never) -> dict:
        """Ré-évalue les edges validés sur les nouvelles données (décroissance / forward test)."""
        stats = {"revalidated": 0, "decayed": 0, "demoted": 0}
        self._cell_srs.clear()
        self._cell_p = None
        self.cache.refresh()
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
            self._record_cell(res)
            self._log_lifecycle(event, hyp, res)
            stats["revalidated"] += 1
        return stats

    # ---------------------------------------------------------- paper trading
    def _paper_inputs(self, hyp: dict):
        """(close clôturé, signal, ppy, timeframe) sur les seules barres terminées, ou None."""
        ds = self.cache.get(hyp["asset_key"])
        if ds is None or len(ds) < 2:
            return None
        asset = self.store.get_asset(hyp["asset_key"]) or {}
        df = closed_bars(ds.df, TF_DELTA.get(asset.get("timeframe") or ""), self.clock())
        if len(df) < 2:
            return None
        leader = None
        if hyp.get("leader_key"):
            lds = self.cache.get(hyp["leader_key"])
            leader = lds.df if lds is not None else None
        sig = generate_signal(hyp["family"], df, hyp["params"], leader=leader)
        return df["close"], sig, ds.ppy, df

    def _paper_exec(self, hyp: dict, df: pd.DataFrame) -> dict:
        """Mêmes conventions d'exécution et de coûts que le backtest."""
        cls = self._asset_class(hyp["asset_key"])
        nxt = self.s.execution == "next_open" and not uses_close_execution(hyp["family"], hyp["params"])
        return {"open_": df["open"] if nxt else None, "short_cost_annual_bps": self.s.short_cost_for(cls)}

    def paper_trade(self, should_stop: StopFn = _never) -> dict:
        """Étape paper : ouvre un portefeuille pour chaque edge validé vivant, puis joue
        les nouvelles barres clôturées de tous les portefeuilles ouverts."""
        cfg = self.s.paper
        stats = {"opened": 0, "advanced": 0, "bars": 0, "closed": 0}
        if not cfg.enabled:
            return stats
        now = self.clock()
        for reg in self.store.edges_to_paper():
            if should_stop():
                return stats
            hyp = self.store.get_hypothesis(reg["hyp_id"])
            inputs = self._paper_inputs(hyp) if hyp else None
            if inputs is None:
                continue
            close, sig, ppy, _ = inputs
            ts = close.index[-1]
            v = sig.get(ts)
            pos = float(np.clip(v, -1.0, 1.0)) if v is not None and pd.notna(v) else 0.0
            cost_bps = self.s.cost_for(self._asset_class(hyp["asset_key"]))
            book = self.store.open_paper_book(
                hyp["id"], int(reg.get("deaths") or 0), hyp["asset_key"], hyp["family"], ts.isoformat(),
                float(close.iloc[-1]), pos, cost_bps, ppy, abs(pos) * cost_bps / 1e4, now)
            if book is not None:
                stats["opened"] += 1
                self.store.log_event("info", "paper", f"Paper ouvert: {self._desc(hyp)} "
                                                      f"position={pos:+.2f} @ {close.iloc[-1]:.6g}")
        for book in self.store.open_paper_books():
            if should_stop():
                break
            hyp = self.store.get_hypothesis(book["hyp_id"])
            if hyp is None or book["edge_status"] != "alive" or (book["edge_deaths"] or 0) != book["edge_gen"]:
                self.store.close_paper_book(book["id"], "edge_dead", now)
                stats["closed"] += 1
                if hyp is not None:
                    self.store.log_event("warning", "paper", f"Paper clôturé (edge mort): {self._desc(hyp)} "
                                                             f"rend={book['equity'] - 1:+.2%} sur {book['n_bars']} barres")
                continue
            last_bar = pd.Timestamp(book["last_bar"])
            try:
                ds = self.cache.get(hyp["asset_key"])
                if ds is None or not (ds.df.index > last_bar).any():
                    continue
                inputs = self._paper_inputs(hyp)
            except Exception as e:
                self.store.log_event("warning", "paper", f"{hyp['id']}: {type(e).__name__}: {e}")
                continue
            if inputs is None:
                continue
            close, sig, _, df = inputs
            state = BookState(last_bar=last_bar, last_close=book["last_close"], position=book["position"],
                              equity=book["equity"], peak=book["peak"], max_dd=book["max_dd"],
                              n_bars=book["n_bars"], n_trades=book["n_trades"], sum_r=book["sum_r"],
                              sum_r2=book["sum_r2"], prev_position=book.get("prev_position"))
            step_book(state, close, sig, book["cost_bps"], cfg.kill_drawdown, ppy=book["ppy"],
                      **self._paper_exec(hyp, df))
            if not state.marks:
                continue
            sharpe = paper_sharpe(state.n_bars, state.sum_r, state.sum_r2, book["ppy"])
            verdict = paper_verdict(state.n_bars, sharpe, cfg)
            reason = "max_dd" if state.max_dd >= cfg.kill_drawdown else None
            self.store.record_paper_step(book["id"], state, sharpe, verdict, now, close_reason=reason)
            stats["advanced"] += 1
            stats["bars"] += len(state.marks)
            fs = f"{sharpe:.2f}" if sharpe is not None else "—"
            if reason:
                stats["closed"] += 1
                self.store.log_event("warning", "paper", f"Paper coupé (drawdown {state.max_dd:.1%}): "
                                                         f"{self._desc(hyp)} SR paper={fs}")
            elif verdict != book["verdict"] and verdict != "warming":
                self.store.log_event("info" if verdict == "passing" else "warning", "paper",
                                     f"Paper {verdict}: {self._desc(hyp)} SR paper={fs} "
                                     f"rend={state.equity - 1:+.2%} sur {state.n_bars} barres")
        return stats

    @staticmethod
    def _desc(hyp: dict) -> str:
        desc = f"{hyp['asset_key']} {hyp['family']} {hyp['params']}"
        if hyp.get("leader_key"):
            desc += f" <- {hyp['leader_key']}"
        return desc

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
        self.cache.refresh()
        if should_stop():
            return out

        self.heartbeat("research")
        pending = self.store.hypothesis_counts().get("pending", 0)
        inserted = 0
        if pending < self.s.max_pending:
            specs = {a.key: a for a in self.config.assets}
            leaders = self.store.eligible_assets(min(self.s.min_bars, SIGNAL_MIN_BARS), keys=list(specs))
            for row in leaders:  # rôle / type / cibles autorisées viennent de la config courante
                spec = specs[row["key"]]
                row.update(role=spec.role, kind=spec.kind, targets=spec.targets)
            # une série « signal » (VIX, FRED, COT, funding…) n'est qu'un leader / une feature :
            # il lui suffit de SIGNAL_MIN_BARS points (COT hebdomadaire) ; les cibles tradables,
            # elles, doivent avoir min_bars barres
            leaders = [r for r in leaders if r["role"] == "signal" or (r["n_bars"] or 0) >= self.s.min_bars]
            eligible = [r for r in leaders if r["role"] == "trade"]
            proposals = self.research.propose(eligible, self.s.hypotheses_per_cycle, leaders=leaders)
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
        if should_stop():
            return out
        self.heartbeat("paper")
        out["paper"] = self.paper_trade(should_stop)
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
