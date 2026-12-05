"""Orchestration d'un cycle : collect > process > research > backtest > evaluate > revalidate > paper.

Chaque unité de travail est commitée individuellement : on peut couper le
processus à n'importe quel moment et reprendre sans perte ni doublon.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from concurrent.futures.process import BrokenProcessPool
from typing import Callable

import numpy as np

from . import engine, xsection
from .botfeed import BotFeedStage
from .collector import Collector, build_sources
from .config import Config
from .evaluation import bh_cutoff, rescale_dsr, robust_trial_variance
from .labops import METHODOLOGY, SHARPE_MAX, LabOps  # noqa: F401  (ré-exportés)
from .prereg import PreregStage
from .processing import DatasetCache
from .research import ResearchEngine
from .signals import FAMILIES
from .stages import ForwardStages
from .storage import Store
from .worker import init_worker, run_neff_tasks, run_tasks

log = logging.getLogger(__name__)

StopFn = Callable[[], bool]

# Nombre minimal de points d'une série « signal seulement » pour servir de feature
# (~5 ans de COT hebdomadaire, ~1 an de série quotidienne).
SIGNAL_MIN_BARS = 250

# Variantes backtestées pour mesurer le N effectif d'une cellule, et version du modèle
# d'essais (un changement déclenche une re-notation unique des résultats existants).
NEFF_SAMPLE = 96
NEFF_MODEL = "li_ji_powerlaw_v1"



def _never() -> bool:
    return False


class Pipeline(ForwardStages, LabOps, PreregStage, BotFeedStage):
    """Cycle de recherche. Étapes forward : stages.py ; opérations du labo : labops.py ;
    piste confirmatoire pré-enregistrée : prereg.py."""

    def __init__(self, config: Config, store: Store | None = None, sources: dict | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self.config = config
        self.s = config.settings
        self.store = store or Store(self.s.data_dir)
        self.clock = clock
        self.sources = sources if sources is not None else build_sources(config.sources, self.s.history_start)
        self.collector = Collector(self.store, self.sources, self.s, clock=clock, sleep=sleep)
        self._cache_size = self.s.dataset_cache_size or (len(config.assets) + 16)
        self.cache = DatasetCache(self.store, maxsize=self._cache_size, baskets={**self.s.baskets, **self.s.research_baskets})
        self.rng = np.random.default_rng(self.s.seed)
        self.research = ResearchEngine(self.store, self.rng, exploration=self.s.exploration)
        self.heartbeat: Callable[[str], None] = lambda stage: None
        self._specs = {a.key: a for a in config.assets}
        self._asset_classes = {a.key: a.asset_class for a in config.assets}
        self._cell_srs: dict[tuple[str, str], list[float]] = {}
        self._cell_p: dict[tuple[str, str], float] | None = None
        self._pool_sizes: dict[tuple[str, str], int] = {}
        self._pool_key_cache: dict[tuple[str, str], list[str]] = {}
        self._neff: dict[tuple[str, str], tuple[float, int]] | None = None
        self._cell_w: dict[tuple[str, str], float] = {}
        self._prior_w: dict[str, float] = {}
        self._n_cells = self._count_cells()
        self._carry_versions: dict[str, tuple] = {}
        self._basket_versions: dict[str, tuple] = {}
        self._n_workers = self.s.n_workers()
        self._executor: ProcessPoolExecutor | None = None
        self._last_proposed = 0

    # Délai max d'un aller-retour avec les workers. Un worker spawn peut rester figé au
    # démarrage (vu sous Windows : CPU nul, aucune réponse) : sans délai, f.result() attend
    # pour toujours et le runner 24/7 se fige avec lui.
    POOL_TIMEOUT = 1800.0

    def close(self) -> None:
        """Arrête les process d'évaluation (le Store reste à fermer par l'appelant)."""
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def _kill_pool(self) -> None:
        """Tue les workers sans attendre (un worker figé ferait bloquer shutdown(wait=True))."""
        ex, self._executor = self._executor, None
        if ex is None:
            return
        for proc in list((getattr(ex, "_processes", None) or {}).values()):
            try:
                proc.kill()
            except Exception:
                pass
        ex.shutdown(wait=False, cancel_futures=True)

    def _gather(self, futures: list) -> list:
        """Résultats dans l'ordre, avec une échéance globale ; au-delà : pool tué, BrokenProcessPool."""
        deadline = time.monotonic() + self.POOL_TIMEOUT
        out = []
        try:
            for f in futures:
                out.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
        except FuturesTimeout:
            self._kill_pool()
            raise BrokenProcessPool(f"workers sans réponse après {self.POOL_TIMEOUT:.0f} s") from None
        return out

    # ------------------------------------------------- univers & essais a priori
    def _asset_class(self, key: str) -> str:
        if xsection.is_basket(key):
            return "basket"
        if key in self._asset_classes:
            return self._asset_classes[key]
        row = self.store.get_asset(key)
        return row["asset_class"] if row else "default"

    def _tradable(self, key: str) -> bool:
        if xsection.is_basket(key):
            return key in self.s.baskets
        spec = self._specs.get(key)
        return spec is None or spec.tradable  # actif retiré de la config : on ne le condamne pas

    def _pool_keys(self, key: str, pool: str) -> list[str]:
        """Leaders possibles pour une cible, d'après la CONFIG (stable dans le temps)."""
        ck = (key, pool)
        if ck not in self._pool_key_cache:
            spec = self._specs.get(key)
            if spec is None:
                keys = [a.key for a in self._specs.values() if a.key != key]
            elif pool == "price":  # role=research : historique long réservé à la piste pré-enregistrée
                keys = [a.key for a in self._specs.values() if a.key != key and a.kind == "price"
                        and a.role != "research"]
            else:
                row = {"asset_class": spec.asset_class, "grp": spec.group, "symbol": spec.symbol, "key": spec.key}
                keys = [a.key for a in self._specs.values()
                        if a.key != key and a.role == "signal" and a.can_inform(row)]
            self._pool_key_cache[ck] = keys
        return self._pool_key_cache[ck]

    def _pool_size(self, key: str, pool: str) -> int:
        """Nombre de leaders possibles pour une cible, d'après la CONFIG."""
        ck = (key, pool)
        if ck not in self._pool_sizes:
            if key in self._specs:
                self._pool_sizes[ck] = len(self._pool_keys(key, pool))
            else:
                self._pool_sizes[ck] = max(len(self._specs) - 1, 1)
        return self._pool_sizes[ck]

    def n_total(self, asset_key: str, family: str) -> int:
        """Taille brute de l'espace de recherche de la cellule (actif, famille), fixée A PRIORI
        (et non le nombre d'essais déjà faits : le verdict ne dépend pas de l'ordre de tirage)."""
        fam = FAMILIES[family]
        n = fam.grid_size()
        if fam.needs_leader:
            n *= max(1, self._pool_size(asset_key, fam.leader_pool))
        return int(n)

    def _neffs(self) -> dict[tuple[str, str], tuple[float, int]]:
        if self._neff is None:
            self._neff = self.store.cell_neffs()
        return self._neff

    def n_trials(self, asset_key: str, family: str) -> int:
        """Nombre EFFECTIF d'essais indépendants de la cellule, utilisé par le DSR.

        Les variantes d'une cellule sont fortement corrélées (paramètres voisins, overlays,
        leaders qui bougent ensemble) : on mesure leur nombre effectif (`_ensure_neff`). Tant
        que la mesure n'existe pas, ou si l'espace a changé depuis, on retombe sur la taille
        brute, ce qui est prudent."""
        total = self.n_total(asset_key, family)
        got = self._neffs().get((asset_key, family))
        if got is None or got[1] != total:
            return total
        return int(max(1, min(total, round(got[0]))))

    # ------------------------------------------------------------ N effectif
    def _neff_task(self, key: str, family: str) -> dict | None:
        fam = FAMILIES[family]
        if self._meta(key) is None:
            return None
        seed = zlib.crc32(f"{key}|{family}".encode())
        rng = np.random.default_rng(seed)
        asset = {"asset_class": self._asset_class(key)}
        pool = [k for k in self._pool_keys(key, fam.leader_pool) if self._meta(k)] if fam.needs_leader else []
        if fam.needs_leader and not pool:
            return None
        samples, seen = [], set()
        for _ in range(NEFF_SAMPLE * 20):
            if len(samples) >= NEFF_SAMPLE:
                break
            params = fam.sample_params(rng)
            if params is None or not fam.valid_for_asset(params, asset):
                continue
            lk = pool[int(rng.integers(len(pool)))] if pool else None
            sig = (json.dumps(params, sort_keys=True), lk)
            if sig in seen:
                continue
            seen.add(sig)
            samples.append({"params": params, "leader_key": lk})
        metas = {k: self._meta(k) for k in {key, *(h["leader_key"] for h in samples if h["leader_key"])}}
        return {"asset_key": key, "family": family, "samples": samples, "asset_class": self._asset_class(key),
                "n_total": self.n_total(key, family), "seed": seed, "metas": metas}

    def _neff_local(self, t: dict) -> dict:
        try:
            r = engine.cell_effective_trials(t["asset_key"], t["family"], t["samples"], self.cache.get, self.s,
                                             t["asset_class"], t["n_total"], t["seed"])
            return {"ok": True, "asset_key": t["asset_key"], "family": t["family"], **r}
        except Exception as e:
            return {"ok": False, "asset_key": t["asset_key"], "family": t["family"],
                    "error": f"{type(e).__name__}: {e}"}

    def _ensure_neff(self, cells, should_stop: StopFn = _never) -> int:
        """Mesure le N effectif des cellules qui n'en ont pas (ou dont l'espace a changé)."""
        known = self._neffs()
        todo = []
        for key, family in dict.fromkeys(cells):
            if family not in FAMILIES or not self._tradable(key):
                continue
            got = known.get((key, family))
            if got is not None and got[1] == self.n_total(key, family):
                continue
            task = self._neff_task(key, family)
            if task is not None:
                todo.append(task)
        done = 0
        step = max(32, 4 * self._n_workers)
        for i in range(0, len(todo), step):
            if should_stop():
                break
            chunk = todo[i:i + step]
            if self._n_workers > 1 and len(chunk) > 1:
                n = min(self._n_workers, len(chunk))
                futures = [self._pool().submit(run_neff_tasks, [chunk[j] for j in b])
                           for b in np.array_split(np.arange(len(chunk)), n) if len(b)]
                try:
                    outs = [o for r in self._gather(futures) for o in r]
                except BrokenProcessPool:
                    self._executor = None
                    raise
            else:
                outs = [self._neff_local(t) for t in chunk]
            ok = [o for o in outs if o.get("ok")]
            for o in outs:
                if not o.get("ok"):
                    self.store.log_event("warning", "neff", f"{o['asset_key']} {o['family']}: {o.get('error')}")
            self.store.set_cell_neffs(ok, self.clock())
            for o in ok:
                known[(o["asset_key"], o["family"])] = (float(o["n_eff"]), int(o["n_total"]))
            done += len(ok)
            self.heartbeat("neff")
        return done

    def rescore_existing(self, should_stop: StopFn = _never, requeue: bool = True) -> dict:
        """Migration unique vers le N effectif : recalcule le DSR de tous les résultats existants
        (sans backtest, cf. `rescale_dsr`) pour que le contrôle FDR global parte des bons
        p-values, puis remet en file les hypothèses que l'ancien N brut avait rejetées sur le
        seul DSR : elles sont réévaluées entièrement (OOS, FDR) par le circuit normal."""
        stats = {"cells": 0, "rescored": 0, "requeued": 0, "candidates": 0, "done": False}
        if requeue and self.store.get_kv("neff_model") == NEFF_MODEL:
            stats["done"] = True
            return stats
        if requeue:
            self.store.log_event("info", "neff", "Passage au N effectif : mesure des cellules et re-notation")
        stats["cells"] = self._ensure_neff(self.store.result_cells(), should_stop)
        if should_stop():
            return stats
        th = self.s.thresholds
        requeue_ids: list[str] = []
        for rows in self.store.iter_rescorable():
            if should_stop():
                return stats
            upd = []
            for r in rows:
                m = json.loads(r["metrics"]) if r["metrics"] else {}
                n_eff = self.n_trials(r["asset_key"], r["family"])
                dsr = rescale_dsr(m.get("psr"), r["is_sr_pp"], n_eff, m.get("var_trials"))
                if dsr is None:
                    continue
                m["n_trials_raw"] = self.n_total(r["asset_key"], r["family"])
                m["n_trials"] = n_eff
                m["dsr"] = dsr
                checks = m.get("checks") if isinstance(m.get("checks"), dict) else {}
                if checks:
                    checks["dsr"] = dsr >= th.min_dsr
                upd.append((dsr, json.dumps(m, sort_keys=True), r["hyp_id"]))
                others = {k: v for k, v in checks.items() if k not in ("dsr", "fdr", "oos")}
                if (r["verdict"] == "rejected" and dsr >= th.min_dsr and others
                        and all(others.values()) and self._tradable(r["asset_key"])):
                    requeue_ids.append(r["hyp_id"])
            if requeue:
                self.store.update_dsrs(upd)
            stats["rescored"] += len(upd)
            self.heartbeat("rescore")
        stats["candidates"] = len(requeue_ids)
        if not requeue:
            stats["candidate_ids"] = requeue_ids
            return stats
        if requeue_ids:
            stats["requeued"] = self.store.requeue_hypotheses(requeue_ids, self.clock())
        self.store.set_kv("neff_model", NEFF_MODEL)
        self._cell_p = None
        stats["done"] = True
        self.store.log_event("info", "neff", f"N effectif : {stats['cells']} cellules mesurées, "
                                             f"{stats['rescored']} résultats re-notés, "
                                             f"{stats['requeued']} candidats remis en file")
        return stats

    def _basket_has_carry(self, key: str) -> bool:
        spec = self.s.baskets.get(key) or {}
        return bool(self.s.fx_carry.get("enabled")) and bool(spec.get("classes")) and all(
            c == "fx" for c in spec["classes"].values())

    def _count_cells(self) -> int:
        """Nombre total de cellules testables (actif tradable × famille applicable) = m du BH.
        Calcule aussi le poids a priori normalisé de chaque cellule (FDR pondéré)."""
        cells: list[tuple[tuple[str, str], float]] = []
        for spec in self._specs.values():
            if not spec.tradable:
                continue
            row = {"asset_class": spec.asset_class, "timeframe": spec.timeframe}
            for fam in FAMILIES.values():
                if not fam.applies_to(row):
                    continue
                if fam.needs_leader and self._pool_size(spec.key, fam.leader_pool) == 0:
                    continue
                cells.append(((spec.key, fam.name), self.s.prior_weight(fam.prior)))
        for key in self.s.baskets:
            row = {"asset_class": "basket", "timeframe": key.rsplit(":", 1)[-1],
                   "has_carry": self._basket_has_carry(key)}
            for fam in FAMILIES.values():
                if fam.applies_to(row):
                    cells.append(((key, fam.name), self.s.prior_weight(fam.prior)))
        mean_w = float(np.mean([w for _, w in cells])) if cells else 1.0
        self._cell_w = {c: w / mean_w for c, w in cells}
        self._prior_w = {cat: self.s.prior_weight(cat) / mean_w for cat in self.s.priors}
        return max(len(cells), 1)

    def cell_weight(self, key: str, family: str) -> float:
        """Poids a priori normalisé de la cellule (moyenne 1 sur toutes les cellules)."""
        w = self._cell_w.get((key, family))
        if w is None:
            fam = FAMILIES.get(family)
            w = self._prior_w.get(fam.prior, 1.0) if fam else 1.0
        return float(w)

    def _cell_trials(self, key: str, family: str) -> list[float]:
        ck = (key, family)
        if ck not in self._cell_srs:
            self._cell_srs[ck] = self.store.trial_srs(key, family)
        return self._cell_srs[ck]

    # ------------------------------------------------------------- FDR global
    def _load_cells(self) -> dict[tuple[str, str], float]:
        """p-values PONDÉRÉES (p / w) de chaque cellule : entrée du BH pondéré."""
        if self._cell_p is None:
            self._cell_p = {c: min(1.0, (1.0 - d) / self.cell_weight(*c))
                            for c, d in self.store.cell_best_dsr().items() if self._tradable(c[0])}
        return self._cell_p

    def _record_cell(self, res: dict) -> None:
        if res.get("dsr") is None or not self._tradable(res["asset_key"]):
            return
        cells = self._load_cells()
        ck = (res["asset_key"], res["family"])
        cells[ck] = min(cells.get(ck, 1.0), (1.0 - float(res["dsr"])) / self.cell_weight(*ck))

    def _apply_fdr(self, res: dict) -> None:
        """Benjamini-Hochberg PONDÉRÉ entre cellules sur p = 1 - DSR (le DSR a déjà corrigé la
        sélection DANS la cellule) : chaque p est divisé par le poids a priori de sa cellule
        (moyenne 1), ce qui garde le FDR à q (Genovese et al. 2006). Un candidat qui ne passe pas le seuil global n'est pas un edge :
        s'il a tout passé par ailleurs (OOS compris), il part en PROBATION (suivi paper, seule
        la performance future tranchera) ; sinon il est rejeté."""
        if res["verdict"] not in ("validated", "probation", "rejected_oos") or res.get("dsr") is None:
            return
        ck = (res["asset_key"], res["family"])
        w = self.cell_weight(*ck)
        p = min(1.0, (1.0 - float(res["dsr"])) / w)
        cells = dict(self._load_cells())
        cells[ck] = min(cells.get(ck, 1.0), p)
        cut = bh_cutoff(cells.values(), self.s.thresholds.fdr_q, max(self._n_cells, len(cells)))
        m = res["metrics"]
        m["bh_cutoff"] = cut
        m["fdr_weight"] = w
        m.setdefault("checks", {})["fdr"] = p <= cut
        if p > cut:
            if res["verdict"] in ("validated", "probation"):
                res["verdict"] = "probation"
            else:
                res["verdict"] = "rejected"
                res["score"] = (max(0.0, res.get("is_sharpe") or 0.0) * float(res["dsr"])
                                * float(m.get("consistency") or 0.0) * 0.1)
        elif res["verdict"] == "probation":
            res["verdict"] = "validated"

    def _finalize(self, hyp: dict, res: dict) -> dict:
        """Contrôles qui dépendent de l'état global : tradabilité, FDR, gel de la fenêtre."""
        if res["verdict"] != "insufficient" and not self._tradable(hyp["asset_key"]):
            res["metrics"].setdefault("checks", {})["tradable"] = False
            res["metrics"]["reason"] = "actif role=signal : information seulement, non tradable"
            res["verdict"] = "rejected"
            res["score"] = 0.0
        if isinstance(res.get("metrics"), dict) and hyp.get("family") in FAMILIES:
            res["metrics"]["n_trials_raw"] = self.n_total(hyp["asset_key"], hyp["family"])
        self._apply_fdr(res)
        validated = res["verdict"] in ("validated", "probation")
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
        meta = {"version": (row.get("last_bar"), row.get("n_bars"), row.get("last_fetch")),
                "kind": row.get("kind") or "price"}
        if key in self.s.baskets:  # le worker reconstruit le panier depuis ses membres
            meta["kind"] = "basket"
            meta["members"] = {k: m for k in self.s.baskets[key]["members"] if (m := self._meta(k))}
        return meta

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
        return [o for r in self._gather(futures) for o in r]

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
            self._ensure_neff([(h["asset_key"], h["family"]) for h in batch])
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
            self._ensure_neff([(hyp["asset_key"], hyp["family"])])
            res = engine.score_backtest(hyp, ds, bt, self.s, self.n_trials(hyp["asset_key"], hyp["family"]),
                                        self._var_for(hyp), now)
        return self._finalize(hyp, res), ds, bt

    def evaluate_hypothesis(self, hyp: dict) -> dict:
        return self._evaluate(hyp)[0]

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
        elif event == "probation":
            self.store.log_event("info", "edge", f"En probation (FDR global non passé, suivi paper): {desc} "
                                                 f"IS={f('is_sharpe')} OOS={f('oos_sharpe')} DSR={res.get('dsr') or 0:.4f}")
        elif event == "promoted":
            self.store.log_event("info", "edge", f"EDGE validé (sorti de probation): {desc} DSR={res.get('dsr') or 0:.5f}")
        elif event == "demoted":
            self.store.log_event("warning", "edge", f"Edge repassé en probation (FDR global): {desc}")
        elif event == "revived":
            self.store.log_event("info", "edge", f"Edge ressuscité: {desc}")
        elif event == "dropped":
            self.store.log_event("info", "edge", f"Probation abandonnée ({res['verdict']}): {desc}")
        elif event == "died":
            self.store.log_event("warning", "graveyard",
                                 f"Edge mort ({res['verdict']}): {desc} fwd={f('fwd_sharpe')} -> cimetière")

    # ------------------------------------------------------------------ cycle
    def run_cycle(self, should_stop: StopFn = _never) -> dict:
        t0 = self.clock()
        out: dict = {"started_at": t0}
        mig = self.migrate_methodology()
        if mig:
            out["migration"] = mig
        self.heartbeat("collect")
        out["collect"] = self.collector.collect(self.config.assets, should_stop, on_progress=self.heartbeat)
        self.cache.refresh()
        out["carry"] = self._enrich_carry()
        out["baskets"] = self._sync_baskets()
        if should_stop():
            return out

        self.heartbeat("research")
        pending = self.store.hypothesis_counts().get("pending", 0)
        inserted = 0
        if not self.s.explore:
            out["research"] = {"proposed": 0, "pending_before": pending, "explore": False}
        elif pending < self.s.max_pending:
            specs = {a.key: a for a in self.config.assets}
            leaders = self.store.eligible_assets(min(self.s.min_bars, SIGNAL_MIN_BARS), keys=list(specs))
            for row in leaders:  # rôle / type / cibles autorisées viennent de la config courante
                spec = specs[row["key"]]
                row.update(role=spec.role, kind=spec.kind, targets=spec.targets)
            # une série « signal » (VIX, FRED, COT, funding…) n'est qu'un leader / une feature :
            # il lui suffit de SIGNAL_MIN_BARS points (COT hebdomadaire) ; les cibles tradables,
            # elles, doivent avoir min_bars barres
            leaders = [r for r in leaders if r["role"] != "research"
                       and (r["role"] == "signal" or (r["n_bars"] or 0) >= self.s.min_bars)]
            eligible = [r for r in leaders if r["role"] == "trade"] + self._basket_rows()
            sig = f"{METHODOLOGY}|{self._n_cells}|{len(eligible)}|{len(leaders)}"
            ex = self.store.get_kv("space_exhausted") or {}
            now = self.clock()
            if ex.get("sig") == sig and now - float(ex.get("at", 0)) < self.s.exhausted_recheck_hours * 3600:
                out["research"] = {"proposed": 0, "pending_before": pending, "exhausted": True}
            else:
                proposals = self.research.propose(eligible, self.s.hypotheses_per_cycle, leaders=leaders)
                inserted = self.store.insert_hypotheses(proposals, now)
                if inserted < self.s.exhausted_min_new:
                    if ex.get("sig") != sig:
                        self.store.log_event("info", "research",
                                             f"Espace de recherche épuisé ({inserted} hypothèses nouvelles) : "
                                             f"veille, nouvel essai dans {self.s.exhausted_recheck_hours:g} h")
                    self.store.set_kv("space_exhausted", {"sig": sig, "at": now, "last_new": inserted})
                elif ex:
                    self.store.set_kv("space_exhausted", None)
        out.setdefault("research", {"proposed": inserted, "pending_before": pending})
        self._last_proposed = inserted
        if should_stop():
            return out

        if self.store.get_kv("neff_model") != NEFF_MODEL:
            self.heartbeat("rescore")
            out["rescore"] = self.rescore_existing(should_stop)
            if should_stop():
                return out
        out["evaluate"] = self.evaluate_pending(should_stop)
        if should_stop():
            return out
        self.heartbeat("revalidate")
        out["revalidate"] = self.revalidate(should_stop)
        if should_stop():
            return out
        self.heartbeat("watch")
        out["watch"] = self.watch_forward(should_stop)
        if should_stop():
            return out
        self.heartbeat("prereg")
        out["prereg"] = self.prereg_step(should_stop)
        if should_stop():
            return out
        self.heartbeat("paper")
        out["paper"] = self.paper_trade(should_stop)
        if should_stop():
            return out
        self.heartbeat("bot")
        out["bot"] = self.bot_feed(should_stop)
        if not should_stop():
            out["lab"] = self.refresh_lab()
        out["duration_s"] = round(self.clock() - t0, 3)
        out["cache"] = {"hits": self.cache.hits, "misses": self.cache.misses}
        self.store.set_kv("last_cycle", out)
        return out

    def idle_delay(self) -> float:
        """Attente entre deux cycles sans travail : longue quand l'espace de recherche est épuisé
        (il ne reste que collecte, revalidation, watchlist et paper, au rythme des données)."""
        ex = self.store.get_kv("space_exhausted")
        return float(self.s.exhausted_sleep_seconds if ex or not self.s.explore else self.s.idle_sleep_seconds)

    def has_more_work(self) -> bool:
        """Vrai s'il faut enchaîner un cycle tout de suite :
        - des hypothèses sont réclamables maintenant (pas celles en attente de retry), ou
        - le dernier cycle a encore trouvé des hypothèses nouvelles (espace non épuisé).
        Avant ce correctif, le runner dormait idle_sleep (120 s) entre chaque lot de 400
        hypothèses alors que l'espace de recherche était loin d'être épuisé."""
        if self.store.has_claimable(self.clock()):
            return True
        return self._last_proposed >= max(1, self.s.exhausted_min_new)

    has_backlog = has_more_work  # compat


def family_catalog() -> list[dict]:
    return [{"name": f.name, "description": f.description, "grid_size": f.grid_size(),
             "needs_leader": f.needs_leader, "timeframes": f.timeframes} for f in FAMILIES.values()]
