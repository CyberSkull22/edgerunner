"""Évaluation parallèle des hypothèses (process séparés).

Les workers ne touchent JAMAIS à SQLite : ils lisent les barres Parquet (écrites de façon
atomique) et renvoient un résultat ; seul le process principal écrit en base. Une
hypothèse dont le worker meurt reste louée, et sa location expirera comme après un crash.

Chaque tâche transporte la version des barres (last_bar, n_bars, last_fetch) : le cache
du worker est donc invalidé exactement comme celui du process principal.
"""

from __future__ import annotations

import traceback
from collections import OrderedDict
from pathlib import Path

import pandas as pd

from .config import Settings
from .engine import cell_effective_trials, evaluate_hypothesis
from .processing import Dataset, prepare_dataset
from .storage import safe_filename

_CTX: "WorkerContext | None" = None


class WorkerContext:
    def __init__(self, settings: Settings, bars_dir: str, cache_size: int):
        self.s = settings
        self.bars_dir = Path(bars_dir)
        self.cache_size = max(4, cache_size)
        self._cache: OrderedDict[str, tuple[tuple, Dataset | None]] = OrderedDict()

    def dataset(self, key: str | None, meta: dict | None) -> Dataset | None:
        if not key or not meta:
            return None
        version = meta["version"]
        hit = self._cache.get(key)
        if hit is not None and hit[0] == version:
            self._cache.move_to_end(key)
            return hit[1]
        ds = None
        if meta.get("kind") == "basket":  # panier : construit à partir des membres (versionnés eux aussi)
            from .xsection import build_basket
            spec = self.s.baskets.get(key) or {}
            members = {k: self.dataset(k, m) for k, m in (meta.get("members") or {}).items()}
            ds = build_basket(key, members, spec.get("classes"))
            self._cache[key] = (version, ds)
            self._cache.move_to_end(key)
            return ds
        path = self.bars_dir / f"{safe_filename(key)}.parquet"
        if path.exists():
            raw = pd.read_parquet(path)
            if len(raw):
                ds = prepare_dataset(key, raw, meta.get("kind") or "price")
        self._cache[key] = (version, ds)
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return ds

    def run(self, task: dict) -> dict:
        hyp = task["hyp"]
        try:
            ds = self.dataset(hyp["asset_key"], task.get("asset_meta"))
            leader = None
            if hyp.get("leader_key"):
                lds = self.dataset(hyp["leader_key"], task.get("leader_meta"))
                leader = lds.df if lds is not None else None
            res, _ = evaluate_hypothesis(hyp, ds, leader, self.s, task["asset_class"], task["n_trials"],
                                         task["var"], task["now"])
            return {"id": hyp["id"], "ok": True, "result": res}
        except Exception as e:  # renvoyé au process principal, qui gère retry / abandon
            return {"id": hyp["id"], "ok": False,
                    "error": f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"}


def init_worker(settings: Settings, bars_dir: str, cache_size: int) -> None:
    global _CTX
    _CTX = WorkerContext(settings, bars_dir, cache_size)


def run_task(task: dict) -> dict:
    assert _CTX is not None, "worker non initialisé"
    return _CTX.run(task)


def run_tasks(tasks: list[dict]) -> list[dict]:
    """Un bloc de tâches contiguës (même actif le plus souvent) : un seul aller-retour IPC."""
    return [run_task(t) for t in tasks]


def run_neff_tasks(tasks: list[dict]) -> list[dict]:
    """Calcule le N effectif de cellules. Tâche : {asset_key, family, samples, asset_class,
    n_total, seed, metas: {key: meta}}."""
    assert _CTX is not None, "worker non initialisé"
    out = []
    for t in tasks:
        try:
            get = lambda k, m=t["metas"]: _CTX.dataset(k, m.get(k))
            r = cell_effective_trials(t["asset_key"], t["family"], t["samples"], get, _CTX.s,
                                      t["asset_class"], t["n_total"], t["seed"])
            out.append({"ok": True, "asset_key": t["asset_key"], "family": t["family"], **r})
        except Exception as e:
            out.append({"ok": False, "asset_key": t["asset_key"], "family": t["family"],
                        "error": f"{type(e).__name__}: {e}"})
    return out
