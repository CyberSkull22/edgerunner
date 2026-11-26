"""Stage 3 — Research engine : génération d'hypothèses.

Chaque hypothèse = (actif, famille de signal, paramètres[, actif leader]).
Son identifiant est un hash déterministe : une même hypothèse n'est jamais
testée deux fois (idempotence + reprise sans doublon).

L'allocation de l'effort entre familles est adaptative (bandit simple) : les
familles qui produisent des edges validés sont échantillonnées plus souvent,
avec une part d'exploration uniforme pour ne jamais abandonner une famille.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from .signals import FAMILIES, Family
from .storage import Store


def hypothesis_id(asset_key: str, family: str, params: dict, leader_key: str | None = None) -> str:
    payload = json.dumps([asset_key, family, params, leader_key], sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:20]


class ResearchEngine:
    def __init__(self, store: Store, rng: np.random.Generator,
                 families: dict[str, Family] | None = None, exploration: float = 0.35):
        self.store = store
        self.rng = rng
        self.families = families or FAMILIES
        self.exploration = float(np.clip(exploration, 0.0, 1.0))

    def family_weights(self, names: list[str], stats: dict | None = None) -> np.ndarray:
        if stats is None:
            stats = {r["family"]: r for r in self.store.family_stats()}
        rates = []
        for n in names:
            s = stats.get(n, {})
            tested = s.get("tested") or 0
            good = (s.get("validated") or 0) + 0.25 * ((s.get("passed_is") or 0) - (s.get("validated") or 0))
            rates.append((good + 1.0) / (tested + 20.0))
        rates = np.asarray(rates, dtype=float)
        k = len(names)
        w = self.exploration / k + (1 - self.exploration) * rates / rates.sum()
        return w / w.sum()

    def propose(self, assets: list[dict], n: int) -> list[dict]:
        if not assets or n <= 0:
            return []
        proposals: dict[str, dict] = {}
        stats = {r["family"]: r for r in self.store.family_stats()}
        weights_cache: dict[tuple, np.ndarray] = {}
        attempts = 0
        while len(proposals) < n and attempts < n * 20:
            attempts += 1
            asset = assets[int(self.rng.integers(len(assets)))]
            names = [f for f, fam in self.families.items() if fam.supports(asset["timeframe"])]
            if not names:
                continue
            key = tuple(names)
            if key not in weights_cache:
                weights_cache[key] = self.family_weights(names, stats)
            fam = self.families[names[int(self.rng.choice(len(names), p=weights_cache[key]))]]
            params = fam.sample_params(self.rng)
            if params is None or not fam.valid_for_asset(params, asset):
                continue
            leader_key = None
            if fam.needs_leader:
                others = [a for a in assets if a["key"] != asset["key"]]
                if not others:
                    continue
                leader_key = others[int(self.rng.integers(len(others)))]["key"]
            hid = hypothesis_id(asset["key"], fam.name, params, leader_key)
            if hid in proposals:
                continue
            proposals[hid] = {"id": hid, "asset_key": asset["key"], "family": fam.name,
                              "params": params, "leader_key": leader_key}
        known = self.store.existing_ids(proposals.keys())
        return [h for hid, h in proposals.items() if hid not in known]
