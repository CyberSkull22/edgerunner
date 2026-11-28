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

    @staticmethod
    def _informs(feature: dict, target: dict) -> bool:
        targets = feature.get("targets") or ()
        if not targets:
            return True
        tags = {target.get("asset_class"), target.get("grp"), target.get("symbol"), target.get("key")}
        return any(t in tags for t in targets)

    def _pools(self, asset: dict, assets: list[dict], leaders: list[dict] | None) -> dict[str, list[dict]]:
        """Candidats leaders par type de pool, pour une cible donnée."""
        if leaders is None:  # compat : leaders = cibles elles-mêmes, pas de features
            return {"price": [a for a in assets if a["key"] != asset["key"]], "signal": []}
        return {
            "price": [a for a in leaders if a["key"] != asset["key"] and (a.get("kind") or "price") == "price"],
            "signal": [a for a in leaders if a.get("role") == "signal" and a["key"] != asset["key"]
                       and self._informs(a, asset)],
        }

    def propose(self, assets: list[dict], n: int, leaders: list[dict] | None = None) -> list[dict]:
        """`assets` = cibles tradables ; `leaders` = toutes les séries utilisables comme
        information (cibles + séries « signal », annotées role/kind/targets)."""
        if not assets or n <= 0:
            return []
        fresh: dict[str, dict] = {}      # nouvelles (absentes de la base), dans l'ordre de tirage
        pending: dict[str, dict] = {}    # tirées, pas encore confrontées à la base
        seen: set[str] = set()
        stats = {r["family"]: r for r in self.store.family_stats()}
        weights_cache: dict[tuple, np.ndarray] = {}
        pools_cache: dict[str, dict[str, list[dict]]] = {}

        def flush() -> None:
            # Confronte les tirages à la base PENDANT la boucle : auparavant le filtrage avait
            # lieu après, si bien qu'un espace aux trois quarts exploré renvoyait ~0 hypothèse
            # (les n tirages étaient presque tous déjà connus) et le runner se croyait à court.
            known = self.store.existing_ids(pending.keys())
            for hid, h in pending.items():
                if hid not in known and len(fresh) < n:
                    fresh[hid] = h
            pending.clear()

        attempts = 0
        max_attempts = max(n * 50, 5000)
        while len(fresh) < n and attempts < max_attempts:
            if pending and (len(fresh) + len(pending) >= n or len(pending) >= 512):
                flush()
                continue
            attempts += 1
            asset = assets[int(self.rng.integers(len(assets)))]
            if asset["key"] not in pools_cache:
                pools_cache[asset["key"]] = self._pools(asset, assets, leaders)
            pools = pools_cache[asset["key"]]
            # les familles à features ne sont proposées que si une série compatible existe
            names = [f for f, fam in self.families.items() if fam.supports(asset["timeframe"])
                     and not (fam.needs_leader and fam.leader_pool == "signal" and not pools["signal"])]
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
                others = pools.get(fam.leader_pool, [])
                if not others:
                    continue
                leader_key = others[int(self.rng.integers(len(others)))]["key"]
            hid = hypothesis_id(asset["key"], fam.name, params, leader_key)
            if hid in seen:
                continue
            seen.add(hid)
            pending[hid] = {"id": hid, "asset_key": asset["key"], "family": fam.name,
                            "params": params, "leader_key": leader_key}
        if pending:
            flush()
        return list(fresh.values())
