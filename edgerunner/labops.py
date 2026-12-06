"""Opérations du labo : migration de méthodologie, carry FX, paniers, analyse de puissance."""

from __future__ import annotations

import json

import numpy as np

from . import lab, xsection
from .collector import fx_pair

# Version de la méthodologie d'évaluation. Un changement déclenche UNE migration automatique :
# toutes les hypothèses sont réévaluées avec les nouvelles règles, sans perdre le suivi forward
# (registre, watchlist, paper). Historique :
#   labo-v1 : trades = entrées en position (plus d'inflation avec voltarget), carry FX, paniers
#             cross-section, FDR pondéré par l'a priori, actions individuelles non tradables.
METHODOLOGY = "labo-v1"
SHARPE_MAX = 3.0  # plus grand Sharpe testé par l'analyse de puissance


class LabOps:
    """Mixin de `Pipeline` (voir `pipeline.py`)."""

    # ------------------------------------------------------- méthodologie / données dérivées
    def migrate_methodology(self) -> dict | None:
        """Passage à une nouvelle méthodologie (METHODOLOGY) : une seule fois, automatiquement."""
        cur = self.store.get_kv("methodology")
        if cur == METHODOLOGY:
            return None
        now = self.clock()
        untradable = [a.key for a in self.config.assets if not a.tradable]
        neff_reset = [a.key for a in self.config.assets if a.asset_class == "fx"] + list(self.s.baskets)
        self.heartbeat("migrate")
        out = self.store.migrate_methodology(untradable, neff_reset, now, progress=lambda n: self.heartbeat("migrate"))
        self.store.set_kv("methodology", METHODOLOGY)
        self.store.set_kv("space_exhausted", None)
        self.store.set_kv("lab_power", None)
        if out["requeued"] or out["deleted"]:
            self.store.set_kv("vacuum_due", True)
            self.store.log_event("info", "methodology",
                                 f"Méthodologie {cur or 'initiale'} -> {METHODOLOGY} : {out['requeued']} hypothèses "
                                 f"remises en file, {out['deleted']} supprimées (actifs non tradables), "
                                 f"N effectif à remesurer sur {out['neff_cleared']} cellules")
        self._neff = None
        self._cell_p = None
        self._cell_srs.clear()
        return out

    def _enrich_carry(self) -> int:
        """Colonne `carry` des paires FX : différentiel annualisé des taux courts (base - cotation),
        chaque taux pris à sa date de PUBLICATION (séries signal). Réécrit seulement si ça change."""
        cfg = self.s.fx_carry
        if not cfg.get("enabled"):
            return 0
        done = 0
        for spec in self.config.assets:
            if spec.asset_class != "fx" or spec.kind != "price":
                continue
            sym = fx_pair(spec.symbol)  # 'EURUSD=X' (Yahoo) ou 'DEXUSEU' (FRED H.10)
            if sym is None:
                continue
            res = spec.role == "research"
            kb, kq = self.s.fx_rate_key(sym[:3], res), self.s.fx_rate_key(sym[3:], res)
            if not kb or not kq:
                continue
            ver = tuple((self._meta(k) or {}).get("version") for k in (spec.key, kb, kq))
            if None in ver or self._carry_versions.get(spec.key) == ver:
                continue
            rb, rq = self.cache.get(kb), self.cache.get(kq)
            raw = self.store.read_bars(spec.key)
            if rb is None or rq is None or raw is None or len(raw) == 0:
                continue

            def asof(ds):
                c = ds.df["close"]
                return c.reindex(c.index.union(raw.index)).ffill().reindex(raw.index)

            carry = ((asof(rb) - asof(rq)) / 100.0).to_numpy(dtype=float)
            old = raw["carry"].to_numpy(dtype=float) if "carry" in raw.columns else None
            if old is None or not np.allclose(old, carry, equal_nan=True, atol=1e-10):
                raw = raw.copy()
                raw["carry"] = carry
                self.store.write_bars(spec.key, raw)
                self.store.update_asset(spec.key, last_fetch=self.clock())
                done += 1
            self._carry_versions[spec.key] = ver
        if done:
            self.cache.refresh()
            for k, v in list(self._carry_versions.items()):  # notre propre écriture n'invalide rien
                self._carry_versions[k] = ((self._meta(k) or {}).get("version"), *v[1:])
        return done

    def _sync_baskets(self) -> int:
        """Enregistre / met à jour les paniers (pseudo-actifs) dont un membre a changé."""
        n = 0
        research = set(self.s.research_baskets)
        for key, spec in {**self.s.baskets, **self.s.research_baskets}.items():
            metas = {k: self._meta(k) for k in spec["members"]}
            ver = tuple(sorted((k, m["version"]) for k, m in metas.items() if m))
            if len(ver) < xsection.MIN_MEMBERS:
                continue
            # séries auxiliaires (funding…) : leur mise à jour doit aussi rafraîchir le panier
            aux_metas = {k: self._meta(k) for keys in self.cache.aux_keys(key, spec).values() for k in keys.values()}
            ver = ver + tuple(sorted((k, m["version"]) for k, m in aux_metas.items() if m))
            if self._basket_versions.get(key) == ver:
                continue
            ds = xsection.build_basket(key, {k: self.cache.get(k) for k, m in metas.items() if m},
                                       spec.get("classes"))
            if ds is None:
                continue
            last_fetch = max(float(m["version"][2] or 0) for m in [*metas.values(), *aux_metas.values()] if m)
            self.store.upsert_basket(key, spec["name"], len(ds), ds.df.index[0].isoformat(),
                                     ds.df.index[-1].isoformat(), last_fetch,
                                     {"members": ds.quality.get("members"), "has_carry": ds.carry is not None},
                                     role="research" if key in research else "trade")
            self._basket_versions[key] = ver
            n += 1
        if n:
            self.cache.refresh()
        return n

    def _basket_rows(self) -> list[dict]:
        rows = []
        for key in self.s.baskets:
            row = self.cache._asset_row(key)
            if not row or (row.get("n_bars") or 0) < self.s.min_bars:
                continue
            q = row.get("quality")
            q = json.loads(q) if isinstance(q, str) and q else (q or {})
            rows.append({**row, "role": "trade", "kind": "basket", "targets": (),
                         "has_carry": bool(q.get("has_carry")) and self._basket_has_carry(key)})
        return rows

    def refresh_lab(self, force: bool = False) -> dict | None:
        """Analyse de puissance du labo, au plus une fois par `power_refresh_hours`."""
        if self.s.power_refresh_hours <= 0 and not force:  # 0 = désactivée (tests)
            return None
        now = self.clock()
        prev = self.store.get_kv("lab_power") or {}
        if not force and prev and now - float(prev.get("at", 0)) < self.s.power_refresh_hours * 3600:
            return None
        rows = [r for r in self.cache._assets.values()] if self.cache._assets else self.store.list_assets()
        t_is = [int((r.get("n_bars") or 0) * (1 - self.s.oos_fraction)) for r in rows
                if r.get("timeframe") == "1d" and (r.get("n_bars") or 0) >= self.s.min_bars
                and self._tradable(r["key"]) and (r.get("kind") or "price") != "series"
                and (r["key"] in self._specs or r["key"] in self.s.baskets)]
        neffs = [v[0] for v in self._neffs().values()]
        res = lab.power_analysis(int(np.median(t_is)) if t_is else 2500, float(np.median(neffs)) if neffs else 35.0,
                                 self._n_cells, self._prior_w, self.s.thresholds, self.s.oos_fraction,
                                 self.s.min_bars)
        res["at"] = now
        self.store.set_kv("lab_power", res)
        md = res["min_detectable_sharpe"]
        self.store.log_event("info", "lab", "Puissance : Sharpe détectable (50 %) " + ", ".join(
            f"{c}={v:.2f}" if v is not None else f"{c}=>{SHARPE_MAX:g}" for c, v in md.items()))
        return {"power": md}
