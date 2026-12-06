"""Couche de sortie pour un bot : positions cibles des seules stratégies qui ont passé un test honnête.

Le labo ne produit que des verdicts ; un bot a besoin de savoir QUOI détenir APRÈS la dernière
clôture. Cette étape (fin de cycle) publie `<data_dir>/bot/signals.json` :

- **live** : confirmé sur des barres postérieures au gel (piste pré-enregistrée `confirmed`,
  portefeuille pré-enregistré `confirmed`, watchlist `confirmed`). C'est la seule preuve du labo.
- **postpub** (`bot.postpub`) : hypothèse pré-enregistrée `supported` par le test
  post-publication (barres que l'article n'a jamais vues), forward en cours. Budget
  `bot.postpub_scale`, mêmes coupe-circuits que le pilote.
- **pilot** (`bot.pilot`) : hypothèse pré-enregistrée `supported` par le test historique (Holm),
  pas encore confirmée en forward. Taille réduite (`bot.pilot_scale`) et coupée si son rendement
  forward depuis le gel passe sous `-bot.pilot_max_fwd_loss`. C'est un pari pris tôt, assumé
  comme tel : le forward peut encore l'invalider.

Rien d'autre n'en sort : ni les edges « validés » de la recherche exploratoire (leur OOS a servi
de filtre), ni la probation, ni la watchlist en cours.

Chaque stratégie (« unité ») donne ses poids cibles par instrument, calculés avec exactement les
fonctions du backtest sur les seules barres clôturées : décision à la clôture de la dernière
barre, exécution à l'ouverture suivante (`execution: next_open`) ou, pour un signal calendaire
sans overlay, au close (`execution: close`, ordre MOC à préparer à l'avance). Une stratégie
testée en alpha (`test: alpha`) est publiée couverte du bêta estimé avant le gel, comme dans son
test forward. Allocation : chaque unité a un budget (live 1, postpub, pilot) ; budgets
normalisés pour que leur somme ne dépasse pas 1. Le livre agrégé (`book`) somme les unités.

Les ordres, la taille en capital et le risque d'exécution restent du ressort du bot.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import xsection
from .collector import TF_DELTA
from .paper import closed_bars
from .prereg import prereg_report
from .signals import generate_signal, uses_close_execution, weights_for

StopFn = Callable[[], bool]
SCHEMA = 1
KV_KEY = "bot_signals"


def _never() -> bool:
    return False


def bot_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "bot"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def split_key(key: str) -> dict:
    """'yahoo:SPY:1d' -> {source, symbol, timeframe}."""
    source, rest = key.split(":", 1)
    symbol, _, tf = rest.rpartition(":")
    return {"source": source, "symbol": symbol or rest, "timeframe": tf or None}


def size_factor(posterior: dict | None, ref: float) -> float:
    """Part du budget du niveau selon l'a posteriori : min(1, Sharpe a posteriori / ref), 0 si <= 0.
    Sans a posteriori (watchlist) : budget plein du niveau."""
    if not posterior or posterior.get("mean") is None:
        return 1.0
    return float(min(1.0, max(0.0, float(posterior["mean"]) / ref)))


def allocate(units: list[dict], live_scale: float, pilot_scale: float, postpub_scale: float | None = None,
             sizing: str = "tiers", posterior_ref: float = 0.5) -> None:
    """Budget par unité (live / postpub / pilot), éventuellement modulé par l'a posteriori
    (`sizing: posterior`), normalisé pour que la somme ne dépasse pas 1."""
    budget = {"live": live_scale, "pilot": pilot_scale,
              "postpub": pilot_scale if postpub_scale is None else postpub_scale}
    raw = {}
    for i, u in enumerate(units):
        f = size_factor(u.get("posterior"), posterior_ref) if sizing == "posterior" else 1.0
        u["size_factor"] = round(f, 4)
        raw[i] = budget[u["tier"]] * f if u.get("targets") else 0.0
    total = sum(raw.values())
    for i, u in enumerate(units):
        u["allocation"] = raw[i] / max(total, 1.0)


def aggregate(units: list[dict]) -> dict[str, float]:
    book: dict[str, float] = {}
    for u in units:
        for k, w in (u.get("targets") or {}).items():
            book[k] = book.get(k, 0.0) + u["allocation"] * w
    return {k: round(v, 6) for k, v in sorted(book.items()) if abs(v) > 1e-9}


class BotFeedStage:
    """Mixin de `Pipeline` (voir `pipeline.py`)."""

    # ------------------------------------------------------------ sélection
    def _bot_units(self) -> list[dict]:
        cfg = self.s.bot
        units: list[dict] = []
        rep = prereg_report(self.store)
        e_bar = 1.0 / float((rep.get("meta") or {}).get("e_alpha", self.s.prereg.e_alpha))
        specs = {h["id"]: h for h in self.prereg_specs()}
        active = [r for r in rep["hypotheses"] if r["status"] == "active" and r["frozen_end"] is not None]
        by_name = {r["name"]: r for r in active}

        def phyp(r):
            return ({"id": r["id"], "asset_key": r["asset_key"], "family": r["family"], "params": r["params"]},
                    float(r.get("hist_beta") or 0.0) if r["test"] == "alpha" else None)

        def early_ok(status, fwd_ret, e_neg) -> bool:
            """Pari pris tôt : forward en cours, perte bornée, et pas d'alarme d'échec (e-process)."""
            if status != "watching" or (fwd_ret or 0.0) <= -cfg.pilot_max_fwd_loss:
                return False
            return not (cfg.e_exit and e_neg is not None and e_neg >= e_bar)

        def tier_of(r):
            if r["fwd_status"] == "confirmed":
                return "live"
            if not early_ok(r["fwd_status"], r.get("fwd_return"), r.get("fwd_e_neg")):
                return None
            if cfg.postpub and r.get("pub_verdict") == "supported":
                return "postpub"
            if cfg.pilot and r["hist_verdict"] == "supported":
                return "pilot"
            return None

        def evidence(r):
            return {"hist_verdict": r["hist_verdict"], "hist_sharpe": r.get("hist_sharpe"),
                    "pub_verdict": r.get("pub_verdict"), "published": r.get("published"),
                    "pub_sharpe": r.get("pub_sharpe"), "pub_t": r.get("pub_t"), "pub_years": r.get("pub_years"),
                    "hist_t": r.get("hist_t"), "hist_years": r.get("hist_years"),
                    "fwd_status": r["fwd_status"], "fwd_bars": r.get("fwd_bars"),
                    "fwd_sharpe": r.get("fwd_sharpe"), "fwd_return": r.get("fwd_return"),
                    "fwd_e": r.get("fwd_e"), "fwd_e_neg": r.get("fwd_e_neg"), "frozen_end": r["frozen_end"],
                    "posterior": r.get("posterior"), "rationale": r.get("rationale")}

        rank = {"live": 3, "postpub": 2, "pilot": 1}
        chosen: dict[str, dict] = {}  # nom de l'hypothèse TRADÉE -> unité
        for r in active:
            tier = tier_of(r)
            if tier is None:
                continue
            target = r
            twin_name = (specs.get(r["id"]) or {}).get("trade_as")
            if twin_name:  # historique long : le pari se trade via sa jumelle
                target = by_name.get(twin_name)
                if target is None:
                    continue
                # pari pris tôt via la jumelle : ses PROPRES coupe-circuits (c'est elle qui est tradée)
                if (tier != "live" and target["fwd_status"] != "confirmed"
                        and not early_ok(target["fwd_status"], target.get("fwd_return"), target.get("fwd_e_neg"))):
                    continue
            elif r["asset_key"] in self.s.research_baskets or not self._tradable(r["asset_key"]):
                continue  # données « recherche » sans jumelle : rien à trader
            u = chosen.get(target["name"])
            ev = {**evidence(r), "via": r["name"]} if target is not r else evidence(r)
            if u is None:
                hyp, beta = phyp(target)
                chosen[target["name"]] = {"name": f"prereg:{target['name']}", "source": "prereg", "tier": tier,
                                          "test": target["test"], "members": [(hyp, 1.0, beta)],
                                          "evidence": ev, "posterior": r.get("posterior"), "support": [r["name"]]}
                continue
            u["support"].append(r["name"])
            post, upost = r.get("posterior"), u.get("posterior")
            if post and (not upost or post["sd"] < upost["sd"]):  # l'a posteriori le plus informé
                u["posterior"] = post
            if rank[tier] > rank[u["tier"]]:
                u["tier"], u["evidence"] = tier, ev
        units.extend(chosen.values())

        # Portefeuille pré-enregistré : l'objet testé (membres et poids du test forward)
        pf, pf_hist = rep.get("portfolio") or {}, rep.get("portfolio_hist") or {}
        pf_pub = rep.get("portfolio_pub") or {}
        tier = None
        if pf.get("status") == "confirmed":
            tier = "live"
        elif early_ok(pf.get("status", "watching"), pf.get("total_return"), pf.get("e_neg")):
            if cfg.postpub and pf_pub.get("verdict") == "supported":
                tier = "postpub"
            elif cfg.pilot and pf_hist.get("verdict") == "supported":
                tier = "pilot"
        pf_rows = [r for r in active if not (specs.get(r["id"]) or {}).get("trade_as")
                   and r["asset_key"] not in self.s.research_baskets and self._tradable(r["asset_key"])]
        if tier and pf_rows:
            wts = pf.get("weights") or {}
            raw = {r["id"]: float(wts.get(r["id"], 0.0)) if wts else 1.0 for r in pf_rows}
            tot = sum(raw.values()) or 1.0
            members = [(h, raw[r["id"]] / tot, b) for r in pf_rows for h, b in [phyp(r)] if raw[r["id"]] > 0]
            units.append({"name": "prereg:portfolio", "source": "prereg", "tier": tier, "test": "mean",
                          "members": members, "posterior": pf.get("posterior"),
                          "evidence": {"fwd_status": pf.get("status"), "fwd_bars": pf.get("bars"),
                                       "fwd_sharpe": pf.get("sharpe"), "fwd_return": pf.get("total_return"),
                                       "fwd_e_neg": pf.get("e_neg"), "posterior": pf.get("posterior"),
                                       "hist_verdict": pf_hist.get("verdict"), "hist_sharpe": pf_hist.get("sharpe"),
                                       "hist_t": pf_hist.get("t"), "pub_verdict": pf_pub.get("verdict"),
                                       "pub_sharpe": pf_pub.get("sharpe"), "pub_t": pf_pub.get("t")}})

        # Watchlist : seul un t-stat forward au-dessus du seuil Bonferroni confirme
        for w in self.store.watchlist(status="confirmed", limit=10_000):
            hyp = self.store.get_hypothesis(w["hyp_id"])
            if hyp is None or not self._tradable(hyp["asset_key"]):
                continue
            units.append({"name": f"watch:{hyp['asset_key']}:{hyp['family']}:{hyp['id'][:8]}", "source": "watchlist",
                          "tier": "live", "test": "mean", "members": [(hyp, 1.0, None)],
                          "evidence": {"fwd_status": "confirmed", "fwd_bars": w.get("fwd_bars"),
                                       "fwd_sharpe": w.get("fwd_sharpe"), "fwd_t": w.get("fwd_t"),
                                       "z_required": w.get("z_required"), "frozen_end": w.get("frozen_end")}})
        return units

    # ------------------------------------------------------ poids cibles
    def _bot_targets(self, hyp: dict, beta: float | None, now: float) -> dict:
        """Poids cibles décidés à la clôture de la dernière barre clôturée (mêmes fonctions que le
        backtest). `beta` (test alpha) : couverture contre le benchmark du test."""
        key = hyp["asset_key"]
        ds = self.cache.get(key)
        if ds is None or len(ds) < 2:
            raise ValueError("données indisponibles")
        tf = split_key(key)["timeframe"] or "1d"
        df = closed_bars(ds.df, TF_DELTA.get(tf), now)
        if len(df) < 2:
            raise ValueError("pas de barre clôturée")
        as_of = df.index[-1]
        if isinstance(ds, xsection.BasketDataset):
            idx = df.index
            sub = dataclasses.replace(ds, df=df, closes=ds.closes.loc[idx], opens=ds.opens.loc[idx],
                                      carry=None if ds.carry is None else ds.carry.loc[idx],
                                      aux={k: v.loc[idx] for k, v in (ds.aux or {}).items()})
            w = weights_for(hyp["family"], sub, hyp["params"])
            last = w.reindex(index=idx).iloc[-1].astype(float).fillna(0.0).clip(-1.0, 1.0)
            targets = {k: float(v) for k, v in last.items()}
            if beta:  # benchmark = panier équipondéré des membres cotés
                quoted = [k for k in sub.closes.columns if pd.notna(sub.closes[k].iloc[-1])]
                for k in quoted:
                    targets[k] = targets.get(k, 0.0) - beta / len(quoted)
            execution = self.s.execution
        else:
            leader = None
            if hyp.get("leader_key"):
                lds = self.cache.get(hyp["leader_key"])
                if lds is None:
                    raise ValueError(f"leader {hyp['leader_key']} indisponible")
                leader = lds.df
            sig = generate_signal(hyp["family"], df, hyp["params"], leader=leader)
            v = sig.iloc[-1]
            v = float(np.clip(v, -1.0, 1.0)) if pd.notna(v) else 0.0
            targets = {key: v - (beta or 0.0)}
            execution = ("close" if self.s.execution == "close" or uses_close_execution(hyp["family"], hyp["params"])
                         else "next_open")
        return {"as_of": as_of.isoformat(), "execution": execution,
                "targets": {k: round(v, 6) for k, v in targets.items() if abs(v) > 1e-9}}

    # ---------------------------------------------------------------- étape
    def bot_feed(self, should_stop: StopFn = _never) -> dict:
        cfg = self.s.bot
        stats = {"units": 0, "live": 0, "postpub": 0, "pilot": 0, "errors": 0, "changed": False}
        if not cfg.enabled:
            return stats
        now = self.clock()
        stale_after = pd.Timedelta(days=cfg.stale_days)
        units = []
        for u in self._bot_units():
            if should_stop():
                return stats
            targets: dict[str, float] = {}
            as_of, execs, errors = [], set(), []
            for hyp, weight, beta in u.pop("members"):
                try:
                    t = self._bot_targets(hyp, beta, now)
                except Exception as e:
                    errors.append(f"{hyp['asset_key']} {hyp['family']}: {type(e).__name__}: {e}")
                    continue
                as_of.append(t["as_of"])
                execs.add(t["execution"])
                for k, w in t["targets"].items():
                    targets[k] = targets.get(k, 0.0) + weight * w
            u.update(targets={k: round(v, 6) for k, v in sorted(targets.items()) if abs(v) > 1e-9},
                     as_of=max(as_of) if as_of else None, execution=sorted(execs), errors=errors)
            # une unité incomplète ne doit pas être tradée à moitié
            if errors:
                u["targets"] = {}
                stats["errors"] += 1
            u["stale"] = bool(u["as_of"] is None or pd.Timestamp(now, unit="s", tz="UTC")
                              - pd.Timestamp(u["as_of"]).tz_convert("UTC") > stale_after)
            units.append(u)
        allocate(units, cfg.live_scale, cfg.pilot_scale, cfg.postpub_scale, cfg.sizing, cfg.posterior_ref)
        book = aggregate([u for u in units if not u["stale"]])
        instruments = {k: {**split_key(k), "asset_class": self._asset_class(k), "weight": w} for k, w in book.items()}
        feed = {
            "schema": SCHEMA,
            "generated_at": pd.Timestamp(now, unit="s", tz="UTC").isoformat(),
            "methodology": self.store.get_kv("methodology"),
            "sizing": {"mode": cfg.sizing, "posterior_ref": cfg.posterior_ref},
            "rule": {"live": "confirmé sur barres postérieures au gel",
                     "postpub": f"pré-enregistrée soutenue après publication (Holm), taille ×{cfg.postpub_scale:g}",
                     "pilot": f"pré-enregistrée soutenue par l'historique (Holm), taille ×{cfg.pilot_scale:g}, "
                              f"coupée sous {-cfg.pilot_max_fwd_loss:.0%} forward"},
            "units": units,
            "book": instruments,
            "gross": round(sum(abs(i["weight"]) for i in instruments.values()), 6),
        }
        stats.update(units=len(units), live=sum(u["tier"] == "live" for u in units),
                     postpub=sum(u["tier"] == "postpub" for u in units),
                     pilot=sum(u["tier"] == "pilot" for u in units))
        sig = hashlib.sha1(json.dumps([[u["name"], u["tier"], u["as_of"], u["targets"]] for u in units],
                                      sort_keys=True).encode()).hexdigest()
        prev = self.store.get_kv(KV_KEY) or {}
        feed["signature"] = sig
        out = bot_dir(self.s.data_dir)
        _atomic_write(out / "signals.json", json.dumps(feed, indent=2, ensure_ascii=False, default=str))
        if prev.get("signature") != sig:
            stats["changed"] = True
            with open(out / "signals_history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"generated_at": feed["generated_at"], "signature": sig, "book": book,
                                    "units": [{k: u[k] for k in ("name", "tier", "as_of", "allocation", "targets")}
                                              for u in units]}, ensure_ascii=False, default=str) + "\n")
            prev_tiers = {u["name"]: u["tier"] for u in prev.get("units") or []}
            for u in units:
                if prev_tiers.get(u["name"]) != u["tier"]:
                    self.store.log_event("info", "bot", f"Bot : {u['name']} -> {u['tier']} "
                                                        f"(allocation {u['allocation']:.0%})")
            for name in set(prev_tiers) - {u["name"] for u in units}:
                self.store.log_event("warning", "bot", f"Bot : {name} retirée du flux")
        self.store.set_kv(KV_KEY, feed)
        return stats


def bot_report(store) -> dict:
    return store.get_kv(KV_KEY) or {}

