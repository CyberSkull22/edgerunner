"""Étapes « forward » du cycle : revalidation des edges, watchlist hors échantillon, paper trading."""

from __future__ import annotations

import dataclasses
from typing import Callable

import numpy as np
import pandas as pd

from . import engine, xsection
from .collector import TF_DELTA
from .evaluation import ann_sharpe, forward_metrics, watch_verdict
from .paper import BookState, closed_bars, paper_sharpe, paper_verdict, step_book
from .signals import FAMILIES, generate_signal, uses_close_execution

StopFn = Callable[[], bool]


def _never() -> bool:
    return False


class ForwardStages:
    """Mixin de `Pipeline` (voir `pipeline.py`)."""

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
            if res["verdict"] not in ("validated", "probation", "decayed"):
                stats["demoted"] += 1
            event = self.store.complete_hypothesis(hyp["id"], res, self.clock())
            self._record_cell(res)
            self._log_lifecycle(event, hyp, res)
            stats["revalidated"] += 1
        return stats

    # ------------------------------------------------- watchlist forward-only
    def watch_forward(self, should_stop: StopFn = _never) -> dict:
        """Vrai test hors échantillon des quasi-edges : remplit la watchlist avec les meilleurs
        recalés (DSR >= watchlist.min_dsr), figés à la fin des données qui ont servi à les
        sélectionner, puis les juge sur les seules barres arrivées APRÈS (cf. watch_verdict)."""
        cfg = self.s.watchlist
        stats = {"added": 0, "pruned": 0, "checked": 0, "confirmed": 0, "failed": 0, "expired": 0}
        if not cfg.enabled or cfg.max_size <= 0:
            return stats
        now = self.clock()
        stats["pruned"] = self.store.prune_watch_duplicates(now)
        if stats["pruned"]:
            self.store.log_event("info", "watch", f"Watchlist : {stats['pruned']} doublons de cellule écartés")
        floor = self.s.prior_weight(cfg.min_prior)
        allowed = {n for n, f in FAMILIES.items() if self.s.prior_weight(f.prior) >= floor}
        # Candidats entrés sous d'anciennes règles (actif devenu `role: signal`, famille sous
        # `min_prior`) : jamais jugés, ils sont écartés et rendent leur place et leur α.
        stale = [r["hyp_id"] for r in self.store.unjudged_watch()
                 if not self._tradable(r["asset_key"])
                 or (r["family"] not in allowed and r["verdict"] not in ("validated", "probation"))]
        if stale:
            stats["pruned"] += self.store.prune_watch(stale, now)
            self.store.log_event("info", "watch", f"Watchlist : {len(stale)} candidats écartés "
                                                  "(actif non tradable ou a priori trop faible), jamais jugés")
        free = cfg.max_size - self.store.watch_count("watching")
        if free > 0:
            cands = [c for c in self.store.watch_candidates(cfg.min_dsr, free * 2, families=allowed)
                     if self._tradable(c["asset_key"])]
            stats["added"] = self.store.add_watch(cands[:free], now)
        # Bonferroni pondéré par l'a priori : W = somme des poids de tous les candidats comptés
        weight = (lambda fam: self.s.prior_weight(FAMILIES[fam].prior) if fam in FAMILIES else 1.0) \
            if cfg.prior_weighted else (lambda fam: 1.0)
        total_w = sum(n * weight(f) for f, n in self.store.watch_family_counts().items()) or 1.0
        for row in self.store.watchlist(status="watching", limit=cfg.max_size * 2):
            if should_stop():
                break
            ds = self.cache.get(row["asset_key"])
            if ds is None:
                continue
            frozen = pd.Timestamp(row["frozen_end"])
            n_fwd = int((ds.df.index > frozen).sum())
            # rien de neuf à juger tant qu'aucun nouveau checkpoint n'est atteint
            if row["checked_at"] is not None and n_fwd // cfg.min_bars <= row["checkpoint"]:
                if n_fwd != row["fwd_bars"]:
                    self.store.update_watch(row["hyp_id"], now, fwd_bars=n_fwd)
                continue
            hyp = self.store.get_hypothesis(row["hyp_id"])
            if hyp is None:
                continue
            try:
                ds, bt = self.backtest_hypothesis(hyp)
            except Exception as e:
                self.store.log_event("warning", "watch", f"{row['hyp_id']}: {type(e).__name__}: {e}")
                continue
            if bt is None:
                continue
            mask = bt.returns.index > frozen
            fwd = bt.returns[mask].to_numpy()
            pos = np.abs(bt.positions[mask].to_numpy()) > 0
            holding = pos.sum() / max(int(bt.trade_events()[np.asarray(mask)].sum()), 1)
            v = watch_verdict(fwd, total_w / weight(row["family"]), cfg.min_bars, cfg.max_bars, cfg.alpha, holding)
            seg = fwd[: v["checkpoint"] * cfg.min_bars]
            fsr = ann_sharpe(seg, ds.ppy) if len(seg) > 5 else None
            final = v["status"] != "watching"
            self.store.update_watch(row["hyp_id"], now, status=v["status"], fwd_bars=v["fwd_bars"],
                                    fwd_sharpe=fsr, fwd_t=v["fwd_t"], z_required=v["z_required"],
                                    checkpoint=v["checkpoint"], decided_at=now if final else None)
            stats["checked"] += 1
            if final:
                stats[v["status"]] += 1
                t = v["fwd_t"] or 0.0
                msg = (f"{self._desc(hyp)} t={t:.2f} (exigé {v['z_required']:.2f}) sur "
                       f"{v['checkpoint'] * cfg.min_bars} barres forward")
                if v["status"] == "confirmed":
                    self.store.log_event("info", "watch", f"CONFIRMÉ hors échantillon: {msg}")
                else:
                    self.store.log_event("info", "watch", f"Watchlist {v['status']}: {msg}")
        return stats

    # ---------------------------------------------------------- paper trading
    def _paper_inputs(self, hyp: dict, anchor: tuple | None = None):
        """(close clôturé, signal, ppy, df) sur les seules barres terminées, ou None.

        Panier : le « prix » est la courbe de la stratégie (coûts et carry inclus) et le signal
        vaut 1 ; `anchor` = (dernière barre jouée, son niveau) recale la courbe pour que seules
        les barres NOUVELLES comptent (une révision passée ne crée aucun faux rendement)."""
        ds = self.cache.get(hyp["asset_key"])
        if ds is None or len(ds) < 2:
            return None
        asset = self.store.get_asset(hyp["asset_key"]) or {}
        df = closed_bars(ds.df, TF_DELTA.get(asset.get("timeframe") or "1d"), self.clock())
        if len(df) < 2:
            return None
        if isinstance(ds, xsection.BasketDataset):
            idx = df.index
            sub = dataclasses.replace(ds, df=df, closes=ds.closes.loc[idx], opens=ds.opens.loc[idx],
                                      carry=None if ds.carry is None else ds.carry.loc[idx],
                                      aux={k: v.loc[idx] for k, v in (ds.aux or {}).items()})
            bt = engine.backtest_hypothesis(hyp, sub, None, self.s, "basket")
            close = (1.0 + bt.returns).cumprod() * 100.0
            if anchor is not None:
                last_bar, level = anchor
                ref = close[close.index <= last_bar]
                if len(ref) and ref.iloc[-1] > 0:
                    close = close * (level / float(ref.iloc[-1]))
            synth = pd.DataFrame({"open": close, "close": close}, index=idx)
            return close, pd.Series(1.0, index=idx), ds.ppy, synth
        leader = None
        if hyp.get("leader_key"):
            lds = self.cache.get(hyp["leader_key"])
            leader = lds.df if lds is not None else None
        sig = generate_signal(hyp["family"], df, hyp["params"], leader=leader)
        return df["close"], sig, ds.ppy, df

    def _paper_exec(self, hyp: dict, df: pd.DataFrame) -> dict:
        """Mêmes conventions d'exécution et de coûts que le backtest."""
        if FAMILIES[hyp["family"]].basket:  # coûts, portage et carry déjà dans la courbe du panier
            return {"open_": None, "short_cost_annual_bps": 0.0}
        cls = self._asset_class(hyp["asset_key"])
        nxt = self.s.execution == "next_open" and not uses_close_execution(hyp["family"], hyp["params"])
        return {"open_": df["open"] if nxt else None, "short_cost_annual_bps": self.s.short_cost_for(cls),
                "fx_carry": df["carry"] if "carry" in df.columns else None}

    def paper_trade(self, should_stop: StopFn = _never) -> dict:
        """Étape paper : ouvre un portefeuille pour chaque edge validé vivant, puis joue
        les nouvelles barres clôturées de tous les portefeuilles ouverts."""
        cfg = self.s.paper
        stats = {"opened": 0, "advanced": 0, "bars": 0, "closed": 0, "pruned": 0}
        if not cfg.enabled:
            return stats
        now = self.clock()
        stats["pruned"] = self.store.prune_paper_duplicates(now)
        if stats["pruned"]:
            self.store.log_event("info", "paper", f"Paper : {stats['pruned']} doublons de cellule (probation) clos")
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
            cost_bps = 0.0 if FAMILIES[hyp["family"]].basket else self.s.cost_for(self._asset_class(hyp["asset_key"]))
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
            if (hyp is None or book["edge_status"] not in ("alive", "probation")
                    or (book["edge_deaths"] or 0) != book["edge_gen"]):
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
                inputs = self._paper_inputs(hyp, anchor=(last_bar, float(book["last_close"])))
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
            # pas de Sharpe avant `min_bars` : annualisé sur quelques barres, ce n'est que du bruit
            sharpe = (paper_sharpe(state.n_bars, state.sum_r, state.sum_r2, book["ppy"])
                      if state.n_bars >= cfg.min_bars else None)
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
