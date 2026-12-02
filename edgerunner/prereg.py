"""Piste confirmatoire pré-enregistrée.

La recherche exploratoire teste des millions de variantes : pour qu'un edge y survive au DSR
(sélection dans la cellule) puis au FDR global (~2 000 cellules), il lui faut un Sharpe net de
l'ordre de 1,8. Les primes documentées (momentum, trend, carry, low-vol) sont plutôt à 0,3-0,8 :
la recherche est structurellement aveugle à ce qui a le plus de chances d'exister.

Ici, rien n'est cherché. Une poignée d'hypothèses est fixée À L'AVANCE dans la config
(`preregistered`, paramètres canoniques de la littérature), chacune est UN test :

* **test historique** — sur les barres antérieures au gel (fin des données clôturées le jour où
  l'hypothèse a assez d'historique), calculé une fois. t-stat Newey-West unilatéral du rendement
  net moyen (`mean`) ou de l'alpha vs le benchmark (`alpha`). Holm au niveau `alpha_hist` sur
  TOUTES les hypothèses jamais déclarées (retirées comprises). Verdict : `supported`.
  Limite : la littérature qui a inspiré ces paramètres a vu une partie de ces années-là.
* **test forward** — sur les seules barres postérieures au gel, jugées à des checkpoints fixés
  d'avance. Moitié du risque `alpha_fwd` pour le portefeuille équipondéré de toutes les hypothèses
  actives (un seul test, le plus puissant), moitié en Bonferroni sur hypothèses × checkpoints.
  Verdict : `confirmed`. C'est le seul vrai hors-échantillon.

Une hypothèse `alpha` (long-only) est couverte de son bêta historique (estimé avant le gel) pour
le forward et le portefeuille : sinon le test mesurerait la hausse du marché.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from .collector import TF_DELTA
from .evaluation import alpha_tstat, ann_return, ann_sharpe, mean_tstat, newey_west_lags
from .paper import closed_bars

StopFn = Callable[[], bool]
FINAL = ("confirmed", "expired")


def _never() -> bool:
    return False


def prereg_id(h: dict) -> str:
    """Identité d'une hypothèse : ce qui est parié (actif, famille, paramètres, test), pas son nom.
    Modifier un paramètre crée donc une nouvelle hypothèse (et l'ancienne est retirée)."""
    payload = json.dumps([h["asset_key"], h["family"], h["params"], h.get("test", "mean")], sort_keys=True)
    return "pr_" + hashlib.sha1(payload.encode()).hexdigest()[:16]


def _active_slice(bt, end: pd.Timestamp | None = None):
    """(rendements, positions, événements, benchmark) jusqu'à `end` inclus, à partir de la
    première barre avec une position (la période de chauffe des signaux ne compte pas)."""
    idx = bt.returns.index
    keep = np.ones(len(idx), bool) if end is None else np.asarray(idx <= end)
    r = bt.returns.to_numpy()[keep]
    pos = bt.positions.to_numpy()[keep]
    ev = bt.trade_events()[keep]
    a = bt.asset_returns.to_numpy()[keep]
    active = np.nonzero(np.abs(pos) > 0)[0]
    if len(active) == 0:
        return r[:0], pos[:0], ev[:0], a[:0], idx[keep][:0]
    i = int(active[0])
    return r[i:], pos[i:], ev[i:], a[i:], idx[keep][i:]


def _holding(pos: np.ndarray, ev: np.ndarray) -> float:
    return float((np.abs(pos) > 0).sum() / max(int(np.asarray(ev, bool).sum()), 1))


def hist_test(bt, frozen_end: pd.Timestamp, test: str, ppy: float) -> dict:
    """Test historique d'une hypothèse, sur les barres <= gel."""
    r, pos, ev, a, idx = _active_slice(bt, frozen_end)
    n = len(r)
    out = {"hist_bars": int(n), "hist_start": idx[0].isoformat() if n else None,
           "hist_years": n / ppy if ppy else 0.0}
    if n < 20:
        return {**out, "hist_t": None, "hist_p": None, "hist_mean_t": None, "hist_alpha_t": None,
                "hist_sharpe": None, "hist_return": None, "hist_beta": 0.0}
    lags = newey_west_lags(n, _holding(pos, ev))
    mean_t = mean_tstat(r, lags)
    alpha_t = alpha_tstat(r, a, lags)
    va = float(np.var(a))
    beta = float(np.cov(r, a, ddof=0)[0, 1] / va) if va > 1e-18 else 0.0
    t = alpha_t if test == "alpha" else mean_t
    return {**out, "hist_t": float(t), "hist_p": float(1.0 - stats.norm.cdf(t)), "hist_mean_t": float(mean_t),
            "hist_alpha_t": float(alpha_t), "hist_sharpe": ann_sharpe(r, ppy), "hist_return": ann_return(r, ppy),
            "hist_beta": beta if test == "alpha" else 0.0}


def holm(pvals: list[float | None], m: int, alpha: float) -> list[bool]:
    """Holm-Bonferroni (contrôle du FWER) ; ``m`` = hypothèses jamais déclarées (une hypothèse
    sans p-value compte comme p = 1). Rejet de p_(k) tant que p_(k) <= alpha / (m - k)."""
    m = max(int(m), len([p for p in pvals if p is not None]), 1)
    order = sorted((p, i) for i, p in enumerate(pvals) if p is not None and np.isfinite(p))
    out = [False] * len(pvals)
    for k, (p, i) in enumerate(order):
        if p > alpha / (m - k):
            break
        out[i] = True
    return out


def z_bonferroni(alpha: float, m: int) -> float:
    return float(stats.norm.ppf(1.0 - alpha / max(int(m), 1)))


def detectable_sharpe(z: float, years: float) -> float | None:
    """Sharpe annuel détecté une fois sur deux : t ≈ S·√années doit atteindre z."""
    return float(z / math.sqrt(years)) if years and years > 0 else None


def forward_verdict(r: np.ndarray, min_bars: int, max_bars: int, z: float, holding: float = 1.0) -> dict:
    """Jugement aux seuls checkpoints k·min_bars (k = 1..K), sur exactement les k·min_bars
    premières barres forward : le nombre de regards est fixé d'avance. Pas d'échec anticipé :
    un edge de Sharpe 0,7 a une chance sur quatre d'être négatif après un an."""
    r = np.asarray(r, float)
    n_looks = max(1, max_bars // min_bars)
    k = min(len(r) // min_bars, n_looks)
    out = {"fwd_bars": int(len(r)), "checkpoint": int(k), "z_required": float(z), "fwd_t": None,
           "fwd_status": "watching"}
    if k == 0:
        return out
    seg = r[: k * min_bars]
    t = mean_tstat(seg, newey_west_lags(len(seg), holding))
    out["fwd_t"] = float(t)
    if t >= z:
        out["fwd_status"] = "confirmed"
    elif k >= n_looks:
        out["fwd_status"] = "expired"
    return out


def portfolio_returns(members: dict[str, tuple[pd.Series, pd.Timestamp]]) -> pd.Series:
    """Portefeuille équipondéré : à chaque date, capital réparti entre les hypothèses dont le
    forward a commencé (date > gel). Un marché fermé ce jour-là compte pour 0, pas pour absent."""
    cols = {k: s for k, (s, _) in members.items() if len(s)}
    if not cols:
        return pd.Series(dtype=float)
    df = pd.concat(cols, axis=1).sort_index()
    for k, (_, frozen) in members.items():
        if k in df:
            started = df.index > frozen
            df.loc[started, k] = df.loc[started, k].fillna(0.0)
    n = df.notna().sum(axis=1)
    out = df.fillna(0.0).sum(axis=1) / n.replace(0, np.nan)
    return out[n > 0]


class PreregStage:
    """Mixin de `Pipeline` (voir `pipeline.py`)."""

    def prereg_specs(self) -> list[dict]:
        return [{**h, "id": prereg_id(h)} for h in self.s.preregistered]

    def prereg_step(self, should_stop: StopFn = _never) -> dict:
        cfg = self.s.prereg
        stats_ = {"registered": 0, "checked": 0, "confirmed": 0, "expired": 0}
        if not cfg.enabled:
            return stats_
        now = self.clock()
        sync = self.store.sync_prereg(self.prereg_specs(), now)
        for kind, label in (("declared", "déclarée"), ("withdrawn", "retirée (compte toujours dans la correction)"),
                            ("restored", "réactivée")):
            for name in sync[kind]:
                self.store.log_event("info", "prereg", f"Hypothèse pré-enregistrée {label} : {name}")
        m = self.store.prereg_declared()
        n_looks = max(1, cfg.fwd_max_bars // cfg.fwd_min_bars)
        z_ind = z_bonferroni(cfg.alpha_fwd / 2, m * n_looks)
        z_pf = z_bonferroni(cfg.alpha_fwd / 2, n_looks)
        self.store.set_kv("prereg_meta", {
            "m": m, "alpha_hist": cfg.alpha_hist, "alpha_fwd": cfg.alpha_fwd, "n_looks": n_looks,
            "fwd_min_bars": cfg.fwd_min_bars, "fwd_max_bars": cfg.fwd_max_bars, "z_ind": z_ind, "z_pf": z_pf,
            "z_hist": z_bonferroni(cfg.alpha_hist, m), "min_hist_bars": cfg.min_hist_bars})

        todo = []
        for row in self.store.prereg_rows("active"):
            ds = self.cache.get(row["asset_key"])
            if ds is None or len(ds) < 2:
                continue
            tf = row["asset_key"].rsplit(":", 1)[-1]
            closed = closed_bars(ds.df, TF_DELTA.get(tf), now)
            if len(closed):
                todo.append((row, closed.index[-1]))
        pf_prev = self.store.get_kv("prereg_portfolio") or {}
        stale = any(row["last_bar"] != last.isoformat() for row, last in todo)
        if not stale and pf_prev.get("m") == m:
            return stats_

        members: dict[str, tuple[pd.Series, pd.Timestamp]] = {}
        for row, last in todo:
            if should_stop():
                return stats_
            hyp = {"id": row["id"], "asset_key": row["asset_key"], "family": row["family"], "params": row["params"]}
            try:
                ds, bt = self.backtest_hypothesis(hyp)
            except Exception as e:
                self.store.log_event("warning", "prereg", f"{row['name']}: {type(e).__name__}: {e}")
                continue
            if bt is None:
                continue
            if row["frozen_end"] is None:  # gel : première fois qu'il y a assez d'historique
                h = hist_test(bt, last, row["test"], ds.ppy)
                if h["hist_bars"] < cfg.min_hist_bars:  # pas encore assez d'historique : on attend
                    self.store.update_prereg(row["id"], last_bar=last.isoformat(), checked_at=now)
                    continue
                self.store.update_prereg(row["id"], registered_at=now, frozen_end=last.isoformat(),
                                         last_bar=last.isoformat(), fwd_status="watching", checked_at=now, **h)
                row.update(h, frozen_end=last.isoformat(), fwd_status="watching")
                stats_["registered"] += 1
                t = h["hist_t"] or 0.0
                self.store.log_event("info", "prereg", f"Pré-enregistrée gelée : {row['name']} au {last.date()} — "
                                                       f"historique {h['hist_years']:.1f} ans, t={t:.2f}, "
                                                       f"Sharpe={h['hist_sharpe'] or 0:.2f}")
            frozen = pd.Timestamp(row["frozen_end"])
            ret = bt.returns
            seg = (ret.index > frozen) & (ret.index <= last)
            r = ret[seg]
            if row["test"] == "alpha":  # couverture du bêta estimé AVANT le gel
                r = r - float(row.get("hist_beta") or 0.0) * bt.asset_returns[seg]
            members[row["id"]] = (r, frozen)
            pos = bt.positions[seg].to_numpy()
            holding = _holding(pos, bt.trade_events()[np.asarray(seg)])
            fields = {"last_bar": last.isoformat(), "checked_at": now, "fwd_bars": int(len(r)),
                      "fwd_sharpe": ann_sharpe(r.to_numpy(), ds.ppy) if len(r) > 5 else None,
                      "fwd_return": float(np.prod(1.0 + r.to_numpy()) - 1.0)}
            if row["fwd_status"] not in FINAL:
                v = forward_verdict(r.to_numpy(), cfg.fwd_min_bars, cfg.fwd_max_bars, z_ind, holding)
                if v["checkpoint"] > (row["checkpoint"] or 0):
                    fields.update(fwd_t=v["fwd_t"], z_required=v["z_required"], checkpoint=v["checkpoint"],
                                  fwd_status=v["fwd_status"])
                    stats_["checked"] += 1
                    if v["fwd_status"] in FINAL:
                        fields["decided_at"] = now
                        stats_[v["fwd_status"]] += 1
                        word = "CONFIRMÉE hors échantillon" if v["fwd_status"] == "confirmed" else "expirée"
                        self.store.log_event("info", "prereg", f"Pré-enregistrée {word} : {row['name']} "
                                                               f"t={v['fwd_t']:.2f} (exigé {z_ind:.2f}) sur "
                                                               f"{v['checkpoint'] * cfg.fwd_min_bars} barres forward")
            self.store.update_prereg(row["id"], **fields)
        self._prereg_portfolio(members, pf_prev, m, n_looks, z_pf, now)
        return stats_

    def _prereg_portfolio(self, members, prev: dict, m: int, n_looks: int, z: float, now: float) -> None:
        cfg = self.s.prereg
        pr = portfolio_returns(members)
        x = pr.to_numpy()
        out = {"m": m, "members": len(members), "bars": int(len(x)), "z_required": z, "checked_at": now,
               "start": pr.index[0].isoformat() if len(pr) else None,
               "sharpe": ann_sharpe(x, 252.0) if len(x) > 5 else None,
               "total_return": float(np.prod(1.0 + x) - 1.0) if len(x) else 0.0,
               "status": prev.get("status", "watching"), "checkpoint": prev.get("checkpoint", 0),
               "t": prev.get("t"), "decided_at": prev.get("decided_at")}
        if out["status"] not in FINAL:
            v = forward_verdict(x, cfg.fwd_min_bars, cfg.fwd_max_bars, z)
            if v["checkpoint"] > (out["checkpoint"] or 0):
                out.update(status=v["fwd_status"], checkpoint=v["checkpoint"], t=v["fwd_t"])
                if v["fwd_status"] in FINAL:
                    out["decided_at"] = now
                    self.store.log_event("info", "prereg", f"Portefeuille pré-enregistré {v['fwd_status']} : "
                                                           f"t={v['fwd_t']:.2f} (exigé {z:.2f})")
        self.store.set_kv("prereg_portfolio", out)


def prereg_report(store) -> dict:
    """Verdicts courants : Holm historique (recalculé : il dépend de m), forward, portefeuille."""
    meta = store.get_kv("prereg_meta") or {}
    rows = store.prereg_rows()
    m = max(store.prereg_declared(), 1)
    alpha = float(meta.get("alpha_hist", 0.05))
    rej = holm([r["hist_p"] for r in rows], m, alpha)
    z_hist = z_bonferroni(alpha, m)
    out = []
    for r, ok in zip(rows, rej):
        verdict = "waiting" if r["frozen_end"] is None else ("supported" if ok else "not_supported")
        out.append({**r, "hist_verdict": verdict, "hist_detectable_sharpe": detectable_sharpe(z_hist, r.get("hist_years"))})
    years_fwd = float(meta.get("fwd_max_bars", 1260)) / 252.0
    return {
        "meta": meta, "declared": m,
        "counts": {"active": sum(r["status"] == "active" for r in rows),
                   "registered": sum(r["frozen_end"] is not None for r in rows),
                   "supported": sum(r["hist_verdict"] == "supported" for r in out),
                   "confirmed": sum(r["fwd_status"] == "confirmed" for r in rows)},
        "hypotheses": out,
        "portfolio": store.get_kv("prereg_portfolio"),
        "fwd_detectable_sharpe": {
            "individual": detectable_sharpe(float(meta["z_ind"]), years_fwd) if "z_ind" in meta else None,
            "portfolio": detectable_sharpe(float(meta["z_pf"]), years_fwd) if "z_pf" in meta else None},
    }
