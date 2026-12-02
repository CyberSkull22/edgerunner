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

from .backtest import run_backtest
from .collector import TF_DELTA
from .evaluation import alpha_tstat, ann_return, ann_sharpe, mean_tstat, newey_west_lags
from .paper import closed_bars
from .signals import FAMILIES, POOLED, _member_frame, generate_signal

StopFn = Callable[[], bool]
FINAL = ("confirmed", "expired")


def eb_shrink(sharpes, years) -> dict:
    """Shrinkage empirique (James-Stein / Bayes empirique) des Sharpe annuels d'une même famille
    sur plusieurs actifs, vers leur moyenne. Erreur standard d'un Sharpe annuel ≈ 1/√années.
    tau² = dispersion VRAIE entre actifs = variance observée - bruit moyen (bornée à 0) : si la
    dispersion n'excède pas le bruit, tous les actifs sont ramenés à la moyenne de la famille.
    Informatif : les actifs sont corrélés, la moyenne n'est donc pas un test (c'est le rôle du
    portefeuille groupé, testé une seule fois)."""
    s = np.asarray(sharpes, float)
    y = np.asarray(years, float)
    ok = np.isfinite(s) & (y > 0)
    s, y = s[ok], y[ok]
    if len(s) == 0:
        return {"n": 0, "mu": None, "tau": None, "shrink": None, "raw": [], "shrunk": []}
    se2 = 1.0 / y
    w = 1.0 / se2
    mu = float(np.sum(w * s) / np.sum(w))
    tau2 = max(0.0, float(np.var(s, ddof=1)) - float(np.mean(se2))) if len(s) > 1 else 0.0
    b = tau2 / (tau2 + se2)
    shrunk = mu + b * (s - mu)
    return {"n": int(len(s)), "mu": mu, "tau": math.sqrt(tau2), "shrink": float(1.0 - np.mean(b)),
            "raw": [float(v) for v in s], "shrunk": [float(v) for v in shrunk]}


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


def window_portfolio(members: dict[str, tuple[pd.Series, pd.Timestamp | None, pd.Timestamp | None]]) -> pd.Series:
    """Portefeuille équipondéré : à chaque date, capital réparti entre les membres dont la fenêtre
    [début, fin] contient la date. Un marché fermé ce jour-là compte pour 0, pas pour absent."""
    cols = {k: s for k, (s, _, _) in members.items() if len(s)}
    if not cols:
        return pd.Series(dtype=float)
    df = pd.concat(cols, axis=1).sort_index()
    for k, (_, start, end) in members.items():
        if k not in df:
            continue
        inside = np.ones(len(df), bool)
        if start is not None:
            inside &= np.asarray(df.index >= start)
        if end is not None:
            inside &= np.asarray(df.index <= end)
        col = df[k].copy()
        col[inside] = col[inside].fillna(0.0)
        col[~inside] = np.nan
        df[k] = col
    n = df.notna().sum(axis=1)
    out = (df.fillna(0.0).sum(axis=1) / n.replace(0, np.nan))[n > 0]
    # Calendrier en jours ouvrés : les rendements du week-end (crypto) sont composés dans le jour
    # ouvré suivant. Sinon le portefeuille aurait ~365 barres par an, et Sharpe annualisé (252),
    # durée et checkpoints seraient faux dès qu'un membre cote 7 j / 7.
    idx = out.index
    wd = np.asarray(idx.weekday)
    day = idx.normalize() + pd.to_timedelta(np.where(wd >= 5, 7 - wd, 0), unit="D")
    return (1.0 + out).groupby(day).prod() - 1.0


def portfolio_returns(members: dict[str, tuple[pd.Series, pd.Timestamp]]) -> pd.Series:
    """Portefeuille forward : chaque membre compte à partir du lendemain de son gel (date > gel)."""
    return window_portfolio({k: (s, frozen + pd.Timedelta(microseconds=1), None)
                             for k, (s, frozen) in members.items()})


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
            "z_hist": z_bonferroni(cfg.alpha_hist, m + 1), "min_hist_bars": cfg.min_hist_bars})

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
        need_hist_pf = self.store.get_kv("prereg_portfolio_hist") is None
        hist_members: dict[str, tuple[pd.Series, pd.Timestamp, pd.Timestamp]] = {}
        holdings: list[float] = []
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
                if row["family"] == POOLED:
                    self._pooled_shrinkage(row, ds, last)
                t = h["hist_t"] or 0.0
                self.store.log_event("info", "prereg", f"Pré-enregistrée gelée : {row['name']} au {last.date()} — "
                                                       f"historique {h['hist_years']:.1f} ans, t={t:.2f}, "
                                                       f"Sharpe={h['hist_sharpe'] or 0:.2f}")
            frozen = pd.Timestamp(row["frozen_end"])
            if need_hist_pf:  # historique de la stratégie (couverte du bêta pour un test alpha)
                hr, hpos, hev, ha, hidx = _active_slice(bt, frozen)
                if len(hr):
                    hr = hr - float(row.get("hist_beta") or 0.0) * ha
                    hist_members[row["name"]] = (pd.Series(hr, hidx), hidx[0], frozen)
                    holdings.append(_holding(hpos, hev))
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
        active = self.store.prereg_rows("active")
        all_frozen = bool(active) and all(r["frozen_end"] is not None for r in active)
        if need_hist_pf and all_frozen and len(hist_members) == len(active):
            self._prereg_portfolio_hist(hist_members, holdings, now)
        return stats_

    def _pooled_shrinkage(self, row: dict, ds, frozen: pd.Timestamp) -> None:
        """Famille groupée : Sharpe historique de la famille de base sur CHAQUE membre (barres <=
        gel, mêmes coûts et exécution), puis shrinkage empirique vers la moyenne de la famille."""
        base = row["params"]["base"]
        sub = {k: v for k, v in row["params"].items() if k != "base"}
        nxt = self.s.execution == "next_open" and not FAMILIES[base].calendar
        names, srs, yrs = [], [], []
        for k in ds.closes.columns:
            m = _member_frame(ds, k)
            if len(m) < 50:
                continue
            cls = ds.classes.get(k, "default")
            bt = run_backtest(m["close"], generate_signal(base, m, sub), self.s.cost_for(cls),
                              open_=m["open"] if nxt else None, short_cost_annual_bps=self.s.short_cost_for(cls),
                              ppy=ds.ppy)
            r, *_ = _active_slice(bt, frozen)
            if len(r) < 50:
                continue
            names.append(k)
            srs.append(ann_sharpe(r, ds.ppy))
            yrs.append(len(r) / ds.ppy)
        res = eb_shrink(srs, yrs)
        res["members"] = names
        allres = self.store.get_kv("prereg_shrinkage") or {}
        allres[row["name"]] = res
        self.store.set_kv("prereg_shrinkage", allres)

    def _prereg_portfolio_hist(self, members: dict, holdings: list[float], now: float) -> None:
        """Test historique du portefeuille équipondéré de toutes les hypothèses actives, une seule
        fois (dès qu'elles sont toutes gelées), chaque membre jusqu'à son propre gel. C'est un test
        de plus dans la famille de Holm (m + 1), prévu d'avance : la diversification entre primes
        peu corrélées donne au portefeuille un Sharpe supérieur à celui de chaque membre."""
        pr = window_portfolio(members)
        x = pr.to_numpy()
        if len(x) < 20:
            return
        t = mean_tstat(x, newey_west_lags(len(x), float(np.mean(holdings)) if holdings else 1.0))
        out = {"members": sorted(members), "bars": int(len(x)), "start": pr.index[0].isoformat(),
               "end": pr.index[-1].isoformat(), "years": len(x) / 252.0, "sharpe": ann_sharpe(x, 252.0),
               "ann_return": ann_return(x, 252.0), "t": float(t), "p": float(1.0 - stats.norm.cdf(t)),
               "computed_at": now}
        self.store.set_kv("prereg_portfolio_hist", out)
        self.store.log_event("info", "prereg", f"Portefeuille pré-enregistré, historique ({len(members)} membres, "
                                               f"{out['years']:.1f} ans) : Sharpe={out['sharpe']:.2f} t={t:.2f}")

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
    pf_hist = store.get_kv("prereg_portfolio_hist")
    # famille de Holm : toutes les hypothèses jamais déclarées + le test du portefeuille (prévu d'avance)
    rej = holm([r["hist_p"] for r in rows] + [pf_hist["p"] if pf_hist else None], m + 1, alpha)
    if pf_hist:
        pf_hist = {**pf_hist, "verdict": "supported" if rej[-1] else "not_supported"}
    rej = rej[:-1]
    z_hist = z_bonferroni(alpha, m + 1)
    out = []
    for r, ok in zip(rows, rej):
        verdict = "waiting" if r["frozen_end"] is None else ("supported" if ok else "not_supported")
        out.append({**r, "hist_verdict": verdict, "hist_detectable_sharpe": detectable_sharpe(z_hist, r.get("hist_years"))})
    years_fwd = float(meta.get("fwd_max_bars", 1260)) / 252.0
    return {
        "meta": meta, "declared": m, "holm_m": m + 1,
        "counts": {"active": sum(r["status"] == "active" for r in rows),
                   "registered": sum(r["frozen_end"] is not None for r in rows),
                   "supported": sum(r["hist_verdict"] == "supported" for r in out),
                   "confirmed": sum(r["fwd_status"] == "confirmed" for r in rows)},
        "hypotheses": out,
        "portfolio": store.get_kv("prereg_portfolio"),
        "portfolio_hist": pf_hist,
        "shrinkage": store.get_kv("prereg_shrinkage") or {},
        "fwd_detectable_sharpe": {
            "individual": detectable_sharpe(float(meta["z_ind"]), years_fwd) if "z_ind" in meta else None,
            "portfolio": detectable_sharpe(float(meta["z_pf"]), years_fwd) if "z_pf" in meta else None},
    }
