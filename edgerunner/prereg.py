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
* **test post-publication** — sur les barres entre la publication de l'article qui a fixé les
  paramètres (`published`) et le gel : l'auteur ne les a jamais vues, c'est donc un
  hors-échantillon pour les PARAMÈTRES (McLean & Pontiff 2016). Calculé une fois, Holm au niveau
  `alpha_hist` sur toutes les hypothèses jamais déclarées + le portefeuille. Verdict : `supported`.
  Limite : le CHOIX des primes est fait aujourd'hui, en sachant lesquelles ont survécu ; Holm
  sur tout ce qui a été déclaré (échecs compris) en limite l'effet sans l'annuler.
* **test forward** — sur les seules barres postérieures au gel, jugées à des checkpoints fixés
  d'avance. Moitié du risque `alpha_fwd` pour le portefeuille équipondéré de toutes les hypothèses
  actives (un seul test, le plus puissant), moitié en Bonferroni entre hypothèses ; seuil
  séquentiel de Pocock entre checkpoints. Verdict : `confirmed`. Le seul vrai hors-échantillon.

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
from .evaluation import (
    alpha_tstat,
    ann_return,
    ann_sharpe,
    mean_tstat,
    newey_west_lags,
    z_sequential,
)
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
    ident = [h["asset_key"], h["family"], h["params"], h.get("test", "mean")]
    if h.get("discovered"):  # une découverte n'est pas le même pari qu'une hypothèse a priori
        ident.append({"discovered": h["discovered"]})
    payload = json.dumps(ident, sort_keys=True)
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


def hist_test(bt, frozen_end: pd.Timestamp, test: str, ppy: float, start: pd.Timestamp | None = None) -> dict:
    """Test historique d'une hypothèse, sur les barres <= gel (et > `start` si donné)."""
    r, pos, ev, a, idx = _active_slice(bt, frozen_end)
    if start is not None:
        keep = np.asarray(idx > start)
        r, pos, ev, a, idx = r[keep], pos[keep], ev[keep], a[keep], idx[keep]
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


def pub_test(bt, published: pd.Timestamp, frozen_end: pd.Timestamp, test: str, ppy: float) -> dict:
    """Test post-publication : barres > publication et <= gel, même statistique que l'historique.
    Le bêta d'un test alpha est celui de la fenêtre (le forward garde le bêta historique)."""
    h = hist_test(bt, frozen_end, test, ppy, start=published)
    return {"pub_bars": h["hist_bars"], "pub_years": h["hist_years"], "pub_t": h["hist_t"], "pub_p": h["hist_p"],
            "pub_sharpe": h["hist_sharpe"], "pub_return": h["hist_return"]}


def parse_published(v) -> pd.Timestamp | None:
    """'2012', '2012-05' ou '2012-05-01' -> premier jour de la période, en UTC."""
    if v in (None, ""):
        return None
    t = pd.Timestamp(str(v))
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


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


# Thème économique d'une famille : a priori du Sharpe (cf. PreregSettings.prior_sharpe)
THEMES = {"xs_momentum": "momentum", "tsmom": "trend", "xs_trend": "trend", "xs_trend_blend": "trend",
          "trend_low_vol": "trend", "sma_cross": "trend", "xs_carry": "carry", "xs_funding_carry": "carry",
          "xs_lowvol": "lowvol", "xs_valmom": "value", "turn_of_month": "seasonality",
          "month_of_year": "seasonality", "day_of_week": "seasonality"}


def theme_of(row: dict) -> str:
    if row.get("theme"):
        return str(row["theme"])
    fam = row.get("family")
    if fam == POOLED:
        fam = (row.get("params") or {}).get("base")
    return THEMES.get(fam, "default")


def posterior_sharpe(prior_mu: float, prior_sd: float, obs: list[tuple[float | None, float | None]]) -> dict:
    """A posteriori normal-normal du Sharpe annuel. Chaque observation (Sharpe, années) a une
    variance ≈ 1/années (erreur standard d'un Sharpe annuel). Observations indépendantes
    (segments disjoints). Retourne moyenne, écart-type et P(Sharpe > 0)."""
    prec = 1.0 / prior_sd ** 2
    num = prior_mu * prec
    for sr, yrs in obs:
        if sr is None or yrs is None or not np.isfinite(sr) or yrs <= 0:
            continue
        prec += float(yrs)
        num += float(sr) * float(yrs)
    mean, sd = num / prec, 1.0 / math.sqrt(prec)
    return {"mean": float(mean), "sd": float(sd), "p_pos": float(stats.norm.cdf(mean / sd))}


def effect(t, years) -> float | None:
    """Sharpe annuel implicite d'un test : t / √années."""
    if t is None or not years or years <= 0:
        return None
    return float(t) / math.sqrt(float(years))


def split_prepub(hist_sr, hist_years, pub_sr, pub_years) -> tuple[float | None, float]:
    """Sharpe et durée de la partie de l'historique ANTÉRIEURE à la publication (segment vu par
    l'auteur), déduits de l'historique complet et du segment post-publication (t additifs)."""
    if hist_sr is None or not hist_years:
        return None, 0.0
    if pub_sr is None or not pub_years:
        return float(hist_sr), float(hist_years)
    yp = float(hist_years) - float(pub_years)
    if yp <= 0.5:
        return None, 0.0
    return (float(hist_sr) * float(hist_years) - float(pub_sr) * float(pub_years)) / yp, yp


def block_z(r: np.ndarray, vol: float | None, block: int = 21) -> np.ndarray:
    """Rendements forward agrégés par blocs de `block` barres, standardisés par la vol par barre
    estimée AVANT le gel : ~N(μ, 1) par bloc si la vol historique est juste. L'agrégation absorbe
    l'autocorrélation d'une position tenue plusieurs barres."""
    r = np.asarray(r, float)
    k = len(r) // block
    if k == 0 or not vol or vol <= 0:
        return np.zeros(0)
    sums = r[: k * block].reshape(k, block).sum(axis=1)
    return sums / (float(vol) * math.sqrt(block))


def mixture_evalue(x: np.ndarray, rho: float = 0.15) -> float:
    """e-value à tout instant (Robbins, mélange demi-normal sur la dérive >= 0) contre
    H0 : « moyenne des x <= 0 », pour des x ~ sous-gaussiens de variance 1. E_n est une
    sur-martingale sous H0 : P(sup_n E_n >= 1/α) <= α (Ville), quel que soit le nombre de regards.
    Hypothèse forte : variance connue (vol historique) et queues sous-gaussiennes ; c'est un
    indicateur de surveillance, pas le test de confirmation."""
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return 1.0
    s = float(x.sum())
    v = 1.0 + n * rho * rho
    log_e = math.log(2.0) - 0.5 * math.log(v) + rho * rho * s * s / (2.0 * v) + stats.norm.logcdf(rho * s / math.sqrt(v))
    return float(math.exp(min(log_e, 700.0)))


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


def window_portfolio(members: dict[str, tuple[pd.Series, pd.Timestamp | None, pd.Timestamp | None]],
                     weights: dict[str, float] | None = None) -> pd.Series:
    """Portefeuille : à chaque date, capital réparti entre les membres dont la fenêtre [début, fin]
    contient la date, à poids égaux ou proportionnels à `weights` (renormalisés parmi les membres
    présents). Un marché fermé ce jour-là compte pour 0, pas pour absent."""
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
    if weights:
        w = pd.Series({k: float(weights.get(k, 0.0)) for k in df.columns})
        present = df.notna().mul(w, axis=1)
        tot = present.sum(axis=1)
        out = (df.fillna(0.0).mul(w, axis=1).sum(axis=1) / tot.replace(0, np.nan))[tot > 0]
    else:
        n = df.notna().sum(axis=1)
        out = (df.fillna(0.0).sum(axis=1) / n.replace(0, np.nan))[n > 0]
    # Calendrier en jours ouvrés : les rendements du week-end (crypto) sont composés dans le jour
    # ouvré suivant. Sinon le portefeuille aurait ~365 barres par an, et Sharpe annualisé (252),
    # durée et checkpoints seraient faux dès qu'un membre cote 7 j / 7.
    idx = out.index
    wd = np.asarray(idx.weekday)
    day = idx.normalize() + pd.to_timedelta(np.where(wd >= 5, 7 - wd, 0), unit="D")
    return (1.0 + out).groupby(day).prod() - 1.0


def portfolio_returns(members: dict[str, tuple[pd.Series, pd.Timestamp]],
                      weights: dict[str, float] | None = None) -> pd.Series:
    """Portefeuille forward : chaque membre compte à partir du lendemain de son gel (date > gel)."""
    return window_portfolio({k: (s, frozen + pd.Timedelta(microseconds=1), None)
                             for k, (s, frozen) in members.items()}, weights)


def inv_vol_weights(vols: dict[str, float | None]) -> dict[str, float]:
    """Poids ∝ 1/vol historique (vol inconnue ou nulle : poids de la vol médiane)."""
    ok = [v for v in vols.values() if v and v > 0]
    med = float(np.median(ok)) if ok else 1.0
    return {k: 1.0 / (v if v and v > 0 else med) for k, v in vols.items()}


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
        specs = {h["id"]: h for h in self.prereg_specs()}
        sync = self.store.sync_prereg(list(specs.values()), now)
        for kind, label in (("declared", "déclarée"), ("withdrawn", "retirée (compte toujours dans la correction)"),
                            ("restored", "réactivée")):
            for name in sync[kind]:
                self.store.log_event("info", "prereg", f"Hypothèse pré-enregistrée {label} : {name}")
        m = self.store.prereg_declared()
        n_looks = max(1, cfg.fwd_max_bars // cfg.fwd_min_bars)
        rules = self._prereg_fwd_rules(now)
        a = cfg.alpha_fwd
        graph = rules["procedure"] == "graph"
        # Bonferroni entre hypothèses, Pocock entre checkpoints : moitié portefeuille, moitié individuel.
        # Procédure graphique : un portefeuille confirmé recycle son α vers les hypothèses (α/m chacune),
        # une hypothèse confirmée recycle le sien vers le portefeuille.
        z_ind = z_sequential(a / 2 / max(m, 1), n_looks)
        z_ind_boost = z_sequential(a / max(m, 1), n_looks) if graph else z_ind
        z_pf = z_sequential(a / 2, n_looks)
        self.store.set_kv("prereg_meta", {
            "m": m, "alpha_hist": cfg.alpha_hist, "alpha_fwd": cfg.alpha_fwd, "n_looks": n_looks,
            "fwd_min_bars": cfg.fwd_min_bars, "fwd_max_bars": cfg.fwd_max_bars, "z_ind": z_ind, "z_pf": z_pf,
            "z_ind_boost": z_ind_boost,
            "z_hist": z_bonferroni(cfg.alpha_hist, m + 1), "min_hist_bars": cfg.min_hist_bars,
            "fwd_procedure": rules["procedure"], "fwd_weighting": rules["weighting"],
            "prior_sharpe": dict(cfg.prior_sharpe), "prior_sd": cfg.prior_sd, "e_alpha": cfg.e_alpha,
            "prepub_haircut": cfg.prepub_haircut})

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
        pub_pending = any(r["frozen_end"] and r["pub_status"] is None and r.get("published")
                          for r, _ in todo) or (self.store.get_kv("prereg_portfolio_pub") is None
                                                and any(r.get("published") for r, _ in todo))
        vol_pending = any(r["frozen_end"] and r.get("hist_vol") is None for r, _ in todo)
        if not stale and not pub_pending and not vol_pending and pf_prev.get("m") == m:
            return stats_

        def twin(row) -> bool:  # même pari qu'une autre hypothèse (jumelle tradable) : compté une fois
            return bool((specs.get(row["id"]) or {}).get("trade_as"))

        members: dict[str, tuple[pd.Series, pd.Timestamp]] = {}
        vols: dict[str, float | None] = {}
        need_hist_pf = self.store.get_kv("prereg_portfolio_hist") is None
        need_pub_pf = self.store.get_kv("prereg_portfolio_pub") is None
        hist_members: dict[str, tuple[pd.Series, pd.Timestamp, pd.Timestamp]] = {}
        pub_members: dict[str, tuple[pd.Series, pd.Timestamp, pd.Timestamp]] = {}
        holdings: list[float] = []
        pub_holdings: list[float] = []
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
            beta = float(row.get("hist_beta") or 0.0)
            if row.get("hist_vol") is None:  # vol par barre de la stratégie (couverte), barres <= gel
                hr, *_rest, ha, _hidx = _active_slice(bt, frozen)
                x = hr - beta * ha if row["test"] == "alpha" else hr
                vol = float(np.std(x, ddof=1)) if len(x) > 20 else None
                self.store.update_prereg(row["id"], hist_vol=vol)
                row["hist_vol"] = vol
            pub = parse_published(row.get("published"))
            if pub is not None and row["pub_status"] is None:  # calculé une fois, jamais réécrit
                p_ = pub_test(bt, pub, frozen, row["test"], ds.ppy)
                status = "computed" if p_["pub_t"] is not None else "too_short"
                self.store.update_prereg(row["id"], pub_status=status, **p_)
                row.update(p_, pub_status=status)
                self.store.log_event("info", "prereg", f"Post-publication : {row['name']} depuis {pub.date()} — "
                                                       f"{p_['pub_years']:.1f} ans, t={p_['pub_t'] or 0:.2f}, "
                                                       f"Sharpe={p_['pub_sharpe'] or 0:.2f}")
            if need_pub_pf and pub is not None and not twin(row):
                pr_, ppos, pev, pa, pidx = _active_slice(bt, frozen)
                keep = np.asarray(pidx > pub)
                if keep.any():
                    pr_ = pr_[keep] - beta * pa[keep]
                    pub_members[row["name"]] = (pd.Series(pr_, pidx[keep]), pidx[keep][0], frozen)
                    pub_holdings.append(_holding(ppos[keep], pev[keep]))
            if need_hist_pf and not twin(row):  # historique de la stratégie (couverte du bêta pour un test alpha)
                hr, hpos, hev, ha, hidx = _active_slice(bt, frozen)
                if len(hr):
                    hr = hr - beta * ha
                    hist_members[row["name"]] = (pd.Series(hr, hidx), hidx[0], frozen)
                    holdings.append(_holding(hpos, hev))
            ret = bt.returns
            seg = (ret.index > frozen) & (ret.index <= last)
            r = ret[seg]
            if row["test"] == "alpha":  # couverture du bêta estimé AVANT le gel
                r = r - beta * bt.asset_returns[seg]
            if not twin(row):
                members[row["id"]] = (r, frozen)
                vols[row["id"]] = row.get("hist_vol")
            pos = bt.positions[seg].to_numpy()
            holding = _holding(pos, bt.trade_events()[np.asarray(seg)])
            zb = block_z(r.to_numpy(), row.get("hist_vol"))
            fields = {"last_bar": last.isoformat(), "checked_at": now, "fwd_bars": int(len(r)),
                      "fwd_sharpe": ann_sharpe(r.to_numpy(), ds.ppy) if len(r) > 5 else None,
                      "fwd_return": float(np.prod(1.0 + r.to_numpy()) - 1.0),
                      "fwd_e": mixture_evalue(zb), "fwd_e_neg": mixture_evalue(-zb)}
            if row["fwd_status"] not in FINAL and row["fwd_status"] != "pending":
                z_cur = z_ind_boost if pf_prev.get("status") == "confirmed" else z_ind
                v = forward_verdict(r.to_numpy(), cfg.fwd_min_bars, cfg.fwd_max_bars, z_cur, holding)
                if v["checkpoint"] > (row["checkpoint"] or 0):
                    # plus haut t aux checkpoints : seuil de Pocock constant, « franchi à un regard »
                    # = tmax >= z, ce qui permet de rejuger les regards passés à un seuil recyclé
                    tmax = max(float(row["fwd_tmax"]) if row.get("fwd_tmax") is not None else -np.inf, v["fwd_t"])
                    if tmax >= z_cur:
                        status = "confirmed"
                    elif v["checkpoint"] >= n_looks:
                        status = "pending" if graph and pf_prev.get("status") not in FINAL else "expired"
                    else:
                        status = "watching"
                    fields.update(fwd_t=v["fwd_t"], fwd_tmax=tmax, z_required=z_cur, checkpoint=v["checkpoint"],
                                  fwd_status=status)
                    stats_["checked"] += 1
                    if status in FINAL:
                        fields["decided_at"] = now
                        stats_[status] += 1
                        word = "CONFIRMÉE hors échantillon" if status == "confirmed" else "expirée"
                        self.store.log_event("info", "prereg", f"Pré-enregistrée {word} : {row['name']} "
                                                               f"t={v['fwd_t']:.2f} (exigé {z_cur:.2f}) sur "
                                                               f"{v['checkpoint'] * cfg.fwd_min_bars} barres forward")
            self.store.update_prereg(row["id"], **fields)
        weights = inv_vol_weights(vols) if rules["weighting"] == "inv_vol" else None
        if graph:  # α recyclé des hypothèses confirmées (au niveau de base : avant le portefeuille)
            n_conf = sum(r["fwd_status"] == "confirmed" for r in self.store.prereg_rows())
            z_pf = z_sequential(min(a, a / 2 + n_conf * a / 2 / max(m, 1)), n_looks)
        self._prereg_portfolio(members, pf_prev, m, n_looks, z_pf, now, weights, vols)
        if graph:
            stats_["confirmed"] += self._prereg_gate(now, z_ind, z_ind_boost)
        active = [r for r in self.store.prereg_rows("active") if not twin(r)]
        all_frozen = bool(active) and all(r["frozen_end"] is not None for r in active)
        if need_hist_pf and all_frozen and len(hist_members) == len(active):
            self._prereg_portfolio_hist(hist_members, holdings, now)
        if (need_pub_pf and all_frozen and active and all(r.get("published") for r in active)
                and len(pub_members) == len(active)):
            self._prereg_portfolio_hist(pub_members, pub_holdings, now, key="prereg_portfolio_pub",
                                        label="post-publication")
        return stats_

    def _prereg_fwd_rules(self, now: float) -> dict:
        """Règles du test forward (procédure, pondération du portefeuille). Elles suivent la config
        tant qu'aucun checkpoint forward n'a été jugé ; ensuite elles sont FIGÉES : changer la règle
        après avoir vu un verdict serait choisir le test qui arrange."""
        cfg = self.s.prereg
        want = {"procedure": cfg.fwd_procedure, "weighting": cfg.fwd_weighting}
        cur = self.store.get_kv("prereg_fwd_rules")
        looked = (any((r.get("checkpoint") or 0) > 0 for r in self.store.prereg_rows())
                  or ((self.store.get_kv("prereg_portfolio") or {}).get("checkpoint") or 0) > 0)
        if cur is None:
            # base existante : un checkpoint déjà jugé l'a été avec l'ancienne règle (moitié / moitié)
            cur = ({"procedure": "split", "weighting": "equal", "set_at": now, "locked": True} if looked
                   else {**want, "set_at": now})
            self.store.set_kv("prereg_fwd_rules", cur)
        if looked and not cur.get("locked"):
            cur = {**cur, "locked": True}
            self.store.set_kv("prereg_fwd_rules", cur)
        if not cur.get("locked") and {k: cur.get(k) for k in want} != want:
            cur = {**want, "set_at": now}
            self.store.set_kv("prereg_fwd_rules", cur)
        elif cur.get("locked") and {k: cur.get(k) for k in want} != want and not cur.get("warned"):
            self.store.log_event("warning", "prereg", f"Règles forward figées ({cur['procedure']}, {cur['weighting']}) : "
                                                      f"un checkpoint a déjà été jugé, la config ({want}) est ignorée")
            self.store.set_kv("prereg_fwd_rules", {**cur, "warned": True})
        return cur

    def _prereg_gate(self, now: float, z_ind: float, z_boost: float) -> int:
        """Recyclage : portefeuille confirmé -> chaque hypothèse non tranchée est rejugée au seuil
        α/m sur son plus haut t passé ; une hypothèse dont les regards sont épuisés (`pending`)
        expire quand le portefeuille est tranché sans lui avoir donné son α."""
        pf = self.store.get_kv("prereg_portfolio") or {}
        z = z_boost if pf.get("status") == "confirmed" else z_ind
        n = 0
        for r in self.store.prereg_rows():
            if r["fwd_status"] in FINAL or not r.get("checkpoint"):
                continue
            if r.get("fwd_tmax") is not None and float(r["fwd_tmax"]) >= z:
                self.store.update_prereg(r["id"], fwd_status="confirmed", z_required=z, decided_at=now)
                n += 1
                self.store.log_event("info", "prereg", f"Pré-enregistrée CONFIRMÉE hors échantillon (α recyclé du "
                                                       f"portefeuille) : {r['name']} t max={r['fwd_tmax']:.2f} "
                                                       f"(exigé {z:.2f})")
            elif r["fwd_status"] == "pending" and pf.get("status") in FINAL:
                self.store.update_prereg(r["id"], fwd_status="expired", decided_at=now)
                self.store.log_event("info", "prereg", f"Pré-enregistrée expirée : {r['name']}")
        return n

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

    def _prereg_portfolio_hist(self, members: dict, holdings: list[float], now: float,
                               key: str = "prereg_portfolio_hist", label: str = "historique") -> None:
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
        self.store.set_kv(key, out)
        self.store.log_event("info", "prereg", f"Portefeuille pré-enregistré, {label} ({len(members)} membres, "
                                               f"{out['years']:.1f} ans) : Sharpe={out['sharpe']:.2f} t={t:.2f}")

    def _prereg_portfolio(self, members, prev: dict, m: int, n_looks: int, z: float, now: float,
                          weights: dict[str, float] | None = None, vols: dict[str, float | None] | None = None) -> None:
        cfg = self.s.prereg
        pr = portfolio_returns(members, weights)
        x = pr.to_numpy()
        # e-process du portefeuille : vol par barre majorée par la somme pondérée des vols historiques
        # des membres (corrélation parfaite) -> z sous-estimés, e-values prudentes sous H0
        pvol = None
        if vols:
            w = weights or {k: 1.0 for k in vols}
            tot = sum(w.get(k, 0.0) for k in vols if vols[k])
            if tot > 0:
                pvol = sum(w.get(k, 0.0) * vols[k] for k in vols if vols[k]) / tot
        zb = block_z(x, pvol)
        out = {"m": m, "members": len(members), "bars": int(len(x)), "z_required": z, "checked_at": now,
               "weights": {k: round(v / sum(weights.values()), 6) for k, v in weights.items()} if weights else None,
               "e": mixture_evalue(zb) if pvol else None, "e_neg": mixture_evalue(-zb) if pvol else None,
               "start": pr.index[0].isoformat() if len(pr) else None,
               "sharpe": ann_sharpe(x, 252.0) if len(x) > 5 else None,
               "total_return": float(np.prod(1.0 + x) - 1.0) if len(x) else 0.0,
               "status": prev.get("status", "watching"), "checkpoint": prev.get("checkpoint", 0),
               "t": prev.get("t"), "decided_at": prev.get("decided_at")}
        out["tmax"] = prev.get("tmax")
        if out["status"] not in FINAL:
            v = forward_verdict(x, cfg.fwd_min_bars, cfg.fwd_max_bars, z)
            if v["checkpoint"] > (out["checkpoint"] or 0):
                out.update(checkpoint=v["checkpoint"], t=v["fwd_t"],
                           tmax=max(v["fwd_t"], out["tmax"] if out["tmax"] is not None else -np.inf))
            # seuil constant (Pocock) : franchi à un regard <=> t max >= z ; z peut baisser (α recyclé)
            if out["checkpoint"]:
                status = ("confirmed" if out["tmax"] is not None and out["tmax"] >= z
                          else "expired" if out["checkpoint"] >= n_looks else "watching")
                out["status"] = status
                if status in FINAL:
                    out["decided_at"] = now
                    self.store.log_event("info", "prereg", f"Portefeuille pré-enregistré {status} : "
                                                           f"t max={out['tmax']:.2f} (exigé {z:.2f})")
        self.store.set_kv("prereg_portfolio", out)


def prereg_report(store) -> dict:
    """Verdicts courants : Holm historique (recalculé : il dépend de m), forward, portefeuille."""
    meta = store.get_kv("prereg_meta") or {}
    rows = store.prereg_rows()
    m = max(store.prereg_declared(), 1)
    alpha = float(meta.get("alpha_hist", 0.05))
    pf_hist = store.get_kv("prereg_portfolio_hist")
    # famille de Holm : toutes les hypothèses jamais déclarées + le test du portefeuille (prévu d'avance).
    # Une découverte (`discovered`) n'a pas de test historique valide : elle compte pour p = 1.
    rej = holm([None if r.get("discovered") else r["hist_p"] for r in rows]
               + [pf_hist["p"] if pf_hist else None], m + 1, alpha)
    if pf_hist:
        pf_hist = {**pf_hist, "verdict": "supported" if rej[-1] else "not_supported"}
    rej = rej[:-1]
    # post-publication : famille de Holm à part (autre affirmation, sur une partie des mêmes barres)
    pf_pub = store.get_kv("prereg_portfolio_pub")
    rej_pub = holm([r.get("pub_p") for r in rows] + [pf_pub["p"] if pf_pub else None], m + 1, alpha)
    if pf_pub:
        pf_pub = {**pf_pub, "verdict": "supported" if rej_pub[-1] else "not_supported"}
    rej_pub = rej_pub[:-1]
    z_hist = z_bonferroni(alpha, m + 1)
    priors = meta.get("prior_sharpe") or {}
    prior_sd = float(meta.get("prior_sd", 0.3))
    haircut = float(meta.get("prepub_haircut", 0.5))
    out = []
    for r, ok, okp in zip(rows, rej, rej_pub):
        verdict = "waiting" if r["frozen_end"] is None else ("supported" if ok else "not_supported")
        if r.get("discovered") and r["frozen_end"] is not None:
            verdict = "n/a"  # la sélection a vu ces barres : seul le test après la coupure compte
        if not r.get("published"):
            pverdict = "n/a"
        elif r.get("pub_status") is None:
            pverdict = "waiting"
        elif r["pub_status"] == "too_short":
            pverdict = "too_short"
        else:
            pverdict = "supported" if okp else "not_supported"
        # A posteriori : a priori du thème + segments disjoints (avant publication rétréci, après
        # publication, forward). Une découverte ne garde que l'après-coupure et le forward.
        theme = theme_of(r)
        post = None
        if r["frozen_end"] is not None:
            # effet MESURÉ PAR LE TEST : t / √années (Sharpe Newey-West ; pour un test alpha, celui de
            # la stratégie couverte du bêta — le Sharpe brut d'un long-only compterait la hausse du marché)
            sr_h, sr_p = effect(r.get("hist_t"), r.get("hist_years")), effect(r.get("pub_t"), r.get("pub_years"))
            pre_sr, pre_y = (None, 0.0) if r.get("discovered") else split_prepub(
                sr_h, r.get("hist_years"), sr_p, r.get("pub_years"))
            fwd_y = (r.get("fwd_bars") or 0) / 252.0
            obs = [(None if pre_sr is None else pre_sr * (1.0 - haircut), pre_y),
                   (sr_p, r.get("pub_years")),
                   (r.get("fwd_sharpe"), fwd_y if fwd_y >= 21 / 252.0 else None)]  # forward déjà couvert du bêta
            if not r.get("published"):  # sans date de publication : tout l'historique, rétréci
                obs = [(None if sr_h is None else sr_h * (1.0 - haircut), r.get("hist_years")), obs[2]]
            post = posterior_sharpe(float(priors.get(theme, priors.get("default", 0.15))), prior_sd, obs)
        out.append({**r, "hist_verdict": verdict, "pub_verdict": pverdict, "theme": theme, "posterior": post,
                    "hist_detectable_sharpe": detectable_sharpe(z_hist, r.get("hist_years")),
                    "pub_detectable_sharpe": detectable_sharpe(z_hist, r.get("pub_years"))})
    years_fwd = float(meta.get("fwd_max_bars", 1260)) / 252.0
    return {
        "meta": meta, "declared": m, "holm_m": m + 1,
        "counts": {"active": sum(r["status"] == "active" for r in rows),
                   "registered": sum(r["frozen_end"] is not None for r in rows),
                   "supported": sum(r["hist_verdict"] == "supported" for r in out),
                   "pub_supported": sum(r["pub_verdict"] == "supported" for r in out),
                   "confirmed": sum(r["fwd_status"] == "confirmed" for r in rows),
                   "pending": sum(r["fwd_status"] == "pending" for r in rows)},
        "hypotheses": out,
        "portfolio": _pf_with_posterior(store.get_kv("prereg_portfolio"), pf_hist, pf_pub, priors, prior_sd, haircut),
        "fwd_rules": store.get_kv("prereg_fwd_rules"),
        "portfolio_hist": pf_hist,
        "portfolio_pub": pf_pub,
        "shrinkage": store.get_kv("prereg_shrinkage") or {},
        "fwd_detectable_sharpe": {
            "individual": detectable_sharpe(float(meta["z_ind"]), years_fwd) if "z_ind" in meta else None,
            "portfolio": detectable_sharpe(float(meta["z_pf"]), years_fwd) if "z_pf" in meta else None},
    }


def _pf_with_posterior(pf: dict | None, pf_hist: dict | None, pf_pub: dict | None, priors: dict,
                       prior_sd: float, haircut: float) -> dict | None:
    """Portefeuille forward + a posteriori de son Sharpe (historique rétréci, post-publication,
    forward ; segments approximativement disjoints)."""
    if pf is None:
        return None
    h, p = pf_hist or {}, pf_pub or {}
    sr_p = effect(p.get("t"), p.get("years"))
    pre_sr, pre_y = split_prepub(effect(h.get("t"), h.get("years")), h.get("years"), sr_p, p.get("years"))
    bars = pf.get("bars") or 0
    obs = [(None if pre_sr is None else pre_sr * (1.0 - haircut), pre_y), (sr_p, p.get("years")),
           (pf.get("sharpe"), bars / 252.0 if bars >= 21 else None)]
    return {**pf, "posterior": posterior_sharpe(float(priors.get("portfolio", 0.4)), prior_sd, obs)}
