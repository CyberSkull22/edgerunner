"""Le labo : ce que le pipeline est CAPABLE de détecter, et ce qu'il a réellement trouvé.

- `power_analysis` : on plante des edges de Sharpe connu dans des séries synthétiques de la
  taille des vraies (barres IS, N effectif d'essais, nombre de cellules, poids a priori du
  FDR) et on mesure la probabilité qu'ils franchissent TOUTE la chaîne de contrôles. Sans ça,
  « 0 edge trouvé » ne veut rien dire : rien à trouver, ou barre trop haute ?
- `lab_portfolio` : portefeuille équipondéré de tous les portefeuilles paper (edges et
  probations), barre par barre. Rien n'y est recalculé : c'est la performance réelle des
  décisions du labo depuis qu'elles ont été prises.
- `lab_report` : l'entonnoir complet, de l'hypothèse à la confirmation hors échantillon.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from .backtest import BacktestResult
from .config import Thresholds
from .evaluation import evaluate, max_drawdown

SHARPES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)


def power_analysis(t_is: int, n_eff: float, n_cells: int, weights: dict[str, float], th: Thresholds,
                   oos_fraction: float = 0.3, min_bars: int = 500, sharpes=SHARPES, n_sims: int = 120,
                   holding: int = 20, seed: int = 0) -> dict:
    """Probabilité de détection d'un edge de Sharpe annuel donné (net, i.i.d.), par catégorie
    d'a priori. Hypothèse prudente pour le FDR : l'edge est la SEULE découverte (seuil BH
    q·w/m). La variance des essais est celle de H0 (1/T), comme pour une cellule neuve."""
    rng = np.random.default_rng(seed)
    t_is = max(int(t_is), 50)
    n = max(int(round(t_is / (1 - oos_fraction))), min_bars)
    idx = pd.date_range("2000-01-03", periods=n, freq="B")
    sd, ppy = 0.01, 252.0
    pos = np.ones(n)
    events = (np.arange(n) % max(holding, 1)) == 0
    rows = []
    for S in sharpes:
        mu = S / math.sqrt(ppy) * sd
        local = 0
        hits = {c: 0 for c in weights}
        for _ in range(n_sims):
            r = rng.normal(mu, sd, n)
            a = rng.normal(0.0003, sd, n)
            bt = BacktestResult(returns=pd.Series(r, idx), gross=pd.Series(r, idx), positions=pd.Series(pos, idx),
                                turnover=pd.Series(events.astype(float), idx), asset_returns=pd.Series(a, idx),
                                events=pd.Series(events, idx))
            ev = evaluate(bt, ppy, max(int(round(n_eff)), 1), None, th, oos_fraction, min_bars)
            if ev.verdict != "validated":
                continue
            local += 1
            p = 1.0 - float(ev.metrics["dsr"])
            for c, w in weights.items():
                hits[c] += int(p / max(w, 1e-9) <= th.fdr_q / max(n_cells, 1))
        rows.append({"sharpe": S, "p_local": local / n_sims, "p_detect": {c: h / n_sims for c, h in hits.items()}})
    min_det = {}
    for c in weights:
        xs, ys = [r["sharpe"] for r in rows], [r["p_detect"][c] for r in rows]
        min_det[c] = next((x0 + (0.5 - y0) / (y1 - y0) * (x1 - x0)
                           for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]) if y0 < 0.5 <= y1),
                          xs[0] if ys and ys[0] >= 0.5 else None)
    return {"t_is": t_is, "n_eff": float(n_eff), "n_cells": int(n_cells), "weights": weights,
            "n_sims": n_sims, "rows": rows, "min_detectable_sharpe": min_det}


# En dessous, un Sharpe annualisé n'a aucun sens (6 jours à -0,5 % donnaient « Sharpe -16 »)
MIN_SHARPE_DAYS = 40


def lab_portfolio(rows: list[dict], ppy: float = 252.0, max_points: int = 400,
                  min_days: int = MIN_SHARPE_DAYS) -> dict:
    """Portefeuille équipondéré des portefeuilles paper actifs chaque jour (rendements journalisés).
    Le Sharpe n'est donné qu'à partir de `min_days` jours."""
    if not rows:
        return {"n_books": 0, "n_days": 0}
    df = pd.DataFrame(rows)
    df["day"] = pd.to_datetime(df["bar_ts"], utc=True, format="ISO8601").dt.floor("D")
    daily_book = df.groupby(["day", "book_id"])["ret"].apply(lambda x: float(np.prod(1 + x) - 1))
    port = daily_book.groupby(level=0).mean().sort_index()
    r = port.to_numpy()
    eq = np.cumprod(1 + r)
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    step = max(1, len(eq) // max_points)
    return {
        "n_books": int(df["book_id"].nunique()),
        "n_days": int(len(r)),
        "start": port.index[0].isoformat(),
        "total_return": float(eq[-1] - 1),
        "sharpe": float(np.mean(r) / sd * math.sqrt(ppy)) if sd > 1e-12 and len(r) >= min_days else None,
        "min_days": int(min_days),
        "max_dd": max_drawdown(r),
        "curve": {"t": [t.isoformat() for t in port.index[::step]], "equity": [round(float(x), 5) for x in eq[::step]]},
    }


def lab_report(store, methodology: str | None = None) -> dict:
    """Entonnoir complet du labo, lisible par `edgerunner lab`, le dashboard et l'API."""
    from .prereg import prereg_report  # prereg importe paper, qui n'a pas besoin du labo
    watch = store.watch_counts()
    confirmed = store.watchlist(status="confirmed", limit=50)
    return {
        "generated_at": time.time(),
        "methodology": methodology or store.get_kv("methodology"),
        "funnel": {
            "hypotheses": store.hypothesis_counts(),
            "verdicts": store.verdict_counts(),
            "registry": store.registry_counts(),
            "watchlist": watch,
            "paper": store.paper_counts(),
        },
        "confirmed": [{k: c.get(k) for k in ("hyp_id", "asset_key", "family", "params", "leader_key", "fwd_t",
                                             "z_required", "fwd_sharpe", "fwd_bars", "frozen_end", "decided_at")}
                      for c in confirmed],
        "power": store.get_kv("lab_power"),
        "portfolio": lab_portfolio(store.paper_returns()),
        "space": store.get_kv("space_exhausted"),
        "prereg": prereg_report(store),
    }
