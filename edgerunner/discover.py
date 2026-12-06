"""Découverte sur une moitié de l'historique, confirmation sur l'autre.

La recherche exploratoire teste tout sur tout l'historique : la barre (DSR + FDR sur ~2 000
cellules) devient si haute qu'elle ne détecte qu'un Sharpe ≈ 1,8. Ici, la recherche ne voit que
les barres <= `split` ; les meilleures cellules (une par panier × thème) sont proposées comme
hypothèses pré-enregistrées avec `discovered: <split>`. Une fois collées dans la config, leur
test historique est ignoré (la sélection l'a vu) et seul compte le test sur les barres
postérieures à la coupure (mécanique du test post-publication), dans la famille de Holm de
TOUTES les hypothèses déclarées. Rien n'est ajouté automatiquement : coller une hypothèse dans la
config est l'acte de pré-enregistrement, et chacune relève la barre de toutes les autres.

Puissance : n'a de sens qu'avec beaucoup d'années après la coupure, donc sur les paniers à
historique long (`research: true`, FRED H.10 depuis 1971, Ken French depuis 1926).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable

import pandas as pd
from scipy import stats

from .evaluation import alpha_tstat, ann_sharpe, mean_tstat, newey_west_lags
from .prereg import THEMES, _active_slice, _holding
from .signals import FAMILIES, PREREG_FAMILIES

# familles de panier explorées et leur test (long-only -> alpha contre le panier équipondéré)
DISCOVER_FAMILIES = ("xs_momentum", "xs_trend", "xs_lowvol", "xs_carry", "xs_reversal", "xs_trend_blend", "xs_valmom")


def _grid(fam) -> Iterable[dict]:
    keys = list(fam.grid)
    for combo in itertools.product(*(fam.grid[k] for k in keys)):
        p = dict(zip(keys, combo))
        if fam.valid(p):
            yield p


def score_until(bt, split: pd.Timestamp, test: str, ppy: float) -> dict | None:
    """t-stat Newey-West (moyenne ou alpha) sur les seules barres <= split."""
    r, pos, ev, a, idx = _active_slice(bt, split)
    if len(r) < 500:
        return None
    lags = newey_west_lags(len(r), _holding(pos, ev))
    t = alpha_tstat(r, a, lags) if test == "alpha" else mean_tstat(r, lags)
    return {"t": float(t), "sharpe": ann_sharpe(r, ppy), "years": len(r) / ppy, "start": idx[0].isoformat()}


def discover(pipeline, split: pd.Timestamp, baskets: list[str] | None = None, top: int = 5,
             min_years_after: float = 15.0) -> dict:
    """Explore les familles de panier sur les données <= split ; renvoie les candidats (un par
    panier × thème, meilleur t), les `top` premiers, et le nombre d'essais (à garder en tête : le
    meilleur de N essais a un t gonflé, d'où la confirmation sur les barres d'après)."""
    s = pipeline.s
    keys = baskets or list(s.research_baskets)
    tried, best = 0, {}
    skipped = []
    for key in keys:
        ds = pipeline.cache.get(key)
        if ds is None or len(ds) < 2:
            skipped.append(f"{key}: pas de données")
            continue
        after = (ds.df.index > split).sum() / max(ds.ppy, 1.0)
        if after < min_years_after:
            skipped.append(f"{key}: {after:.1f} ans après la coupure (< {min_years_after:g})")
            continue
        has_carry = ds.carry is not None
        for name in DISCOVER_FAMILIES:
            fam = FAMILIES.get(name) or PREREG_FAMILIES.get(name)
            if fam is None or ("carry" in fam.requires and not has_carry):
                continue
            for params in _grid(fam):
                test = "alpha" if params.get("mode") == "long_only" else "mean"
                hyp = {"id": "discover", "asset_key": key, "family": name, "params": params}
                try:
                    _, bt = pipeline.backtest_hypothesis(hyp)
                except Exception as e:  # une combinaison invalide ne doit pas arrêter l'exploration
                    skipped.append(f"{key} {name} {params}: {type(e).__name__}")
                    continue
                if bt is None:
                    continue
                sc = score_until(bt, split, test, ds.ppy)
                tried += 1
                if sc is None:
                    continue
                cell = (key, THEMES.get(name, name))
                if cell not in best or sc["t"] > best[cell]["t"]:
                    best[cell] = {**sc, "asset": key, "family": name, "params": params, "test": test,
                                  "theme": cell[1], "years_after": float(after)}
    cands = sorted(best.values(), key=lambda c: -c["t"])
    # t attendu du meilleur de N essais indépendants sous H0 (borne haute : les essais sont corrélés)
    t_null = float(stats.norm.ppf(1.0 - 1.0 / (tried + 1))) if tried else None
    return {"split": split.date().isoformat(), "tried": tried, "t_best_of_null": t_null,
            "candidates": cands, "top": cands[:top], "skipped": skipped}


def to_yaml(res: dict) -> str:
    """Bloc à coller dans `preregistered` (après relecture : chaque ligne collée compte dans m)."""
    out = [f"  # Découvertes sur données <= {res['split']} ({res['tried']} essais ; le meilleur de N essais nuls",
           f"  # aurait t ≈ {res['t_best_of_null'] or 0:.2f}). Seul le test APRÈS la coupure compte.)"]
    for c in res["top"]:
        base = c["asset"].split(":")[1]
        name = f"disc_{c['theme']}_{base}"
        params = ", ".join(f"{k}: {list(v) if isinstance(v, tuple | list) else v}" for k, v in c["params"].items())
        out += [f"  - name: {name}",
                f"    asset: \"{c['asset']}\"",
                f"    family: {c['family']}",
                f"    params: {{{params}}}",
                *([f"    test: {c['test']}"] if c["test"] != "mean" else []),
                f"    rationale: \"Découverte : t={c['t']:.2f}, Sharpe={c['sharpe']:.2f} sur {c['years']:.0f} ans <= "
                f"{res['split']} ; {c['years_after']:.0f} ans de test après\"",
                f"    discovered: \"{res['split']}\""]
    return "\n".join(out) + "\n"


def detectable_after(years_after: float, m: int, alpha: float = 0.05) -> float | None:
    """Sharpe détecté une fois sur deux par le test après la coupure (Bonferroni, borne de Holm)."""
    if years_after <= 0:
        return None
    return float(stats.norm.ppf(1.0 - alpha / max(m, 1)) / math.sqrt(years_after))


__all__ = ["DISCOVER_FAMILIES", "detectable_after", "discover", "score_until", "to_yaml"]
