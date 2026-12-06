"""Stage 5 — Edge evaluation.

Garde-fous statistiques contre les faux positifs :
1. Split in-sample / out-of-sample (les derniers `oos_fraction` ne servent qu'à valider).
2. Deflated Sharpe Ratio (Bailey & López de Prado, 2014) : corrige le Sharpe IS
   pour le nombre EFFECTIF d'essais indépendants de la cellule (actif × famille, mesuré
   par la corrélation entre variantes, cf. `effective_trials`) et la non-normalité.
3. t-stat de l'alpha vs buy & hold (erreurs Newey-West, robustes à l'autocorrélation
   créée par les positions tenues plusieurs barres) : un edge ne doit pas être juste du beta.
4. Cohérence sous-périodes : l'edge doit être profitable sur la majorité des
   sous-périodes IS, pas sur un seul épisode.
5. FDR global (Benjamini-Hochberg) entre cellules actif × famille : le DSR corrige la
   sélection DANS une cellule, le BH corrige le fait de chercher dans des milliers de cellules
   (appliqué par le pipeline, cf. `bh_cutoff`).
6. Forward test : après validation, la fenêtre est figée (`frozen_end`) et les
   données arrivées ensuite constituent un OOS vraiment vierge (détection de décroissance).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .backtest import BacktestResult
from .config import Thresholds

EULER_GAMMA = 0.5772156649015329

# probation = passe tous les contrôles SAUF le FDR global : suivi en paper, pas compté comme edge
VERDICTS = ("validated", "probation", "rejected_oos", "rejected", "insufficient", "decayed")


def sharpe_pp(r: pd.Series | np.ndarray) -> float:
    """Sharpe par période (non annualisé)."""
    r = np.asarray(r, dtype=float)
    if len(r) < 2:
        return 0.0
    sd = r.std(ddof=1)
    if not np.isfinite(sd) or sd < 1e-12:
        return 0.0
    return float(r.mean() / sd)


def ann_sharpe(r, ppy: float) -> float:
    return sharpe_pp(r) * math.sqrt(ppy)


def max_drawdown(r: pd.Series | np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return 0.0
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return float(np.max(1 - eq / peak))


def ann_return(r, ppy: float) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return 0.0
    total = float(np.prod(1 + r))
    if total <= 0:
        return -1.0
    return total ** (ppy / len(r)) - 1


def probabilistic_sharpe(sr: float, n: int, skew: float, kurt: float, sr_benchmark: float = 0.0) -> float:
    """PSR : P(vrai Sharpe > benchmark). sr par période, kurt non-excédentaire (normale = 3)."""
    if n < 3:
        return 0.0
    denom = 1 - skew * sr + (kurt - 1) / 4.0 * sr ** 2
    if not np.isfinite(denom) or denom <= 1e-12:
        denom = 1e-12
    z = (sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_trials: float) -> float:
    """Sharpe maximal attendu sous H0 après n_trials essais indépendants."""
    if n_trials <= 1 or var_trials <= 0:
        return 0.0
    a = stats.norm.ppf(1 - 1.0 / n_trials)
    b = stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(var_trials) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b))


def _moments(r: np.ndarray) -> tuple[float, float]:
    """Skewness et kurtosis (non-excédentaire) sans biais — identiques à
    scipy.stats.skew/kurtosis(bias=False) mais ~10x plus rapides."""
    n = len(r)
    if n < 4:
        return 0.0, 3.0
    d = r - r.mean()
    m2 = float(np.mean(d * d))
    if m2 <= 0:
        return 0.0, 3.0
    m3 = float(np.mean(d ** 3))
    m4 = float(np.mean(d ** 4))
    g1 = m3 / m2 ** 1.5
    g2 = m4 / m2 ** 2 - 3.0
    sk = math.sqrt(n * (n - 1)) / (n - 2) * g1
    ku = ((n + 1) * g2 + 6.0) * (n - 1) / ((n - 2) * (n - 3)) + 3.0
    return (sk if math.isfinite(sk) else 0.0), (ku if math.isfinite(ku) else 3.0)


def deflated_sharpe(r, n_trials: int, var_trials: float, _moments_cache: tuple | None = None) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) < 3 or np.std(r) < 1e-12:
        return 0.0
    sr = sharpe_pp(r)
    sk, ku = _moments_cache or _moments(r)
    return probabilistic_sharpe(sr, len(r), sk, ku, expected_max_sharpe(n_trials, var_trials))


def newey_west_lags(n: int, holding: float = 1.0) -> int:
    """Nombre de retards HAC : règle usuelle 4·(n/100)^(2/9), au moins la durée moyenne de
    détention (les rendements d'une même position sont corrélés), plafonné à 60."""
    rule = int(4 * (max(n, 1) / 100.0) ** (2.0 / 9.0))
    return int(max(1, min(60, max(rule, math.ceil(holding)))))


def alpha_tstat(strat: np.ndarray, asset: np.ndarray, lags: int | None = None) -> float:
    """t-stat de l'intercept de strat = a + b * asset (OLS), erreur standard Newey-West.

    Avec ``lags=0`` on retrouve l'OLS classique. Les stratégies qui tiennent une position
    plusieurs barres ont des résidus autocorrélés : l'OLS sous-estime alors l'erreur
    standard et gonfle le t-stat."""
    y = np.asarray(strat, float)
    x = np.asarray(asset, float)
    n = len(y)
    if n < 10 or np.std(y) < 1e-12:
        return 0.0
    X = np.column_stack([np.ones(n), x])
    try:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        xtx_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return 0.0
    resid = y - X @ beta
    L = newey_west_lags(n) if lags is None else int(lags)
    if L <= 0:
        cov = resid @ resid / max(n - 2, 1) * xtx_inv
    else:
        xu = X * resid[:, None]
        S = xu.T @ xu
        for l in range(1, min(L, n - 1) + 1):
            g = xu[l:].T @ xu[:-l]
            S += (1.0 - l / (L + 1.0)) * (g + g.T)
        cov = xtx_inv @ S @ xtx_inv * (n / max(n - 2, 1))
    se = math.sqrt(max(cov[0, 0], 1e-30))
    return float(beta[0] / se)


def meff_li_ji(corr: np.ndarray) -> float:
    """Nombre effectif de tests indépendants d'une matrice de corrélation (Li & Ji, 2005) :
    somme sur les valeurs propres |λ| de 1{|λ|>=1} + (|λ| - floor|λ|). Vaut k pour k séries
    indépendantes, 1 pour k copies d'une même série."""
    c = np.nan_to_num(np.asarray(corr, float), nan=0.0)
    if c.ndim != 2 or c.shape[0] == 0:
        return 0.0
    np.fill_diagonal(c, 1.0)
    ev = np.abs(np.linalg.eigvalsh((c + c.T) / 2.0))
    return float(np.sum((ev >= 1.0) + (ev - np.floor(ev))))


def effective_trials(R: np.ndarray, n_total: int, rng: np.random.Generator | None = None,
                     reps: int = 6) -> float:
    """Nombre effectif d'essais indépendants d'une cellule de `n_total` variantes, estimé à
    partir d'un échantillon de K variantes (colonnes de R = rendements IS).

    Les variantes d'une grille (paramètres voisins, overlays, leaders corrélés) sont très
    corrélées : les compter comme `n_total` essais indépendants surestime le Sharpe maximal
    attendu sous H0 et rend le DSR aveugle. On mesure M_eff (Li & Ji) sur des sous-échantillons
    de taille croissante, on ajuste une loi M_eff(k) = a·k^b (0 <= b <= 1) et on extrapole à
    `n_total`. La croissance réelle sature plus vite qu'une loi puissance : l'extrapolation
    SURESTIME N_eff, donc le DSR reste du côté prudent."""
    n_total = max(int(n_total), 1)
    R = np.asarray(R, float)
    if R.ndim != 2:
        return float(n_total)
    R = R[:, np.nanstd(R, axis=0) > 1e-12]
    K = R.shape[1]
    if K < 8:  # échantillon trop pauvre pour mesurer : on garde le compte brut (prudent)
        return float(n_total)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(R.T)
    full = meff_li_ji(C)
    if n_total <= K:
        return float(min(n_total, max(full, 1.0)))
    rng = rng if rng is not None else np.random.default_rng(0)
    sizes = sorted({max(4, K // 8), max(4, K // 4), max(4, K // 2)}) + [K]
    ms = []
    for k in sizes:
        if k >= K:
            ms.append(full)
        else:
            ms.append(float(np.mean([meff_li_ji(C[np.ix_(ix, ix)])
                                     for ix in (rng.choice(K, k, replace=False) for _ in range(reps))])))
    b = float(np.clip(np.polyfit(np.log(sizes), np.log(np.maximum(ms, 1.0)), 1)[0], 0.0, 1.0))
    return float(np.clip(full * (n_total / K) ** b, max(full, 1.0), n_total))


def rescale_dsr(psr: float | None, sr_pp: float | None, n_trials: float, var_trials: float) -> float | None:
    """Recalcule un DSR pour un autre nombre d'essais SANS refaire le backtest : le PSR
    (benchmark 0) stocké donne z0 = SR·sqrt(n-1)/sqrt(denom), d'où le facteur d'échelle ;
    seul le benchmark E[max SR] change."""
    if psr is None or sr_pp is None or not np.isfinite(sr_pp) or sr_pp <= 0 or var_trials is None:
        return None
    z0 = float(stats.norm.ppf(min(max(float(psr), 1e-300), 1 - 1e-16)))
    if z0 <= 0:
        return None
    scale = z0 / sr_pp
    return float(stats.norm.cdf((sr_pp - expected_max_sharpe(int(round(n_trials)), var_trials)) * scale))


def bh_cutoff(pvals, q: float, m: int | None = None) -> float:
    """Seuil de Benjamini-Hochberg : plus grande p_(k) telle que p_(k) <= q·k/m.
    Retourne -1 si aucune découverte. ``m`` = nombre total de tests (les tests pas encore
    faits comptent comme p = 1, ce qui ne change rien au seuil mais garde m honnête)."""
    p = np.sort(np.asarray([v for v in pvals if v is not None and np.isfinite(v)], float))
    m = max(int(m if m is not None else len(p)), len(p), 1)
    if len(p) == 0:
        return -1.0
    ok = p <= q * np.arange(1, len(p) + 1) / m
    if not ok.any():
        return -1.0
    return float(p[np.nonzero(ok)[0][-1]])


def subperiod_consistency(r: np.ndarray, pos: np.ndarray, k: int = 4) -> float:
    """Part des sous-périodes (avec exposition) dont le rendement moyen est > 0."""
    r = np.asarray(r, float)
    pos = np.asarray(pos, float)
    if len(r) < k * 10:
        return 0.0
    chunks = np.array_split(np.arange(len(r)), k)
    active = [c for c in chunks if np.any(np.abs(pos[c]) > 0)]
    if not active:
        return 0.0
    return float(np.mean([r[c].mean() > 0 for c in active]))


def null_trial_variance(n_obs: int) -> float:
    """Variance du Sharpe par période sous H0 (aucun edge) : ~1/T."""
    return 1.0 / max(n_obs, 2)


def robust_trial_variance(trial_srs, n_obs: int, min_trials: int = 10) -> float:
    """Variance des Sharpe entre essais, estimée de façon robuste (MAD).

    La variance empirique classique est gonflée par les vrais edges et par les
    stratégies symétriques (long/short et leur inverse), ce qui rend le DSR
    aveugle précisément quand un edge existe. La MAD capte la dispersion du
    bruit ; on la borne par la variance sous H0.
    """
    floor = null_trial_variance(n_obs)
    x = np.asarray([v for v in (trial_srs if trial_srs is not None else []) if v is not None], float)
    x = x[np.isfinite(x)]
    if len(x) < min_trials:
        return floor
    mad = float(np.median(np.abs(x - np.median(x)))) * 1.4826
    return max(mad ** 2, floor)


def segment_metrics(r: np.ndarray, pos: np.ndarray, events: np.ndarray, ppy: float) -> dict:
    """`events` = barres où un trade est ouvert (cf. `BacktestResult.trade_events`)."""
    trades = int(np.asarray(events, bool).sum())
    active = r[np.abs(pos) > 0]
    gains, losses = active[active > 0].sum(), -active[active < 0].sum()
    return {
        "sharpe": ann_sharpe(r, ppy),
        "sr_pp": sharpe_pp(r),
        "ann_return": ann_return(r, ppy),
        "ann_vol": float(np.std(r, ddof=1) * math.sqrt(ppy)) if len(r) > 1 else 0.0,
        "max_dd": max_drawdown(r),
        "n_trades": trades,
        "exposure": float(np.mean(np.abs(pos) > 0)) if len(pos) else 0.0,
        "hit_rate": float((active > 0).mean()) if len(active) else 0.0,
        "profit_factor": float(gains / losses) if losses > 0 else (float("inf") if gains > 0 else 0.0),
        "n_bars": int(len(r)),
    }


@dataclass
class Evaluation:
    verdict: str
    score: float
    metrics: dict = field(default_factory=dict)
    split_ts: pd.Timestamp | None = None


def evaluate(bt: BacktestResult, ppy: float, n_trials: int, var_trials: float | None,
             th: Thresholds, oos_fraction: float = 0.3, min_bars: int = 500) -> Evaluation:
    """var_trials : variance (par période) des Sharpe entre essais ; None = variance sous H0."""
    r = bt.returns.to_numpy()
    pos = bt.positions.to_numpy()
    to = bt.trade_events()
    a = bt.asset_returns.to_numpy()
    n = len(r)
    if n < min_bars:
        return Evaluation("insufficient", 0.0, {"reason": f"{n} barres < {min_bars}", "n_bars": n})

    split = int(n * (1 - oos_fraction))
    is_m = segment_metrics(r[:split], pos[:split], to[:split], ppy)
    oos_m = segment_metrics(r[split:], pos[split:], to[split:], ppy)
    var = var_trials if (var_trials is not None and var_trials > 0) else null_trial_variance(split)
    mom = _moments(r[:split])
    dsr = deflated_sharpe(r[:split], max(n_trials, 1), var, mom)
    psr = deflated_sharpe(r[:split], 1, var, mom)
    holding = (np.abs(pos[:split]) > 0).sum() / max(is_m["n_trades"], 1)
    alpha_t = alpha_tstat(r[:split], a[:split], newey_west_lags(split, holding))
    consistency = subperiod_consistency(r[:split], pos[:split])
    bh_sharpe = ann_sharpe(a[:split], ppy)

    metrics = {
        "is": is_m, "oos": oos_m, "dsr": dsr, "psr": psr, "alpha_t": alpha_t,
        "consistency": consistency, "n_trials": int(n_trials), "var_trials": var,
        "bh_is_sharpe": bh_sharpe, "ppy": ppy, "split_index": split,
        "split_ts": bt.returns.index[split].isoformat() if split < n else None,
    }

    checks = {
        "trades": is_m["n_trades"] >= th.min_trades,
        "is_sharpe": is_m["sharpe"] >= th.min_is_sharpe,
        "dsr": dsr >= th.min_dsr,
        "alpha": alpha_t >= th.min_alpha_t,
        "consistency": consistency >= th.min_consistency,
        "drawdown": is_m["max_dd"] <= th.max_drawdown,
    }
    metrics["checks"] = checks
    if not checks["trades"]:
        verdict = "insufficient"
    elif all(checks.values()):
        oos_ok = oos_m["sharpe"] >= th.min_oos_sharpe and oos_m["n_trades"] >= max(3, th.min_trades // 5)
        metrics["checks"]["oos"] = oos_ok
        verdict = "validated" if oos_ok else "rejected_oos"
    else:
        verdict = "rejected"

    score = 0.0
    if verdict in ("validated", "rejected_oos"):
        score = max(0.0, min(is_m["sharpe"], oos_m["sharpe"])) * dsr * consistency
    elif verdict == "rejected":
        score = max(0.0, is_m["sharpe"]) * dsr * consistency * 0.1
    split_ts = bt.returns.index[split] if split < n else None
    return Evaluation(verdict, float(score), metrics, split_ts)


def mean_tstat(r: np.ndarray, lags: int | None = None) -> float:
    """t-stat de la moyenne des rendements (H0 : moyenne nulle), erreur Newey-West."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if len(r) < 10 or np.std(r) < 1e-12:
        return 0.0
    n = len(r)
    u = r - r.mean()
    L = newey_west_lags(n) if lags is None else int(lags)
    s = float(u @ u) / n
    for l in range(1, min(L, n - 1) + 1):
        s += 2.0 * (1.0 - l / (L + 1.0)) * float(u[l:] @ u[:-l]) / n
    return float(r.mean() / math.sqrt(max(s, 1e-30) / n))


def _no_crossing(c: float, n_looks: int, h: float = 0.01) -> float:
    """P(Z_k < c pour k = 1..K) sous H0, Z_k = S_k/√k et S marche aléatoire gaussienne à
    incréments N(0, 1) (regards à information k/K). Intégration numérique récursive de la
    densité de S_k, tronquée à chaque regard (Armitage, McPherson & Rowe 1969)."""
    from scipy.signal import fftconvolve

    lo = -9.0 * math.sqrt(n_looks)
    x = np.arange(lo, c * math.sqrt(n_looks) + h, h)
    kx = np.arange(-9.0, 9.0 + h / 2, h)
    kern = stats.norm.pdf(kx) * h
    f = np.where(x < c, stats.norm.pdf(x), 0.0)
    for k in range(2, n_looks + 1):
        f = fftconvolve(f, kern, mode="same")
        f = np.where(x < c * math.sqrt(k), np.maximum(f, 0.0), 0.0)
    return float(f.sum() * h)


@functools.lru_cache(maxsize=4096)
def _z_sequential(alpha: float, n_looks: int) -> float:
    lo = float(stats.norm.ppf(1.0 - alpha))                # un seul regard
    if n_looks <= 1:
        return lo
    hi = float(stats.norm.ppf(1.0 - alpha / n_looks))      # Bonferroni sur les regards
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 1.0 - _no_crossing(mid, n_looks) > alpha:
            lo = mid
        else:
            hi = mid
    return min(hi, float(stats.norm.ppf(1.0 - alpha / n_looks)))


def z_sequential(alpha: float, n_looks: int) -> float:
    """Seuil constant (Pocock 1977) pour K regards successifs sur des données CUMULÉES :
    P(au moins un franchissement sous H0) = alpha. Les regards sont très corrélés (le k-ième
    contient le précédent) : Bonferroni sur les regards (alpha/K) est inutilement sévère.
    Ex. K = 5, alpha = 2,5 % : 2,41 au lieu de 2,58. Jamais au-dessus de Bonferroni."""
    a = min(max(float(alpha), 1e-12), 0.5)
    return _z_sequential(float(f"{a:.10g}"), max(int(n_looks), 1))


def watch_threshold(n_watched: float, n_looks: int, alpha: float) -> float:
    """z unilatéral exigé d'un candidat : Bonferroni entre tous les candidats jamais suivis, puis
    seuil séquentiel de Pocock sur ses regards successifs (checkpoints) : P(au moins une fausse
    confirmation) <= alpha. Bonferroni pondéré : `n_watched` = W / w_i (poids total / poids du
    candidat) ; la somme des α_i = α·w_i/W vaut toujours α. Poids égaux : nombre de candidats.
    L'échec anticipé (t < 0) ne fait qu'arrêter plus tôt : il ne peut qu'abaisser le risque."""
    return z_sequential(alpha / max(float(n_watched), 1.0), n_looks)


def watch_verdict(fwd_returns: np.ndarray, n_watched: float, min_bars: int, max_bars: int,
                  alpha: float, holding: float = 1.0) -> dict:
    """Juge un candidat de la watchlist sur ses rendements FORWARD (postérieurs au gel).

    On ne regarde qu'aux checkpoints k·min_bars (k = 1..K, K = max_bars // min_bars) et sur
    exactement les k·min_bars premières barres forward : le nombre de regards est fixé
    d'avance, donc la correction est exacte. Verdicts : watching, confirmed (t >= z),
    failed (rendement forward négatif à un checkpoint), expired (dernier checkpoint passé)."""
    r = np.asarray(fwd_returns, float)
    n_looks = max(1, max_bars // min_bars)
    k = min(len(r) // min_bars, n_looks)
    z = watch_threshold(n_watched, n_looks, alpha)
    out = {"fwd_bars": int(len(r)), "checkpoint": int(k), "z_required": z, "fwd_t": None, "fwd_sharpe": None}
    if k == 0:
        out["status"] = "watching"
        return out
    seg = r[: k * min_bars]
    t = mean_tstat(seg, newey_west_lags(len(seg), holding))
    sd = float(np.std(seg, ddof=1)) if len(seg) > 1 else 0.0
    out["fwd_t"] = t
    out["fwd_sharpe_pp"] = float(seg.mean() / sd) if sd > 1e-12 else 0.0
    if t >= z:
        out["status"] = "confirmed"
    elif t < 0:
        out["status"] = "failed"
    elif k >= n_looks:
        out["status"] = "expired"
    else:
        out["status"] = "watching"
    return out


def forward_metrics(bt: BacktestResult, frozen_end: pd.Timestamp, ppy: float) -> dict:
    """Performance sur les barres arrivées après la validation (OOS vierge)."""
    mask = bt.returns.index > frozen_end
    r = bt.returns[mask].to_numpy()
    if len(r) == 0:
        return {"fwd_bars": 0, "fwd_sharpe": None, "fwd_return": 0.0}
    return {
        "fwd_bars": int(len(r)),
        "fwd_sharpe": ann_sharpe(r, ppy) if len(r) > 5 else None,
        "fwd_return": float(np.prod(1 + r) - 1),
    }
