"""Chargement et validation de la configuration."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).with_name("default_config.yaml")
VALID_TIMEFRAMES = {"1h", "4h", "1d"}
VALID_ROLES = {"trade", "signal"}
VALID_KINDS = {"price", "series"}
# Types de source qui produisent des séries de valeurs (taux, spreads, positionnement…),
# pas des prix : valeurs possiblement négatives, jamais tradées directement.
SERIES_SOURCE_TYPES = {"fred", "cftc_cot", "funding", "derived"}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class AssetSpec:
    symbol: str
    source: str
    timeframe: str
    asset_class: str
    group: str = ""
    # "trade" : cible d'hypothèses ; "signal" : collecté mais seulement utilisé comme
    # source d'information (leader / feature), jamais tradé (ex. ^VIX, spreads FRED).
    role: str = "trade"
    # "price" : prix positifs (nettoyage des pics, rendements) ; "series" : valeurs brutes.
    kind: str = "price"
    # Pour un actif "signal" : restreint les cibles qui peuvent l'utiliser comme feature
    # (classe d'actif, groupe, symbole ou clé). Vide = toutes les cibles.
    targets: tuple[str, ...] = ()

    @property
    def tradable(self) -> bool:
        return self.role == "trade"

    def can_inform(self, target: dict) -> bool:
        """Vrai si cette série peut servir de feature pour l'actif cible (ligne `assets`)."""
        if not self.targets:
            return True
        tags = {target.get("asset_class"), target.get("grp"), target.get("symbol"), target.get("key")}
        return any(t in tags for t in self.targets)

    @property
    def key(self) -> str:
        return f"{self.source}:{self.symbol}:{self.timeframe}"


@dataclass
class Thresholds:
    min_is_sharpe: float = 0.6
    min_oos_sharpe: float = 0.4
    min_dsr: float = 0.95
    min_trades: int = 30
    max_drawdown: float = 0.45
    min_consistency: float = 0.6
    min_alpha_t: float = 2.0
    decay_min_bars: int = 60
    # Taux de fausses découvertes visé entre « cellules » (actif × famille), Benjamini-Hochberg
    # sur les p-values déjà déflatées (DSR) : contrôle le multiple testing GLOBAL.
    fdr_q: float = 0.10


@dataclass
class PaperSettings:
    """Paper trading des edges validés : chaque edge vivant reçoit un portefeuille fictif
    qui avance barre par barre à partir de sa validation (décisions figées, jamais recalculées)."""
    enabled: bool = True
    min_bars: int = 40              # barres paper avant de rendre un verdict
    pass_sharpe: float = 0.5        # Sharpe paper annualisé >= -> 'passing'
    fail_sharpe: float = 0.0        # Sharpe paper annualisé <  -> 'failing'
    kill_drawdown: float = 0.30     # drawdown paper qui coupe le portefeuille (stop-loss)


@dataclass
class WatchlistSettings:
    """Vrai test hors échantillon : les quasi-edges (bon DSR mais recalés) sont figés à la
    date de leur évaluation, puis jugés UNIQUEMENT sur les barres arrivées après. La sélection
    n'a jamais vu ces barres, et le seuil (Bonferroni sur tous les candidats jamais suivis)
    est fixé avant de les voir."""
    enabled: bool = True
    max_size: int = 100             # candidats suivis simultanément
    min_dsr: float = 0.5            # DSR IS minimal pour entrer (les validés ont leur propre forward test)
    min_bars: int = 120             # barres forward avant tout verdict
    max_bars: int = 750             # au-delà sans confirmation : 'expired'
    alpha: float = 0.05             # risque global de fausse confirmation (Bonferroni)


@dataclass
class Settings:
    data_dir: Path
    history_start: str = "2010-01-01"
    seed: int | None = None
    refresh_hours: dict[str, float] = field(default_factory=lambda: {"1d": 12, "4h": 2, "1h": 1})
    overlap_bars: int = 5
    hypotheses_per_cycle: int = 400
    max_pending: int = 2000
    eval_batch: int = 1000
    claim_chunk: int = 25
    exploration: float = 0.35
    oos_fraction: float = 0.30
    min_bars: int = 500
    revalidate_hours: float = 24
    idle_sleep_seconds: float = 120
    lease_seconds: float = 900
    max_attempts: int = 3
    fetch_retries: int = 3
    retry_base_delay: float = 2.0
    max_backoff_hours: float = 6
    costs_bps: dict[str, float] = field(default_factory=lambda: {"default": 5})
    slippage_bps: float = 1.0            # ajouté aux coûts de chaque classe (aller simple)
    short_cost_annual_bps: dict[str, float] = field(default_factory=lambda: {"default": 50})
    execution: str = "next_open"         # next_open (réaliste) | close (exécution au close du signal)
    workers: int = 0                     # 0 = auto (cœurs - 1, max 8) ; 1 = évaluation dans le process
    dataset_cache_size: int = 0          # 0 = auto (taille de l'univers + marge)
    thresholds: Thresholds = field(default_factory=Thresholds)
    paper: PaperSettings = field(default_factory=PaperSettings)
    watchlist: WatchlistSettings = field(default_factory=WatchlistSettings)
    # Paniers cross-section RÉSOLUS : {clé panier: {"name", "members": [clés], "classes": {clé: classe}}}
    # (construits par load_config depuis la section `baskets` ; vides = pas de cross-section)
    baskets: dict[str, dict] = field(default_factory=dict)
    # Carry FX : taux courts par devise (clés d'actifs « signal »), crédité dans les backtests FX
    fx_carry: dict[str, Any] = field(default_factory=lambda: {"enabled": False, "rates": {}})
    # Poids a priori du FDR global par catégorie de famille (normalisés : moyenne 1 sur les cellules)
    priors: dict[str, float] = field(default_factory=lambda: {"strong": 2.0, "medium": 1.0, "weak": 0.5})
    # Espace de recherche épuisé : moins de `exhausted_min_new` hypothèses nouvelles par cycle ->
    # plus de tirages pendant `exhausted_recheck_hours`, et le runner dort `exhausted_sleep_seconds`
    exhausted_min_new: int = 20
    exhausted_recheck_hours: float = 6
    exhausted_sleep_seconds: float = 1800
    power_refresh_hours: float = 24          # analyse de puissance du labo

    def fx_rate_key(self, ccy: str) -> str | None:
        v = (self.fx_carry.get("rates") or {}).get(ccy)
        return f"{v}:1d" if v else None

    def prior_weight(self, category: str) -> float:
        return float(self.priors.get(category, 1.0))

    def cost_for(self, asset_class: str) -> float:
        """Coût aller simple en bps de notionnel : commission/spread de la classe + slippage."""
        base = float(self.costs_bps.get(asset_class, self.costs_bps.get("default", 5.0)))
        return base + float(self.slippage_bps)

    def short_cost_for(self, asset_class: str) -> float:
        """Coût annuel (bps) d'une position courte : emprunt de titres, funding des perps…"""
        d = self.short_cost_annual_bps
        return float(d.get(asset_class, d.get("default", 0.0)))

    def n_workers(self) -> int:
        if self.workers > 0:
            return self.workers
        return max(1, min(8, (os.cpu_count() or 2) - 1))


@dataclass
class Config:
    settings: Settings
    sources: dict[str, dict[str, Any]]
    assets: list[AssetSpec]

    def asset(self, key: str) -> AssetSpec | None:
        return next((a for a in self.assets if a.key == key), None)

    @property
    def tradable_assets(self) -> list[AssetSpec]:
        return [a for a in self.assets if a.tradable]


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _build_settings(raw: dict) -> Settings:
    raw = dict(raw or {})
    known = {f.name for f in fields(Settings)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"Paramètres inconnus dans settings: {sorted(unknown)}")
    th_raw = raw.pop("thresholds", {}) or {}
    th_known = {f.name for f in fields(Thresholds)}
    if set(th_raw) - th_known:
        raise ConfigError(f"Seuils inconnus: {sorted(set(th_raw) - th_known)}")
    paper_raw = raw.pop("paper", {}) or {}
    paper_known = {f.name for f in fields(PaperSettings)}
    if set(paper_raw) - paper_known:
        raise ConfigError(f"Paramètres paper inconnus: {sorted(set(paper_raw) - paper_known)}")
    wl_raw = raw.pop("watchlist", {}) or {}
    wl_known = {f.name for f in fields(WatchlistSettings)}
    if set(wl_raw) - wl_known:
        raise ConfigError(f"Paramètres watchlist inconnus: {sorted(set(wl_raw) - wl_known)}")
    env_dir = os.environ.get("EDGERUNNER_DATA_DIR")
    data_dir = Path(os.path.expanduser(env_dir or raw.pop("data_dir", "~/.edgerunner")))
    raw.pop("data_dir", None)
    s = Settings(data_dir=data_dir, thresholds=Thresholds(**th_raw), paper=PaperSettings(**paper_raw),
                 watchlist=WatchlistSettings(**wl_raw), **raw)
    wl = s.watchlist
    if wl.max_size < 0 or wl.min_bars < 10 or wl.max_bars < wl.min_bars or not 0 < wl.alpha < 1:
        raise ConfigError("watchlist : max_size >= 0, min_bars >= 10, max_bars >= min_bars, alpha dans ]0, 1[")
    if not 0.05 <= s.oos_fraction <= 0.6:
        raise ConfigError("oos_fraction doit être entre 0.05 et 0.6")
    if s.min_bars < 100:
        raise ConfigError("min_bars doit être >= 100")
    if s.paper.min_bars < 2 or not 0 < s.paper.kill_drawdown <= 1:
        raise ConfigError("paper.min_bars doit être >= 2 et paper.kill_drawdown dans ]0, 1]")
    if s.claim_chunk < 1 or s.eval_batch < 1:
        raise ConfigError("claim_chunk et eval_batch doivent être >= 1")
    if s.execution not in ("next_open", "close"):
        raise ConfigError("execution doit valoir 'next_open' ou 'close'")
    if s.workers < 0 or s.dataset_cache_size < 0:
        raise ConfigError("workers et dataset_cache_size doivent être >= 0")
    if not 0 < s.thresholds.fdr_q < 1:
        raise ConfigError("thresholds.fdr_q doit être dans ]0, 1[")
    if any(float(v) <= 0 for v in s.priors.values()):
        raise ConfigError("priors : poids strictement positifs")
    return s


def _resolve_baskets(raw: list, assets: list[AssetSpec]) -> dict[str, dict]:
    """Section `baskets` -> {clé: {name, members, classes}}. Membres = actifs TRADABLES à prix
    du timeframe demandé, choisis par groupe (`groups`) et/ou symbole (`symbols`)."""
    out: dict[str, dict] = {}
    for b in raw or []:
        if "name" not in b:
            raise ConfigError(f"Panier sans 'name': {b}")
        tf = b.get("timeframe", "1d")
        groups, symbols = set(b.get("groups") or []), {str(x) for x in (b.get("symbols") or [])}
        members = [a for a in assets if a.tradable and a.kind == "price" and a.timeframe == tf
                   and (a.group in groups or a.symbol in symbols)]
        if len(members) < 3:
            continue
        key = f"basket:{b['name']}:{tf}"
        out[key] = {"name": b["name"], "members": [a.key for a in members],
                    "classes": {a.key: a.asset_class for a in members}}
    return out


def _as_targets(v: Any) -> tuple[str, ...]:
    if v is None:
        return ()
    if isinstance(v, str):
        return (v,)
    return tuple(str(x) for x in v)


def _build_universe(raw: list, source_types: dict[str, str] | None = None) -> list[AssetSpec]:
    source_types = source_types or {}
    assets: list[AssetSpec] = []
    seen: set[str] = set()
    for grp in raw or []:
        for key in ("source", "asset_class", "symbols"):
            if key not in grp:
                raise ConfigError(f"Groupe d'univers sans '{key}': {grp}")
        role = grp.get("role", "trade")
        if role not in VALID_ROLES:
            raise ConfigError(f"role invalide {role!r} (valides: {sorted(VALID_ROLES)})")
        default_kind = "series" if source_types.get(grp["source"], grp["source"]) in SERIES_SOURCE_TYPES else "price"
        kind = grp.get("kind", default_kind)
        if kind not in VALID_KINDS:
            raise ConfigError(f"kind invalide {kind!r} (valides: {sorted(VALID_KINDS)})")
        if kind == "series" and role == "trade":
            raise ConfigError(f"Une série (kind=series) ne peut pas être tradée : groupe {grp.get('group')}")
        tfs = grp.get("timeframes") or [grp.get("timeframe", "1d")]
        for tf in tfs:
            if tf not in VALID_TIMEFRAMES:
                raise ConfigError(f"Timeframe invalide {tf!r} (valides: {sorted(VALID_TIMEFRAMES)})")
            for entry in grp["symbols"]:
                # un symbole peut être une chaîne ou {symbol: ..., targets: [...]}
                if isinstance(entry, dict):
                    if "symbol" not in entry:
                        raise ConfigError(f"Entrée de symbole sans 'symbol': {entry}")
                    sym, targets = entry["symbol"], entry.get("targets", grp.get("targets"))
                else:
                    sym, targets = entry, grp.get("targets")
                spec = AssetSpec(
                    symbol=str(sym),
                    source=grp["source"],
                    timeframe=tf,
                    asset_class=grp["asset_class"],
                    group=grp.get("group", grp["asset_class"]),
                    role=role,
                    kind=kind,
                    targets=_as_targets(targets),
                )
                if spec.key not in seen:
                    seen.add(spec.key)
                    assets.append(spec)
    return assets


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    with open(DEFAULT_CONFIG_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    path = path or os.environ.get("EDGERUNNER_CONFIG")
    if path:
        with open(path, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        universe = user.pop("universe", None)
        raw = deep_merge(raw, user)
        if universe is not None:
            raw["universe"] = universe
    if overrides:
        universe = overrides.get("universe")
        raw = deep_merge(raw, {k: v for k, v in overrides.items() if k != "universe"})
        if universe is not None:
            raw["universe"] = universe
    settings = _build_settings(raw.get("settings", {}))
    sources = {k: v for k, v in (raw.get("sources") or {}).items() if (v or {}).get("enabled", True)}
    source_types = {k: (v or {}).get("type", k) for k, v in (raw.get("sources") or {}).items()}
    assets = [a for a in _build_universe(raw.get("universe", []), source_types) if a.source in sources]
    settings.baskets = _resolve_baskets(raw.get("baskets") or [], assets)
    return Config(settings=settings, sources=sources, assets=assets)
