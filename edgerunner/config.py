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


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class AssetSpec:
    symbol: str
    source: str
    timeframe: str
    asset_class: str
    group: str = ""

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
    thresholds: Thresholds = field(default_factory=Thresholds)

    def cost_for(self, asset_class: str) -> float:
        return float(self.costs_bps.get(asset_class, self.costs_bps.get("default", 5.0)))


@dataclass
class Config:
    settings: Settings
    sources: dict[str, dict[str, Any]]
    assets: list[AssetSpec]

    def asset(self, key: str) -> AssetSpec | None:
        return next((a for a in self.assets if a.key == key), None)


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
    env_dir = os.environ.get("EDGERUNNER_DATA_DIR")
    data_dir = Path(os.path.expanduser(env_dir or raw.pop("data_dir", "~/.edgerunner")))
    raw.pop("data_dir", None)
    s = Settings(data_dir=data_dir, thresholds=Thresholds(**th_raw), **raw)
    if not 0.05 <= s.oos_fraction <= 0.6:
        raise ConfigError("oos_fraction doit être entre 0.05 et 0.6")
    if s.min_bars < 100:
        raise ConfigError("min_bars doit être >= 100")
    if s.claim_chunk < 1 or s.eval_batch < 1:
        raise ConfigError("claim_chunk et eval_batch doivent être >= 1")
    return s


def _build_universe(raw: list) -> list[AssetSpec]:
    assets: list[AssetSpec] = []
    seen: set[str] = set()
    for grp in raw or []:
        for key in ("source", "asset_class", "symbols"):
            if key not in grp:
                raise ConfigError(f"Groupe d'univers sans '{key}': {grp}")
        tfs = grp.get("timeframes") or [grp.get("timeframe", "1d")]
        for tf in tfs:
            if tf not in VALID_TIMEFRAMES:
                raise ConfigError(f"Timeframe invalide {tf!r} (valides: {sorted(VALID_TIMEFRAMES)})")
            for sym in grp["symbols"]:
                spec = AssetSpec(
                    symbol=str(sym),
                    source=grp["source"],
                    timeframe=tf,
                    asset_class=grp["asset_class"],
                    group=grp.get("group", grp["asset_class"]),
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
    assets = [a for a in _build_universe(raw.get("universe", [])) if a.source in sources]
    return Config(settings=settings, sources=sources, assets=assets)
