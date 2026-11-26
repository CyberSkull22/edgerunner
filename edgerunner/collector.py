"""Stage 1 — Market data collector.

Sources :
- YahooSource  : actions, ETF, indices, FX, futures (yfinance)
- CcxtSource   : crypto (exchange public, sans clé API)
- SyntheticSource : données déterministes pour les tests (edges plantés)

La collecte est incrémentale (on ne retélécharge que depuis la dernière barre
moins un petit recouvrement), avec retry + backoff exponentiel persistant par
actif : un actif en échec n'empêche jamais les autres d'avancer.
"""

from __future__ import annotations

import logging
import time
import zlib
from typing import Callable, Protocol

import numpy as np
import pandas as pd

from .config import AssetSpec, Settings
from .processing import quality_report
from .storage import OHLCV, Store, dumps

log = logging.getLogger(__name__)

TF_DELTA = {"1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1)}


class DataSource(Protocol):
    name: str
    min_interval: float

    def fetch(self, symbol: str, timeframe: str, start: pd.Timestamp | None) -> pd.DataFrame: ...


class NoDataError(RuntimeError):
    pass


def empty_ohlcv() -> pd.DataFrame:
    return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], tz="UTC"), dtype=float)


def normalize_ohlcv(df: pd.DataFrame | None) -> pd.DataFrame:
    """Format canonique : index DatetimeIndex UTC trié unique, colonnes OHLCV float."""
    if df is None or len(df) == 0:
        return empty_ohlcv()
    df = df.rename(columns={c: str(c).lower().replace("adj close", "adj_close") for c in df.columns})
    missing = {"open", "high", "low", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes: {sorted(missing)}")
    if "volume" not in df.columns:
        df = df.assign(volume=0.0)
    idx = pd.DatetimeIndex(pd.to_datetime(df.index))
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    idx = idx.as_unit("ns")  # résolution homogène entre sources (pandas 3 infère ms/s/us)
    out = df[OHLCV].astype(float).set_axis(idx)
    out.index.name = "ts"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def merge_bars(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Fusion incrémentale : les nouvelles barres écrasent les anciennes au même timestamp."""
    if old is None or len(old) == 0:
        return normalize_ohlcv(new)
    if len(new) == 0:
        return old
    merged = pd.concat([old, new])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged


# --------------------------------------------------------------------- sources
class YahooSource:
    name = "yahoo"

    def __init__(self, history_start: str = "2010-01-01", min_interval: float = 0.4, **_):
        self.history_start = history_start
        self.min_interval = float(min_interval)

    def fetch(self, symbol: str, timeframe: str, start: pd.Timestamp | None) -> pd.DataFrame:
        import yfinance as yf

        interval = {"1d": "1d", "1h": "1h"}.get(timeframe)
        if interval is None:
            raise ValueError(f"Timeframe {timeframe} non supporté par Yahoo")
        start_s = (start or pd.Timestamp(self.history_start)).strftime("%Y-%m-%d")
        df = yf.Ticker(symbol).history(start=start_s, interval=interval, auto_adjust=True, actions=False)
        if df is None or df.empty:
            if start is None:
                raise NoDataError(f"Yahoo: aucune donnée pour {symbol}")
            return empty_ohlcv()
        if timeframe == "1d":
            # barre journalière étiquetée à la date locale de l'échange (00:00 UTC)
            idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
            df = df.set_axis(idx.normalize().tz_localize("UTC"))
        return normalize_ohlcv(df)


class CcxtSource:
    name = "ccxt"

    def __init__(self, exchange: str = "binance", history_start: str = "2017-08-01",
                 min_interval: float = 0.2, page_limit: int = 1000, max_pages: int = 500,
                 client=None, **_):
        self.exchange = exchange
        self.history_start = history_start
        self.min_interval = float(min_interval)
        self.page_limit = page_limit
        self.max_pages = max_pages
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import ccxt

            self._client = getattr(ccxt, self.exchange)({"enableRateLimit": True})
        return self._client

    def fetch(self, symbol: str, timeframe: str, start: pd.Timestamp | None) -> pd.DataFrame:
        c = self.client
        tf_ms = int(c.parse_timeframe(timeframe) * 1000)
        start_ts = start or pd.Timestamp(self.history_start, tz="UTC")
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
        # les barres sont étiquetées à leur heure de clôture -> on recule d'une barre
        since = int(start_ts.timestamp() * 1000) - tf_ms
        now_ms = int(c.milliseconds())
        rows: list[list] = []
        for _ in range(self.max_pages):
            batch = c.fetch_ohlcv(symbol, timeframe, since=since, limit=self.page_limit)
            if not batch:
                break
            rows.extend(batch)
            last = int(batch[-1][0])
            nxt = last + tf_ms
            if nxt <= since or last + 2 * tf_ms > now_ms:
                break
            since = nxt
        if not rows:
            if start is None:
                raise NoDataError(f"{self.exchange}: aucune donnée pour {symbol}")
            return empty_ohlcv()
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        df = df[df["ts"] + tf_ms <= now_ms]  # retire la bougie en cours
        # étiquette = heure de clôture : l'information est connue à ce timestamp
        df.index = pd.to_datetime(df.pop("ts") + tf_ms, unit="ms", utc=True)
        return normalize_ohlcv(df)


class SyntheticSource:
    """Données déterministes. Préfixe du symbole = type de processus :

    RW_*   marche aléatoire (aucun edge)
    MOM_*  rendements autocorrélés positivement (edge momentum planté)
    MR_*   rendements autocorrélés négativement (edge mean-reversion planté)
    FAIL_* lève une exception (test de résilience)
    """

    name = "synthetic"

    def __init__(self, end: str | pd.Timestamp = "2024-12-31", n_max: int = 4000,
                 start: str = "2010-01-04", phi: float = 0.15, vol: float = 0.01,
                 min_interval: float = 0.0, **_):
        self.end = pd.Timestamp(end, tz="UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end)
        self.start = pd.Timestamp(start, tz="UTC")
        self.n_max = n_max
        self.phi = phi
        self.vol = vol
        self.min_interval = min_interval
        self.calls = 0

    def _full_series(self, symbol: str, timeframe: str) -> pd.DataFrame:
        seed = zlib.crc32(f"{symbol}|{timeframe}".encode())
        rng = np.random.default_rng(seed)
        if timeframe == "1d":
            idx = pd.bdate_range(self.start, periods=self.n_max, tz="UTC")
        else:
            idx = pd.date_range(self.start, periods=self.n_max, freq=TF_DELTA[timeframe], tz="UTC")
        eps = rng.normal(0, self.vol, self.n_max)
        phi = self.phi if symbol.startswith("MOM_") else -self.phi if symbol.startswith("MR_") else 0.0
        r = np.empty(self.n_max)
        r[0] = eps[0]
        for i in range(1, self.n_max):
            r[i] = phi * r[i - 1] + eps[i]
        close = 100 * np.exp(np.cumsum(r))
        open_ = np.r_[100.0, close[:-1]]
        spread = np.abs(rng.normal(0, self.vol / 2, self.n_max)) * close
        high = np.maximum(open_, close) + spread
        low = np.minimum(open_, close) - spread
        vol = rng.integers(1_000, 10_000, self.n_max).astype(float)
        return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

    def fetch(self, symbol: str, timeframe: str, start: pd.Timestamp | None) -> pd.DataFrame:
        self.calls += 1
        if symbol.startswith("FAIL_"):
            raise ConnectionError(f"synthetic failure for {symbol}")
        df = self._full_series(symbol, timeframe)
        df = df[df.index <= self.end]
        if start is not None:
            df = df[df.index >= start]
        return normalize_ohlcv(df)


SOURCE_REGISTRY: dict[str, type] = {
    "yahoo": YahooSource,
    "ccxt": CcxtSource,
    "synthetic": SyntheticSource,
}


def build_sources(sources_cfg: dict[str, dict], history_start: str) -> dict[str, DataSource]:
    out: dict[str, DataSource] = {}
    for name, cfg in sources_cfg.items():
        cls = SOURCE_REGISTRY.get(cfg.get("type", name))
        if cls is None:
            raise ValueError(f"Source inconnue: {name}")
        kwargs = {k: v for k, v in (cfg or {}).items() if k not in ("enabled", "type")}
        kwargs.setdefault("history_start", history_start)
        out[name] = cls(**kwargs)
    return out


# ------------------------------------------------------------------ collector
class Collector:
    def __init__(self, store: Store, sources: dict[str, DataSource], settings: Settings,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self.store = store
        self.sources = sources
        self.settings = settings
        self.clock = clock
        self.sleep = sleep
        self._last_call: dict[str, float] = {}
        self._registered: set[str] = set()

    def is_due(self, row: dict, now: float) -> bool:
        if (row.get("next_retry") or 0) > now:
            return False
        last = row.get("last_fetch")
        if not last:
            return True
        refresh = float(self.settings.refresh_hours.get(row["timeframe"], 12)) * 3600
        return now - last >= refresh

    def _throttle(self, source: DataSource) -> None:
        wait = self._last_call.get(source.name, 0) + getattr(source, "min_interval", 0) - self.clock()
        if wait > 0:
            self.sleep(wait)
        self._last_call[source.name] = self.clock()

    def _fetch_with_retry(self, source: DataSource, spec: AssetSpec, start) -> pd.DataFrame:
        last_exc: Exception | None = None
        for attempt in range(max(1, self.settings.fetch_retries)):
            try:
                self._throttle(source)
                return source.fetch(spec.symbol, spec.timeframe, start)
            except NoDataError:
                raise
            except Exception as e:  # erreurs réseau / rate-limit
                last_exc = e
                if attempt + 1 < self.settings.fetch_retries:
                    self.sleep(self.settings.retry_base_delay * (2 ** attempt))
        assert last_exc is not None
        raise last_exc

    def collect_one(self, spec: AssetSpec) -> int:
        """Retourne le nombre de nouvelles barres. Lève en cas d'échec."""
        source = self.sources.get(spec.source)
        if source is None:
            raise RuntimeError(f"Source {spec.source} désactivée ou inconnue")
        existing = self.store.read_bars(spec.key)
        start = None
        if existing is not None and len(existing):
            start = existing.index[max(0, len(existing) - self.settings.overlap_bars)]
        new = normalize_ohlcv(self._fetch_with_retry(source, spec, start))
        n_before = 0 if existing is None else len(existing)
        merged = merge_bars(existing, new)
        if len(merged) == 0:
            raise NoDataError(f"Aucune donnée pour {spec.key}")
        if len(merged) != n_before or len(new):
            self.store.write_bars(spec.key, merged)
        now = self.clock()
        self.store.update_asset(
            spec.key,
            first_bar=merged.index[0].isoformat(),
            last_bar=merged.index[-1].isoformat(),
            n_bars=len(merged),
            last_fetch=now,
            fail_count=0,
            next_retry=0,
            last_error=None,
            quality=dumps(quality_report(merged)),
        )
        return len(merged) - n_before

    def collect(self, specs: list[AssetSpec], should_stop: Callable[[], bool] = lambda: False,
                on_progress: Callable[[str], None] | None = None) -> dict:
        stats = {"due": 0, "ok": 0, "failed": 0, "new_bars": 0, "skipped": 0}
        # enregistrement des actifs une seule fois par process (évitait 128 écritures par cycle)
        for spec in specs:
            if spec.key not in self._registered:
                self.store.upsert_asset(spec)
                self._registered.add(spec.key)
        rows ={r["key"]: r for r in self.store.list_assets()}
        for spec in specs:
            if should_stop():
                break
            row = rows.get(spec.key) or {}
            row.setdefault("timeframe", spec.timeframe)
            if not self.is_due(row, self.clock()):
                stats["skipped"] += 1
                continue
            stats["due"] += 1
            if on_progress:
                on_progress(f"collect {stats['due']}: {spec.key}")
            try:
                stats["new_bars"] += self.collect_one(spec)
                stats["ok"] += 1
            except Exception as e:
                stats["failed"] += 1
                fails = int(row.get("fail_count") or 0) + 1
                backoff = min(60 * 2 ** fails, self.settings.max_backoff_hours * 3600)
                self.store.update_asset(
                    spec.key, fail_count=fails, next_retry=self.clock() + backoff,
                    last_error=f"{type(e).__name__}: {e}"[:500],
                )
                self.store.log_event("warning", "collect", f"{spec.key}: {type(e).__name__}: {e}"[:500])
                log.warning("collect %s failed: %s", spec.key, e)
        return stats
