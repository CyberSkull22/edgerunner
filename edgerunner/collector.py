"""Stage 1 — Market data collector.

Sources de prix :
- YahooSource  : actions, ETF, indices, FX, futures (yfinance)
- CcxtSource   : crypto (exchange public, sans clé API)
- SyntheticSource : données déterministes pour les tests (edges plantés)

Sources de séries (« signal seulement », jamais tradées) — gratuites, sans clé :
- FredSource      : macro / taux / spreads (fred.stlouisfed.org, CSV public)
- CftcCotSource   : positionnement Commitments of Traders (API Socrata de la CFTC)
- FundingSource   : funding rate des perpétuels crypto (Binance USDⓈ-M via ccxt)
- DerivedSource   : ratio / écart de deux séries déjà collectées (ex. VIX / VIX3M)

Sources d'historique long (role: research, piste pré-enregistrée seulement) :
- FredSource (kind: price) : changes quotidiens H.10 depuis 1971 (DEXJPUS, DEXUSUK…)
- FrenchSource    : portefeuilles d'industries quotidiens de Ken French depuis 1926

Règle anti look-ahead des séries : chaque valeur est horodatée à l'instant où elle
devient PUBLIQUE (pas à sa date d'observation). L'alignement sur la cible
(`signals.align_leader`) n'utilise ensuite que des valeurs strictement antérieures.

La collecte est incrémentale (on ne retélécharge que depuis la dernière barre
moins un petit recouvrement), avec retry + backoff exponentiel persistant par
actif : un actif en échec n'empêche jamais les autres d'avancer.
"""

from __future__ import annotations

import io
import json
import logging
import sys
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from typing import Callable, Protocol

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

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


def series_frame(values: pd.Series) -> pd.DataFrame:
    """Série de valeurs -> format OHLCV canonique (open=high=low=close=valeur, volume=0).
    Permet de réutiliser tel quel le stockage, la collecte incrémentale et le cache."""
    if values is None or len(values) == 0:
        return empty_ohlcv()
    v = pd.to_numeric(pd.Series(values), errors="coerce").astype(float).dropna()
    df = pd.DataFrame({"open": v, "high": v, "low": v, "close": v, "volume": 0.0}, index=v.index)
    return normalize_ohlcv(df)


# Le filtre anti-bot de fred.stlouisfed.org laisse pendre (timeout) les requêtes urllib dont
# l'UA ne commence pas par un client connu : « edgerunner/0.1 … » seul ou « Mozilla/5.0
# (compatible; edgerunner) » pendent, « Python-urllib/x.y edgerunner/0.1 » passe (nov. 2026).
USER_AGENT = f"Python-urllib/{sys.version_info.major}.{sys.version_info.minor} edgerunner/0.1"


def http_get(url: str, timeout: float = 30.0) -> str:
    # sans en-tête Accept, fred.stlouisfed.org laisse aussi la connexion pendre indéfiniment
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (URL https fixe)
        return resp.read().decode("utf-8")


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _finish(s: pd.Series, start: pd.Timestamp | None, history_start: str, what: str) -> pd.DataFrame:
    s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
    s = s[s.index >= _utc(history_start)]
    if start is not None:
        s = s[s.index >= _utc(start)]
    if len(s) == 0:
        if start is None:
            raise NoDataError(f"{what}: aucune donnée")
        return empty_ohlcv()
    return series_frame(s)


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


# Séries de change FRED H.10 -> paire au format Yahoo (même sens de cotation) : carry FX
FRED_FX_PAIRS = {
    "DEXUSEU": "EURUSD", "DEXUSUK": "GBPUSD", "DEXJPUS": "USDJPY", "DEXUSAL": "AUDUSD",
    "DEXSZUS": "USDCHF", "DEXCAUS": "USDCAD", "DEXUSNZ": "NZDUSD", "DEXMXUS": "USDMXN",
    "DEXSFUS": "USDZAR",
}


def fx_pair(symbol: str) -> str | None:
    """'EURUSD=X' ou 'DEXUSEU' -> 'EURUSD' (None si ce n'est pas une paire reconnue)."""
    sym = FRED_FX_PAIRS.get(symbol, symbol.replace("=X", ""))
    return sym if len(sym) == 6 and sym.isalpha() else None


class FredSource:
    """Séries FRED via le CSV public (sans clé API). Symbole = identifiant FRED (ex. T10Y2Y).

    Une observation datée d est publiée au plus tôt le jour ouvré suivant : elle est
    horodatée d + `publication_lag_bdays` jours ouvrés (00:00 UTC), donc utilisée par
    une cible au plus tôt sur la barre d'après. Seules les séries QUOTIDIENNES de
    marché conviennent (les séries mensuelles ont des délais de publication longs
    et sont révisées)."""

    name = "fred"
    URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}"
    backfill = True  # le CSV contient tout l'historique : un history_start avancé se rattrape

    def __init__(self, history_start: str = "2010-01-01", min_interval: float = 1.0,
                 publication_lag_bdays: int = 1, timeout: float = 30.0, getter=None, **_):
        self.history_start = history_start
        self.min_interval = float(min_interval)
        self.lag = int(publication_lag_bdays)
        self.timeout = timeout
        self.get = getter or (lambda url: http_get(url, self.timeout))

    def fetch(self, symbol: str, timeframe: str, start: pd.Timestamp | None) -> pd.DataFrame:
        if timeframe != "1d":
            raise ValueError("FRED : seul le timeframe 1d est supporté")
        text = self.get(self.URL.format(id=urllib.parse.quote(symbol)))
        df = pd.read_csv(io.StringIO(text))
        if symbol not in df.columns or len(df.columns) < 2:
            raise NoDataError(f"FRED: série {symbol} introuvable")
        obs = pd.DatetimeIndex(pd.to_datetime(df[df.columns[0]]))
        avail = (obs + BDay(self.lag)).tz_localize("UTC")
        values = pd.to_numeric(df[symbol], errors="coerce")  # FRED code les manquants par "."
        return _finish(pd.Series(values.to_numpy(), index=avail), start, self.history_start, f"FRED {symbol}")


class FrenchSource:
    """Portefeuilles quotidiens de la Kenneth R. French Data Library (CSV zippé public).

    Symbole = '<fichier>/<colonne>', ex. '12_Industry_Portfolios_daily/NoDur' : fichier
    `<fichier>_CSV.zip`, première section (« Average Value Weighted Returns -- Daily »), colonne
    donnée. Rendements en % -> niveau de prix (base 100). La base est révisée chaque année (CRSP) :
    chaque collecte renvoie TOUT l'historique, qui remplace l'ancien (un raccord entre deux
    millésimes créerait un faux rendement). Mise à jour mensuelle, ~2 mois de retard : série
    `role: research` seulement (tests historiques), jamais tradée."""

    name = "french"
    URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{file}_CSV.zip"
    backfill = True

    def __init__(self, history_start: str = "1926-01-01", min_interval: float = 2.0, timeout: float = 120.0,
                 cache_seconds: float = 6 * 3600, getter=None, clock=time.time, **_):
        self.history_start = history_start
        self.min_interval = float(min_interval)
        self.timeout = timeout
        self.cache_seconds = float(cache_seconds)
        self.clock = clock
        self.get = getter or self._download
        self._files: dict[str, tuple[float, pd.DataFrame]] = {}

    def _download(self, url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 (URL https fixe)
            return resp.read()

    @staticmethod
    def parse(text: str) -> pd.DataFrame:
        """Première section d'un CSV French quotidien -> DataFrame de rendements en %."""
        lines = text.splitlines()
        head = next((i for i, l in enumerate(lines) if l.strip().startswith(",")), None)
        if head is None:
            raise NoDataError("French : en-tête introuvable")
        cols = [c.strip() for c in lines[head].split(",")[1:]]
        rows, idx = [], []
        for l in lines[head + 1:]:
            parts = [p.strip() for p in l.split(",")]
            if len(parts) != len(cols) + 1 or not parts[0].isdigit() or len(parts[0]) != 8:
                break  # fin de la première section
            idx.append(pd.Timestamp(parts[0]))
            rows.append([float(p) for p in parts[1:]])
        df = pd.DataFrame(rows, index=pd.DatetimeIndex(idx), columns=cols)
        return df.where(df > -99.0)  # -99.99 / -999 = manquant

    def _file(self, name: str) -> pd.DataFrame:
        hit = self._files.get(name)
        if hit and self.clock() - hit[0] < self.cache_seconds:
            return hit[1]
        raw = self.get(self.URL.format(file=urllib.parse.quote(name)))
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            text = z.read(z.namelist()[0]).decode("latin-1")
        df = self.parse(text)
        self._files[name] = (self.clock(), df)
        return df

    def fetch(self, symbol: str, timeframe: str, start: pd.Timestamp | None) -> pd.DataFrame:
        if timeframe != "1d":
            raise ValueError("French : seul le timeframe 1d est supporté")
        file, _, col = symbol.partition("/")
        df = self._file(file)
        if col not in df.columns:
            raise NoDataError(f"French : colonne {col!r} absente de {file}")
        r = df[col].dropna() / 100.0
        r = r[r.index >= pd.Timestamp(self.history_start)]
        if len(r) == 0:
            raise NoDataError(f"French {symbol}: aucune donnée")
        level = 100.0 * (1.0 + r).cumprod()
        # historique complet à chaque fois (révisions annuelles) : `start` est ignoré
        return series_frame(pd.Series(level.to_numpy(), index=level.index.tz_localize("UTC")))


class CftcCotSource:
    """Positionnement Commitments of Traders (rapport Legacy, futures seuls).

    Symbole = code de marché CFTC (ex. 088691 = or COMEX). Valeur = position nette des
    non-commerciaux (spéculateurs) en % de l'open interest.
    Le rapport porte sur le mardi et sort le vendredi 15:30 ET : il est horodaté
    mardi + `release_lag_days` (4 -> samedi 00:00 UTC), puis repoussé au samedi suivant si
    le rapport n'est pas daté d'un mardi (semaines fériées), donc utilisé au plus tôt sur la
    barre du lundi suivant. Limite connue : pendant les shutdowns de l'administration US
    (2013, 2018-19, 2025) les rapports sont sortis avec plusieurs semaines de retard, et
    l'API ne fournit pas la date de publication réelle."""

    name = "cftc_cot"
    BASE = "https://publicreporting.cftc.gov/resource/{dataset}.json"

    def __init__(self, history_start: str = "2010-01-01", min_interval: float = 1.0,
                 dataset: str = "6dca-aqww", release_lag_days: int = 4, timeout: float = 60.0,
                 getter=None, **_):
        self.history_start = history_start
        self.min_interval = float(min_interval)
        self.dataset = dataset
        self.release_lag = pd.Timedelta(days=int(release_lag_days))
        self.timeout = timeout
        self.get = getter or (lambda url: http_get(url, self.timeout))

    def fetch(self, symbol: str, timeframe: str, start: pd.Timestamp | None) -> pd.DataFrame:
        if timeframe != "1d":
            raise ValueError("COT : seul le timeframe 1d est supporté")
        # une semaine de marge pour récupérer une éventuelle révision
        if start is not None:
            since = _utc(start) - self.release_lag - pd.Timedelta(days=7)
        else:
            since = _utc(self.history_start) - pd.Timedelta(days=14)
        code = symbol.replace("'", "")
        params = {
            "$select": "report_date_as_yyyy_mm_dd,open_interest_all,"
                       "noncomm_positions_long_all,noncomm_positions_short_all",
            "$where": f"cftc_contract_market_code='{code}' AND "
                      f"report_date_as_yyyy_mm_dd >= '{since.strftime('%Y-%m-%dT00:00:00')}'",
            "$order": "report_date_as_yyyy_mm_dd",
            "$limit": "50000",
        }
        url = self.BASE.format(dataset=self.dataset) + "?" + urllib.parse.urlencode(params)
        rows = json.loads(self.get(url))
        if not rows:
            if start is None:
                raise NoDataError(f"CFTC: aucun rapport pour le marché {symbol}")
            return empty_ohlcv()
        df = pd.DataFrame(rows)
        oi = pd.to_numeric(df["open_interest_all"], errors="coerce")
        net = (pd.to_numeric(df["noncomm_positions_long_all"], errors="coerce")
               - pd.to_numeric(df["noncomm_positions_short_all"], errors="coerce"))
        value = (100.0 * net / oi.where(oi > 0)).to_numpy()
        report = pd.DatetimeIndex(pd.to_datetime(df["report_date_as_yyyy_mm_dd"])).normalize()
        avail = report + self.release_lag
        # semaines fériées : rapport daté lundi / mercredi / vendredi et publication décalée ->
        # on repousse toujours au samedi suivant (jamais plus tôt que la règle du mardi)
        avail = avail + pd.to_timedelta((5 - avail.weekday) % 7, unit="D")
        return _finish(pd.Series(value, index=avail.tz_localize("UTC")), start, self.history_start,
                       f"COT {symbol}")


class FundingSource:
    """Funding rate des perpétuels USDⓈ-M (Binance via ccxt, public).

    Symbole = paire spot (BTC/USDT) ou perpétuel ccxt (BTC/USDT:USDT). Valeur = somme des
    funding de la journée UTC, en points de base. Un funding est connu à son heure de
    règlement : la journée (D-1 00:00, D 00:00] est horodatée D 00:00 UTC, et une
    journée pas encore terminée est exclue."""

    name = "funding"

    def __init__(self, exchange: str = "binanceusdm", history_start: str = "2019-09-01",
                 min_interval: float = 0.3, page_limit: int = 1000, max_pages: int = 200,
                 client=None, clock: Callable[[], float] = time.time, **_):
        self.exchange = exchange
        self.history_start = history_start
        self.min_interval = float(min_interval)
        self.page_limit = page_limit
        self.max_pages = max_pages
        self._client = client
        self.clock = clock

    @property
    def client(self):
        if self._client is None:
            import ccxt

            self._client = getattr(ccxt, self.exchange)({"enableRateLimit": True})
        return self._client

    @staticmethod
    def perp_symbol(symbol: str) -> str:
        if ":" in symbol:
            return symbol
        return f"{symbol}:{symbol.split('/')[-1]}"

    def fetch(self, symbol: str, timeframe: str, start: pd.Timestamp | None) -> pd.DataFrame:
        if timeframe != "1d":
            raise ValueError("Funding : seul le timeframe 1d est supporté")
        # la journée étiquetée `start` commence 24 h plus tôt
        first = (_utc(start) - pd.Timedelta(days=1)) if start is not None else _utc(self.history_start)
        since = int(first.timestamp() * 1000) + 1
        perp = self.perp_symbol(symbol)
        rows: list[tuple[int, float]] = []
        for _ in range(self.max_pages):
            batch = self.client.fetch_funding_rate_history(perp, since=since, limit=self.page_limit)
            if not batch:
                break
            rows.extend((int(b["timestamp"]), float(b["fundingRate"])) for b in batch
                        if b.get("timestamp") is not None and b.get("fundingRate") is not None)
            last = int(batch[-1]["timestamp"])
            if last < since or len(batch) < self.page_limit:
                break
            since = last + 1
        if not rows:
            if start is None:
                raise NoDataError(f"Funding: aucune donnée pour {perp}")
            return empty_ohlcv()
        ts = pd.to_datetime([r[0] for r in rows], unit="ms", utc=True).round("min")
        rates = pd.Series([r[1] for r in rows], index=ts)
        rates = rates[~rates.index.duplicated(keep="last")]
        daily = rates.groupby(rates.index.ceil("D")).sum() * 1e4  # (D-1, D] -> D, en bps
        now = pd.Timestamp(self.clock(), unit="s", tz="UTC")
        daily = daily[daily.index <= now]  # journée en cours : pas encore connue
        return _finish(daily, start, self.history_start, f"Funding {perp}")


class DerivedSource:
    """Combinaison de deux séries déjà collectées : "a / b" ou "a - b", où a et b sont des
    clés complètes (source:symbole:tf) ou des symboles nus de `default_source`.

    Ex. "^VIX / ^VIX3M" = pente de la structure par terme de la
    volatilité. Les entrées doivent figurer AVANT dans l'univers (collectées plus tôt
    dans le même cycle). Seules les dates communes aux deux séries sont gardées :
    aucune valeur n'est propagée vers l'avant."""

    name = "derived"
    needs_store = True
    OPS = {"/": lambda a, b: a / b.where(b != 0), "-": lambda a, b: a - b}

    def __init__(self, history_start: str = "2010-01-01", min_interval: float = 0.0,
                 store: Store | None = None, default_source: str = "yahoo", **_):
        self.history_start = history_start
        self.min_interval = float(min_interval)
        self.store = store
        self.default_source = default_source

    def resolve(self, part: str, timeframe: str) -> str:
        """Un symbole nu (« ^VIX ») désigne la clé `default_source:^VIX:timeframe`."""
        return part if part.count(":") >= 2 else f"{self.default_source}:{part}:{timeframe}"

    @classmethod
    def parse(cls, symbol: str) -> tuple[str, str, str]:
        for op in cls.OPS:
            parts = symbol.split(f" {op} ")
            if len(parts) == 2:
                return parts[0].strip(), op, parts[1].strip()
        raise ValueError(f"Expression dérivée invalide {symbol!r} (attendu 'a / b' ou 'a - b')")

    def fetch(self, symbol: str, timeframe: str, start: pd.Timestamp | None) -> pd.DataFrame:
        if self.store is None:
            raise RuntimeError("DerivedSource sans store")
        a_part, op, b_part = self.parse(symbol)
        a_key, b_key = self.resolve(a_part, timeframe), self.resolve(b_part, timeframe)
        a, b = self.store.read_bars(a_key), self.store.read_bars(b_key)
        if a is None or b is None or len(a) == 0 or len(b) == 0:
            raise RuntimeError(f"Entrées pas encore collectées pour {symbol}")
        both = pd.concat({"a": a["close"], "b": b["close"]}, axis=1, join="inner").dropna()
        value = self.OPS[op](both["a"], both["b"])
        return _finish(value, start, self.history_start, f"Dérivé {symbol}")


SOURCE_REGISTRY: dict[str, type] = {
    "yahoo": YahooSource,
    "ccxt": CcxtSource,
    "synthetic": SyntheticSource,
    "fred": FredSource,
    "cftc_cot": CftcCotSource,
    "funding": FundingSource,
    "derived": DerivedSource,
    "french": FrenchSource,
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
        for src in sources.values():  # sources dérivées : lisent les séries déjà stockées
            if getattr(src, "needs_store", False) and getattr(src, "store", None) is None:
                src.store = store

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
        backfill = None
        if existing is not None and len(existing):
            start = existing.index[max(0, len(existing) - self.settings.overlap_bars)]
            # history_start avancé (ex. FRED 2010 -> 1971 pour le carry FX long) : une seule
            # recollecte complète, pour les sources dont la réponse contient tout l'historique
            hs = getattr(source, "history_start", None)
            if getattr(source, "backfill", False) and hs and existing.index[0] > _utc(hs) + pd.Timedelta(days=31):
                done = (self.store.get_kv("backfilled") or {}).get(spec.key)
                if done != hs:
                    start, backfill = None, hs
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
        if backfill is not None:
            done = self.store.get_kv("backfilled") or {}
            done[spec.key] = backfill
            self.store.set_kv("backfilled", done)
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
