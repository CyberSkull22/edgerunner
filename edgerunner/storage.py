"""Persistance : SQLite (état, file de travail, résultats) + Parquet (barres OHLCV).

Principes de reprise :
- Toutes les écritures d'état sont transactionnelles (SQLite WAL).
- Les fichiers Parquet sont écrits dans un .tmp puis renommés atomiquement :
  un arrêt brutal ne laisse jamais un fichier de barres à moitié écrit.
- Les hypothèses sont « louées » (lease) avant évaluation ; une location expirée
  (crash) est automatiquement reprise.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    key TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    source TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    asset_class TEXT NOT NULL,
    grp TEXT,
    first_bar TEXT,
    last_bar TEXT,
    n_bars INTEGER DEFAULT 0,
    last_fetch REAL,
    fail_count INTEGER DEFAULT 0,
    next_retry REAL DEFAULT 0,
    last_error TEXT,
    quality TEXT,
    kind TEXT NOT NULL DEFAULT 'price',
    role TEXT NOT NULL DEFAULT 'trade'
);
CREATE TABLE IF NOT EXISTS hypotheses (
    id TEXT PRIMARY KEY,
    asset_key TEXT NOT NULL,
    family TEXT NOT NULL,
    params TEXT NOT NULL,
    leader_key TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    lease_until REAL,
    attempts INTEGER DEFAULT 0,
    created_at REAL,
    updated_at REAL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_hyp_status ON hypotheses(status, asset_key);
CREATE TABLE IF NOT EXISTS results (
    hyp_id TEXT PRIMARY KEY,
    asset_key TEXT NOT NULL,
    family TEXT NOT NULL,
    verdict TEXT NOT NULL,
    score REAL,
    is_sharpe REAL,
    is_sr_pp REAL,
    oos_sharpe REAL,
    fwd_sharpe REAL,
    fwd_bars INTEGER,
    dsr REAL,
    n_trades INTEGER,
    max_dd REAL,
    metrics TEXT,
    data_end TEXT,
    frozen_end TEXT,
    evaluated_at REAL
);
-- Index « couvrants » : les requêtes de chaque cycle et du dashboard se lisent dans l'index
-- sans toucher aux lignes (la colonne metrics pèse ~1,5 Go sur 3 M résultats). Sans eux,
-- chaque cycle relisait toute la table plusieurs fois et la durée croissait avec la base.
CREATE INDEX IF NOT EXISTS idx_res_verdict2 ON results(verdict, score DESC, is_sharpe DESC);
CREATE INDEX IF NOT EXISTS idx_res_cell2 ON results(asset_key, family, dsr, is_sr_pp);
CREATE INDEX IF NOT EXISTS idx_res_family ON results(family, verdict, is_sharpe, score);
CREATE INDEX IF NOT EXISTS idx_res_score ON results(score DESC, is_sharpe DESC);
CREATE INDEX IF NOT EXISTS idx_res_dsr ON results(dsr);
CREATE INDEX IF NOT EXISTS idx_res_evaluated ON results(evaluated_at);
-- Registre des edges : une ligne par edge ayant été validé AU MOINS UNE FOIS.
-- Jamais supprimé ; le snapshot de validation (first_*) n'est jamais écrasé.
CREATE TABLE IF NOT EXISTS edge_registry (
    hyp_id TEXT PRIMARY KEY,
    asset_key TEXT NOT NULL,
    family TEXT NOT NULL,
    params TEXT NOT NULL,
    leader_key TEXT,
    status TEXT NOT NULL,              -- alive | probation | dead | dropped (probation abandonnée)
    validated_at REAL NOT NULL,
    frozen_end TEXT,
    first_score REAL,
    first_is_sharpe REAL,
    first_oos_sharpe REAL,
    first_dsr REAL,
    first_metrics TEXT,
    last_checked REAL,
    last_verdict TEXT,
    last_score REAL,
    fwd_bars INTEGER,
    fwd_sharpe REAL,
    died_at REAL,
    death_cause TEXT,
    deaths INTEGER DEFAULT 0,
    revivals INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_reg_status ON edge_registry(status);
-- Cimetière : historique append-only de chaque mort d'edge (un edge peut mourir, revivre, re-mourir).
CREATE TABLE IF NOT EXISTS graveyard (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hyp_id TEXT NOT NULL,
    asset_key TEXT NOT NULL,
    family TEXT NOT NULL,
    params TEXT NOT NULL,
    leader_key TEXT,
    validated_at REAL,
    died_at REAL NOT NULL,
    lifetime_days REAL,
    cause TEXT NOT NULL,              -- decayed | rejected | rejected_oos | insufficient
    failed_checks TEXT,               -- critères qui ont lâché (json)
    first_is_sharpe REAL,
    first_oos_sharpe REAL,
    last_is_sharpe REAL,
    last_oos_sharpe REAL,
    fwd_bars INTEGER,
    fwd_sharpe REAL,
    final_metrics TEXT
);
CREATE INDEX IF NOT EXISTS idx_grave_died ON graveyard(died_at);
-- Paper trading : un portefeuille fictif par « vie » d'edge (edge_gen = nb de morts à l'ouverture).
CREATE TABLE IF NOT EXISTS paper_books (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hyp_id TEXT NOT NULL,
    edge_gen INTEGER NOT NULL DEFAULT 0,
    asset_key TEXT NOT NULL,
    family TEXT NOT NULL,
    status TEXT NOT NULL,              -- open | closed
    opened_at REAL NOT NULL,
    start_bar TEXT NOT NULL,
    last_bar TEXT NOT NULL,
    last_close REAL NOT NULL,
    position REAL NOT NULL,
    cost_bps REAL NOT NULL,
    ppy REAL NOT NULL,
    equity REAL NOT NULL DEFAULT 1,
    peak REAL NOT NULL DEFAULT 1,
    max_dd REAL NOT NULL DEFAULT 0,
    n_bars INTEGER NOT NULL DEFAULT 0,
    n_trades INTEGER NOT NULL DEFAULT 0,
    sum_r REAL NOT NULL DEFAULT 0,
    sum_r2 REAL NOT NULL DEFAULT 0,
    sharpe REAL,
    verdict TEXT NOT NULL DEFAULT 'warming',
    updated_at REAL,
    closed_at REAL,
    close_reason TEXT                  -- edge_dead | max_dd | disabled
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_paper_gen ON paper_books(hyp_id, edge_gen);
CREATE INDEX IF NOT EXISTS idx_paper_status ON paper_books(status);
-- Journal append-only des barres jouées en paper (jamais recalculé).
CREATE TABLE IF NOT EXISTS paper_marks (
    book_id INTEGER NOT NULL,
    bar_ts TEXT NOT NULL,
    close REAL NOT NULL,
    position REAL NOT NULL,
    new_position REAL NOT NULL,
    ret REAL NOT NULL,
    cost REAL NOT NULL,
    equity REAL NOT NULL,
    recorded_at REAL NOT NULL,
    PRIMARY KEY (book_id, bar_ts)
);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
-- Nombre effectif d'essais indépendants d'une cellule (actif, famille), mesuré par la
-- corrélation entre variantes ; n_total = taille brute de l'espace au moment de la mesure.
CREATE TABLE IF NOT EXISTS cell_neff (
    asset_key TEXT NOT NULL,
    family TEXT NOT NULL,
    n_eff REAL NOT NULL,
    n_total INTEGER NOT NULL,
    sample INTEGER NOT NULL,
    computed_at REAL NOT NULL,
    PRIMARY KEY (asset_key, family)
);
-- Watchlist « forward-only » : quasi-edges figés à frozen_end (fin des données qui ont servi
-- à les sélectionner), jugés uniquement sur les barres postérieures. Un verdict final
-- (confirmed / failed / expired) n'est jamais réécrit.
CREATE TABLE IF NOT EXISTS watchlist (
    hyp_id TEXT PRIMARY KEY,
    asset_key TEXT NOT NULL,
    family TEXT NOT NULL,
    frozen_end TEXT NOT NULL,
    is_dsr REAL,
    status TEXT NOT NULL DEFAULT 'watching',
    fwd_bars INTEGER NOT NULL DEFAULT 0,
    fwd_sharpe REAL,
    fwd_t REAL,
    z_required REAL,
    checkpoint INTEGER NOT NULL DEFAULT 0,
    added_at REAL NOT NULL,
    checked_at REAL,
    decided_at REAL
);
CREATE INDEX IF NOT EXISTS idx_watch_status ON watchlist(status);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    level TEXT NOT NULL,
    stage TEXT NOT NULL,
    message TEXT NOT NULL
);
"""

ASSET_FIELDS = {
    "first_bar", "last_bar", "n_bars", "last_fetch", "fail_count",
    "next_retry", "last_error", "quality", "asset_class", "grp", "kind", "role",
}
# Colonnes ajoutées après la première version du schéma : (table, colonne, définition).
MIGRATIONS = [
    ("assets", "kind", "TEXT NOT NULL DEFAULT 'price'"),
    ("assets", "role", "TEXT NOT NULL DEFAULT 'trade'"),
    # position détenue AVANT la dernière décision (exécution next_open : porte le gap de nuit)
    ("paper_books", "prev_position", "REAL"),
]
# Remplacés par des index couvrants (cf. SCHEMA) : même préfixe, donc redondants.
OBSOLETE_INDEXES = ("idx_res_verdict", "idx_res_asset", "idx_res_cell")
WAL_SIZE_LIMIT = 64 * 1024 * 1024
RESULT_COLUMNS = [
    "hyp_id", "asset_key", "family", "verdict", "score", "is_sharpe", "is_sr_pp",
    "oos_sharpe", "fwd_sharpe", "fwd_bars", "dsr", "n_trades", "max_dd", "metrics",
    "data_end", "frozen_end", "evaluated_at",
]
OHLCV = ["open", "high", "low", "close", "volume"]


def _clean_json(obj: Any) -> Any:
    """Remplace NaN/inf par None pour produire du JSON strict."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    return obj


def dumps(obj: Any) -> str:
    return json.dumps(_clean_json(obj), sort_keys=True, default=str)


def safe_filename(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


class Store:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.bars_dir = self.data_dir / "bars"
        self.bars_dir.mkdir(exist_ok=True)
        self.db_path = self.data_dir / "state.db"
        self.conn = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=30000")
        # après un checkpoint complet, le fichier -wal est ramené à cette taille (sinon il garde
        # sa taille maximale historique, plusieurs centaines de Mo)
        self.conn.execute(f"PRAGMA journal_size_limit={WAL_SIZE_LIMIT}")
        with self.conn:
            new_indexes = self._missing_indexes()
            self.conn.executescript(SCHEMA)
            self._migrate()
            for name in OBSOLETE_INDEXES:
                self.conn.execute(f"DROP INDEX IF EXISTS {name}")
        if new_indexes:
            # statistiques pour que le planificateur choisisse les index couvrants
            # (analysis_limit : échantillon, quelques secondes même sur des millions de lignes)
            self.conn.execute("PRAGMA analysis_limit=2000")
            self.conn.execute("ANALYZE")
        self._event_counter = 0
        self.journal_path = self.data_dir / "edges_journal.jsonl"
        self.reconcile_registry()

    def _missing_indexes(self) -> set[str]:
        wanted = set(re.findall(r"CREATE INDEX IF NOT EXISTS (\w+)", SCHEMA))
        have = {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        return wanted - have

    def checkpoint(self) -> tuple[int, int, int]:
        """Reporte le WAL dans la base sans attendre les lecteurs (PASSIVE). Appelé entre deux
        cycles : un dashboard ouvert ne doit plus pouvoir faire grossir le WAL indéfiniment.
        Retourne (busy, frames du WAL, frames reportées)."""
        row = self.conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        return tuple(row) if row else (0, 0, 0)

    def _migrate(self) -> None:
        """Ajoute les colonnes manquantes d'une base créée par une version antérieure."""
        for table, col, ddl in MIGRATIONS:
            cols = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            if col not in cols:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    # ------------------------------------------------------------------ utils
    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self.conn:
            yield self.conn

    def _rows(self, sql: str, params: Iterable = ()) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    # --------------------------------------------------------------------- kv
    def get_kv(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def set_kv(self, key: str, value: Any) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO kv(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, dumps(value)),
            )

    # ----------------------------------------------------------------- events
    def log_event(self, level: str, stage: str, message: str, ts: float | None = None) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO events(ts, level, stage, message) VALUES(?,?,?,?)",
                (ts or time.time(), level, stage, message[:2000]),
            )
        self._event_counter += 1
        if self._event_counter % 500 == 0:
            with self.tx() as c:
                c.execute("DELETE FROM events WHERE id <= (SELECT MAX(id) FROM events) - 20000")

    def recent_events(self, limit: int = 100) -> list[dict]:
        return self._rows("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))

    # ----------------------------------------------------------------- assets
    def upsert_asset(self, spec) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO assets(key, symbol, source, timeframe, asset_class, grp, kind, role) "
                "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                "asset_class=excluded.asset_class, grp=excluded.grp, kind=excluded.kind, role=excluded.role",
                (spec.key, spec.symbol, spec.source, spec.timeframe, spec.asset_class, spec.group,
                 getattr(spec, "kind", "price"), getattr(spec, "role", "trade")),
            )

    def get_asset(self, key: str) -> dict | None:
        rows = self._rows("SELECT * FROM assets WHERE key=?", (key,))
        return rows[0] if rows else None

    def list_assets(self) -> list[dict]:
        return self._rows("SELECT * FROM assets ORDER BY asset_class, key")

    def update_asset(self, key: str, **values: Any) -> None:
        bad = set(values) - ASSET_FIELDS
        if bad:
            raise KeyError(f"Champs asset inconnus: {bad}")
        if not values:
            return
        cols = ", ".join(f"{k}=?" for k in values)
        with self.tx() as c:
            c.execute(f"UPDATE assets SET {cols} WHERE key=?", (*values.values(), key))

    def eligible_assets(self, min_bars: int, keys: Iterable[str] | None = None) -> list[dict]:
        rows = self._rows("SELECT * FROM assets WHERE n_bars >= ? ORDER BY key", (min_bars,))
        if keys is not None:
            allowed = set(keys)
            rows = [r for r in rows if r["key"] in allowed]
        return rows

    # ------------------------------------------------------------------- bars
    def bars_path(self, key: str) -> Path:
        return self.bars_dir / f"{safe_filename(key)}.parquet"

    def read_bars(self, key: str) -> pd.DataFrame | None:
        path = self.bars_path(key)
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
        except Exception:
            # fichier corrompu (ne devrait pas arriver grâce à l'écriture atomique)
            return None
        return df

    def write_bars(self, key: str, df: pd.DataFrame) -> None:
        path = self.bars_path(key)
        tmp = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp)
        for attempt in range(10):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # Windows : fichier ouvert par un lecteur
                time.sleep(0.2 * (attempt + 1))
        os.replace(tmp, path)

    # ------------------------------------------------------------- hypotheses
    def insert_hypotheses(self, hyps: list[dict], now: float | None = None) -> int:
        now = time.time() if now is None else now
        with self.tx() as c:
            before = c.total_changes
            c.executemany(
                "INSERT OR IGNORE INTO hypotheses(id, asset_key, family, params, leader_key, "
                "status, created_at, updated_at) VALUES(?,?,?,?,?,'pending',?,?)",
                [
                    (h["id"], h["asset_key"], h["family"], dumps(h["params"]),
                     h.get("leader_key"), now, now)
                    for h in hyps
                ],
            )
            return c.total_changes - before

    def existing_ids(self, ids: Iterable[str]) -> set[str]:
        ids = list(ids)
        out: set[str] = set()
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            q = ",".join("?" * len(chunk))
            out |= {r[0] for r in self.conn.execute(f"SELECT id FROM hypotheses WHERE id IN ({q})", chunk)}
        return out

    def claim_hypotheses(self, n: int, lease_seconds: float, now: float | None = None) -> list[dict]:
        """Réserve atomiquement n hypothèses (pending ou location expirée)."""
        now = time.time() if now is None else now
        with self.tx() as c:
            rows = c.execute(
                "UPDATE hypotheses SET status='running', lease_until=?, updated_at=? "
                "WHERE id IN (SELECT id FROM hypotheses WHERE "
                "(status='pending' AND (lease_until IS NULL OR lease_until < ?)) "
                "OR (status='running' AND lease_until < ?) "
                "ORDER BY asset_key, created_at LIMIT ?) RETURNING *",
                (now + lease_seconds, now, now, now, n),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["params"] = json.loads(d["params"])
            out.append(d)
        out.sort(key=lambda d: (d["asset_key"], d["created_at"]))
        return out

    def complete_hypothesis(self, hyp_id: str, result: dict, now: float | None = None) -> str | None:
        """Enregistre le résultat ET met à jour registre/cimetière dans LA MÊME transaction.

        Retourne l'événement de cycle de vie : 'validated', 'died', 'revived' ou None.
        """
        now = time.time() if now is None else now
        row = {k: result.get(k) for k in RESULT_COLUMNS}
        row["hyp_id"] = hyp_id
        if isinstance(row.get("metrics"), dict):
            row["metrics"] = dumps(row["metrics"])
        for k in ("score", "is_sharpe", "is_sr_pp", "oos_sharpe", "fwd_sharpe", "dsr", "max_dd"):
            v = row.get(k)
            if v is not None and not math.isfinite(float(v)):
                row[k] = None
        cols = ",".join(RESULT_COLUMNS)
        q = ",".join("?" * len(RESULT_COLUMNS))
        upd = ",".join(f"{k}=excluded.{k}" for k in RESULT_COLUMNS if k != "hyp_id")
        with self.tx() as c:
            c.execute(
                f"INSERT INTO results({cols}) VALUES({q}) ON CONFLICT(hyp_id) DO UPDATE SET {upd}",
                [row[k] for k in RESULT_COLUMNS],
            )
            c.execute(
                "UPDATE hypotheses SET status='done', lease_until=NULL, updated_at=?, error=NULL WHERE id=?",
                (now, hyp_id),
            )
            event = self._update_registry(c, hyp_id, row, result, now)
        if event:
            self._journal(event, hyp_id, now)
        return event

    # ------------------------------------------------- registre & cimetière
    def _update_registry(self, c: sqlite3.Connection, hyp_id: str, row: dict, result: dict,
                         now: float) -> str | None:
        verdict = row.get("verdict")
        prev = c.execute("SELECT * FROM edge_registry WHERE hyp_id=?", (hyp_id,)).fetchone()
        metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
        if verdict in ("validated", "probation"):
            target = "alive" if verdict == "validated" else "probation"
            if prev is None:
                h = c.execute("SELECT params, leader_key FROM hypotheses WHERE id=?", (hyp_id,)).fetchone()
                c.execute(
                    "INSERT INTO edge_registry(hyp_id, asset_key, family, params, leader_key, status, "
                    "validated_at, frozen_end, first_score, first_is_sharpe, first_oos_sharpe, first_dsr, "
                    "first_metrics, last_checked, last_verdict, last_score, fwd_bars, fwd_sharpe) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (hyp_id, row["asset_key"], row["family"], h["params"] if h else "{}",
                     h["leader_key"] if h else None, target, now, row.get("frozen_end") or row.get("data_end"),
                     row.get("score"), row.get("is_sharpe"), row.get("oos_sharpe"), row.get("dsr"),
                     row.get("metrics"), now, verdict, row.get("score"), row.get("fwd_bars"),
                     row.get("fwd_sharpe")),
                )
                return verdict
            revived = prev["status"] in ("dead", "dropped")
            c.execute(
                "UPDATE edge_registry SET status=?, last_checked=?, last_verdict=?, last_score=?, "
                "fwd_bars=?, fwd_sharpe=?, revivals=revivals+? WHERE hyp_id=?",
                (target, now, verdict, row.get("score"), row.get("fwd_bars"), row.get("fwd_sharpe"),
                 1 if revived else 0, hyp_id),
            )
            if revived:
                return "revived"
            if prev["status"] == "probation" and target == "alive":
                return "promoted"
            if prev["status"] == "alive" and target == "probation":
                return "demoted"
            return None
        if prev is None:
            return None
        if prev["status"] == "probation":
            # un candidat en probation n'a jamais été un edge : il sort sans passer au cimetière
            # (deaths = compteur de générations, pour qu'un retour ouvre un nouveau paper)
            c.execute(
                "UPDATE edge_registry SET status='dropped', died_at=?, death_cause=?, deaths=deaths+1, "
                "last_checked=?, last_verdict=?, last_score=?, fwd_bars=?, fwd_sharpe=? WHERE hyp_id=?",
                (now, verdict, now, verdict, row.get("score"), row.get("fwd_bars"), row.get("fwd_sharpe"), hyp_id),
            )
            return "dropped"
        if prev["status"] == "alive":
            failed = [k for k, ok in (metrics.get("checks") or {}).items() if not ok]
            c.execute(
                "UPDATE edge_registry SET status='dead', died_at=?, death_cause=?, deaths=deaths+1, "
                "last_checked=?, last_verdict=?, last_score=?, fwd_bars=?, fwd_sharpe=? WHERE hyp_id=?",
                (now, verdict, now, verdict, row.get("score"), row.get("fwd_bars"), row.get("fwd_sharpe"), hyp_id),
            )
            c.execute(
                "INSERT INTO graveyard(hyp_id, asset_key, family, params, leader_key, validated_at, died_at, "
                "lifetime_days, cause, failed_checks, first_is_sharpe, first_oos_sharpe, last_is_sharpe, "
                "last_oos_sharpe, fwd_bars, fwd_sharpe, final_metrics) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (hyp_id, prev["asset_key"], prev["family"], prev["params"], prev["leader_key"],
                 prev["validated_at"], now, (now - prev["validated_at"]) / 86400, verdict, dumps(failed),
                 prev["first_is_sharpe"], prev["first_oos_sharpe"], row.get("is_sharpe"), row.get("oos_sharpe"),
                 row.get("fwd_bars"), row.get("fwd_sharpe"), row.get("metrics")),
            )
            return "died"
        c.execute("UPDATE edge_registry SET last_checked=?, last_verdict=?, last_score=?, fwd_bars=?, "
                  "fwd_sharpe=? WHERE hyp_id=?",
                  (now, verdict, row.get("score"), row.get("fwd_bars"), row.get("fwd_sharpe"), hyp_id))
        return None

    def _journal(self, event: str, hyp_id: str, now: float) -> None:
        """Deuxième copie lisible et append-only (survit même à une perte de la base)."""
        reg = self.get_registry_entry(hyp_id) or {}
        reg.pop("first_metrics", None)
        line = dumps({"ts": now, "event": event, **reg})
        try:
            with open(self.journal_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            pass  # la base reste la source de vérité

    def reconcile_registry(self) -> int:
        """Rattrapage au démarrage : tout résultat 'validated' doit figurer au registre
        (bases créées avant le registre, ou tout écart inattendu)."""
        with self.tx() as c:
            n = c.execute(
                "INSERT OR IGNORE INTO edge_registry(hyp_id, asset_key, family, params, leader_key, status, "
                "validated_at, frozen_end, first_score, first_is_sharpe, first_oos_sharpe, first_dsr, "
                "first_metrics, last_checked, last_verdict, last_score, fwd_bars, fwd_sharpe) "
                "SELECT r.hyp_id, r.asset_key, r.family, COALESCE(h.params, '{}'), h.leader_key, "
                "CASE WHEN r.verdict='validated' THEN 'alive' ELSE 'probation' END, "
                "COALESCE(r.evaluated_at, ?), COALESCE(r.frozen_end, r.data_end), r.score, r.is_sharpe, "
                "r.oos_sharpe, r.dsr, r.metrics, r.evaluated_at, r.verdict, r.score, r.fwd_bars, r.fwd_sharpe "
                "FROM results r LEFT JOIN hypotheses h ON h.id=r.hyp_id "
                "WHERE r.verdict IN ('validated','probation')",
                (time.time(),),
            ).rowcount
        missing = self.conn.execute(
            "SELECT COUNT(*) FROM results r LEFT JOIN edge_registry g ON g.hyp_id=r.hyp_id "
            "WHERE r.verdict IN ('validated','probation') AND g.hyp_id IS NULL").fetchone()[0]
        if missing:  # ne devrait jamais arriver : on le signale bruyamment
            raise RuntimeError(f"{missing} edges validés absents du registre après réconciliation")
        return max(n, 0)

    def _decode(self, rows: list[dict], *keys: str) -> list[dict]:
        for r in rows:
            for k in keys:
                if r.get(k):
                    r[k] = json.loads(r[k])
        return rows

    def get_registry_entry(self, hyp_id: str) -> dict | None:
        rows = self._decode(self._rows("SELECT * FROM edge_registry WHERE hyp_id=?", (hyp_id,)), "params")
        return rows[0] if rows else None

    def registry(self, status: str | None = None, limit: int = 1000) -> list[dict]:
        sql = ("SELECT g.*, a.symbol, a.timeframe, a.asset_class FROM edge_registry g "
               "LEFT JOIN assets a ON a.key=g.asset_key")
        args: list[Any] = []
        if status:
            sql += " WHERE g.status=?"
            args.append(status)
        sql += " ORDER BY g.status, COALESCE(g.last_score, g.first_score) DESC LIMIT ?"
        args.append(limit)
        rows = self._decode(self._rows(sql, args), "params")
        for r in rows:
            r.pop("first_metrics", None)
        return rows

    def graveyard(self, limit: int = 500) -> list[dict]:
        rows = self._rows(
            "SELECT g.*, a.symbol, a.timeframe, a.asset_class FROM graveyard g "
            "LEFT JOIN assets a ON a.key=g.asset_key ORDER BY g.died_at DESC LIMIT ?", (limit,))
        rows = self._decode(rows, "params", "failed_checks")
        for r in rows:
            r.pop("final_metrics", None)
        return rows

    def registry_counts(self) -> dict[str, int]:
        out = {r["status"]: r["n"] for r in self._rows(
            "SELECT status, COUNT(*) AS n FROM edge_registry GROUP BY status")}
        out["buried"] = self.conn.execute("SELECT COUNT(*) FROM graveyard").fetchone()[0]
        return out

    # ---------------------------------------------------------- paper trading
    def edges_to_paper(self) -> list[dict]:
        """Edges vivants ou en probation sans portefeuille paper pour leur vie actuelle
        (deaths = génération).

        Probation : un seul portefeuille par cellule (actif × famille), le meilleur DSR IS, et
        aucun si la cellule a déjà un portefeuille ouvert. Les variantes d'une cellule sont
        presque le même pari : les suivre toutes compterait N fois la même chance. Un edge
        validé (alive) a toujours le sien."""
        rows = self._decode(self._rows(
            "SELECT g.* FROM edge_registry g WHERE g.status IN ('alive','probation') AND NOT EXISTS ("
            "SELECT 1 FROM paper_books p WHERE p.hyp_id=g.hyp_id AND p.edge_gen=g.deaths) "
            "ORDER BY g.status='alive' DESC, g.first_dsr DESC NULLS LAST, g.validated_at, g.hyp_id"), "params")
        # cellule occupée : un portefeuille courant (edge vivant, même génération), ou un
        # portefeuille coupé pour drawdown (ouvrir une variante voisine = rejouer le même pari)
        busy = {(r[0], r[1]) for r in self.conn.execute(
            "SELECT p.asset_key, p.family FROM paper_books p JOIN edge_registry g ON g.hyp_id=p.hyp_id "
            "WHERE (p.status='open' AND g.status IN ('alive','probation') AND p.edge_gen=g.deaths) "
            "OR p.close_reason='max_dd'")}
        out = []
        for r in rows:
            cell = (r["asset_key"], r["family"])
            if r["status"] == "probation" and cell in busy:
                continue
            busy.add(cell)
            out.append(r)
        return sorted(out, key=lambda r: (r["validated_at"], r["hyp_id"]))

    def prune_paper_duplicates(self, now: float) -> int:
        """Clôt (raison 'cell_duplicate') les portefeuilles ouverts de probation en double dans
        une cellule. On garde celui d'un edge validé s'il y en a un, sinon le meilleur DSR IS :
        un choix fait sur les seules données IS, jamais sur la performance paper."""
        rows = self.conn.execute(
            "SELECT p.id, p.asset_key, p.family, g.status FROM paper_books p "
            "JOIN edge_registry g ON g.hyp_id=p.hyp_id WHERE p.status='open' "
            "ORDER BY g.status='alive' DESC, g.first_dsr DESC NULLS LAST, p.opened_at, p.id").fetchall()
        seen: set[tuple[str, str]] = set()
        drop = []
        for book_id, asset_key, family, status in rows:
            cell = (asset_key, family)
            if cell in seen and status == "probation":
                drop.append(book_id)
            else:
                seen.add(cell)
        for book_id in drop:
            self.close_paper_book(book_id, "cell_duplicate", now)
        return len(drop)

    def open_paper_book(self, hyp_id: str, edge_gen: int, asset_key: str, family: str, start_bar: str,
                        close: float, position: float, cost_bps: float, ppy: float, entry_cost: float,
                        now: float) -> int | None:
        """Ouvre un portefeuille (idempotent : un seul par (edge, génération)). Retourne son id."""
        equity = 1.0 - entry_cost
        with self.tx() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO paper_books(hyp_id, edge_gen, asset_key, family, status, opened_at, "
                "start_bar, last_bar, last_close, position, cost_bps, ppy, equity, peak, max_dd, n_trades, "
                "updated_at, prev_position) VALUES(?,?,?,?,'open',?,?,?,?,?,?,?,?,1,?,?,?,0)",
                (hyp_id, edge_gen, asset_key, family, now, start_bar, start_bar, close, position, cost_bps,
                 ppy, equity, 1 - equity, int(abs(position) > 1e-12), now))
            if cur.rowcount == 0:
                return None
            book_id = cur.lastrowid
            c.execute(
                "INSERT INTO paper_marks(book_id, bar_ts, close, position, new_position, ret, cost, equity, "
                "recorded_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (book_id, start_bar, close, 0.0, position, -entry_cost, entry_cost, equity, now))
        return book_id

    def open_paper_books(self) -> list[dict]:
        return self._rows(
            "SELECT p.*, g.status AS edge_status, g.deaths AS edge_deaths FROM paper_books p "
            "LEFT JOIN edge_registry g ON g.hyp_id=p.hyp_id WHERE p.status='open' ORDER BY p.id")

    def record_paper_step(self, book_id: int, state, sharpe: float | None, verdict: str, now: float,
                          close_reason: str | None = None) -> None:
        """Avance un portefeuille et journalise ses barres dans UNE transaction (reprise sûre)."""
        with self.tx() as c:
            c.executemany(
                "INSERT OR IGNORE INTO paper_marks(book_id, bar_ts, close, position, new_position, ret, cost, "
                "equity, recorded_at) VALUES(?,?,?,?,?,?,?,?,?)",
                [(book_id, m["bar_ts"], m["close"], m["position"], m["new_position"], m["ret"], m["cost"],
                  m["equity"], now) for m in state.marks])
            c.execute(
                "UPDATE paper_books SET last_bar=?, last_close=?, position=?, equity=?, peak=?, max_dd=?, "
                "n_bars=?, n_trades=?, sum_r=?, sum_r2=?, sharpe=?, verdict=?, updated_at=?, prev_position=?, "
                "status=CASE WHEN ? IS NULL THEN status ELSE 'closed' END, "
                "closed_at=CASE WHEN ? IS NULL THEN closed_at ELSE ? END, "
                "close_reason=COALESCE(?, close_reason) WHERE id=?",
                (state.last_bar.isoformat(), state.last_close, state.position, state.equity, state.peak,
                 state.max_dd, state.n_bars, state.n_trades, state.sum_r, state.sum_r2, sharpe, verdict, now,
                 state.prev_position, close_reason, close_reason, now, close_reason, book_id))

    def close_paper_book(self, book_id: int, reason: str, now: float) -> None:
        with self.tx() as c:
            c.execute("UPDATE paper_books SET status='closed', closed_at=?, close_reason=?, updated_at=? "
                      "WHERE id=? AND status='open'", (now, reason, now, book_id))

    def paper_books(self, status: str | None = None, hyp_id: str | None = None, limit: int = 1000) -> list[dict]:
        sql = ("SELECT p.*, h.params, h.leader_key, a.symbol, a.timeframe, a.asset_class, "
               "g.status AS edge_status FROM paper_books p "
               "LEFT JOIN hypotheses h ON h.id=p.hyp_id LEFT JOIN assets a ON a.key=p.asset_key "
               "LEFT JOIN edge_registry g ON g.hyp_id=p.hyp_id WHERE 1=1")
        args: list[Any] = []
        if status:
            sql += " AND p.status=?"
            args.append(status)
        if hyp_id:
            sql += " AND p.hyp_id=?"
            args.append(hyp_id)
        sql += " ORDER BY p.status DESC, p.opened_at DESC LIMIT ?"
        args.append(limit)
        return self._decode(self._rows(sql, args), "params")

    def paper_marks(self, book_id: int) -> list[dict]:
        return self._rows("SELECT * FROM paper_marks WHERE book_id=? ORDER BY bar_ts", (book_id,))

    def paper_counts(self) -> dict[str, int]:
        out = {f"open_{r['verdict']}": r["n"] for r in self._rows(
            "SELECT verdict, COUNT(*) AS n FROM paper_books WHERE status='open' GROUP BY verdict")}
        out["open"] = sum(out.values())
        out["closed"] = self.conn.execute("SELECT COUNT(*) FROM paper_books WHERE status='closed'").fetchone()[0]
        return out

    def claimable_count(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        return self.conn.execute(
            "SELECT COUNT(*) FROM hypotheses WHERE (status='pending' AND (lease_until IS NULL OR lease_until < ?)) "
            "OR (status='running' AND lease_until < ?)", (now, now)).fetchone()[0]

    def activity(self, since: float, bucket_s: int = 300) -> list[dict]:
        """Évaluations par tranche de temps (pour le graphique d'activité du dashboard)."""
        return self._rows(
            "SELECT CAST(evaluated_at / ? AS INTEGER) * ? AS t, COUNT(*) AS n, "
            "SUM(CASE WHEN verdict='validated' THEN 1 ELSE 0 END) AS validated "
            "FROM results WHERE evaluated_at >= ? GROUP BY 1 ORDER BY 1",
            (bucket_s, bucket_s, since))

    def fail_hypothesis(self, hyp_id: str, error: str, max_attempts: int, now: float | None = None,
                        retry_delay: float = 60.0) -> str:
        """Échec : remise en file avec délai croissant, ou abandon après max_attempts."""
        now = time.time() if now is None else now
        with self.tx() as c:
            row = c.execute("SELECT attempts FROM hypotheses WHERE id=?", (hyp_id,)).fetchone()
            attempts = (row["attempts"] if row else 0) + 1
            status = "error" if attempts >= max_attempts else "pending"
            retry_at = None if status == "error" else now + retry_delay * attempts
            c.execute(
                "UPDATE hypotheses SET status=?, attempts=?, error=?, lease_until=?, updated_at=? WHERE id=?",
                (status, attempts, error[:1000], retry_at, now, hyp_id),
            )
        return status

    def release_hypotheses(self, ids: Iterable[str]) -> None:
        ids = list(ids)
        if not ids:
            return
        with self.tx() as c:
            c.executemany(
                "UPDATE hypotheses SET status='pending', lease_until=NULL WHERE id=? AND status='running'",
                [(i,) for i in ids],
            )

    def reset_running(self) -> int:
        with self.tx() as c:
            return c.execute(
                "UPDATE hypotheses SET status='pending', lease_until=NULL WHERE status='running'"
            ).rowcount

    def hypothesis_counts(self) -> dict[str, int]:
        return {r["status"]: r["n"] for r in self._rows(
            "SELECT status, COUNT(*) AS n FROM hypotheses GROUP BY status")}

    def get_hypothesis(self, hyp_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM hypotheses WHERE id=?", (hyp_id,))
        if not rows:
            return None
        rows[0]["params"] = json.loads(rows[0]["params"])
        return rows[0]

    # ---------------------------------------------------------------- results
    def trial_srs(self, asset_key: str, family: str | None = None) -> list[float]:
        """Sharpe IS (par période) des essais déjà faits sur l'actif (et la famille si donnée)."""
        if family is None:
            return [r[0] for r in self.conn.execute(
                "SELECT is_sr_pp FROM results WHERE asset_key=? AND is_sr_pp IS NOT NULL", (asset_key,))]
        return [r[0] for r in self.conn.execute(
            "SELECT is_sr_pp FROM results WHERE asset_key=? AND family=? AND is_sr_pp IS NOT NULL",
            (asset_key, family))]

    def cell_best_dsr(self) -> dict[tuple[str, str], float]:
        """Meilleur DSR de chaque cellule (actif, famille) — entrée du contrôle FDR global."""
        return {(r[0], r[1]): float(r[2]) for r in self.conn.execute(
            "SELECT asset_key, family, MAX(dsr) FROM results WHERE dsr IS NOT NULL GROUP BY asset_key, family")}

    # ------------------------------------------------------- watchlist forward-only
    def watch_candidates(self, min_dsr: float, limit: int) -> list[dict]:
        """Quasi-edges pas encore suivis : recalés (critères IS ou OOS) mais DSR >= min_dsr.

        Un seul candidat par cellule (actif × famille), le meilleur DSR, et aucun dans une
        cellule déjà en suivi : les variantes d'une même cellule sont quasiment le même pari,
        elles prendraient des places et gonfleraient le seuil Bonferroni pour rien."""
        if limit <= 0:
            return []
        busy = {(r[0], r[1]) for r in self.conn.execute(
            "SELECT asset_key, family FROM watchlist WHERE status='watching'")}
        out: list[dict] = []
        batch, offset, max_scan = max(limit * 20, 500), 0, 50_000
        while len(out) < limit and offset < max_scan:
            rows = self._rows(
                "SELECT r.hyp_id, r.asset_key, r.family, r.dsr, r.data_end, r.metrics FROM results r "
                # « +r.verdict » : ne pas passer par l'index des verdicts (98 % de rejets, donc
                # toute la table) mais parcourir idx_res_dsr par DSR décroissant
                "WHERE +r.verdict IN ('rejected','rejected_oos') AND r.dsr >= ? AND r.is_sr_pp > 0 "
                "AND r.data_end IS NOT NULL AND r.hyp_id NOT IN (SELECT hyp_id FROM watchlist) "
                "ORDER BY r.dsr DESC, r.hyp_id LIMIT ? OFFSET ?", (min_dsr, batch, offset))
            for r in rows:
                cell = (r["asset_key"], r["family"])
                if cell in busy:
                    continue
                m = json.loads(r.pop("metrics") or "{}")
                if (m.get("checks") or {}).get("drawdown", True):
                    busy.add(cell)
                    out.append(r)
                    if len(out) >= limit:
                        break
            if len(rows) < batch:
                break
            offset += batch
        return out

    def prune_watch_duplicates(self, now: float) -> int:
        """Écarte (statut 'pruned') les doublons de cellule encore en suivi et jamais regardés
        (checkpoint 0) : on garde le meilleur DSR IS de chaque cellule. Le choix ne dépend que
        des données IS, jamais des barres forward, et aucun écarté n'a été jugé : les sortir du
        compte Bonferroni ne crée aucune fausse confirmation."""
        rows = self.conn.execute(
            "SELECT hyp_id, asset_key, family, checkpoint FROM watchlist WHERE status='watching' "
            "ORDER BY checkpoint DESC, is_dsr DESC NULLS LAST, added_at, hyp_id").fetchall()
        seen: set[tuple[str, str]] = set()
        drop = []
        for hyp_id, asset_key, family, checkpoint in rows:
            cell = (asset_key, family)
            if cell in seen and checkpoint == 0:
                drop.append(hyp_id)
            else:
                seen.add(cell)
        if drop:
            with self.tx() as c:
                c.executemany("UPDATE watchlist SET status='pruned', decided_at=? "
                              "WHERE hyp_id=? AND status='watching'", [(now, h) for h in drop])
        return len(drop)

    def add_watch(self, rows: Iterable[dict], now: float) -> int:
        rows = list(rows)
        with self.tx() as c:
            c.executemany(
                "INSERT OR IGNORE INTO watchlist(hyp_id, asset_key, family, frozen_end, is_dsr, added_at) "
                "VALUES(?,?,?,?,?,?)",
                [(r["hyp_id"], r["asset_key"], r["family"], r["data_end"], r.get("dsr"), now) for r in rows])
        return len(rows)

    def watch_count(self, status: str | None = None) -> int:
        """Sans statut : candidats comptés dans le Bonferroni (tous sauf les doublons écartés
        avant d'avoir été regardés)."""
        if status:
            return int(self.conn.execute("SELECT COUNT(*) FROM watchlist WHERE status=?", (status,)).fetchone()[0])
        return int(self.conn.execute("SELECT COUNT(*) FROM watchlist WHERE status<>'pruned'").fetchone()[0])

    def watch_counts(self) -> dict[str, int]:
        return {r[0]: int(r[1]) for r in self.conn.execute("SELECT status, COUNT(*) FROM watchlist GROUP BY status")}

    def update_watch(self, hyp_id: str, now: float, **fields: Any) -> None:
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.tx() as c:
            c.execute(f"UPDATE watchlist SET {cols}, checked_at=? WHERE hyp_id=? AND status='watching'",
                      [*fields.values(), now, hyp_id])

    def watchlist(self, status: str | None = None, limit: int = 1000) -> list[dict]:
        sql = ("SELECT w.*, h.params, h.leader_key, a.symbol, a.timeframe, a.asset_class FROM watchlist w "
               "LEFT JOIN hypotheses h ON h.id=w.hyp_id LEFT JOIN assets a ON a.key=w.asset_key WHERE 1=1")
        args: list[Any] = []
        if status:
            sql += " AND w.status=?"
            args.append(status)
        sql += (" ORDER BY CASE w.status WHEN 'confirmed' THEN 0 WHEN 'watching' THEN 1 ELSE 2 END, "
                "w.fwd_t DESC NULLS LAST LIMIT ?")
        args.append(limit)
        rows = self._rows(sql, args)
        for r in rows:
            r["params"] = json.loads(r["params"]) if r["params"] else {}
        return rows

    # ------------------------------------------------------- N effectif / rescoring
    def cell_neffs(self) -> dict[tuple[str, str], tuple[float, int]]:
        return {(r[0], r[1]): (float(r[2]), int(r[3])) for r in self.conn.execute(
            "SELECT asset_key, family, n_eff, n_total FROM cell_neff")}

    def set_cell_neffs(self, rows: Iterable[dict], now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self.tx() as c:
            c.executemany(
                "INSERT INTO cell_neff(asset_key, family, n_eff, n_total, sample, computed_at) "
                "VALUES(?,?,?,?,?,?) ON CONFLICT(asset_key, family) DO UPDATE SET n_eff=excluded.n_eff, "
                "n_total=excluded.n_total, sample=excluded.sample, computed_at=excluded.computed_at",
                [(r["asset_key"], r["family"], float(r["n_eff"]), int(r["n_total"]), int(r.get("sample") or 0),
                  now) for r in rows])

    def result_cells(self) -> list[tuple[str, str]]:
        return [(r[0], r[1]) for r in self.conn.execute(
            "SELECT DISTINCT asset_key, family FROM results WHERE dsr IS NOT NULL")]

    def iter_rescorable(self, batch: int = 5000) -> Iterator[list[dict]]:
        """Résultats à Sharpe IS positif (les seuls dont le DSR peut compter), par lots."""
        last = ""
        while True:
            rows = self._rows(
                "SELECT hyp_id, asset_key, family, verdict, is_sr_pp, oos_sharpe, dsr, metrics FROM results "
                "WHERE hyp_id > ? AND is_sr_pp > 0 AND dsr IS NOT NULL ORDER BY hyp_id LIMIT ?", (last, batch))
            if not rows:
                return
            last = rows[-1]["hyp_id"]
            yield rows

    def update_dsrs(self, rows: Iterable[tuple[float, str, str]]) -> None:
        """rows = (dsr, metrics_json, hyp_id)."""
        with self.tx() as c:
            c.executemany("UPDATE results SET dsr=?, metrics=? WHERE hyp_id=?", list(rows))

    def requeue_hypotheses(self, ids: Iterable[str], now: float | None = None) -> int:
        """Remet en file des hypothèses déjà évaluées (réévaluation complète)."""
        ids = list(ids)
        now = time.time() if now is None else now
        with self.tx() as c:
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                c.execute(f"UPDATE hypotheses SET status='pending', lease_until=NULL, attempts=0, updated_at=? "
                          f"WHERE id IN ({','.join('?' * len(chunk))})", [now, *chunk])
        return len(ids)

    def compact_results(self, compact_fn, batch: int = 2000) -> int:
        """Réécrit `metrics` en version compacte pour les verdicts sans suivi. Retourne le nb de lignes."""
        done = 0
        last = ""
        while True:
            rows = self.conn.execute(
                "SELECT hyp_id, verdict, metrics FROM results WHERE hyp_id > ? AND verdict IN "
                "('rejected','insufficient') ORDER BY hyp_id LIMIT ?", (last, batch)).fetchall()
            if not rows:
                return done
            upd = []
            for r in rows:
                m = json.loads(r["metrics"]) if r["metrics"] else {}
                small = compact_fn({"verdict": r["verdict"], "metrics": m})["metrics"]
                new = dumps(small)
                if new != r["metrics"]:
                    upd.append((new, r["hyp_id"]))
            with self.tx() as c:
                c.executemany("UPDATE results SET metrics=? WHERE hyp_id=?", upd)
            done += len(upd)
            last = rows[-1]["hyp_id"]

    def vacuum(self) -> None:
        self.conn.execute("VACUUM")

    def trial_stats(self, asset_key: str) -> tuple[int, float | None]:
        """Nombre d'essais déjà faits sur l'actif + variance des Sharpe IS (par période)."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS n, AVG(is_sr_pp) AS m, AVG(is_sr_pp*is_sr_pp) AS m2 "
            "FROM results WHERE asset_key=? AND is_sr_pp IS NOT NULL",
            (asset_key,),
        ).fetchone()
        n = int(row["n"] or 0)
        if n < 2:
            return n, None
        var = max(float(row["m2"]) - float(row["m"]) ** 2, 0.0) * n / (n - 1)
        return n, var

    def get_result(self, hyp_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM results WHERE hyp_id=?", (hyp_id,))
        if not rows:
            return None
        r = rows[0]
        r["metrics"] = json.loads(r["metrics"]) if r["metrics"] else {}
        return r

    def results_for_revalidation(self, older_than: float, limit: int = 200) -> list[dict]:
        return self._rows(
            "SELECT r.*, h.params, h.leader_key FROM results r JOIN hypotheses h ON h.id=r.hyp_id "
            "WHERE r.verdict IN ('validated','probation','decayed') AND r.evaluated_at < ? "
            "ORDER BY r.evaluated_at LIMIT ?",
            (older_than, limit),
        )

    def top_results(self, verdict: str | None = None, limit: int = 200,
                    asset_class: str | None = None) -> list[dict]:
        sql = ("SELECT r.*, h.params, h.leader_key, a.symbol, a.timeframe, a.asset_class "
               "FROM results r JOIN hypotheses h ON h.id=r.hyp_id "
               "LEFT JOIN assets a ON a.key=r.asset_key WHERE 1=1")
        args: list[Any] = []
        if verdict:
            sql += " AND r.verdict=?"
            args.append(verdict)
        if asset_class:
            sql += " AND a.asset_class=?"
            args.append(asset_class)
        sql += " ORDER BY r.score DESC NULLS LAST, r.is_sharpe DESC LIMIT ?"
        args.append(limit)
        rows = self._rows(sql, args)
        for r in rows:
            r["params"] = json.loads(r["params"]) if r["params"] else {}
            r["metrics"] = json.loads(r["metrics"]) if r["metrics"] else {}
        return rows

    def verdict_counts(self) -> dict[str, int]:
        return {r["verdict"]: r["n"] for r in self._rows(
            "SELECT verdict, COUNT(*) AS n FROM results GROUP BY verdict")}

    def family_stats(self) -> list[dict]:
        return self._rows(
            "SELECT family, COUNT(*) AS tested, "
            "SUM(CASE WHEN verdict='validated' THEN 1 ELSE 0 END) AS validated, "
            "SUM(CASE WHEN verdict IN ('validated','rejected_oos') THEN 1 ELSE 0 END) AS passed_is, "
            "AVG(is_sharpe) AS avg_is_sharpe, MAX(score) AS best_score "
            "FROM results GROUP BY family ORDER BY validated DESC, tested DESC"
        )

    def class_stats(self) -> list[dict]:
        # deux agrégats lisibles dans les index (comptes par actif ; validés, peu nombreux)
        # au lieu d'un parcours de toute la table
        return self._rows(
            "SELECT a.asset_class AS asset_class, SUM(t.n) AS tested, SUM(t.v) AS validated FROM ("
            "SELECT asset_key, COUNT(*) AS n, 0 AS v FROM results GROUP BY asset_key "
            "UNION ALL SELECT asset_key, 0, COUNT(*) FROM results WHERE verdict='validated' "
            "GROUP BY asset_key) t JOIN assets a ON a.key=t.asset_key GROUP BY a.asset_class "
            "ORDER BY validated DESC, tested DESC"
        )
