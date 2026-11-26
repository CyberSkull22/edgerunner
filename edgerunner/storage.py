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
    quality TEXT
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
CREATE INDEX IF NOT EXISTS idx_res_verdict ON results(verdict, score);
CREATE INDEX IF NOT EXISTS idx_res_asset ON results(asset_key);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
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
    "next_retry", "last_error", "quality", "asset_class", "grp",
}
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
        with self.conn:
            self.conn.executescript(SCHEMA)
        self._event_counter = 0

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
                "INSERT INTO assets(key, symbol, source, timeframe, asset_class, grp) "
                "VALUES(?,?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                "asset_class=excluded.asset_class, grp=excluded.grp",
                (spec.key, spec.symbol, spec.source, spec.timeframe, spec.asset_class, spec.group),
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
        now = now or time.time()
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
        now = now or time.time()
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

    def complete_hypothesis(self, hyp_id: str, result: dict, now: float | None = None) -> None:
        now = now or time.time()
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

    def fail_hypothesis(self, hyp_id: str, error: str, max_attempts: int, now: float | None = None,
                        retry_delay: float = 60.0) -> str:
        """Échec : remise en file avec délai croissant, ou abandon après max_attempts."""
        now = now or time.time()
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
    def trial_srs(self, asset_key: str) -> list[float]:
        """Sharpe IS (par période) de tous les essais déjà faits sur l'actif."""
        return [r[0] for r in self.conn.execute(
            "SELECT is_sr_pp FROM results WHERE asset_key=? AND is_sr_pp IS NOT NULL", (asset_key,))]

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
            "WHERE r.verdict IN ('validated','decayed') AND r.evaluated_at < ? "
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
        return self._rows(
            "SELECT a.asset_class AS asset_class, COUNT(*) AS tested, "
            "SUM(CASE WHEN r.verdict='validated' THEN 1 ELSE 0 END) AS validated "
            "FROM results r JOIN assets a ON a.key=r.asset_key GROUP BY a.asset_class "
            "ORDER BY validated DESC, tested DESC"
        )
