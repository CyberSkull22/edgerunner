"""Requêtes du suivi forward : portefeuilles paper et watchlist hors échantillon."""

from __future__ import annotations

import json
from typing import Any, Iterable

class ForwardStore:
    """Mixin de `Store` (voir `storage.py`)."""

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

    # ------------------------------------------------------- watchlist forward-only
    def watch_candidates(self, min_dsr: float, limit: int, families: set[str] | None = None) -> list[dict]:
        """Quasi-edges pas encore suivis : recalés (critères IS ou OOS) mais DSR >= min_dsr.

        Un seul candidat par cellule (actif × famille), le meilleur DSR, et aucun dans une
        cellule déjà en suivi : les variantes d'une même cellule sont quasiment le même pari,
        elles prendraient des places et gonfleraient le seuil Bonferroni pour rien.
        `families` (si donné) restreint les quasi-edges (pas les validés / probations) à ces
        familles : un candidat sans a priori économique coûte du α à tous les autres."""
        if limit <= 0:
            return []
        busy = {(r[0], r[1]) for r in self.conn.execute(
            "SELECT asset_key, family FROM watchlist WHERE status='watching'")}
        out: list[dict] = []
        # D'abord les edges validés et en probation : leur OOS (30 % finaux) a servi de filtre à
        # des millions d'hypothèses, ce n'est plus un hors-échantillon. Seules les barres
        # postérieures au gel, jugées par la watchlist, peuvent les CONFIRMER.
        for r in self._rows(
                "SELECT r.hyp_id, r.asset_key, r.family, r.dsr, r.data_end FROM results r "
                "WHERE r.verdict IN ('validated','probation') AND r.data_end IS NOT NULL "
                "AND r.hyp_id NOT IN (SELECT hyp_id FROM watchlist) ORDER BY r.dsr DESC, r.hyp_id"):
            cell = (r["asset_key"], r["family"])
            if cell not in busy:
                busy.add(cell)
                out.append(r)
                if len(out) >= limit:
                    return out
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
                if cell in busy or (families is not None and r["family"] not in families):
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

    def unjudged_watch(self) -> list[dict]:
        """Candidats en suivi jamais jugés (checkpoint 0), avec le verdict de leur hypothèse."""
        return self._rows(
            "SELECT w.hyp_id, w.asset_key, w.family, r.verdict FROM watchlist w "
            "LEFT JOIN results r ON r.hyp_id=w.hyp_id WHERE w.status='watching' AND w.checkpoint=0")

    def prune_watch(self, hyp_ids: Iterable[str], now: float) -> int:
        """Écarte (statut 'pruned', hors compte Bonferroni) des candidats JAMAIS jugés. Réservé à
        des règles qui ne regardent pas les barres forward (doublon, actif non tradable, a priori) :
        aucun écarté n'ayant été jugé, les sortir du compte ne crée aucune fausse confirmation."""
        ids = list(hyp_ids)
        if ids:
            with self.tx() as c:
                c.executemany("UPDATE watchlist SET status='pruned', decided_at=? "
                              "WHERE hyp_id=? AND status='watching' AND checkpoint=0", [(now, h) for h in ids])
        return len(ids)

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

    def watch_family_counts(self) -> dict[str, int]:
        """Candidats comptés dans le Bonferroni (hors doublons écartés), par famille."""
        return {r[0]: int(r[1]) for r in self.conn.execute(
            "SELECT family, COUNT(*) FROM watchlist WHERE status<>'pruned' GROUP BY family")}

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

    def paper_returns(self) -> list[dict]:
        """Rendements paper barre par barre de tous les portefeuilles (portefeuille du labo)."""
        return self._rows(
            "SELECT m.book_id, m.bar_ts, m.ret, b.asset_key, b.family, b.status FROM paper_marks m "
            "JOIN paper_books b ON b.id=m.book_id ORDER BY m.bar_ts")
