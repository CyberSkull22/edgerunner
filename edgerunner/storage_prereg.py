"""Requêtes de la piste confirmatoire pré-enregistrée (cf. prereg.py)."""

from __future__ import annotations

import json
from typing import Any

# Une ligne par hypothèse JAMAIS déclarée : une hypothèse retirée de la config reste (status
# 'withdrawn') et continue de compter dans la correction du multiple testing.
PREREG_SCHEMA = """
CREATE TABLE IF NOT EXISTS prereg (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    asset_key TEXT NOT NULL,
    family TEXT NOT NULL,
    params TEXT NOT NULL,
    test TEXT NOT NULL,
    rationale TEXT,
    published TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    declared_at REAL NOT NULL,
    registered_at REAL,
    frozen_end TEXT,
    hist_start TEXT,
    hist_bars INTEGER,
    hist_sharpe REAL,
    hist_return REAL,
    hist_t REAL,
    hist_p REAL,
    hist_alpha_t REAL,
    hist_mean_t REAL,
    hist_beta REAL,
    hist_years REAL,
    pub_status TEXT,
    pub_bars INTEGER,
    pub_years REAL,
    pub_t REAL,
    pub_p REAL,
    pub_sharpe REAL,
    pub_return REAL,
    discovered TEXT,
    theme TEXT,
    hist_vol REAL,
    fwd_tmax REAL,
    fwd_e REAL,
    fwd_e_neg REAL,
    fwd_status TEXT NOT NULL DEFAULT 'waiting',
    fwd_bars INTEGER NOT NULL DEFAULT 0,
    fwd_sharpe REAL,
    fwd_return REAL,
    fwd_t REAL,
    z_required REAL,
    checkpoint INTEGER NOT NULL DEFAULT 0,
    last_bar TEXT,
    checked_at REAL,
    decided_at REAL
);
"""

PREREG_FIELDS = {
    "registered_at", "frozen_end", "hist_start", "hist_bars", "hist_sharpe", "hist_return", "hist_t", "hist_p",
    "hist_alpha_t", "hist_mean_t", "hist_beta", "hist_years", "fwd_status", "fwd_bars", "fwd_sharpe", "fwd_return", "fwd_t", "z_required",
    "checkpoint", "last_bar", "checked_at", "decided_at",
    "pub_status", "pub_bars", "pub_years", "pub_t", "pub_p", "pub_sharpe", "pub_return",
    "hist_vol", "fwd_tmax", "fwd_e", "fwd_e_neg",
}


class PreregStore:
    """Mixin de `Store` (voir `storage.py`)."""

    def sync_prereg(self, specs: list[dict], now: float) -> dict[str, list[str]]:
        """Aligne la table sur la config : nouvelles hypothèses déclarées, absentes retirées,
        revenues réactivées. Rien n'est jamais supprimé."""
        out: dict[str, list[str]] = {"declared": [], "withdrawn": [], "restored": []}
        have = {r["id"]: r["status"] for r in self._rows("SELECT id, status FROM prereg")}
        wanted = {h["id"] for h in specs}
        with self.tx() as c:
            for h in specs:
                if h["id"] not in have:
                    c.execute("INSERT INTO prereg(id, name, asset_key, family, params, test, rationale, published, "
                              "discovered, theme, declared_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                              (h["id"], h["name"], h["asset_key"], h["family"], json.dumps(h["params"], sort_keys=True),
                               h["test"], h.get("rationale") or "", h.get("published"), h.get("discovered"),
                               h.get("theme"), now))
                    out["declared"].append(h["name"])
                    continue
                # date de publication : un fait, pas un choix. Renseignée une fois (hypothèses déclarées
                # avant le champ), puis figée : la déplacer après avoir vu le test serait du bricolage.
                if h.get("published"):
                    c.execute("UPDATE prereg SET published=? WHERE id=? AND published IS NULL AND pub_status IS NULL",
                              (h["published"], h["id"]))
                if h.get("theme"):  # thème = a priori du dimensionnement, pas une partie du test
                    c.execute("UPDATE prereg SET theme=? WHERE id=?", (h["theme"], h["id"]))
                if have[h["id"]] == "withdrawn":
                    c.execute("UPDATE prereg SET status='active' WHERE id=?", (h["id"],))
                    out["restored"].append(h["name"])
            for hid, status in have.items():
                if status == "active" and hid not in wanted:
                    c.execute("UPDATE prereg SET status='withdrawn' WHERE id=?", (hid,))
                    out["withdrawn"].append(hid)
        return out

    def prereg_rows(self, status: str | None = None) -> list[dict]:
        sql = "SELECT * FROM prereg"
        args: tuple = ()
        if status:
            sql += " WHERE status=?"
            args = (status,)
        rows = self._rows(sql + " ORDER BY declared_at, name", args)
        for r in rows:
            r["params"] = json.loads(r["params"]) if r.get("params") else {}
        return rows

    def prereg_declared(self) -> int:
        """Nombre d'hypothèses jamais déclarées : le m de la correction (retirées comprises)."""
        return int(self.conn.execute("SELECT COUNT(*) FROM prereg").fetchone()[0])

    def update_prereg(self, hid: str, **fields: Any) -> None:
        bad = set(fields) - PREREG_FIELDS
        if bad:
            raise ValueError(f"Champs prereg inconnus: {sorted(bad)}")
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.tx() as c:
            c.execute(f"UPDATE prereg SET {cols} WHERE id=?", (*fields.values(), hid))
