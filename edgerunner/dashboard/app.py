"""Dashboard : API JSON (FastAPI) + une page HTML statique."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from ..config import Settings
from ..engine import backtest_hypothesis
from ..processing import DatasetCache
from ..storage import Store, _clean_json

STATIC = Path(__file__).with_name("static")
MAX_POINTS = 1500


def _downsample(s: pd.Series, n: int = MAX_POINTS) -> pd.Series:
    if len(s) <= n:
        return s
    idx = np.unique(np.linspace(0, len(s) - 1, n).astype(int))
    return s.iloc[idx]


def create_app(data_dir: str | Path, cost_lookup: dict | None = None, settings: Settings | None = None) -> FastAPI:
    """`settings` : mêmes conventions d'exécution/coûts que le pipeline pour les courbes.
    `cost_lookup` (compat) : coûts par classe si `settings` n'est pas fourni."""
    data_dir = Path(data_dir)
    if settings is None:
        settings = Settings(data_dir=data_dir, costs_bps=dict(cost_lookup or {"default": 0.0}),
                            slippage_bps=0.0, short_cost_annual_bps={"default": 0.0})
    app = FastAPI(title="EdgeRunner", docs_url="/api/docs")
    local = threading.local()  # une connexion SQLite par thread du serveur
    slow_cache: dict[str, tuple[float, object]] = {}

    def cached(key: str, fn, ttl: float = 60.0):
        """Agrégats sur toute la table results (millions de lignes) : la page les redemande
        toutes les 12 s, ils ne bougent qu'à l'échelle du cycle."""
        hit = slow_cache.get(key)
        now = time.time()
        if hit is None or now - hit[0] > ttl:
            hit = (now, fn())
            slow_cache[key] = hit
        return hit[1]

    def store() -> Store:
        if getattr(local, "store", None) is None:
            local.store = Store(data_dir)
            local.cache = DatasetCache(local.store, maxsize=8, baskets={**settings.baskets, **settings.research_baskets})
        return local.store

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/summary")
    def summary():
        st = store()
        hb = st.get_kv("runner") or {}
        now = time.time()
        age = now - hb["ts"] if hb.get("ts") else None
        state = hb.get("state", "never")
        if state == "running" and age is not None and age > 900:
            state = "stale"
        assets = st.list_assets()
        recent = st.conn.execute("SELECT COUNT(*) FROM results WHERE evaluated_at >= ?", (now - 600,)).fetchone()[0]
        return _clean_json({
            "now": now,
            "runner": {**hb, "state": state, "age_s": age},
            "hypotheses": st.hypothesis_counts(),
            "verdicts": st.verdict_counts(),
            "registry": st.registry_counts(),
            "paper": st.paper_counts(),
            "watchlist": st.watch_counts(),
            "throughput_per_min": recent / 10.0,
            "assets": {
                "total": len(assets),
                "with_data": sum(1 for a in assets if (a.get("n_bars") or 0) > 0),
                "failing": sum(1 for a in assets if a.get("last_error")),
                "bars": sum(int(a.get("n_bars") or 0) for a in assets),
            },
            "last_cycle": st.get_kv("last_cycle"),
        })

    @app.get("/api/edges")
    def edges(verdict: str | None = Query("validated"), asset_class: str | None = None,
              limit: int = Query(200, ge=1, le=2000)):
        rows = store().top_results(verdict=verdict or None, asset_class=asset_class or None, limit=limit)
        out = []
        for r in rows:
            m = r.get("metrics") or {}
            out.append({
                "id": r["hyp_id"], "asset_key": r["asset_key"], "symbol": r.get("symbol"),
                "timeframe": r.get("timeframe"), "asset_class": r.get("asset_class"),
                "family": r["family"], "params": r["params"], "leader_key": r.get("leader_key"),
                "verdict": r["verdict"], "score": r["score"], "is_sharpe": r["is_sharpe"],
                "oos_sharpe": r["oos_sharpe"], "fwd_sharpe": r.get("fwd_sharpe"),
                "fwd_bars": r.get("fwd_bars"), "dsr": r["dsr"], "n_trades": r["n_trades"],
                "max_dd": r["max_dd"], "alpha_t": m.get("alpha_t"),
                "consistency": m.get("consistency"), "evaluated_at": r["evaluated_at"],
            })
        return _clean_json(out)

    @app.get("/api/edge/{hyp_id}")
    def edge_detail(hyp_id: str):
        st = store()
        res = st.get_result(hyp_id)
        hyp = st.get_hypothesis(hyp_id)
        if not res or not hyp:
            raise HTTPException(404, "hypothèse inconnue")
        cache: DatasetCache = local.cache
        ds = cache.get(hyp["asset_key"])
        curve = None
        if ds is not None and len(ds) > 10:
            leader = None
            if hyp.get("leader_key"):
                lds = cache.get(hyp["leader_key"])
                leader = lds.df if lds is not None else None
            asset = st.get_asset(hyp["asset_key"]) or {}
            bt = backtest_hypothesis(hyp, ds, leader, settings, asset.get("asset_class") or "default")
            eq = _downsample(bt.equity)
            bh = (1 + bt.asset_returns).cumprod().reindex(eq.index)
            curve = {
                "t": [t.isoformat() for t in eq.index],
                "strategy": eq.round(5).tolist(),
                "buy_hold": bh.round(5).tolist(),
                "split_ts": res["metrics"].get("split_ts"),
                "frozen_end": res.get("frozen_end"),
            }
        deaths = [g for g in st._rows("SELECT * FROM graveyard WHERE hyp_id=? ORDER BY died_at", (hyp_id,))]
        for g in deaths:
            g.pop("final_metrics", None)
        books = st.paper_books(hyp_id=hyp_id)
        paper = None
        if books:
            b = books[0]  # le plus récent (ouvert en priorité)
            marks = st.paper_marks(b["id"])
            eq = _downsample(pd.Series([m["equity"] for m in marks], index=[m["bar_ts"] for m in marks]))
            paper = {**b, "curve": {"t": list(eq.index), "equity": eq.round(5).tolist()}}
        return _clean_json({"hypothesis": hyp, "result": res, "curve": curve,
                            "registry": st.get_registry_entry(hyp_id), "deaths": deaths,
                            "paper": paper, "paper_books": len(books)})

    @app.get("/api/lab")
    def lab_api():
        from ..lab import lab_report
        return _clean_json(cached("lab", lambda: lab_report(store()), ttl=30.0))

    @app.get("/api/prereg")
    def prereg_api():
        from ..prereg import prereg_report
        return _clean_json(cached("prereg", lambda: prereg_report(store()), ttl=30.0))

    @app.get("/api/bot")
    def bot_api():
        from ..botfeed import bot_report
        return _clean_json(bot_report(store()))

    @app.get("/api/registry")
    def registry(status: str | None = Query(None), limit: int = Query(500, ge=1, le=5000)):
        return _clean_json(store().registry(status=status or None, limit=limit))

    @app.get("/api/graveyard")
    def graveyard(limit: int = Query(500, ge=1, le=5000)):
        return _clean_json(store().graveyard(limit=limit))

    @app.get("/api/paper")
    def paper(status: str | None = Query(None), limit: int = Query(500, ge=1, le=5000)):
        return _clean_json(store().paper_books(status=status or None, limit=limit))

    @app.get("/api/watchlist")
    def watchlist(status: str | None = Query(None), limit: int = Query(500, ge=1, le=5000)):
        return _clean_json(store().watchlist(status=status or None, limit=limit))

    @app.get("/api/activity")
    def activity(hours: float = Query(6, gt=0, le=24 * 14), bucket: int = Query(300, ge=60, le=86400)):
        return _clean_json(store().activity(time.time() - hours * 3600, bucket))

    @app.get("/api/families")
    def families():
        return _clean_json(cached("families", lambda: store().family_stats()))

    @app.get("/api/classes")
    def classes():
        return _clean_json(cached("classes", lambda: store().class_stats()))

    @app.get("/api/assets")
    def assets():
        rows = store().list_assets()
        for r in rows:
            r.pop("quality", None)
        return _clean_json(rows)

    @app.get("/api/events")
    def events(limit: int = Query(80, ge=1, le=1000)):
        return _clean_json(store().recent_events(limit))

    return app
