"""Le labo de bout en bout : paniers cross-section dans le pipeline (séquentiel et parallèle),
carry FX, FDR pondéré, migration de méthodologie, mode espace épuisé, puissance, portefeuille."""

from __future__ import annotations

import numpy as np
import pytest

from edgerunner.collector import SyntheticSource
from edgerunner.config import load_config
from edgerunner.lab import lab_portfolio, lab_report, power_analysis
from edgerunner.config import Thresholds
from edgerunner.pipeline import METHODOLOGY, Pipeline
from edgerunner.signals import FAMILIES

TRADE = ["MOM_A", "MOM_B", "RW_A", "RW_B", "MR_A"]


def _cfg(tmp_path, sub, universe=None, baskets=None, **settings):
    base = {"data_dir": str(tmp_path / sub), "seed": 5, "hypotheses_per_cycle": 200, "min_bars": 500,
            "retry_base_delay": 0.0, "claim_chunk": 10, "eval_batch": 1000, "workers": 1,
            "power_refresh_hours": 0, "explore": True}
    base.update(settings)
    uni = universe or [{"group": "g", "source": "synthetic", "asset_class": "equity_etf", "timeframes": ["1d"],
                        "symbols": TRADE}]
    return load_config(overrides={"settings": base, "sources": {"synthetic": {}}, "universe": uni,
                                  "baskets": baskets if baskets is not None else [{"name": "g", "groups": ["g"]}]})


def _pipe(cfg, n_max=2500):
    return Pipeline(cfg, sources={"synthetic": SyntheticSource(n_max=n_max, phi=0.15)}, sleep=lambda s: None)


def _run_until_basket_hyps(p, cycles=6):
    for _ in range(cycles):
        p.run_cycle()
        n = p.store.conn.execute("SELECT COUNT(*) FROM results WHERE asset_key LIKE 'basket:%'").fetchone()[0]
        if n >= 10:
            return n
    return n


def test_baskets_are_registered_researched_and_evaluated(tmp_path):
    p = _pipe(_cfg(tmp_path, "a"))
    try:
        n = _run_until_basket_hyps(p)
        assert n >= 10
        row = p.store.get_asset("basket:g:1d")
        assert row["kind"] == "basket" and row["asset_class"] == "basket" and row["n_bars"] > 500
        fams = {r[0] for r in p.store.conn.execute("SELECT DISTINCT family FROM hypotheses WHERE asset_key LIKE 'basket:%'")}
        assert fams and all(FAMILIES[f].basket for f in fams) and "xs_carry" not in fams  # pas de carry ici
        single = {r[0] for r in p.store.conn.execute("SELECT DISTINCT family FROM hypotheses WHERE asset_key NOT LIKE 'basket:%'")}
        assert not any(FAMILIES[f].basket for f in single)
        errs = p.store.conn.execute("SELECT COUNT(*) FROM hypotheses WHERE status='error'").fetchone()[0]
        assert errs == 0
        assert p._n_cells > 5 * len(TRADE)  # les cellules des paniers comptent dans le BH
    finally:
        p.store.close()


def test_basket_evaluation_parallel_matches_sequential(tmp_path):
    out = {}
    for w in (1, 2):
        p = _pipe(_cfg(tmp_path, f"w{w}", workers=w, hypotheses_per_cycle=120))
        try:
            p.run_cycle()
            out[w] = {r[0]: (r[1], round(r[2] or 0, 9)) for r in p.store.conn.execute(
                "SELECT hyp_id, verdict, dsr FROM results WHERE asset_key LIKE 'basket:%'")}
        finally:
            p.close()
            p.store.close()
    assert out[1] and out[1] == out[2]


def test_fx_carry_enrichment(tmp_path):
    uni = [{"group": "fx", "source": "synthetic", "asset_class": "fx", "timeframes": ["1d"],
            "symbols": ["EURUSD=X", "USDJPY=X", "EURJPY=X"]},
           {"group": "rates", "source": "synthetic", "asset_class": "short_rate", "role": "signal", "kind": "series",
            "timeframes": ["1d"], "symbols": ["RT_USD", "RT_EUR", "RT_JPY"]}]
    cfg = _cfg(tmp_path, "fx", universe=uni, baskets=[{"name": "fx", "groups": ["fx"]}],
               fx_carry={"enabled": True, "rates": {"USD": "synthetic:RT_USD", "EUR": "synthetic:RT_EUR",
                                                    "JPY": "synthetic:RT_JPY"}})
    p = _pipe(cfg)
    try:
        p.run_cycle()
        bars = p.store.read_bars("synthetic:EURUSD=X:1d")
        assert "carry" in bars.columns and bars["carry"].notna().mean() > 0.9
        eur, usd = p.cache.get("synthetic:RT_EUR:1d").df["close"], p.cache.get("synthetic:RT_USD:1d").df["close"]
        t = bars.index[-1]
        assert bars["carry"].iloc[-1] == pytest.approx((eur.asof(t) - usd.asof(t)) / 100)
        ds = p.cache.get("basket:fx:1d")
        assert ds is not None and ds.carry is not None
        assert p._basket_rows()[0]["has_carry"] is True
        assert p._enrich_carry() == 0  # rien de neuf : pas de réécriture
    finally:
        p.store.close()


def test_weighted_fdr_weights_average_one_and_favour_priors(tmp_path):
    p = _pipe(_cfg(tmp_path, "w"))
    try:
        ws = list(p._cell_w.values())
        assert len(ws) == p._n_cells and np.mean(ws) == pytest.approx(1.0)
        k = "synthetic:RW_A:1d"
        assert p.cell_weight(k, "tsmom") > p.cell_weight(k, "sma_cross") > p.cell_weight(k, "day_of_week")
    finally:
        p.store.close()


def test_methodology_migration_requeues_and_keeps_forward_tracking(tmp_path):
    uni = [{"group": "g", "source": "synthetic", "asset_class": "equity_etf", "timeframes": ["1d"], "symbols": TRADE},
           {"group": "s", "source": "synthetic", "asset_class": "equity", "role": "signal", "timeframes": ["1d"],
            "symbols": ["RW_S"]}]
    p = _pipe(_cfg(tmp_path, "m", universe=uni, baskets=[]))
    try:
        p.run_cycle()
        done = p.store.hypothesis_counts().get("done", 0)
        assert done > 0 and p.store.get_kv("methodology") == METHODOLOGY
        # une hypothèse sur un actif devenu non tradable, dont une suivie en watchlist
        p.store.insert_hypotheses([{"id": "s1", "asset_key": "synthetic:RW_S:1d", "family": "tsmom",
                                    "params": {"lookback": 5, "mode": "long_short"}},
                                   {"id": "s2", "asset_key": "synthetic:RW_S:1d", "family": "tsmom",
                                    "params": {"lookback": 10, "mode": "long_short"}}])
        p.store.conn.execute("UPDATE hypotheses SET status='done' WHERE id IN ('s1','s2')")
        p.store.add_watch([{"hyp_id": "s2", "asset_key": "synthetic:RW_S:1d", "family": "tsmom",
                            "data_end": "2020-01-01", "dsr": 0.6}], 0.0)
        p.store.set_kv("methodology", "ancienne")
        mig = p.migrate_methodology()
        assert mig["deleted"] == 1 and mig["requeued"] >= done
        assert p.store.get_hypothesis("s1") is None and p.store.get_hypothesis("s2") is not None
        assert p.store.get_kv("vacuum_due") and p.store.get_kv("methodology") == METHODOLOGY
        assert p.migrate_methodology() is None  # une seule fois
    finally:
        p.store.close()


def test_exhausted_space_sleeps_and_stops_drawing(tmp_path):
    p = _pipe(_cfg(tmp_path, "x", exhausted_min_new=10_000, exhausted_sleep_seconds=999))
    try:
        p.run_cycle()
        assert p.store.get_kv("space_exhausted")
        assert not p.has_more_work() and p.idle_delay() == 999
        out = p.run_cycle()
        assert out["research"].get("exhausted") is True and out["research"]["proposed"] == 0
    finally:
        p.store.close()


def test_power_analysis_is_monotone_and_priors_help():
    th = Thresholds()
    res = power_analysis(2800, 35, 2000, {"strong": 1.8, "weak": 0.45}, th, n_sims=40,
                         sharpes=(0.25, 1.0, 2.0, 3.0))
    strong = [r["p_detect"]["strong"] for r in res["rows"]]
    weak = [r["p_detect"]["weak"] for r in res["rows"]]
    assert strong[0] == 0.0 and strong[-1] >= 0.9
    assert all(b >= a - 0.1 for a, b in zip(strong, strong[1:]))
    assert all(s >= w for s, w in zip(strong, weak))
    md = res["min_detectable_sharpe"]
    assert md["strong"] is not None and md["weak"] is None or md["strong"] <= md["weak"]


def test_lab_portfolio_equal_weights_active_books():
    rows = [{"book_id": 1, "bar_ts": "2024-01-02T00:00:00+00:00", "ret": 0.02},
            {"book_id": 2, "bar_ts": "2024-01-02T00:00:00+00:00", "ret": 0.00},
            {"book_id": 1, "bar_ts": "2024-01-03T00:00:00+00:00", "ret": -0.01}]
    pf = lab_portfolio(rows)
    assert pf["n_books"] == 2 and pf["n_days"] == 2
    assert pf["total_return"] == pytest.approx(1.01 * 0.99 - 1)


def test_lab_report_and_watchlist_takes_validated_first(tmp_path):
    p = _pipe(_cfg(tmp_path, "r"))
    try:
        p.run_cycle()
        hid = p.store.conn.execute("SELECT hyp_id FROM results WHERE verdict='rejected' LIMIT 1").fetchone()[0]
        p.store.conn.execute("UPDATE results SET verdict='probation', dsr=0.2, data_end='2020-01-01' WHERE hyp_id=?",
                             (hid,))
        p.store.conn.execute("DELETE FROM watchlist")  # cellule libre
        cands = p.store.watch_candidates(0.5, 5)
        assert cands and cands[0]["hyp_id"] == hid  # même avec un DSR sous le seuil des recalés
        p.refresh_lab(force=True)
        rep = lab_report(p.store)
        assert rep["methodology"] == METHODOLOGY and "funnel" in rep and rep["power"]
    finally:
        p.store.close()
