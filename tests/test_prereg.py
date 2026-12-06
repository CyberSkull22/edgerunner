"""Piste confirmatoire pré-enregistrée : Holm, test historique, forward aux checkpoints,
portefeuille équipondéré, gel jamais réécrit, hypothèses retirées toujours comptées."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgerunner.backtest import BacktestResult
from edgerunner.collector import SyntheticSource
from edgerunner.config import ConfigError, load_config
from edgerunner.pipeline import Pipeline
from edgerunner.prereg import (
    forward_verdict, hist_test, holm, portfolio_returns, prereg_id, prereg_report, z_bonferroni,
)

SPECS = [
    {"name": "mom", "asset": "synthetic:MOM_A:1d", "family": "tsmom",
     "params": {"lookback": 1, "mode": "long_short"}},
    {"name": "null", "asset": "synthetic:RW_A:1d", "family": "tsmom",
     "params": {"lookback": 20, "mode": "long_short"}},
]


def _cfg(tmp_path, specs=SPECS, baskets=(), settings=None, **prereg):
    base = {"data_dir": str(tmp_path / "data"), "seed": 3, "hypotheses_per_cycle": 5, "min_bars": 500,
            "retry_base_delay": 0.0, "claim_chunk": 10, "eval_batch": 1000, "workers": 1,
            "power_refresh_hours": 0, "prereg": prereg, **(settings or {})}
    uni = [{"group": "g", "source": "synthetic", "asset_class": "equity_etf", "timeframes": ["1d"],
            "symbols": ["MOM_A", "RW_A", "RW_B"]}]
    return load_config(overrides={"settings": base, "sources": {"synthetic": {}}, "universe": uni,
                                  "baskets": list(baskets), "preregistered": specs})


def _bt(r, pos=None, a=None):
    idx = pd.bdate_range("2010-01-04", periods=len(r), tz="UTC")
    pos = np.ones(len(r)) if pos is None else pos
    a = np.zeros(len(r)) if a is None else a
    ev = np.zeros(len(r), bool)
    ev[::20] = True
    s = lambda x: pd.Series(np.asarray(x, float), idx)
    return BacktestResult(returns=s(r), gross=s(r), positions=s(pos), turnover=s(ev), asset_returns=s(a),
                          events=pd.Series(ev, idx))


# ------------------------------------------------------------------ statistique
def test_holm_step_down_and_m_counts_undeclared():
    assert holm([0.001, 0.02, 0.5], 3, 0.05) == [True, True, False]   # 0.001<=.0167, 0.02<=.025
    assert holm([0.001, 0.02, 0.5], 10, 0.05) == [True, False, False]  # m=10 : 0.02 > 0.05/9
    assert holm([None, 0.004], 10, 0.05) == [False, True]               # 0.004 <= 0.005
    assert holm([0.06, 0.001], 2, 0.05) == [False, True]                # 0.06 > 0.05/1


def test_hist_test_planted_vs_null_and_warmup_trimmed():
    rng = np.random.default_rng(0)
    n = 3000
    pos = np.r_[np.zeros(250), np.ones(n - 250)]
    good = np.r_[np.zeros(250), rng.normal(1.5 / np.sqrt(252) * 0.01, 0.01, n - 250)]
    end = pd.bdate_range("2010-01-04", periods=n, tz="UTC")[-1]
    h = hist_test(_bt(good, pos), end, "mean", 252.0)
    assert h["hist_bars"] == n - 250                       # chauffe exclue
    assert h["hist_t"] > 2 and h["hist_p"] < 0.05
    nulls = [hist_test(_bt(rng.normal(0, 0.01, 1500)), end, "mean", 252.0)["hist_p"] for _ in range(200)]
    assert np.mean(np.array(nulls) < 0.05) < 0.10           # ~5 % de rejets sous H0


def test_hist_test_alpha_ignores_beta():
    rng = np.random.default_rng(1)
    a = rng.normal(0.0012, 0.01, 2500)                     # marché haussier
    r = 0.8 * a + rng.normal(0, 0.003, 2500)               # pur bêta : moyenne > 0, alpha nul
    end = pd.bdate_range("2010-01-04", periods=2500, tz="UTC")[-1]
    h_mean = hist_test(_bt(r, a=a), end, "mean", 252.0)
    h_alpha = hist_test(_bt(r, a=a), end, "alpha", 252.0)
    assert h_mean["hist_t"] > 2
    assert abs(h_alpha["hist_t"]) < 2.5
    assert h_alpha["hist_beta"] == pytest.approx(0.8, abs=0.05)
    assert h_mean["hist_beta"] == 0.0


def test_hist_test_uses_only_bars_up_to_freeze():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 0.01, 2000)
    idx = pd.bdate_range("2010-01-04", periods=2000, tz="UTC")
    h1 = hist_test(_bt(r), idx[1499], "mean", 252.0)
    r2 = r.copy()
    r2[1500:] = 0.05                                       # le futur explose : rien ne doit bouger
    h2 = hist_test(_bt(r2), idx[1499], "mean", 252.0)
    assert h1 == h2 and h1["hist_bars"] == 1500


def test_forward_checkpoints_no_early_failure():
    z = 2.0
    neg = np.full(300, -0.001) + np.r_[0.0, np.zeros(299)]
    assert forward_verdict(neg[:100], 252, 1260, z)["checkpoint"] == 0
    v = forward_verdict(neg, 252, 1260, z)
    assert v["checkpoint"] == 1 and v["fwd_status"] == "watching"   # négatif après un an : on continue
    rng = np.random.default_rng(3)
    assert forward_verdict(rng.normal(-0.0005, 0.01, 1300), 252, 1260, z)["fwd_status"] == "expired"
    assert forward_verdict(rng.normal(0.004, 0.01, 300), 252, 1260, z)["fwd_status"] == "confirmed"


def test_forward_false_confirmations_bounded():
    """Sous H0, P(confirmation à l'un des 5 checkpoints) <= alpha grâce au Bonferroni sur les regards."""
    rng = np.random.default_rng(4)
    alpha, looks = 0.05, 5
    z = z_bonferroni(alpha, looks)
    hits = sum(forward_verdict(rng.normal(0, 0.01, 1260), 252, 1260, z)["fwd_status"] == "confirmed"
               for _ in range(400))
    assert hits / 400 <= alpha + 0.02


def test_portfolio_counts_closed_market_as_zero_after_freeze():
    a_idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"], utc=True)
    b_idx = pd.to_datetime(["2024-01-02", "2024-01-03"], utc=True)
    a = pd.Series([0.01, 0.02, 0.03], a_idx)
    b = pd.Series([0.04, 0.06], b_idx[:2])
    # b gelé au 1er janvier : actif dès le 2 ; c gelé au 2 janvier, rendement seulement le 3
    c = pd.Series([0.10], pd.to_datetime(["2024-01-03"], utc=True))
    pr = portfolio_returns({"a": (a, a_idx[0] - pd.Timedelta(days=1)), "b": (b, a_idx[0]), "c": (c, a_idx[1])})
    assert pr.iloc[0] == pytest.approx(0.01)                 # seul a a commencé
    assert pr.iloc[1] == pytest.approx((0.02 + 0.04) / 2)
    assert pr.iloc[2] == pytest.approx((0.03 + 0.06 + 0.10) / 3)
    assert portfolio_returns({}).empty


# ------------------------------------------------------------------------ config
def test_default_config_preregistered_are_valid():
    cfg = load_config()
    pr = cfg.settings.preregistered
    assert len(pr) >= 8
    s = cfg.settings
    assert all(h["asset_key"] in s.baskets or h["asset_key"] in s.research_baskets for h in pr)
    # une hypothèse sur données « recherche » (historique long) doit avoir une jumelle tradable
    names = {h["name"]: h for h in pr}
    for h in pr:
        if h["asset_key"] in s.research_baskets:
            assert h["trade_as"] in names and names[h["trade_as"]]["asset_key"] in s.baskets
    assert len({prereg_id(h) for h in pr}) == len(pr)


@pytest.mark.parametrize("bad", [
    {"name": "x", "asset": "synthetic:RW_A:1d", "family": "nope", "params": {}},
    {"name": "x", "asset": "synthetic:RW_A:1d", "family": "tsmom", "params": {"lookback": 5}},
    {"name": "x", "asset": "synthetic:RW_A:1d", "family": "xs_trend",
     "params": {"lookback": 21, "mode": "long_short", "weighting": "equal", "rebalance": 5}},
    {"name": "x", "asset": "synthetic:RW_A:1d", "family": "tsmom",
     "params": {"lookback": 5, "mode": "long_short"}, "test": "sharpe"},
])
def test_invalid_preregistered_rejected(tmp_path, bad):
    with pytest.raises(ConfigError):
        _cfg(tmp_path, specs=[bad])


def test_id_ignores_name_but_not_params():
    h = {"asset_key": "k", "family": "tsmom", "params": {"lookback": 5, "mode": "long_short"}, "test": "mean"}
    assert prereg_id({**h, "name": "a"}) == prereg_id({**h, "name": "b"})
    assert prereg_id(h) != prereg_id({**h, "params": {"lookback": 10, "mode": "long_short"}})


# ---------------------------------------------------------------------- pipeline
def _pipe(cfg):
    return Pipeline(cfg, sources={"synthetic": SyntheticSource(n_max=2500, phi=0.15)}, sleep=lambda s: None)


def test_pipeline_freezes_tests_history_then_forward(tmp_path):
    p = _pipe(_cfg(tmp_path))
    try:
        out = p.run_cycle()
        assert out["prereg"]["registered"] == 2
        rows = {r["name"]: r for r in p.store.prereg_rows()}
        mom, null = rows["mom"], rows["null"]
        last = p.cache.get("synthetic:MOM_A:1d").df.index[-1]
        assert pd.Timestamp(mom["frozen_end"]) == last and mom["fwd_bars"] == 0
        rep = prereg_report(p.store)
        verdicts = {r["name"]: r["hist_verdict"] for r in rep["hypotheses"]}
        assert verdicts["mom"] == "supported"
        assert rep["counts"]["supported"] >= 1 and rep["declared"] == 2

        # un cycle sans nouvelle barre ne recalcule rien
        assert p.prereg_step()["registered"] == 0

        # simule un gel 1300 barres plus tôt : le forward porte sur les seules barres postérieures,
        # jugées aux checkpoints (252, 504, ... 1260) ; au 5e, le verdict est final
        idx = p.cache.get("synthetic:MOM_A:1d").df.index
        hist_before = {r["name"]: r["hist_t"] for r in p.store.prereg_rows()}
        for name in ("mom", "null"):
            p.store.conn.execute("UPDATE prereg SET frozen_end=?, last_bar=NULL WHERE name=?",
                                 (idx[-1301].isoformat(), name))
        p.store.conn.commit()
        p.prereg_step()
        rows = {r["name"]: r for r in p.store.prereg_rows()}
        assert rows["mom"]["fwd_bars"] == 1300 and rows["mom"]["checkpoint"] == 5
        assert rows["mom"]["fwd_status"] == "confirmed" and rows["mom"]["decided_at"] is not None
        assert rows["null"]["fwd_status"] == "expired"
        assert {n: r["hist_t"] for n, r in rows.items()} == hist_before    # historique jamais recalculé
        pf = p.store.get_kv("prereg_portfolio")
        assert pf["members"] == 2 and pf["bars"] == 1300 and pf["status"] in ("confirmed", "expired")

        # verdict final jamais réécrit, même si le futur change
        p.store.conn.execute("UPDATE prereg SET last_bar=NULL")
        p.store.conn.commit()
        p.prereg_step()
        assert {r["name"]: r["fwd_status"] for r in p.store.prereg_rows()} == {"mom": "confirmed", "null": "expired"}
    finally:
        p.close()
        p.store.close()


def test_withdrawn_hypothesis_still_counts(tmp_path):
    p = _pipe(_cfg(tmp_path))
    try:
        p.run_cycle()
        assert p.store.prereg_declared() == 2
        # on « bricole » la liste : null retirée, mom modifiée -> nouvelle hypothèse
        p.s.preregistered = [{**p.s.preregistered[0], "params": {"lookback": 2, "mode": "long_short"}}]
        p.prereg_step()
        rows = p.store.prereg_rows()
        assert p.store.prereg_declared() == 3                       # m ne baisse jamais
        assert sorted(r["status"] for r in rows) == ["active", "withdrawn", "withdrawn"]
        assert (p.store.get_kv("prereg_meta") or {})["m"] == 3
        assert any("retirée" in e["message"] for e in p.store.recent_events(50))
    finally:
        p.close()
        p.store.close()


def test_waits_for_enough_history(tmp_path):
    p = _pipe(_cfg(tmp_path, min_hist_bars=5000))
    try:
        out = p.run_cycle()
        assert out["prereg"]["registered"] == 0
        assert all(r["frozen_end"] is None for r in p.store.prereg_rows())
        assert {r["hist_verdict"] for r in prereg_report(p.store)["hypotheses"]} == {"waiting"}
    finally:
        p.close()
        p.store.close()


def test_disabled_does_nothing(tmp_path):
    p = _pipe(_cfg(tmp_path, enabled=False))
    try:
        p.run_cycle()
        assert p.store.prereg_declared() == 0
    finally:
        p.close()
        p.store.close()
