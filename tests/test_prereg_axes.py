"""Suite de la piste confirmatoire : portefeuille testé sur l'historique (axe 3), familles groupées
et shrinkage empirique (axe 2), watchlist pondérée par l'a priori (axe 4), exploration coupée (axe 5),
Sharpe du portefeuille du labo masqué tant qu'il est trop court (axe 6)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from edgerunner.config import ConfigError, load_config
from edgerunner.evaluation import _no_crossing, watch_threshold
from edgerunner.lab import lab_portfolio
from edgerunner.prereg import eb_shrink, prereg_report, window_portfolio
from edgerunner.processing import Dataset, periods_per_year
from edgerunner.signals import _member_frame, generate_signal, pooled_weights
from edgerunner.xsection import build_basket

from .conftest import make_ohlcv
from .test_prereg import _cfg, _pipe


# ------------------------------------------------- axe 3 : portefeuille, test historique
def test_window_portfolio_respects_each_window():
    idx = pd.bdate_range("2024-01-01", periods=4, tz="UTC")
    a = pd.Series([0.01, 0.02, 0.03, 0.04], idx)
    b = pd.Series([0.10, 0.20], idx[1:3])
    pr = window_portfolio({"a": (a, idx[0], idx[2]), "b": (b, idx[1], idx[3])})
    assert pr.iloc[0] == pytest.approx(0.01)                    # b pas encore commencé
    assert pr.iloc[1] == pytest.approx((0.02 + 0.10) / 2)
    assert pr.iloc[3] == pytest.approx(0.0)                     # a fini ; b actif sans cotation -> 0


def test_portfolio_hist_test_once_and_in_holm_family(tmp_path):
    p = _pipe(_cfg(tmp_path))
    try:
        p.run_cycle()
        ph = p.store.get_kv("prereg_portfolio_hist")
        assert ph is not None and ph["members"] == ["mom", "null"] and ph["bars"] > 2000
        rep = prereg_report(p.store)
        assert rep["holm_m"] == 3 and rep["portfolio_hist"]["verdict"] in ("supported", "not_supported")
        p.store.conn.execute("UPDATE prereg SET last_bar=NULL")
        p.store.conn.commit()
        p.prereg_step()
        assert p.store.get_kv("prereg_portfolio_hist")["computed_at"] == ph["computed_at"]  # une seule fois
    finally:
        p.close()
        p.store.close()


# ------------------------------------------------- axe 2 : familles groupées, shrinkage
def test_eb_shrink():
    flat = eb_shrink([0.5, 0.1, 0.3, -0.1], [2, 2, 2, 2])          # dispersion < bruit (se² = 0,5)
    assert flat["tau"] == 0.0 and all(v == pytest.approx(flat["mu"]) for v in flat["shrunk"])
    wide = eb_shrink([2.0, -2.0, 1.5, -1.5], [100, 100, 100, 100])  # vraie dispersion, bruit minime
    assert wide["shrink"] < 0.05 and wide["shrunk"][0] == pytest.approx(2.0, abs=0.05)
    assert eb_shrink([], [])["n"] == 0


def _panel(n=600, k=4, seed=0):
    members = {}
    for i in range(k):
        m = make_ohlcv(n, seed=seed + i)
        if i == 0:
            m = m.iloc[100:]                                         # membre coté plus tard
        members[f"m{i}"] = Dataset(f"m{i}", m, periods_per_year(m.index), {})
    return build_basket("basket:t:1d", members, {f"m{i}": "equity_etf" for i in range(k)})


def test_pooled_weights_average_member_signals_without_lookahead():
    ds = _panel()
    params = {"base": "tsmom", "lookback": 20, "mode": "long_short"}
    w = pooled_weights(ds, params)
    assert (w.abs().sum(axis=1) <= 1 + 1e-12).all()
    assert (w["m0"].iloc[:100] == 0).all()                           # pas de poids avant cotation
    t = ds.closes.index[300]
    n = int(ds.closes.loc[t].notna().sum())
    for k in ds.closes.columns:
        sig = generate_signal("tsmom", _member_frame(ds, k), {"lookback": 20, "mode": "long_short"})
        assert w.loc[t, k] == pytest.approx(sig.loc[t] / n)
    cut = ds.closes.index[400]                                       # tronquer le futur ne change pas le passé
    sub = dataclasses.replace(ds, df=ds.df.loc[:cut], closes=ds.closes.loc[:cut], opens=ds.opens.loc[:cut])
    assert np.allclose(pooled_weights(sub, params).to_numpy(), w.loc[:cut].to_numpy())


@pytest.mark.parametrize("params", [{"base": "donchian_breakout", "window": 20, "mode": "long_short"},
                                    {"base": "tsmom", "lookback": 20}])
def test_pooled_config_rejects_bad_base(tmp_path, params):
    with pytest.raises(ConfigError):
        _cfg(tmp_path, specs=[{"name": "x", "asset": "basket:g:1d", "family": "xs_pooled", "params": params}])


def test_pipeline_pooled_hypothesis_and_shrinkage(tmp_path):
    spec = [{"name": "pooled_mom", "asset": "basket:g:1d", "family": "xs_pooled",
             "params": {"base": "tsmom", "lookback": 1, "mode": "long_short"}}]
    p = _pipe(_cfg(tmp_path, specs=spec, baskets=[{"name": "g", "groups": ["g"]}]))
    try:
        p.run_cycle()
        p.prereg_step()
        row = p.store.prereg_rows()[0]
        assert row["frozen_end"] is not None and row["hist_bars"] > 750
        sh = prereg_report(p.store)["shrinkage"]["pooled_mom"]
        assert sh["n"] == 3 and len(sh["shrunk"]) == 3
        best = max(zip(sh["members"], sh["raw"]), key=lambda x: x[1])[0]
        assert "MOM_A" in best                                       # le momentum planté ressort
    finally:
        p.close()
        p.store.close()


def test_default_config_has_pooled_hypothesis():
    pr = load_config().settings.preregistered
    assert any(h["family"] == "xs_pooled" for h in pr)


# --------------------------------------------- axe 4 : watchlist pondérée par l'a priori
def test_weighted_bonferroni_spends_alpha_on_strong_priors():
    # 10 candidats : 5 forts (poids 2) et 5 faibles (0,5) -> W = 12,5
    z_strong = watch_threshold(12.5 / 2.0, 5, 0.05)
    z_weak = watch_threshold(12.5 / 0.5, 5, 0.05)
    assert z_strong < watch_threshold(10, 5, 0.05) < z_weak
    # P(franchissement sur 5 regards) de chaque candidat (Pocock), sommée sur les 10 candidats
    total = sum(5 * (1 - _no_crossing(z, 5)) for z in (z_strong, z_weak))
    assert total <= 0.05 and total == pytest.approx(0.05, rel=5e-3)  # la somme des α_i reste α


def test_watchlist_min_prior_validated(tmp_path):
    with pytest.raises(ConfigError):
        _cfg(tmp_path, settings={"watchlist": {"min_prior": "nope"}})


def test_watch_candidates_family_filter(make_pipeline):
    p = make_pipeline()
    p.run_cycle()
    fams = {c["family"] for c in p.store.watch_candidates(-1.0, 50)}
    assert len(fams) >= 2
    keep = {sorted(fams)[0]}
    only = p.store.watch_candidates(-1.0, 50, families=keep)
    assert only and {c["family"] for c in only} == keep


# ----------------------------------------------------------- axe 5 : exploration coupée
def test_explore_off_generates_nothing_but_runs_forward_stages(tmp_path):
    p = _pipe(_cfg(tmp_path, settings={"explore": False}))
    try:
        out = p.run_cycle()
        assert out["research"]["proposed"] == 0 and out["research"]["explore"] is False
        assert sum(p.store.hypothesis_counts().values()) == 0
        assert out["prereg"]["registered"] == 2                      # la piste confirmatoire tourne
        assert p.idle_delay() == p.s.exhausted_sleep_seconds
    finally:
        p.close()
        p.store.close()


def test_default_config_explore_off():
    assert load_config().settings.explore is False


# ------------------------------------------------- axe 6 : Sharpe du labo trop court
def test_lab_portfolio_hides_sharpe_before_min_days():
    days = pd.bdate_range("2024-01-01", periods=60, tz="UTC")
    rng = np.random.default_rng(0)
    rows = [{"book_id": 1, "bar_ts": d.isoformat(), "ret": float(x)} for d, x in zip(days, rng.normal(0, 0.01, 60))]
    assert lab_portfolio(rows[:6])["sharpe"] is None
    assert lab_portfolio(rows[:39])["sharpe"] is None
    assert lab_portfolio(rows)["sharpe"] is not None


def test_pocock_matches_tables_and_never_exceeds_bonferroni():
    from edgerunner.evaluation import z_sequential
    assert z_sequential(0.025, 1) == pytest.approx(1.95996, abs=1e-4)
    assert z_sequential(0.025, 2) == pytest.approx(2.178, abs=5e-3)     # Pocock (1977), unilatéral
    assert z_sequential(0.025, 5) == pytest.approx(2.413, abs=5e-3)
    for a, k in ((0.025, 5), (1e-4, 6), (0.05, 10)):
        bonf = float(__import__("scipy.stats").stats.norm.ppf(1 - a / k))
        assert z_sequential(a, k) <= bonf + 1e-12
        assert 1 - _no_crossing(z_sequential(a, k), k) <= a * 1.0001    # jamais plus de α
