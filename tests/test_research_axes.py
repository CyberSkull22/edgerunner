"""Leviers de pertinence (docs/recherche-pertinence-edges.md) :

- historique long (role: research, FRED H.10, Ken French) hors recherche exploratoire ;
- familles réservées à la piste pré-enregistrée (trend multi-vitesses, value+momentum, crypto
  carry) : contrat et absence de look-ahead ;
- procédure forward graphique (recyclage d'α), règles figées après le premier regard ;
- a posteriori bayésien, e-process d'échec, dimensionnement du bot, jumelles `trade_as` ;
- découverte sur une moitié de l'historique.
"""

from __future__ import annotations

import io
import itertools
import zipfile

import numpy as np
import pandas as pd
import pytest

from edgerunner.botfeed import allocate, size_factor
from edgerunner.collector import (
    Collector,
    FredSource,
    FrenchSource,
    SyntheticSource,
    fx_pair,
)
from edgerunner.config import AssetSpec, ConfigError, load_config
from edgerunner.discover import discover, to_yaml
from edgerunner.pipeline import Pipeline
from edgerunner.prereg import (
    block_z,
    effect,
    inv_vol_weights,
    mixture_evalue,
    portfolio_returns,
    posterior_sharpe,
    prereg_id,
    prereg_report,
    split_prepub,
    theme_of,
)
from edgerunner.processing import Dataset, periods_per_year
from edgerunner.signals import FAMILIES, PREREG_FAMILIES, is_basket_family, weights_for
from edgerunner.storage import Store
from edgerunner.xsection import align_aux, build_basket

from .conftest import make_ohlcv

# ------------------------------------------------------------------ sources longues
FRENCH_CSV = """This file was created using the 202609 CRSP database.

Missing data are indicated by -99.99 or -999.


  Average Value Weighted Returns -- Daily
,NoDur,Durbl
19260701,   1.00,  -0.50
19260702,  -99.99,   2.00
19260706,   2.00,   1.00

  Average Equal Weighted Returns -- Daily
,NoDur,Durbl
19260701,   9.00,   9.00
"""


def _zip(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", text)
    return buf.getvalue()


def test_french_parse_first_section_and_levels():
    calls = []

    def getter(url):
        calls.append(url)
        return _zip(FRENCH_CSV)

    src = FrenchSource(getter=getter)
    df = src.fetch("12_Industry_Portfolios_daily/NoDur", "1d", start=pd.Timestamp("2026-01-01", tz="UTC"))
    # -99.99 = manquant ; la section « Equal Weighted » n'est jamais lue ; `start` ignoré (révisions)
    assert list(df["close"].round(6)) == [101.0, round(101.0 * 1.02, 6)]
    assert str(df.index.tz) == "UTC"
    src.fetch("12_Industry_Portfolios_daily/Durbl", "1d", None)
    assert len(calls) == 1  # un seul téléchargement par fichier (cache)
    with pytest.raises(Exception):
        src.fetch("12_Industry_Portfolios_daily/Nope", "1d", None)


def test_fx_pair_mapping():
    assert fx_pair("EURUSD=X") == "EURUSD"
    assert fx_pair("DEXJPUS") == "USDJPY" and fx_pair("DEXUSEU") == "EURUSD"
    assert fx_pair("DGS10") is None and fx_pair("^VIX") is None


def test_backfill_once_when_history_start_moves_earlier(tmp_path):
    full = "observation_date,DFF\n" + "\n".join(
        f"{d.date()},{1 + i / 1000}" for i, d in enumerate(pd.bdate_range("1990-01-01", "2020-12-31")))
    src = FredSource(history_start="2010-01-01", getter=lambda url: full, publication_lag_bdays=0)
    cfg = load_config(overrides={"settings": {"data_dir": str(tmp_path / "d"), "retry_base_delay": 0.0},
                                 "sources": {"fred": {}}, "universe": [], "preregistered": []})
    spec = AssetSpec(symbol="DFF", source="fred", timeframe="1d", asset_class="short_rate", role="signal",
                     kind="series")
    with Store(tmp_path / "d") as st:
        col = Collector(st, {"fred": src}, cfg.settings, sleep=lambda s: None)
        st.upsert_asset(spec)
        col.collect_one(spec)
        assert st.read_bars(spec.key).index[0] >= pd.Timestamp("2010-01-01", tz="UTC")
        src.history_start = "1990-01-01"  # config avancée : une recollecte complète
        col.collect_one(spec)
        first = st.read_bars(spec.key).index[0]
        assert first < pd.Timestamp("1990-01-05", tz="UTC")
        assert (st.get_kv("backfilled") or {}).get(spec.key) == "1990-01-01"
        col.collect_one(spec)  # déjà rattrapé : collecte incrémentale normale
        assert st.read_bars(spec.key).index[0] == first


# ------------------------------------------------------------------ config & exploration
def _cfg(tmp_path, research=True, specs=(), extra_baskets=(), settings=None):
    base = {"data_dir": str(tmp_path / "data"), "seed": 3, "hypotheses_per_cycle": 5, "min_bars": 500,
            "retry_base_delay": 0.0, "claim_chunk": 10, "eval_batch": 1000, "workers": 1,
            "power_refresh_hours": 0, "explore": False, "bot": {"stale_days": 100_000},
            **(settings or {})}
    uni = [{"group": "g", "source": "synthetic", "asset_class": "equity_etf", "timeframes": ["1d"],
            "symbols": ["MOM_A", "RW_A", "RW_B", "RW_C"]}]
    if research:
        uni.append({"group": "long", "source": "synthetic", "asset_class": "equity_etf", "timeframes": ["1d"],
                    "symbols": ["MOM_L", "RW_L1", "RW_L2", "RW_L3"], "role": "research"})
    baskets = [{"name": "b", "groups": ["g"]}]
    if research:
        baskets.append({"name": "blong", "groups": ["long"], "research": True})
    return load_config(overrides={"settings": base, "sources": {"synthetic": {}}, "universe": uni,
                                  "baskets": baskets + list(extra_baskets), "preregistered": list(specs)})


def _pipe(cfg, n_max=2500):
    return Pipeline(cfg, sources={"synthetic": SyntheticSource(n_max=n_max, phi=0.15)}, sleep=lambda s: None)


def test_research_assets_stay_out_of_exploration(tmp_path):
    with_r, without = _cfg(tmp_path / "a"), _cfg(tmp_path / "b", research=False)
    assert list(with_r.settings.research_baskets) == ["basket:blong:1d"]
    assert "basket:blong:1d" not in with_r.settings.baskets
    pa, pb = _pipe(with_r), _pipe(without)
    try:
        # même nombre de cellules (m du FDR global) et mêmes leaders : rien ne change pour l'exploration
        assert pa._n_cells == pb._n_cells
        assert pa._pool_keys("synthetic:MOM_A:1d", "price") == pb._pool_keys("synthetic:MOM_A:1d", "price")
        assert not pa._tradable("basket:blong:1d") and not pa._tradable("synthetic:MOM_L:1d")
    finally:
        for p in (pa, pb):
            p.close()
            p.store.close()


def test_trade_as_validation(tmp_path):
    good = [{"name": "short", "asset": "basket:b:1d", "family": "xs_trend",
             "params": {"lookback": 63, "mode": "long_short", "weighting": "equal", "rebalance": 5}},
            {"name": "long", "asset": "basket:blong:1d", "family": "xs_trend", "trade_as": "short",
             "params": {"lookback": 63, "mode": "long_short", "weighting": "equal", "rebalance": 5}}]
    cfg = _cfg(tmp_path, specs=good)
    assert {h["name"]: h["trade_as"] for h in cfg.settings.preregistered} == {"short": None, "long": "short"}
    with pytest.raises(ConfigError):
        _cfg(tmp_path, specs=[{**good[1], "trade_as": "nope"}])
    with pytest.raises(ConfigError):  # pas de chaîne de jumelles
        _cfg(tmp_path, specs=[{**good[0], "trade_as": "long"}, good[1]])


def test_discovered_changes_identity_and_replaces_published(tmp_path):
    h = {"name": "d", "asset": "basket:blong:1d", "family": "xs_trend", "discovered": "2015-01-01",
         "params": {"lookback": 63, "mode": "long_short", "weighting": "equal", "rebalance": 5}}
    spec = _cfg(tmp_path, specs=[h]).settings.preregistered[0]
    assert spec["published"] == "2015-01-01" and spec["discovered"] == "2015-01-01"
    assert prereg_id(spec) != prereg_id({**spec, "discovered": None})
    with pytest.raises(ConfigError):
        _cfg(tmp_path, specs=[{**h, "published": "2012"}])


# ------------------------------------------------------------------ familles réservées
def _ds(key, df):
    return Dataset(key=key, df=df, ppy=periods_per_year(df.index), quality={})


def _basket(n=2000, k=6, seed=5):
    members = {}
    for i in range(k):
        df = make_ohlcv(n, seed=seed * 10 + i, start="2010-01-01")
        if i == k - 1:
            df = df.iloc[300:]
        members[f"m{i}"] = _ds(f"m{i}", df)
    ds = build_basket("basket:t:1d", members, {f"m{i}": "crypto" for i in range(k)})
    rng = np.random.default_rng(seed)
    f = {f"m{i}": pd.Series(rng.normal(0.0001 * i, 0.0002, n), index=members["m0"].df.index)
         for i in range(k)}
    ds.aux = {"funding": align_aux(ds.closes.index, f)}
    return ds, f


def _params(fam):
    keys = list(fam.grid)
    for combo in itertools.product(*(fam.grid[k] for k in keys)):
        p = dict(zip(keys, combo))
        if fam.valid(p):
            yield p


PCASES = [(n, p) for n, f in PREREG_FAMILIES.items() for p in _params(f)]


@pytest.mark.parametrize("name,params", PCASES, ids=[f"{n}-{p.get('mode')}" for n, p in PCASES])
def test_prereg_families_contract_no_lookahead_and_hidden_from_search(name, params):
    assert name not in FAMILIES and is_basket_family(name)  # invisibles de l'exploration et du FDR
    ds, f = _basket()
    w = weights_for(name, ds, params)
    assert w.index.equals(ds.closes.index) and not w.isna().any().any()
    assert (w.abs().sum(axis=1) <= 1 + 1e-9).all()
    assert (w.abs().sum(axis=1) > 0).mean() > 0.2
    for k in (1600, 1800):  # futur bruité : passé inchangé
        noisy = {}
        for c in ds.closes.columns:
            df = pd.DataFrame({"open": ds.opens[c], "close": ds.closes[c]}).dropna()
            fut = df.index > ds.closes.index[k]
            df.loc[fut, "close"] *= np.exp(np.random.default_rng(1).normal(0, 0.05, fut.sum()))
            df["high"], df["low"], df["volume"] = df["close"], df["close"], 0.0
            df["ret"] = df["close"].pct_change().fillna(0.0)
            noisy[c] = _ds(c, df)
        ds2 = build_basket(ds.key, noisy, ds.classes)
        f2 = {c: s.where(s.index <= ds.closes.index[k], 0.05) for c, s in f.items()}
        ds2.aux = {"funding": align_aux(ds2.closes.index, f2)}
        w2 = weights_for(name, ds2, params)
        pd.testing.assert_frame_equal(w.iloc[: k + 1], w2.iloc[: k + 1], check_freq=False)


def test_funding_carry_longs_low_funding():
    ds, _ = _basket()
    w = weights_for("xs_funding_carry", ds, {"top": 0.34, "mode": "long_short", "rebalance": 7, "smooth": 7})
    late = w.iloc[-200:].mean()
    assert late["m0"] > 0 and late["m4"] < 0  # funding moyen croissant avec i
    empty = weights_for("xs_funding_carry", ds.__class__(**{**ds.__dict__, "aux": {}}),
                        {"top": 0.34, "mode": "long_short", "rebalance": 7, "smooth": 7})
    assert (empty == 0).all().all()


def test_align_aux_uses_only_published_values():
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    s = pd.Series([1.0, 2.0], index=[idx[0] + pd.Timedelta(hours=12), idx[2]])
    out = align_aux(idx, {"a": s})["a"]
    assert np.isnan(out.iloc[0]) and out.iloc[1] == 1.0 and out.iloc[2] == 2.0 and out.iloc[3] == 2.0


# ------------------------------------------------------------------ statistique
def test_posterior_and_prepub_split():
    p = posterior_sharpe(0.3, 0.3, [])
    assert p["mean"] == pytest.approx(0.3) and p["sd"] == pytest.approx(0.3)
    q = posterior_sharpe(0.3, 0.3, [(1.0, 100.0)])  # 100 ans à 1.0 : les données dominent
    # précisions : a priori 1/0.09 ≈ 11, données 100 -> (0.3*11.1 + 100) / 111.1 ≈ 0.93
    assert q["mean"] == pytest.approx(0.93, abs=0.005) and q["p_pos"] > 0.999
    r = posterior_sharpe(0.3, 0.3, [(None, 10), (0.5, None), (float("nan"), 5)])
    assert r["mean"] == pytest.approx(0.3)
    sr, y = split_prepub(0.5, 20.0, 0.2, 10.0)
    assert y == 10.0 and sr == pytest.approx((0.5 * 20 - 0.2 * 10) / 10)
    assert split_prepub(0.5, 10.0, 0.5, 10.0) == (None, 0.0)
    assert split_prepub(None, 10, 0.2, 5) == (None, 0.0)
    assert effect(2.0, 16.0) == pytest.approx(0.5) and effect(None, 3) is None


def test_mixture_evalue_anytime_valid_under_null_and_grows_under_alternative():
    rng = np.random.default_rng(0)
    paths, n, bar = 2000, 120, 20.0
    hits = 0
    for _ in range(paths):
        x = rng.normal(0.0, 1.0, n)
        e = [mixture_evalue(x[:k]) for k in range(1, n + 1)]  # regard à CHAQUE bloc
        hits += max(e) >= bar
    assert hits / paths <= 0.05 + 0.01   # Ville : P(sup E >= 1/α) <= α
    x = rng.normal(0.5, 1.0, 120)
    assert mixture_evalue(x) > 1e3 and mixture_evalue(-x) < 1.0
    assert mixture_evalue(np.zeros(0)) == 1.0


def test_block_z_and_inv_vol_weights():
    r = np.full(63, 0.001)
    z = block_z(r, 0.01, block=21)
    assert len(z) == 3 and z[0] == pytest.approx(0.021 / (0.01 * np.sqrt(21)))
    assert len(block_z(r, None)) == 0
    w = inv_vol_weights({"a": 0.01, "b": 0.02, "c": None})
    assert w["a"] == pytest.approx(2 * w["b"]) and w["c"] == pytest.approx(1 / 0.015)


def test_weighted_portfolio_returns():
    idx = pd.bdate_range("2024-01-01", periods=3, tz="UTC")
    a, b = pd.Series([0.01, 0.01, 0.01], idx), pd.Series([0.04, 0.04, 0.04], idx)
    frozen = idx[0] - pd.Timedelta(days=1)
    pr = portfolio_returns({"a": (a, frozen), "b": (b, frozen)}, {"a": 3.0, "b": 1.0})
    assert pr.iloc[0] == pytest.approx(0.75 * 0.01 + 0.25 * 0.04)


def test_theme_of():
    assert theme_of({"family": "xs_carry"}) == "carry"
    assert theme_of({"family": "xs_pooled", "params": {"base": "turn_of_month"}}) == "seasonality"
    assert theme_of({"family": "xs_trend", "theme": "custom"}) == "custom"


# ------------------------------------------------------------------ bot
def test_posterior_sizing():
    assert size_factor(None, 0.5) == 1.0
    assert size_factor({"mean": -0.1}, 0.5) == 0.0
    assert size_factor({"mean": 0.25}, 0.5) == pytest.approx(0.5)
    assert size_factor({"mean": 2.0}, 0.5) == 1.0
    units = [{"tier": "pilot", "targets": {"a": 1.0}, "posterior": {"mean": 0.25}},
             {"tier": "live", "targets": {"b": 1.0}, "posterior": {"mean": -0.2}}]
    allocate(units, 1.0, 0.25, 0.5, sizing="posterior", posterior_ref=0.5)
    assert units[0]["allocation"] == pytest.approx(0.125) and units[1]["allocation"] == 0.0
    allocate(units, 1.0, 0.25, 0.5, sizing="tiers")
    assert units[1]["allocation"] == pytest.approx(1.0 / 1.25)


# ------------------------------------------------------------------ pipeline complet
TREND = {"lookback": 63, "mode": "long_short", "weighting": "equal", "rebalance": 5}
SPECS = [{"name": "short", "asset": "basket:b:1d", "family": "xs_trend", "params": TREND},
         {"name": "long", "asset": "basket:blong:1d", "family": "xs_trend", "params": TREND,
          "trade_as": "short"},
         {"name": "blend", "asset": "basket:b:1d", "family": "xs_trend_blend",
          "params": {"lookbacks": [21, 63, 252], "weighting": "inv_vol", "mode": "long_short", "rebalance": 5}}]


def test_pipeline_research_twin_graph_rules_and_bot(tmp_path):
    cfg = _cfg(tmp_path, specs=SPECS, settings={"prereg": {"min_hist_bars": 500}})
    p = _pipe(cfg)
    try:
        p.run_cycle()
        rows = {r["name"]: r for r in p.store.prereg_rows()}
        assert all(r["frozen_end"] for r in rows.values())
        assert all(r["hist_vol"] and r["hist_vol"] > 0 for r in rows.values())
        rules = p.store.get_kv("prereg_fwd_rules")
        assert rules["procedure"] == "graph" and rules["weighting"] == "inv_vol" and not rules.get("locked")
        # portefeuille forward : la jumelle « recherche » n'y est pas comptée deux fois
        pf = p.store.get_kv("prereg_portfolio")
        assert pf["members"] == 2 and set(pf["weights"]) == {rows["short"]["id"], rows["blend"]["id"]}
        hist_pf = p.store.get_kv("prereg_portfolio_hist")
        assert sorted(hist_pf["members"]) == ["blend", "short"]
        rep = prereg_report(p.store)
        assert all(h["posterior"] is not None for h in rep["hypotheses"])
        assert rep["portfolio"]["posterior"]["sd"] > 0

        # le bot trade la jumelle : pas d'unité sur le panier « recherche »
        p.store.conn.execute("UPDATE prereg SET fwd_status='confirmed' WHERE name='long'")
        p.store.conn.commit()
        p.bot_feed()
        units = {u["name"]: u for u in p.store.get_kv("bot_signals")["units"]}
        assert "prereg:short" in units and "prereg:long" not in units
        assert units["prereg:short"]["tier"] == "live" and "long" in units["prereg:short"]["support"]
        assert all(not k.startswith("synthetic:RW_L") and "MOM_L" not in k for k in units["prereg:short"]["targets"])

        # alarme d'échec anytime-valid : le pilote / postpub est coupé, pas l'unité confirmée
        p.store.conn.execute("UPDATE prereg SET fwd_status='watching', fwd_e_neg=1000")
        p.store.conn.commit()
        names = [u["name"] for u in p.bot_feed() and p.store.get_kv("bot_signals")["units"]]
        assert "prereg:short" not in names

        # un regard forward jugé -> règles figées : la config ne peut plus changer la procédure
        p.store.conn.execute("UPDATE prereg SET checkpoint=1 WHERE name='short'")
        p.store.conn.commit()
        p.s.prereg.fwd_procedure = "split"
        assert p._prereg_fwd_rules(0.0)["procedure"] == "graph"
        assert p.store.get_kv("prereg_fwd_rules")["locked"]
    finally:
        p.close()
        p.store.close()


def test_graph_gate_recycles_alpha_and_expires_pending(tmp_path):
    cfg = _cfg(tmp_path, specs=SPECS[:1] + SPECS[2:], settings={"prereg": {"min_hist_bars": 500}})
    p = _pipe(cfg)
    try:
        p.run_cycle()
        rows = {r["name"]: r for r in p.store.prereg_rows()}
        z_ind, z_boost = 3.0, 2.5
        p.store.update_prereg(rows["short"]["id"], fwd_status="watching", checkpoint=2, fwd_tmax=2.7)
        p.store.update_prereg(rows["blend"]["id"], fwd_status="pending", checkpoint=5, fwd_tmax=1.0)
        p.store.set_kv("prereg_portfolio", {"status": "watching"})
        assert p._prereg_gate(0.0, z_ind, z_boost) == 0          # 2.7 < z de base : rien
        p.store.set_kv("prereg_portfolio", {"status": "confirmed"})
        assert p._prereg_gate(0.0, z_ind, z_boost) == 1          # α recyclé : 2.7 >= 2.5
        rows = {r["name"]: r for r in p.store.prereg_rows()}
        assert rows["short"]["fwd_status"] == "confirmed"
        assert rows["blend"]["fwd_status"] == "expired"          # regards épuisés, portefeuille tranché
    finally:
        p.close()
        p.store.close()


def test_discover_on_long_basket_and_yaml(tmp_path):
    cfg = _cfg(tmp_path)
    p = _pipe(cfg)
    try:
        p.run_cycle()
        ds = p.cache.get("basket:blong:1d")
        split = ds.df.index[len(ds) // 2]
        res = discover(p, split, min_years_after=1.0, top=3)
        assert res["tried"] > 50 and res["candidates"]
        assert len({(c["asset"], c["theme"]) for c in res["candidates"]}) == len(res["candidates"])
        y = to_yaml(res)
        assert y.count("discovered:") == len(res["top"]) and "basket:blong:1d" in y
        # le bloc produit est une config valide
        import yaml
        specs = yaml.safe_load("preregistered:\n" + y)["preregistered"]
        assert _cfg(tmp_path / "v", specs=specs).settings.preregistered[0]["discovered"] == split.date().isoformat()
        assert discover(p, split, min_years_after=1e6)["tried"] == 0  # pas assez d'années après
    finally:
        p.close()
        p.store.close()
