"""Séries « signal seulement » : sources FRED / COT / funding / dérivées, horodatage à la
publication (anti look-ahead), stockage, familles de features et routage des leaders."""

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from edgerunner.collector import (CftcCotSource, DerivedSource, FredSource, FundingSource, NoDataError,
                                  series_frame)
from edgerunner.config import load_config
from edgerunner.processing import prepare_dataset
from edgerunner.research import ResearchEngine
from edgerunner.signals import FAMILIES, generate_signal
from edgerunner.storage import Store

from .conftest import make_ohlcv

FEATURES = [n for n, f in FAMILIES.items() if f.leader_pool == "signal"]


# ------------------------------------------------------------------- sources
def test_fred_stamps_next_business_day_and_keeps_negatives():
    csv = "observation_date,T10Y2Y\n2024-01-04,-0.30\n2024-01-05,.\n2024-01-08,-0.25\n2024-01-09,0.10\n"
    urls = []
    src = FredSource(getter=lambda u: urls.append(u) or csv, history_start="2000-01-01")
    df = src.fetch("T10Y2Y", "1d", None)
    assert "id=T10Y2Y" in urls[0]
    # jeudi -> vendredi, (vendredi manquant "."), lundi -> mardi, mardi -> mercredi
    assert [d.strftime("%Y-%m-%d") for d in df.index] == ["2024-01-05", "2024-01-09", "2024-01-10"]
    assert df["close"].tolist() == [-0.30, -0.25, 0.10]
    assert (df["open"] == df["close"]).all() and str(df.index.tz) == "UTC"
    inc = src.fetch("T10Y2Y", "1d", pd.Timestamp("2024-01-09", tz="UTC"))
    assert len(inc) == 2


def test_fred_unknown_series():
    with pytest.raises(NoDataError):
        FredSource(getter=lambda u: "<html>not found</html>\n").fetch("NOPE", "1d", None)


def test_cot_net_positioning_stamped_after_friday_release():
    rows = [
        {"report_date_as_yyyy_mm_dd": "2024-01-02T00:00:00.000", "open_interest_all": "1000",
         "noncomm_positions_long_all": "600", "noncomm_positions_short_all": "200"},
        {"report_date_as_yyyy_mm_dd": "2024-01-09T00:00:00.000", "open_interest_all": "1000",
         "noncomm_positions_long_all": "100", "noncomm_positions_short_all": "400"},
    ]
    urls = []
    src = CftcCotSource(getter=lambda u: urls.append(u) or json.dumps(rows), history_start="2000-01-01")
    df = src.fetch("088691", "1d", None)
    assert "088691" in urls[0] and "6dca-aqww" in urls[0]
    # rapport du mardi publié le vendredi : horodaté samedi 00:00 UTC
    assert [d.strftime("%Y-%m-%d %a") for d in df.index] == ["2024-01-06 Sat", "2024-01-13 Sat"]
    assert df["close"].tolist() == [40.0, -30.0]


def test_cot_holiday_week_reports_pushed_to_following_saturday():
    rows = [{"report_date_as_yyyy_mm_dd": d, "open_interest_all": "10", "noncomm_positions_long_all": "5",
             "noncomm_positions_short_all": "0"} for d in ("2018-12-24", "2007-01-03", "2003-02-14")]
    df = CftcCotSource(getter=lambda u: json.dumps(rows), history_start="2000-01-01").fetch("X", "1d", None)
    # lundi -> samedi suivant ; mercredi -> samedi d'après (jamais avant report + 4 j)
    assert [d.strftime("%Y-%m-%d %a") for d in df.index] == ["2003-02-22 Sat", "2007-01-13 Sat",
                                                             "2018-12-29 Sat"]


def test_cot_empty_incremental_is_not_an_error():
    src = CftcCotSource(getter=lambda u: "[]")
    assert len(src.fetch("088691", "1d", pd.Timestamp("2024-01-01", tz="UTC"))) == 0
    with pytest.raises(NoDataError):
        src.fetch("088691", "1d", None)


class FakeFundingClient:
    def __init__(self, events):
        self.events = events  # [(iso, rate)]
        self.calls = []

    def fetch_funding_rate_history(self, symbol, since=None, limit=1000):
        self.calls.append((symbol, since))
        out = [{"timestamp": int(pd.Timestamp(t, tz="UTC").timestamp() * 1000) + 4, "fundingRate": r}
               for t, r in self.events]
        return [e for e in out if e["timestamp"] >= since][:limit]


def test_funding_daily_sum_labelled_at_settlement_and_partial_day_dropped():
    events = [("2024-01-01 08:00", 0.0001), ("2024-01-01 16:00", 0.0002), ("2024-01-02 00:00", 0.0003),
              ("2024-01-02 08:00", -0.0001), ("2024-01-02 16:00", -0.0001), ("2024-01-03 00:00", 0.0),
              ("2024-01-03 08:00", 0.0005)]  # journée du 3 -> 4 pas terminée
    client = FakeFundingClient(events)
    now = pd.Timestamp("2024-01-03 12:00", tz="UTC").timestamp()
    src = FundingSource(client=client, clock=lambda: now, history_start="2024-01-01")
    df = src.fetch("BTC/USDT", "1d", None)
    assert client.calls[0][0] == "BTC/USDT:USDT"
    assert [d.strftime("%Y-%m-%d") for d in df.index] == ["2024-01-02", "2024-01-03"]
    np.testing.assert_allclose(df["close"].to_numpy(), [6.0, -2.0])  # en bps


def test_derived_ratio_uses_common_dates_only(tmp_path):
    store = Store(tmp_path)
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    store.write_bars("yahoo:A:1d", series_frame(pd.Series([10.0, 20, 30, 40, 50], index=idx)))
    store.write_bars("yahoo:B:1d", series_frame(pd.Series([5.0, 10, 15], index=idx[[0, 1, 3]])))
    src = DerivedSource(store=store)
    df = src.fetch("A / B", "1d", None)
    assert df["close"].tolist() == [2.0, 2.0, 40 / 15]
    assert src.fetch("A - yahoo:B:1d", "1d", None)["close"].tolist() == [5.0, 10.0, 25.0]
    with pytest.raises(RuntimeError):
        src.fetch("A / MISSING", "1d", None)
    with pytest.raises(ValueError):
        src.fetch("A * B", "1d", None)
    store.close()


# ---------------------------------------------------------- stockage / prep
def test_series_dataset_keeps_negative_and_jumpy_values():
    idx = pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC")
    vals = np.r_[np.full(30, -1.0), [50.0], np.full(29, -1.0)]  # pic isolé légitime
    ds = prepare_dataset("fred:X:1d", series_frame(pd.Series(vals, index=idx)), kind="series")
    assert len(ds) == 60 and ds.df["close"].min() == -1.0 and ds.df["close"].max() == 50.0
    price = prepare_dataset("x", series_frame(pd.Series(vals, index=idx)))
    assert len(price) < 60  # le nettoyage « prix » aurait tout cassé


def test_store_migrates_old_assets_table(tmp_path):
    con = sqlite3.connect(tmp_path / "state.db")
    con.execute("CREATE TABLE assets (key TEXT PRIMARY KEY, symbol TEXT NOT NULL, source TEXT NOT NULL, "
                "timeframe TEXT NOT NULL, asset_class TEXT NOT NULL, grp TEXT, first_bar TEXT, last_bar TEXT, "
                "n_bars INTEGER DEFAULT 0, last_fetch REAL, fail_count INTEGER DEFAULT 0, "
                "next_retry REAL DEFAULT 0, last_error TEXT, quality TEXT)")
    con.execute("INSERT INTO assets(key, symbol, source, timeframe, asset_class) VALUES('yahoo:SPY:1d','SPY','yahoo','1d','equity_etf')")
    con.commit()
    con.close()
    store = Store(tmp_path)
    row = store.get_asset("yahoo:SPY:1d")
    assert row["kind"] == "price" and row["role"] == "trade"
    store.close()


# ----------------------------------------------------------------- familles
def _neg_series(n, seed, start):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="B", tz="UTC")
    s = pd.Series(np.cumsum(rng.normal(0, 0.1, n)) - 1.0, index=idx)  # traverse zéro
    return prepare_dataset("fred:X:1d", series_frame(s), kind="series").df


DF = make_ohlcv(700, seed=3, start="2019-01-01")
NEG = _neg_series(720, 5, "2018-12-20")
CASES = [(n, p) for n in FEATURES for p in
         [dict(zip(FAMILIES[n].grid, c)) for c in __import__("itertools").product(*FAMILIES[n].grid.values())]]


@pytest.mark.parametrize("name,params", CASES, ids=[f"{n}-{p}" for n, p in CASES])
def test_feature_families_no_lookahead_on_negative_series(name, params):
    full = generate_signal(name, DF, params, leader=NEG)
    assert full.notna().all() and full.between(-1, 1).all()
    for k in (300, 520):
        cut = DF.index[k]
        trunc = generate_signal(name, DF.iloc[: k + 1], params, leader=NEG[NEG.index <= cut])
        pd.testing.assert_series_equal(full.iloc[: k + 1], trunc, check_freq=False, check_names=False)
        pert = NEG.copy()
        pert.loc[pert.index >= cut, "close"] = -pert.loc[pert.index >= cut, "close"] * 7
        out = generate_signal(name, DF, params, leader=pert)
        # la valeur de la feature datée du jour même (>= cut) n'est jamais utilisée à cut
        pd.testing.assert_series_equal(full.iloc[: k + 1], out.iloc[: k + 1], check_freq=False, check_names=False)


@pytest.mark.parametrize("name", FEATURES)
def test_feature_families_trade_and_are_flat_without_leader(name):
    fam = FAMILIES[name]
    p = fam.sample_params(np.random.default_rng(1))
    assert (generate_signal(name, DF, p, leader=None) == 0).all()
    active = max((generate_signal(name, DF, dict(zip(fam.grid, c)), leader=NEG).abs() > 0).mean()
                 for c in __import__("itertools").product(*fam.grid.values()))
    assert active > 0.05


# ------------------------------------------------------- routage des leaders
def _row(key, asset_class, role="trade", kind="price", targets=()):
    src, sym, tf = key.split(":")
    return {"key": key, "symbol": sym, "timeframe": tf, "asset_class": asset_class, "grp": asset_class,
            "role": role, "kind": kind, "targets": targets}


def test_propose_routes_features_to_allowed_targets_only(tmp_path):
    store = Store(tmp_path)
    targets = [_row("yahoo:GC=F:1d", "commodity_future"), _row("yahoo:SPY:1d", "equity_etf"),
               _row("ccxt:BTC/USDT:1d", "crypto")]
    signals = [
        _row("fred:T10Y2Y:1d", "macro", "signal", "series"),
        _row("cftc_cot:088691:1d", "cot", "signal", "series", ("GC=F",)),
        _row("funding:BTC/USDT:1d", "funding", "signal", "series", ("crypto",)),
        _row("yahoo:^VIX:1d", "vol_index", "signal", "price"),
    ]
    eng = ResearchEngine(store, np.random.default_rng(0))
    hyps = eng.propose(targets, 600, leaders=targets + signals)
    assert {h["asset_key"] for h in hyps} <= {t["key"] for t in targets}  # jamais un signal en cible
    feats = [h for h in hyps if h["family"] in FEATURES]
    assert feats and {h["family"] for h in feats} == set(FEATURES)
    allowed = {"yahoo:GC=F:1d": {"fred:T10Y2Y:1d", "cftc_cot:088691:1d", "yahoo:^VIX:1d"},
               "yahoo:SPY:1d": {"fred:T10Y2Y:1d", "yahoo:^VIX:1d"},
               "ccxt:BTC/USDT:1d": {"fred:T10Y2Y:1d", "funding:BTC/USDT:1d", "yahoo:^VIX:1d"}}
    for h in feats:
        assert h["leader_key"] in allowed[h["asset_key"]], h
    # lead_lag : uniquement des séries de prix (rendements), jamais FRED / COT / funding
    for h in hyps:
        if h["family"] == "lead_lag":
            assert h["leader_key"] in {t["key"] for t in targets} | {"yahoo:^VIX:1d"}
    store.close()


def test_propose_without_signal_series_never_picks_feature_families(tmp_path):
    store = Store(tmp_path)
    targets = [_row("yahoo:A:1d", "equity"), _row("yahoo:B:1d", "equity")]
    hyps = ResearchEngine(store, np.random.default_rng(0)).propose(targets, 200, leaders=targets)
    assert hyps and not any(h["family"] in FEATURES for h in hyps)
    store.close()


# ----------------------------------------------------------------- pipeline
def test_pipeline_uses_signal_series_as_features_only(tmp_path):
    from edgerunner.collector import SyntheticSource
    from edgerunner.pipeline import Pipeline

    uni = [
        {"source": "synthetic", "asset_class": "equity", "symbols": ["RW_A", "MOM_A"]},
        {"source": "synthetic", "asset_class": "macro", "role": "signal", "kind": "series",
         "symbols": ["RW_SIG"]},
    ]
    cfg = load_config(overrides={
        "settings": {"data_dir": str(tmp_path / "d"), "seed": 3, "hypotheses_per_cycle": 300,
                     "min_bars": 500, "retry_base_delay": 0.0, "claim_chunk": 50, "eval_batch": 1000, "explore": True},
        "sources": {"synthetic": {}}, "universe": uni})
    p = Pipeline(cfg, sources={"synthetic": SyntheticSource(end="2024-12-31", n_max=3000)}, sleep=lambda s: None)
    try:
        out = p.run_cycle()
        assert out["collect"]["ok"] == 3
        assert p.store.get_asset("synthetic:RW_SIG:1d")["kind"] == "series"
        rows = p.store._rows("SELECT asset_key, family, leader_key, status FROM hypotheses")
        assert rows and all(r["asset_key"] != "synthetic:RW_SIG:1d" for r in rows)
        feats = [r for r in rows if r["family"] in FEATURES]
        assert feats and all(r["leader_key"] == "synthetic:RW_SIG:1d" for r in feats)
        assert all(r["status"] == "done" for r in rows)
    finally:
        p.store.close()
