"""Correctifs méthodologiques : exécution réaliste, coûts des shorts, Newey-West, FDR global,
essais a priori, tradabilité, overlays sans look-ahead, propose() sur espace presque épuisé."""

import itertools

import numpy as np
import pandas as pd
import pytest

from edgerunner.backtest import run_backtest
from edgerunner.collector import SyntheticSource
from edgerunner.evaluation import alpha_tstat, bh_cutoff, newey_west_lags
from edgerunner.paper import BookState, step_book
from edgerunner.pipeline import Pipeline
from edgerunner.processing import clean_bars
from edgerunner.research import ResearchEngine, hypothesis_id
from edgerunner.signals import FAMILIES, OVERLAYS, generate_signal, uses_close_execution
from edgerunner.storage import Store

from .conftest import make_ohlcv


def _gappy(n=600, seed=0):
    """OHLC avec de vrais gaps d'ouverture (open != close précédent)."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.006, n))
    idx = pd.bdate_range("2015-01-01", periods=n, tz="UTC")
    return pd.DataFrame({"open": open_, "close": close, "high": np.maximum(open_, close) * 1.001,
                         "low": np.minimum(open_, close) * 0.999, "volume": 1.0}, index=idx)


# ------------------------------------------------------------------ exécution
def test_next_open_equals_close_execution_without_gaps():
    df = make_ohlcv(500, seed=4)  # open = close précédent : aucun gap
    sig = generate_signal("tsmom", df, {"lookback": 5, "mode": "long_short"})
    a = run_backtest(df["close"], sig, 3)
    b = run_backtest(df["close"], sig, 3, open_=df["open"])
    np.testing.assert_allclose(a.returns.to_numpy(), b.returns.to_numpy(), atol=1e-14)


def test_next_open_gap_belongs_to_previous_position():
    idx = pd.bdate_range("2020-01-01", periods=4, tz="UTC")
    close = pd.Series([100.0, 100.0, 110.0, 110.0], index=idx)
    open_ = pd.Series([100.0, 100.0, 105.0, 110.0], index=idx)
    # décision long à la clôture de la barre 1 -> exécuté à l'ouverture de la barre 2 (105)
    sig = pd.Series([0.0, 1.0, 1.0, 1.0], index=idx)
    bt = run_backtest(close, sig, 0, open_=open_)
    assert bt.returns.iloc[2] == pytest.approx(110 / 105 - 1)  # le gap 100 -> 105 est manqué
    bt_close = run_backtest(close, sig, 0)
    assert bt_close.returns.iloc[2] == pytest.approx(0.10)     # exécution au close : gap capté


def test_short_carry_cost():
    df = make_ohlcv(300)
    short = pd.Series(-1.0, index=df.index)
    a = run_backtest(df["close"], short, 0)
    b = run_backtest(df["close"], short, 0, short_cost_annual_bps=1000, ppy=250)
    diff = (a.returns - b.returns).to_numpy()
    assert diff[0] == 0 and np.allclose(diff[1:], 0.10 / 250)
    long = run_backtest(df["close"], -short, 0, short_cost_annual_bps=1000, ppy=250)
    assert np.allclose(long.returns, run_backtest(df["close"], -short, 0).returns)  # les longs ne paient rien


def test_calendar_signals_keep_close_execution():
    assert uses_close_execution("turn_of_month", {"before": 2, "after": 2})
    assert not uses_close_execution("turn_of_month", {"before": 2, "after": 2, "filter": "trend200"})
    assert not uses_close_execution("tsmom", {"lookback": 5, "mode": "long_short"})


def test_paper_next_open_matches_backtest():
    df = _gappy(400)
    sig = generate_signal("tsmom", df, {"lookback": 3, "mode": "long_short"})
    bt = run_backtest(df["close"], sig, 0, open_=df["open"], short_cost_annual_bps=500, ppy=252)
    st = BookState(last_bar=df.index[0], last_close=float(df["close"].iloc[0]), position=0.0, prev_position=0.0)
    step_book(st, df["close"], sig, 0, open_=df["open"], short_cost_annual_bps=500, ppy=252)
    assert st.equity == pytest.approx(float(bt.equity.iloc[-1]), rel=1e-9)


# -------------------------------------------------------------- statistiques
def test_newey_west_reduces_inflated_tstat_of_persistent_positions():
    rng = np.random.default_rng(3)
    n = 3000
    asset = rng.normal(0, 0.01, n)
    # résidus fortement autocorrélés (positions tenues ~20 barres)
    noise = np.convolve(rng.normal(0, 0.004, n + 19), np.ones(20) / 20, mode="valid")
    strat = 0.3 * asset + noise + 0.0002
    ols = alpha_tstat(strat, asset, lags=0)
    nw = alpha_tstat(strat, asset, lags=newey_west_lags(n, holding=20))
    assert nw < 0.6 * ols


def test_newey_west_close_to_ols_on_iid():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 0.01, 4000)
    s = 0.2 * a + rng.normal(0.0005, 0.005, 4000)
    assert alpha_tstat(s, a) == pytest.approx(alpha_tstat(s, a, lags=0), rel=0.15)


def test_bh_cutoff():
    assert bh_cutoff([0.001, 0.2, 0.5], q=0.1, m=3) == 0.001
    assert bh_cutoff([0.04, 0.05, 0.9], q=0.1, m=3) == 0.05       # 0.05 <= 0.1·2/3
    assert bh_cutoff([0.04], q=0.1, m=1000) == -1.0               # même p, mais 1000 cellules
    assert bh_cutoff([], q=0.1, m=10) == -1.0


# ------------------------------------------------------------------- signaux
OVERLAY_CASES = [(name, params) for name, params in [
    ("tsmom", {"lookback": 5, "mode": "long_short"}),
    ("rsi_reversion", {"window": 2, "low": 10, "mode": "long_only"}),
    ("turn_of_month", {"before": 2, "after": 2}),
]]
COMBOS = [dict(c) for c in itertools.product(*[[(k, v) for v in vals if v is not None] + [(k, None)]
                                              for k, vals in OVERLAYS.items()])]


@pytest.mark.parametrize("name,base", OVERLAY_CASES)
@pytest.mark.parametrize("combo", COMBOS, ids=lambda c: f"{c.get('filter')}-{c.get('sizing')}")
def test_overlays_bounded_and_no_lookahead(name, base, combo):
    params = {**base, **{k: v for k, v in combo.items() if v is not None}}
    df = make_ohlcv(900, seed=8)
    full = generate_signal(name, df, params)
    assert full.notna().all() and full.between(-1, 1).all()
    k = 600
    trunc = generate_signal(name, df.iloc[: k + 1], params)
    pd.testing.assert_series_equal(full.iloc[: k + 1], trunc, check_freq=False, check_names=False)


def test_overlays_keep_historical_ids():
    """Une hypothèse sans overlay garde exactement l'ID qu'elle avait avant les overlays."""
    p = {"lookback": 5, "mode": "long_short"}
    assert hypothesis_id("k", "tsmom", p) == hypothesis_id("k", "tsmom", dict(p))
    assert hypothesis_id("k", "tsmom", p) != hypothesis_id("k", "tsmom", {**p, "filter": "trend200"})
    assert FAMILIES["tsmom"].grid_size() == FAMILIES["tsmom"].base_grid_size() * 8


def test_spike_filter_scale_is_causal():
    """Un krach réel (sans retour) tôt dans l'historique n'est pas retiré, même si la
    volatilité future est très faible ; un aller-retour isolé l'est."""
    n = 800
    rng = np.random.default_rng(0)
    r = np.r_[rng.normal(0, 0.02, 400), rng.normal(0, 0.001, n - 400)]
    r[300] = -0.25                       # krach réel, pas de retour
    r[600], r[601] = -0.30, 0.30         # mauvais tick (aller-retour)
    close = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range("2010-01-01", periods=n, tz="UTC")
    raw = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=idx)
    df, rep = clean_bars(raw)
    assert idx[300] in df.index and idx[600] not in df.index and rep["spikes"] == 1


# --------------------------------------------------------------- recherche
def test_propose_finds_remaining_hypotheses_when_space_nearly_exhausted(tmp_path):
    """Régression : quand l'espace est presque entièrement exploré, propose() doit encore
    trouver les hypothèses restantes (avant : ~0, le runner se croyait à court)."""
    fams = {"tsmom": FAMILIES["tsmom"]}
    asset = [{"key": "s:A:1d", "timeframe": "1d", "asset_class": "equity"}]
    total = FAMILIES["tsmom"].grid_size()
    with Store(tmp_path) as st:
        first = ResearchEngine(st, np.random.default_rng(0), families=fams).propose(asset, total - 10)
        st.insert_hypotheses(first)
        rest = ResearchEngine(st, np.random.default_rng(1), families=fams).propose(asset, 50)
        assert len(rest) == total - len(first) > 0
        assert not {h["id"] for h in rest} & {h["id"] for h in first}


# ---------------------------------------------------------------- pipeline
def _universe(symbols_trade, symbols_signal=()):
    uni = [{"source": "synthetic", "asset_class": "equity", "timeframes": ["1d"], "symbols": list(symbols_trade)}]
    if symbols_signal:
        uni.append({"source": "synthetic", "asset_class": "index", "role": "signal", "timeframes": ["1d"],
                    "symbols": list(symbols_signal)})
    return uni


def _cfg(make_config, tmp_path, sub, **kw):
    from edgerunner.config import load_config
    base = {"data_dir": str(tmp_path / sub), "seed": 3, "hypotheses_per_cycle": 150, "min_bars": 500,
            "retry_base_delay": 0.0, "claim_chunk": 10, "eval_batch": 1000, "workers": 1}
    base.update(kw.pop("settings", {}))
    return load_config(overrides={"settings": base, "sources": {"synthetic": {}},
                                  "universe": kw.pop("universe")})


def test_signal_role_assets_are_never_targets_and_get_rejected(make_config, tmp_path):
    cfg = _cfg(make_config, tmp_path, "a", universe=_universe(["MOM_A", "RW_A"], ["MOM_IDX"]))
    p = Pipeline(cfg, sources={"synthetic": SyntheticSource(n_max=3000, phi=0.2)}, sleep=lambda s: None)
    p.run_cycle()
    targets = {r[0] for r in p.store.conn.execute("SELECT DISTINCT asset_key FROM hypotheses")}
    assert targets and not any("MOM_IDX" in k for k in targets)
    leaders = {r[0] for r in p.store.conn.execute("SELECT DISTINCT leader_key FROM hypotheses WHERE leader_key IS NOT NULL")}
    assert any("MOM_IDX" in k for k in leaders), "un actif signal reste un leader"
    # une hypothèse héritée d'une ancienne config, sur un actif devenu non tradable : rejetée
    hyp = {"id": "old", "asset_key": "synthetic:MOM_IDX:1d", "family": "tsmom",
           "params": {"lookback": 1, "mode": "long_short"}, "leader_key": None}
    res = p.evaluate_hypothesis(hyp)
    assert res["verdict"] == "rejected" and res["metrics"]["checks"]["tradable"] is False
    p.store.close()


def test_n_trials_is_a_priori_and_order_independent(make_config, tmp_path):
    cfg = _cfg(make_config, tmp_path, "b", universe=_universe(["MOM_A", "RW_A", "RW_B"]))
    p = Pipeline(cfg, sources={"synthetic": SyntheticSource(n_max=3000)}, sleep=lambda s: None)
    key = "synthetic:MOM_A:1d"
    assert p.n_trials(key, "tsmom") == FAMILIES["tsmom"].grid_size()
    assert p.n_trials(key, "lead_lag") == FAMILIES["lead_lag"].grid_size() * 2  # 2 autres actifs prix
    before = p.n_trials(key, "tsmom")
    p.run_cycle()
    assert p.n_trials(key, "tsmom") == before  # ne dépend pas du nombre d'essais déjà faits
    p.store.close()


def test_global_fdr_rejects_lucky_cell(make_config, tmp_path):
    cfg = _cfg(make_config, tmp_path, "c", universe=_universe(["RW_A", "RW_B"]))
    p = Pipeline(cfg, sources={"synthetic": SyntheticSource(n_max=3000)}, sleep=lambda s: None)
    p._n_cells = 2000
    p._cell_p = {}
    lucky = {"asset_key": "synthetic:RW_A:1d", "family": "tsmom", "verdict": "validated", "dsr": 0.999,
             "is_sharpe": 1.0, "score": 1.0, "metrics": {"checks": {}, "consistency": 1.0}}
    p._apply_fdr(lucky)  # p = 1e-3 > 0.1/2000
    assert lucky["verdict"] == "rejected" and lucky["metrics"]["checks"]["fdr"] is False
    strong = dict(lucky, verdict="validated", dsr=1 - 1e-7, metrics={"checks": {}, "consistency": 1.0})
    p._apply_fdr(strong)
    assert strong["verdict"] == "validated" and strong["metrics"]["checks"]["fdr"] is True
    p.store.close()


def test_parallel_evaluation_matches_sequential(make_config, tmp_path):
    def run(sub, workers):
        cfg = _cfg(make_config, tmp_path, sub, universe=_universe(["MOM_A", "MR_A", "RW_A"]),
                   settings={"workers": workers, "hypotheses_per_cycle": 120})
        p = Pipeline(cfg, sources={"synthetic": SyntheticSource(n_max=3000, phi=0.2)}, sleep=lambda s: None)
        try:
            out = p.run_cycle()
            rows = sorted((r[0], r[1], round(r[2] or 0, 10)) for r in p.store.conn.execute(
                "SELECT hyp_id, verdict, dsr FROM results"))
        finally:
            p.close()
            p.store.close()
        return out["evaluate"]["evaluated"], rows

    n1, seq = run("seq", 1)
    n2, par = run("par", 2)
    assert n1 == n2 == 120 and seq == par


def test_rejected_metrics_are_compacted(make_config, tmp_path):
    cfg = _cfg(make_config, tmp_path, "d", universe=_universe(["RW_A", "RW_B"]))
    p = Pipeline(cfg, sources={"synthetic": SyntheticSource(n_max=3000)}, sleep=lambda s: None)
    p.run_cycle()
    row = p.store.conn.execute("SELECT metrics FROM results WHERE verdict='rejected' LIMIT 1").fetchone()
    assert row is not None and len(row[0]) < 700 and '"checks"' in row[0]
    p.store.close()


def test_cli_compact_and_reset_research(make_config, tmp_path, monkeypatch, capsys):
    from edgerunner import cli

    cfg = _cfg(make_config, tmp_path, "e", universe=_universe(["RW_A", "RW_B"]))
    p = Pipeline(cfg, sources={"synthetic": SyntheticSource(n_max=3000)}, sleep=lambda s: None)
    p.run_cycle()
    p.store.close()
    monkeypatch.setenv("EDGERUNNER_DATA_DIR", str(tmp_path / "e"))
    assert cli.main(["compact"]) == 0
    assert cli.main(["reset-research"]) == 1          # sans --yes : rien n'est fait
    assert (tmp_path / "e" / "state.db").exists()
    assert cli.main(["reset-research", "--yes"]) == 0
    assert not (tmp_path / "e" / "state.db").exists()
    assert list((tmp_path / "e" / "archive").glob("*/state.db"))
    assert any((tmp_path / "e" / "bars").glob("*.parquet")), "les barres sont conservées"
