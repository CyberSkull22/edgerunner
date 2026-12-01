"""Paper trading des edges validés.

Garanties testées :
- la logique barre par barre reproduit exactement le backtest vectorisé ;
- les barres non clôturées ne sont jamais jouées ;
- chaque edge vivant reçoit un portefeuille, un seul par vie (idempotent, crash-safe) ;
- les barres déjà jouées ne sont jamais recalculées, même si la source révise ses prix ;
- clôture quand l'edge meurt, coupure sur drawdown, nouveau portefeuille après résurrection.
"""

import numpy as np
import pandas as pd
import pytest

from edgerunner.backtest import run_backtest
from edgerunner.collector import SyntheticSource
from edgerunner.config import PaperSettings, load_config, ConfigError
from edgerunner.paper import BookState, closed_bars, paper_sharpe, paper_verdict, step_book
from edgerunner.pipeline import Pipeline
from edgerunner.storage import Store

from .conftest import make_ohlcv

A = "s:A:1d"


def test_step_book_matches_vectorized_backtest():
    df = make_ohlcv(300, seed=3)
    sig = pd.Series(np.sign(np.sin(np.arange(300) / 7.0)), index=df.index)
    pos0 = float(sig.iloc[0])  # entrée à la barre 0 : position = signal[0]
    # sans coûts : equity identique au backtest vectorisé
    bt = run_backtest(df["close"], sig, cost_bps=0)
    st = BookState(last_bar=df.index[0], last_close=float(df["close"].iloc[0]), position=pos0)
    step_book(st, df["close"], sig, 0)
    assert st.n_bars == 299
    assert st.equity == pytest.approx(float(bt.equity.iloc[-1]), rel=1e-12)
    # avec coûts : mêmes coûts totaux, à la décision de la dernière barre près
    # (le paper impute le coût à la décision, le backtest à la barre suivante)
    bt = run_backtest(df["close"], sig, cost_bps=5)
    st = BookState(last_bar=df.index[0], last_close=float(df["close"].iloc[0]), position=pos0)
    step_book(st, df["close"], sig, 5)
    paper_costs = abs(pos0) * 5e-4 + sum(m["cost"] for m in st.marks)
    last_change = abs(float(sig.iloc[-1]) - float(sig.iloc[-2])) * 5e-4
    assert paper_costs == pytest.approx(float(bt.turnover.sum()) * 5e-4 + last_change, rel=1e-12)
    assert sum(m["ret"] + m["cost"] for m in st.marks) == pytest.approx(float(bt.gross.sum()), rel=1e-12)


def test_closed_bars_excludes_partial_bar():
    df = make_ohlcv(10, freq="D", start="2024-01-01")
    now = pd.Timestamp("2024-01-10T12:00", tz="UTC").timestamp()  # barre du 10 encore en cours
    out = closed_bars(df, pd.Timedelta(days=1), now)
    assert out.index[-1] == pd.Timestamp("2024-01-09", tz="UTC")


def test_kill_drawdown_stops_the_book():
    idx = pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC")
    close = pd.Series(100 * 0.95 ** np.arange(20), index=idx)
    st = BookState(last_bar=idx[0], last_close=100.0, position=1.0)
    step_book(st, close, pd.Series(1.0, index=idx), 0, kill_drawdown=0.2)
    assert st.max_dd >= 0.2 and st.n_bars < 19


def test_verdicts():
    cfg = PaperSettings(min_bars=10, pass_sharpe=0.5, fail_sharpe=0.0)
    assert paper_verdict(5, 2.0, cfg) == "warming"
    assert paper_verdict(20, 1.0, cfg) == "passing"
    assert paper_verdict(20, 0.2, cfg) == "inconclusive"
    assert paper_verdict(20, -0.1, cfg) == "failing"
    assert paper_sharpe(3, 0.1, 0.01, 252) is None


def test_paper_config_validation():
    with pytest.raises(ConfigError):
        load_config(overrides={"settings": {"paper": {"bogus": 1}}})
    with pytest.raises(ConfigError):
        load_config(overrides={"settings": {"paper": {"kill_drawdown": 0}}})


def _setup_edge(st, verdict="validated", now=0):
    st.insert_hypotheses([{"id": "h1", "asset_key": A, "family": "tsmom", "params": {"lookback": 5}}])
    st.complete_hypothesis("h1", {"asset_key": A, "family": "tsmom", "verdict": verdict, "score": 1.0,
                                  "data_end": "2024-01-01", "frozen_end": "2024-01-01",
                                  "metrics": {"checks": {}}}, now=now)


def test_one_book_per_edge_life(tmp_path):
    with Store(tmp_path) as st:
        _setup_edge(st)
        assert [r["hyp_id"] for r in st.edges_to_paper()] == ["h1"]
        args = ("h1", 0, A, "tsmom", "2024-01-01T00:00:00+00:00", 100.0, 1.0, 5.0, 252.0, 5e-4, 1.0)
        assert st.open_paper_book(*args) is not None
        assert st.open_paper_book(*args) is None  # idempotent
        assert st.edges_to_paper() == []
        # mort puis résurrection -> nouvelle génération -> nouveau portefeuille
        st.complete_hypothesis("h1", {"asset_key": A, "family": "tsmom", "verdict": "rejected",
                                      "metrics": {"checks": {}}}, now=2)
        assert st.edges_to_paper() == []
        _ = st.complete_hypothesis("h1", {"asset_key": A, "family": "tsmom", "verdict": "validated",
                                          "metrics": {"checks": {}}}, now=3)
        todo = st.edges_to_paper()
        assert [r["hyp_id"] for r in todo] == ["h1"] and todo[0]["deaths"] == 1


def test_probation_lifecycle(tmp_path):
    """Probation : suivie en paper, jamais comptée comme edge ; promotion et abandon sans cimetière."""
    with Store(tmp_path) as st:
        _setup_edge(st, verdict="probation")
        assert st.registry_counts().get("alive", 0) == 0 and st.registry_counts()["probation"] == 1
        assert [r["hyp_id"] for r in st.edges_to_paper()] == ["h1"]
        args = ("h1", 0, A, "tsmom", "2024-01-01T00:00:00+00:00", 100.0, 1.0, 5.0, 252.0, 5e-4, 1.0)
        assert st.open_paper_book(*args) is not None
        assert [b["edge_status"] for b in st.open_paper_books()] == ["probation"]
        ev = st.complete_hypothesis("h1", {"asset_key": A, "family": "tsmom", "verdict": "validated",
                                           "metrics": {"checks": {}}}, now=2)
        assert ev == "promoted" and st.get_registry_entry("h1")["status"] == "alive"
        assert st.edges_to_paper() == []  # même vie : le portefeuille continue
        ev = st.complete_hypothesis("h1", {"asset_key": A, "family": "tsmom", "verdict": "probation",
                                           "metrics": {"checks": {}}}, now=3)
        assert ev == "demoted" and st.get_registry_entry("h1")["status"] == "probation"
        ev = st.complete_hypothesis("h1", {"asset_key": A, "family": "tsmom", "verdict": "rejected",
                                           "metrics": {"checks": {}}}, now=4)
        assert ev == "dropped" and st.get_registry_entry("h1")["status"] == "dropped"
        assert st.registry_counts()["buried"] == 0  # pas de cimetière pour une probation
        ev = st.complete_hypothesis("h1", {"asset_key": A, "family": "tsmom", "verdict": "probation",
                                           "metrics": {"checks": {}}}, now=5)
        assert ev == "revived" and [r["deaths"] for r in st.edges_to_paper()] == [1]


def test_probation_one_book_per_cell(tmp_path):
    """Variantes en probation d'une même cellule : un seul portefeuille, le meilleur DSR IS ;
    un edge validé de la cellule garde toujours le sien et prime sur la probation."""
    def add(st, hid, verdict, dsr, family="tsmom"):
        st.insert_hypotheses([{"id": hid, "asset_key": A, "family": family, "params": {"k": hid}}])
        st.complete_hypothesis(hid, {"asset_key": A, "family": family, "verdict": verdict, "score": 1.0,
                                     "dsr": dsr, "data_end": "2024-01-01", "frozen_end": "2024-01-01",
                                     "metrics": {"checks": {}}}, now=0)

    def open_book(st, hid, family="tsmom"):
        return st.open_paper_book(hid, 0, A, family, "2024-01-01T00:00:00+00:00", 100.0, 1.0, 5.0,
                                  252.0, 5e-4, 1.0)

    with Store(tmp_path) as st:
        add(st, "p1", "probation", 0.96)
        add(st, "p2", "probation", 0.99)
        add(st, "q1", "probation", 0.97, family="sma_cross")
        assert {r["hyp_id"] for r in st.edges_to_paper()} == {"p2", "q1"}
        open_book(st, "p2"), open_book(st, "q1", "sma_cross")
        assert st.edges_to_paper() == []  # p1 : cellule déjà suivie

        # anciens doublons ouverts avant la règle : on clôt la probation la moins bonne
        open_book(st, "p1")
        assert st.prune_paper_duplicates(5.0) == 1
        closed = st.paper_books(status="closed")
        assert [(b["hyp_id"], b["close_reason"]) for b in closed] == [("p1", "cell_duplicate")]
        assert st.prune_paper_duplicates(6.0) == 0, "idempotent"

        # un edge validé dans la cellule : il a son portefeuille et la probation cède la place
        add(st, "v1", "validated", 0.90)
        assert [r["hyp_id"] for r in st.edges_to_paper()] == ["v1"]
        open_book(st, "v1")
        assert st.prune_paper_duplicates(7.0) == 1
        assert {b["hyp_id"] for b in st.paper_books(status="open")} == {"v1", "q1"}


def _pipeline(make_config, symbols=("MOM_A", "MR_A", "RW_A"), **paper):
    cfg = make_config(symbols=list(symbols), hypotheses_per_cycle=400, revalidate_hours=1e9,
                      paper={"min_bars": 20, **paper})
    clock = {"t": 1_800_000_000.0}
    src = SyntheticSource(end="2023-06-30", n_max=4000, phi=0.2)
    p = Pipeline(cfg, sources={"synthetic": src}, clock=lambda: clock["t"], sleep=lambda s: None)
    return p, src, clock


def _freeze_research(p):
    """Plus de nouvelles hypothèses : on observe uniquement l'avancée des portefeuilles
    ouverts (sinon un nouvel edge validé au cycle suivant ouvre un portefeuille de plus)."""
    p.research.propose = lambda *a, **k: []


def test_pipeline_validated_edges_go_to_paper_and_advance(make_config):
    p, src, clock = _pipeline(make_config)
    out = p.run_cycle()
    alive = {r["hyp_id"] for r in p.store.registry("alive")}
    assert alive, "il faut au moins un edge validé"
    probation = p.store.registry("probation")  # la probation est aussi suivie en paper, une par cellule
    books = p.store.paper_books(status="open")
    assert out["paper"]["opened"] == len(books)
    assert alive <= {b["hyp_id"] for b in books}
    alive_cells = {(r["asset_key"], r["family"]) for r in p.store.registry("alive")}
    prob_cells = {(r["asset_key"], r["family"]) for r in probation} - alive_cells
    assert len(books) == len(alive) + len(prob_cells)
    alive = {b["hyp_id"] for b in books}
    assert all(b["start_bar"].startswith("2023-06-30") and b["n_bars"] == 0 for b in books)
    assert any(e["message"].startswith("Paper ouvert") for e in p.store.recent_events(200))

    _freeze_research(p)
    src.end = pd.Timestamp("2023-09-29", tz="UTC")
    clock["t"] += 86400
    out = p.run_cycle()
    assert out["paper"]["opened"] == 0 and out["paper"]["advanced"] == len(alive)
    for b in p.store.paper_books(status="open"):
        marks = p.store.paper_marks(b["id"])
        assert b["n_bars"] == len(marks) - 1 == 65  # entrée + 65 jours ouvrés
        assert b["last_bar"].startswith("2023-09-29")
        assert b["verdict"] in ("passing", "inconclusive", "failing")
        assert marks[-1]["equity"] == pytest.approx(b["equity"])

    # aucune nouvelle barre -> rien ne bouge (idempotent)
    clock["t"] += 86400
    assert p.run_cycle()["paper"]["bars"] == 0
    p.store.close()


def test_paper_marks_are_never_recomputed(make_config):
    """Une révision des prix par la source ne réécrit pas les barres déjà jouées en paper."""
    p, src, clock = _pipeline(make_config)
    p.run_cycle()
    src.end = pd.Timestamp("2023-08-31", tz="UTC")
    clock["t"] += 86400
    p.run_cycle()
    before = {b["id"]: (b["equity"], [m["equity"] for m in p.store.paper_marks(b["id"])])
              for b in p.store.paper_books(status="open")}

    orig = src._full_series

    def revised(symbol, timeframe):
        df = orig(symbol, timeframe)
        return df.assign(close=df["close"] * 1.10)  # toute l'histoire révisée de +10 %

    src._full_series = revised
    p.collector.collect(p.config.assets)  # re-collecte forcée possible ou non : on vérifie les marks
    p.paper_trade()
    for bid, (eq, marks) in before.items():
        assert [m["equity"] for m in p.store.paper_marks(bid)][:len(marks)] == marks
    p.store.close()


def test_dead_edge_closes_book(make_config):
    p, src, clock = _pipeline(make_config)
    p.run_cycle()
    book = p.store.paper_books(status="open")[0]
    with p.store.tx() as c:
        c.execute("UPDATE edge_registry SET status='dead', deaths=deaths+1 WHERE hyp_id=?", (book["hyp_id"],))
    stats = p.paper_trade()
    assert stats["closed"] == 1
    closed = [b for b in p.store.paper_books() if b["id"] == book["id"]][0]
    assert closed["status"] == "closed" and closed["close_reason"] == "edge_dead"
    p.store.close()


def test_drawdown_kill_in_pipeline(make_config):
    p, src, clock = _pipeline(make_config, kill_drawdown=0.001)
    p.run_cycle()
    _freeze_research(p)
    src.end = pd.Timestamp("2023-09-29", tz="UTC")
    clock["t"] += 86400
    out = p.run_cycle()
    assert out["paper"]["closed"] >= 1
    assert any(b["close_reason"] == "max_dd" for b in p.store.paper_books())
    # un portefeuille coupé n'est pas rouvert tant que l'edge vit
    clock["t"] += 86400
    assert p.run_cycle()["paper"]["opened"] == 0
    p.store.close()


def test_paper_disabled(make_config):
    p, _, _ = _pipeline(make_config, enabled=False)
    p.run_cycle()
    assert p.store.paper_books() == []
    p.store.close()
