"""Registre des edges validés + cimetière.

Garanties testées :
- un edge validé est enregistré dans la MÊME transaction que son résultat ;
- un crash juste après la validation ne le perd pas ;
- une erreur d'écriture ne le fait jamais passer pour une hypothèse « en erreur » ;
- la revalidation ne réécrit jamais le snapshot de validation d'origine ;
- un edge qui meurt va au cimetière (historique append-only), peut ressusciter ;
- un journal JSONL fsync'é sert de seconde copie ;
- une base existante est rattrapée au démarrage (réconciliation).
"""

import json
import sqlite3

import pandas as pd
import pytest

from edgerunner.collector import SyntheticSource
from edgerunner.pipeline import Pipeline
from edgerunner.storage import Store

A = "s:A:1d"


def _hyp(st, hid="h1"):
    st.insert_hypotheses([{"id": hid, "asset_key": A, "family": "tsmom", "params": {"lookback": 5}}])


def _res(verdict, **kw):
    base = {"asset_key": A, "family": "tsmom", "verdict": verdict, "score": 1.0, "is_sharpe": 1.2,
            "oos_sharpe": 0.8, "dsr": 0.99, "data_end": "2024-01-01", "frozen_end": "2024-01-01",
            "metrics": {"checks": {"dsr": verdict == "validated", "alpha": True}}}
    base.update(kw)
    return base


def test_validation_registers_edge_and_journal(tmp_path):
    with Store(tmp_path) as st:
        _hyp(st)
        assert st.complete_hypothesis("h1", _res("validated"), now=1000) == "validated"
        reg = st.get_registry_entry("h1")
        assert reg["status"] == "alive" and reg["validated_at"] == 1000
        assert reg["params"] == {"lookback": 5} and reg["first_is_sharpe"] == 1.2
        lines = [json.loads(x) for x in st.journal_path.read_text(encoding="utf-8").splitlines()]
        assert lines[-1]["event"] == "validated" and lines[-1]["hyp_id"] == "h1"


def test_registry_survives_crash_right_after_validation(tmp_path):
    st = Store(tmp_path)
    _hyp(st)
    st.complete_hypothesis("h1", _res("validated"))
    st.conn.close()  # pas de close() propre : simule un kill
    with Store(tmp_path) as st2:
        assert st2.get_registry_entry("h1")["status"] == "alive"


def test_result_and_registry_are_atomic(tmp_path):
    """Si l'écriture du registre échoue, le résultat n'est pas commité non plus."""
    with Store(tmp_path) as st:
        _hyp(st)
        st.claim_hypotheses(1, 100)
        st.conn.execute("CREATE TRIGGER boom BEFORE INSERT ON edge_registry BEGIN SELECT RAISE(ABORT, 'disk'); END")
        with pytest.raises(sqlite3.DatabaseError):
            st.complete_hypothesis("h1", _res("validated"))
        assert st.get_result("h1") is None
        assert st.get_hypothesis("h1")["status"] == "running"  # sera reprise par expiration de location


def test_db_error_on_validated_edge_is_not_swallowed(make_pipeline):
    """Dans le pipeline, une erreur d'écriture fait échouer le cycle (et non l'hypothèse)."""
    p = make_pipeline(symbols=["MOM_A"])
    p.collector.collect(p.config.assets)
    p.store.insert_hypotheses(p.research.propose(p.store.eligible_assets(500), 5))

    def broken(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")

    p.store.complete_hypothesis = broken
    with pytest.raises(sqlite3.OperationalError):
        p.evaluate_pending()
    assert "error" not in p.store.hypothesis_counts()


def test_revalidation_keeps_original_snapshot(tmp_path):
    with Store(tmp_path) as st:
        _hyp(st)
        st.complete_hypothesis("h1", _res("validated"), now=1000)
        st.complete_hypothesis("h1", _res("validated", is_sharpe=0.7, score=0.2, fwd_bars=50, fwd_sharpe=0.5), now=2000)
        reg = st.get_registry_entry("h1")
        assert reg["first_is_sharpe"] == 1.2 and reg["validated_at"] == 1000
        assert reg["last_score"] == 0.2 and reg["fwd_bars"] == 50 and reg["last_checked"] == 2000


def test_death_goes_to_graveyard_and_revival(tmp_path):
    with Store(tmp_path) as st:
        _hyp(st)
        st.complete_hypothesis("h1", _res("validated"), now=0)
        ev = st.complete_hypothesis("h1", _res("decayed", fwd_bars=80, fwd_sharpe=-0.6), now=86400 * 10)
        assert ev == "died"
        reg = st.get_registry_entry("h1")
        assert reg["status"] == "dead" and reg["death_cause"] == "decayed" and reg["deaths"] == 1
        g = st.graveyard()
        assert len(g) == 1 and g[0]["cause"] == "decayed" and g[0]["lifetime_days"] == pytest.approx(10)
        assert g[0]["fwd_sharpe"] == -0.6 and g[0]["first_is_sharpe"] == 1.2
        # rester mort n'ajoute pas de tombe
        assert st.complete_hypothesis("h1", _res("decayed"), now=86400 * 11) is None
        assert len(st.graveyard()) == 1
        # résurrection, puis seconde mort -> 2 entrées historiques
        assert st.complete_hypothesis("h1", _res("validated"), now=86400 * 12) == "revived"
        assert st.get_registry_entry("h1")["revivals"] == 1
        assert st.complete_hypothesis("h1", _res("rejected"), now=86400 * 13) == "died"
        assert [x["cause"] for x in st.graveyard()] == ["rejected", "decayed"]
        assert st.graveyard()[0]["failed_checks"] == ["dsr"]
        assert st.registry_counts() == {"dead": 1, "buried": 2}


def test_never_validated_never_in_registry(tmp_path):
    with Store(tmp_path) as st:
        _hyp(st)
        assert st.complete_hypothesis("h1", _res("rejected")) is None
        assert st.get_registry_entry("h1") is None and st.graveyard() == []


def test_reconcile_backfills_legacy_database(tmp_path):
    with Store(tmp_path) as st:
        _hyp(st)
        st.complete_hypothesis("h1", _res("validated"))
        st.conn.execute("DELETE FROM edge_registry")  # base « d'avant le registre »
        st.conn.commit()
    with Store(tmp_path) as st:
        assert st.get_registry_entry("h1")["status"] == "alive"


def test_pipeline_every_validated_result_is_registered(make_pipeline):
    p = make_pipeline(source=SyntheticSource(end="2024-12-31", n_max=3000, phi=0.2), hypotheses_per_cycle=400)
    p.run_cycle()
    validated = {r["hyp_id"] for r in p.store.top_results("validated", limit=10_000)}
    registered = {r["hyp_id"] for r in p.store.registry()}
    assert validated and validated <= registered
    msgs = [e["message"] for e in p.store.recent_events(500)]
    assert sum(m.startswith("EDGE validé") for m in msgs) == len(validated)


def test_pipeline_decay_buries_edge(make_config):
    """MOM_A momentum validé, puis le régime s'inverse : l'edge doit finir au cimetière."""
    cfg = make_config(symbols=["FLIP_A"], hypotheses_per_cycle=300, revalidate_hours=0,
                      thresholds={"min_dsr": 0.5, "decay_min_bars": 60})

    class Flip(SyntheticSource):
        def _full_series(self, symbol, timeframe):
            mom = super()._full_series("MOM_A", timeframe)
            mr = super()._full_series("MR_A", timeframe)
            cut = pd.Timestamp("2023-01-01", tz="UTC")
            r = mom["close"].pct_change().where(mom.index < cut, mr["close"].pct_change() * 2.5).fillna(0)
            close = 100 * (1 + r).cumprod()
            return mom.assign(close=close, open=close.shift(1).fillna(100.0), high=close * 1.001, low=close * 0.999)

    clock = {"t": 1_700_000_000.0}
    src = Flip(end="2022-12-31", n_max=4000, phi=0.25)
    p = Pipeline(cfg, sources={"synthetic": src}, clock=lambda: clock["t"], sleep=lambda s: None)
    p.run_cycle()
    alive = p.store.registry("alive")
    momentum = [r for r in alive if r["family"] == "tsmom" and r["params"]["lookback"] == 1]
    assert momentum, "le momentum court terme devrait être validé avant l'inversion"
    src.end = pd.Timestamp("2024-06-30", tz="UTC")
    clock["t"] += 86400
    p.run_cycle()
    buried = {g["hyp_id"] for g in p.store.graveyard()}
    assert {r["hyp_id"] for r in momentum} <= buried
    assert any(e["message"].startswith("Edge mort") for e in p.store.recent_events(200))
    p.store.close()


def test_has_more_work_ignores_delayed_retries(make_pipeline):
    p = make_pipeline()
    p.store.insert_hypotheses([{"id": "x", "asset_key": A, "family": "tsmom", "params": {}}])
    p.store.claim_hypotheses(1, 100)
    p.store.fail_hypothesis("x", "boom", max_attempts=3, retry_delay=3600)
    p._last_proposed = 0
    assert not p.has_more_work(), "une hypothèse en attente de retry ne doit pas faire tourner à vide"
    p._last_proposed = p.s.exhausted_min_new
    assert p.has_more_work(), "espace de recherche non épuisé -> enchaîner"
    p._last_proposed = p.s.exhausted_min_new - 1
    assert not p.has_more_work(), "presque rien de neuf : espace épuisé, ne pas tourner à vide"
