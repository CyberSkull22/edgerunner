"""Tests d'intégration du workflow complet : collect > process > research > backtest > evaluate.

Couvre la reprise après arrêt propre, après crash (kill -9 simulé), la collecte
incrémentale, l'isolation des échecs et la détection d'edges plantés.
"""

import time

import pandas as pd

from edgerunner.collector import SyntheticSource
from edgerunner.pipeline import Pipeline


class StopAfter:
    def __init__(self, n):
        self.n = n
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.calls > self.n


def _counts(p):
    return p.store.hypothesis_counts()


def _n_results(p):
    return p.store.conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]


def test_full_cycle_end_to_end(make_pipeline):
    p = make_pipeline()
    out = p.run_cycle()
    assert out["collect"]["ok"] == 4 and out["collect"]["failed"] == 1
    assert out["research"]["proposed"] == 120
    assert out["evaluate"]["evaluated"] == 120 and out["evaluate"]["errors"] == 0
    c = _counts(p)
    assert c.get("done") == 120 and not c.get("running") and not c.get("pending")
    assert _n_results(p) == 120
    assert p.store.get_kv("last_cycle")["evaluate"]["evaluated"] == 120
    # le symbole en échec n'est jamais une cible de recherche
    assert not p.store.conn.execute("SELECT 1 FROM hypotheses WHERE asset_key LIKE '%FAIL%'").fetchone()


def test_planted_edges_found_and_random_walks_clean(make_pipeline):
    p = make_pipeline(source=SyntheticSource(end="2024-12-31", n_max=3000, phi=0.2),
                      hypotheses_per_cycle=600, seed=1)
    p.run_cycle()
    validated = p.store.top_results("validated", limit=1000)
    assets = {r["asset_key"].split(":")[1] for r in validated}
    assert assets & {"MOM_A", "MR_A"}, "aucun edge planté retrouvé"
    rw = [r for r in validated if r["asset_key"].split(":")[1].startswith("RW_")
          and not r.get("leader_key")]
    assert len(rw) <= 1, f"faux positifs sur marche aléatoire: {[(r['family'], r['params']) for r in rw]}"


def test_graceful_stop_then_resume_no_loss_no_duplicates(make_pipeline, make_config):
    cfg = make_config()
    p1 = make_pipeline(config=cfg)
    p1.run_cycle(should_stop=StopAfter(40))
    c1 = _counts(p1)
    done1 = c1.get("done", 0)
    assert 0 < done1 < 120
    assert not c1.get("running"), "un arrêt propre ne doit laisser aucune location"
    p1.store.close()

    p2 = make_pipeline(config=cfg)  # « redémarrage » : nouveau process, même data_dir
    p2.run_cycle()
    c2 = _counts(p2)
    assert c2.get("done") >= 120 and not c2.get("pending") and not c2.get("running")
    assert _n_results(p2) == c2["done"]


def test_crash_recovery_via_lease_expiry(make_pipeline, make_config):
    cfg = make_config(lease_seconds=60)
    clock = {"t": 1_700_000_000.0}
    src = SyntheticSource(end="2024-12-31", n_max=3000)
    p1 = Pipeline(cfg, sources={"synthetic": src}, clock=lambda: clock["t"], sleep=lambda s: None)
    p1.collector.collect(cfg.assets)
    eligible = p1.store.eligible_assets(cfg.settings.min_bars)
    p1.store.insert_hypotheses(p1.research.propose(eligible, 30), clock["t"])
    claimed = p1.store.claim_hypotheses(10, cfg.settings.lease_seconds, clock["t"])
    assert len(claimed) == 10
    p1.store.close()  # kill -9 : les 10 restent 'running'

    clock["t"] += 61
    p2 = Pipeline(cfg, sources={"synthetic": src}, clock=lambda: clock["t"], sleep=lambda s: None)
    st = p2.evaluate_pending()
    assert st["evaluated"] == 30
    assert _counts(p2) == {"done": 30}
    p2.store.close()


def test_truncated_tmp_file_from_crash_is_harmless(make_pipeline):
    p = make_pipeline()
    p.run_cycle()
    key = "synthetic:RW_A:1d"
    tmp = p.store.bars_path(key).with_suffix(".parquet.tmp")
    tmp.write_bytes(b"partial write")
    assert len(p.store.read_bars(key)) > 0
    p.store.update_asset(key, last_fetch=0)
    p.collector.collect(p.config.assets)
    assert len(p.store.read_bars(key)) > 0


def test_evaluation_errors_are_isolated_and_retried(make_pipeline, monkeypatch):
    p = make_pipeline(max_attempts=2)
    p.collector.collect(p.config.assets)
    eligible = p.store.eligible_assets(500)
    hyps = p.research.propose(eligible, 20)
    bad = dict(hyps[0], id="bad", family="sma_cross", params={"fast": 50, "slow": 50, "mode": "long_short"})
    p.store.insert_hypotheses(hyps + [bad])
    s1 = p.evaluate_pending()
    assert s1["evaluated"] == 20 and s1["errors"] == 1
    assert p.store.get_hypothesis("bad")["status"] == "pending"
    assert p.evaluate_pending()["errors"] == 0, "pas de retry immédiat (délai de backoff)"
    later = time.time() + 3600
    p.clock = lambda: later
    s2 = p.evaluate_pending()
    assert s2["errors"] == 1 and p.store.get_hypothesis("bad")["status"] == "error"
    p.clock = lambda: later + 86400
    assert p.evaluate_pending()["errors"] == 0  # abandonnée, plus retentée


def test_incremental_data_then_revalidation_forward_test(make_config):
    # seuil DSR abaissé : on teste ici la mécanique de forward-test, pas la détection
    cfg = make_config(symbols=["MOM_A"], hypotheses_per_cycle=200, revalidate_hours=0,
                      thresholds={"min_dsr": 0.5})
    clock = {"t": 1_700_000_000.0}
    src = SyntheticSource(end="2022-12-31", n_max=4000, phi=0.2)
    p = Pipeline(cfg, sources={"synthetic": src}, clock=lambda: clock["t"], sleep=lambda s: None)
    p.run_cycle()
    # validés ou en probation (FDR global pas encore passé) : les deux ont un forward test
    validated = p.store.top_results("validated", limit=500) + p.store.top_results("probation", limit=500)
    assert validated, "le momentum planté devrait passer les critères IS/OOS"
    frozen = {r["hyp_id"]: r["frozen_end"] for r in validated}
    assert all(frozen.values())

    # nouvelles données : 1 an de plus
    src.end = pd.Timestamp("2023-12-31", tz="UTC")
    clock["t"] += 24 * 3600
    out = p.run_cycle()
    assert out["collect"]["new_bars"] > 200
    assert out["revalidate"]["revalidated"] >= len(validated)
    for hid, fe in frozen.items():
        r = p.store.get_result(hid)
        assert r["frozen_end"] == fe, "la date de validation ne doit jamais bouger"
        if r["verdict"] in ("validated", "probation", "decayed"):
            assert r["fwd_bars"] and r["fwd_bars"] > 200
    p.store.close()


def test_backpressure_limits_queue(make_pipeline):
    p = make_pipeline(max_pending=50, hypotheses_per_cycle=100, eval_batch=1)
    p.run_cycle()
    p.run_cycle()
    pending = _counts(p).get("pending", 0)
    # 2e cycle : la file dépassait max_pending -> aucune nouvelle génération
    assert pending <= 100


def test_same_seed_same_research(make_config, tmp_path):
    def run(sub):
        cfg = make_config(data_dir=str(tmp_path / sub), seed=123)
        p = Pipeline(cfg, sources={"synthetic": SyntheticSource(end="2024-12-31", n_max=3000)}, sleep=lambda s: None)
        p.run_cycle()
        ids = sorted(r[0] for r in p.store.conn.execute("SELECT id FROM hypotheses"))
        verdicts = sorted(tuple(r) for r in p.store.conn.execute("SELECT hyp_id, verdict FROM results"))
        p.store.close()
        return ids, verdicts

    assert run("a") == run("b")


def test_multi_timeframe_universe(make_pipeline):
    p = make_pipeline(symbols=["RW_A", "MOM_A"], timeframes=("1d", "4h"), hypotheses_per_cycle=150)
    p.run_cycle()
    tfs = {r[0] for r in p.store.conn.execute("SELECT DISTINCT asset_key FROM hypotheses")}
    assert any(k.endswith(":4h") for k in tfs) and any(k.endswith(":1d") for k in tfs)
    fams_4h = {r[0] for r in p.store.conn.execute("SELECT family FROM hypotheses WHERE asset_key LIKE '%:4h'")}
    assert "turn_of_month" not in fams_4h and "day_of_week" not in fams_4h


def test_hung_workers_time_out_instead_of_blocking_forever(make_pipeline):
    """Un worker figé ne doit pas geler le runner : échéance, pool tué, erreur rattrapable."""
    import time
    from concurrent.futures.process import BrokenProcessPool

    import pytest
    p = make_pipeline(workers=2)
    p.POOL_TIMEOUT = 2.0
    t0 = time.monotonic()
    futures = [p._pool().submit(time.sleep, 60)]
    with pytest.raises(BrokenProcessPool):
        p._gather(futures)
    assert time.monotonic() - t0 < 30 and p._executor is None
    p.close()
