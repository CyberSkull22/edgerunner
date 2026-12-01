import math
import time

import pandas as pd

from edgerunner.config import AssetSpec
from edgerunner.storage import Store


def _hyp(i, asset="s:A:1d"):
    return {"id": f"h{i}", "asset_key": asset, "family": "tsmom", "params": {"lookback": i}}


def test_kv_roundtrip_and_nan_cleaning(tmp_path):
    with Store(tmp_path) as st:
        st.set_kv("x", {"a": 1, "b": float("nan")})
        assert st.get_kv("x") == {"a": 1, "b": None}
        assert st.get_kv("missing", 42) == 42


def test_bars_atomic_write_roundtrip(tmp_path, ohlcv):
    with Store(tmp_path) as st:
        df = ohlcv(50)[["open", "high", "low", "close", "volume"]]
        st.write_bars("yahoo:^GSPC:1d", df)
        assert not list(st.bars_dir.glob("*.tmp")), "fichier temporaire résiduel"
        back = st.read_bars("yahoo:^GSPC:1d")
        pd.testing.assert_frame_equal(back, df, check_freq=False)


def test_corrupt_bars_file_returns_none(tmp_path):
    with Store(tmp_path) as st:
        st.bars_path("k").write_bytes(b"not parquet")
        assert st.read_bars("k") is None


def test_insert_hypotheses_is_idempotent(tmp_path):
    with Store(tmp_path) as st:
        assert st.insert_hypotheses([_hyp(1), _hyp(2)]) == 2
        assert st.insert_hypotheses([_hyp(1), _hyp(2), _hyp(3)]) == 1
        assert st.hypothesis_counts() == {"pending": 3}


def test_claim_is_exclusive_and_lease_expiry_reclaims(tmp_path):
    with Store(tmp_path) as st:
        st.insert_hypotheses([_hyp(i) for i in range(5)])
        now = time.time()
        a = st.claim_hypotheses(3, lease_seconds=100, now=now)
        b = st.claim_hypotheses(10, lease_seconds=100, now=now)
        assert len(a) == 3 and len(b) == 2
        assert not {h["id"] for h in a} & {h["id"] for h in b}
        assert st.claim_hypotheses(10, 100, now=now + 1) == []
        # crash simulé : la location expire -> reprise
        c = st.claim_hypotheses(10, 100, now=now + 101)
        assert len(c) == 5
        assert isinstance(c[0]["params"], dict)


def test_complete_and_fail_lifecycle(tmp_path):
    with Store(tmp_path) as st:
        st.insert_hypotheses([_hyp(1), _hyp(2)])
        st.claim_hypotheses(2, 100)
        st.complete_hypothesis("h1", {"asset_key": "s:A:1d", "family": "tsmom", "verdict": "rejected",
                                      "score": float("inf"), "is_sr_pp": 0.01, "metrics": {"x": float("nan")}})
        assert st.fail_hypothesis("h2", "boom", max_attempts=2) == "pending"
        st.claim_hypotheses(1, 100)
        assert st.fail_hypothesis("h2", "boom", max_attempts=2) == "error"
        assert st.hypothesis_counts() == {"done": 1, "error": 1}
        r = st.get_result("h1")
        assert r["score"] is None and r["metrics"] == {"x": None}


def test_reset_running(tmp_path):
    with Store(tmp_path) as st:
        st.insert_hypotheses([_hyp(i) for i in range(3)])
        st.claim_hypotheses(3, 1000)
        assert st.reset_running() == 3
        assert st.hypothesis_counts() == {"pending": 3}


def test_trial_stats(tmp_path):
    with Store(tmp_path) as st:
        vals = [0.01, 0.02, 0.03, -0.01]
        st.insert_hypotheses([_hyp(i) for i in range(4)])
        for i, v in enumerate(vals):
            st.complete_hypothesis(f"h{i}", {"asset_key": "s:A:1d", "family": "tsmom",
                                             "verdict": "rejected", "is_sr_pp": v})
        n, var = st.trial_stats("s:A:1d")
        assert n == 4
        assert math.isclose(var, pd.Series(vals).var(), rel_tol=1e-9)
        assert sorted(st.trial_srs("s:A:1d")) == sorted(vals)


def test_assets_upsert_and_update(tmp_path):
    with Store(tmp_path) as st:
        spec = AssetSpec("A", "s", "1d", "equity")
        st.upsert_asset(spec)
        st.upsert_asset(spec)
        st.update_asset(spec.key, n_bars=10, last_error=None)
        assert st.get_asset(spec.key)["n_bars"] == 10
        assert len(st.list_assets()) == 1


def test_events_are_bounded(tmp_path):
    with Store(tmp_path) as st:
        for i in range(10):
            st.log_event("info", "t", f"m{i}")
        ev = st.recent_events(3)
        assert [e["message"] for e in ev] == ["m9", "m8", "m7"]


def test_concurrent_reader_sees_writes(tmp_path):
    """Le dashboard (autre connexion) lit pendant que le runner écrit (WAL)."""
    with Store(tmp_path) as writer, Store(tmp_path) as reader:
        writer.insert_hypotheses([_hyp(1)])
        assert reader.hypothesis_counts() == {"pending": 1}


def test_old_indexes_replaced_by_covering_ones(tmp_path):
    """Base créée par une version antérieure : anciens index supprimés, index couvrants créés,
    et les requêtes de chaque cycle ne lisent plus la table (dont la colonne metrics)."""
    import sqlite3

    db = sqlite3.connect(tmp_path / "state.db")
    db.executescript(
        "CREATE TABLE results (hyp_id TEXT PRIMARY KEY, asset_key TEXT NOT NULL, family TEXT NOT NULL, "
        "verdict TEXT NOT NULL, score REAL, is_sharpe REAL, is_sr_pp REAL, oos_sharpe REAL, "
        "fwd_sharpe REAL, fwd_bars INTEGER, dsr REAL, n_trades INTEGER, max_dd REAL, metrics TEXT, "
        "data_end TEXT, frozen_end TEXT, evaluated_at REAL);"
        "CREATE INDEX idx_res_verdict ON results(verdict, score);"
        "CREATE INDEX idx_res_asset ON results(asset_key);"
        "CREATE INDEX idx_res_cell ON results(asset_key, family);")
    db.close()
    with Store(tmp_path) as st:
        names = {r[0] for r in st.conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert not names & {"idx_res_verdict", "idx_res_asset", "idx_res_cell"}
        assert {"idx_res_cell2", "idx_res_family", "idx_res_dsr", "idx_res_score"} <= names
        plan = " ".join(r[3] for r in st.conn.execute(
            "EXPLAIN QUERY PLAN SELECT asset_key, family, MAX(dsr) FROM results "
            "WHERE dsr IS NOT NULL GROUP BY asset_key, family"))
        assert "COVERING INDEX" in plan
        busy, _, _ = st.checkpoint()
        assert busy == 0
