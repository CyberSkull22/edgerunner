import numpy as np

from edgerunner.research import ResearchEngine, hypothesis_id
from edgerunner.signals import FAMILIES
from edgerunner.storage import Store

ASSETS = [
    {"key": "s:A:1d", "timeframe": "1d", "asset_class": "equity"},
    {"key": "s:B:1d", "timeframe": "1d", "asset_class": "crypto"},
    {"key": "s:C:4h", "timeframe": "4h", "asset_class": "crypto"},
]


def test_hypothesis_id_is_stable_and_order_independent():
    a = hypothesis_id("k", "f", {"x": 1, "y": 2})
    b = hypothesis_id("k", "f", {"y": 2, "x": 1})
    assert a == b and len(a) == 20
    assert a != hypothesis_id("k", "f", {"x": 1, "y": 3})
    assert a != hypothesis_id("k", "f", {"x": 1, "y": 2}, "leader")


def test_propose_unique_valid_and_deterministic(tmp_path):
    with Store(tmp_path) as st:
        h1 = ResearchEngine(st, np.random.default_rng(42)).propose(ASSETS, 200)
        h2 = ResearchEngine(st, np.random.default_rng(42)).propose(ASSETS, 200)
        assert [h["id"] for h in h1] == [h["id"] for h in h2]
        assert len({h["id"] for h in h1}) == len(h1) == 200
        tf = {a["key"]: a for a in ASSETS}
        for h in h1:
            fam = FAMILIES[h["family"]]
            assert fam.valid(h["params"])
            assert fam.supports(tf[h["asset_key"]]["timeframe"])
            assert fam.valid_for_asset(h["params"], tf[h["asset_key"]])
            if fam.needs_leader:
                assert h["leader_key"] and h["leader_key"] != h["asset_key"]
            else:
                assert h["leader_key"] is None


def test_propose_skips_already_known(tmp_path):
    with Store(tmp_path) as st:
        eng = ResearchEngine(st, np.random.default_rng(1))
        first = eng.propose(ASSETS, 100)
        st.insert_hypotheses(first)
        again = ResearchEngine(st, np.random.default_rng(1)).propose(ASSETS, 100)
        assert not {h["id"] for h in first} & {h["id"] for h in again}


def test_weekend_days_only_for_crypto(tmp_path):
    with Store(tmp_path) as st:
        hyps = ResearchEngine(st, np.random.default_rng(3)).propose(ASSETS, 600)
        for h in hyps:
            if h["family"] == "day_of_week" and h["params"]["day"] >= 5:
                assert h["asset_key"] == "s:B:1d"


def test_family_weights_favour_successful_families(tmp_path):
    with Store(tmp_path) as st:
        hyps = [{"id": f"h{i}", "asset_key": "s:A:1d", "family": fam, "params": {}}
                for i, fam in enumerate(["tsmom"] * 50 + ["sma_cross"] * 50)]
        st.insert_hypotheses(hyps)
        for i, h in enumerate(hyps):
            v = "validated" if (h["family"] == "tsmom" and i % 2 == 0) else "rejected"
            st.complete_hypothesis(h["id"], {"asset_key": "s:A:1d", "family": h["family"], "verdict": v})
        eng = ResearchEngine(st, np.random.default_rng(0), exploration=0.2)
        w = eng.family_weights(["tsmom", "sma_cross", "lead_lag"])
        assert w[0] > w[1] and w[2] > 0  # exploration : jamais à zéro
        assert np.isclose(w.sum(), 1)


def test_propose_handles_empty_universe(tmp_path):
    with Store(tmp_path) as st:
        assert ResearchEngine(st, np.random.default_rng(0)).propose([], 10) == []
        # un seul actif : pas de lead_lag possible mais pas de boucle infinie
        out = ResearchEngine(st, np.random.default_rng(0)).propose(ASSETS[:1], 50)
        assert all(h["family"] != "lead_lag" for h in out)
