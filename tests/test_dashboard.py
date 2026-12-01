import pytest
from fastapi.testclient import TestClient

from edgerunner.collector import SyntheticSource
from edgerunner.dashboard.app import create_app


@pytest.fixture
def client(make_pipeline):
    p = make_pipeline(source=SyntheticSource(end="2024-12-31", n_max=3000, phi=0.2),
                      hypotheses_per_cycle=300)
    p.run_cycle()
    p.store.set_kv("runner", {"state": "running", "stage": "idle", "pid": 1, "ts": 1e12, "cycles": 1})
    with TestClient(create_app(p.store.data_dir, cost_lookup=p.s.costs_bps)) as c:
        yield c, p


def test_index_served(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200 and "EdgeRunner" in r.text


def test_summary(client):
    c, _ = client
    s = c.get("/api/summary").json()
    assert s["runner"]["state"] == "running"
    assert sum(s["verdicts"].values()) == 300
    assert s["assets"]["total"] == 5 and s["assets"]["failing"] == 1


def test_edges_filters(client):
    c, _ = client
    allr = c.get("/api/edges", params={"verdict": "", "limit": 1000}).json()
    assert len(allr) == 300
    val = c.get("/api/edges").json()
    assert all(e["verdict"] == "validated" for e in val)
    scores = [e["score"] for e in val]
    assert scores == sorted(scores, reverse=True)
    assert c.get("/api/edges", params={"asset_class": "nope"}).json() == []


def test_edge_detail_curve(client):
    c, _ = client
    e = c.get("/api/edges", params={"verdict": "", "limit": 1}).json()[0]
    d = c.get(f"/api/edge/{e['id']}").json()
    curve = d["curve"]
    assert curve and len(curve["t"]) == len(curve["strategy"]) == len(curve["buy_hold"]) <= 1500
    assert d["result"]["verdict"] == e["verdict"]
    assert c.get("/api/edge/doesnotexist").status_code == 404


def test_side_endpoints(client):
    c, _ = client
    assert c.get("/api/families").json()
    assert c.get("/api/classes").json()
    assets = c.get("/api/assets").json()
    assert len(assets) == 5 and "quality" not in assets[0]
    assert isinstance(c.get("/api/events").json(), list)


def test_stale_runner_detected(client):
    c, p = client
    p.store.set_kv("runner", {"state": "running", "ts": 1.0})
    assert c.get("/api/summary").json()["runner"]["state"] == "stale"


def test_registry_graveyard_activity(client):
    c, p = client
    s = c.get("/api/summary").json()
    alive = c.get("/api/registry", params={"status": "alive"}).json()
    assert len(alive) == s["registry"].get("alive", 0) == s["verdicts"].get("validated", 0)
    assert all(r["status"] == "alive" and isinstance(r["params"], dict) for r in alive)
    assert c.get("/api/graveyard").json() == []
    hid = alive[0]["hyp_id"]
    p.store.complete_hypothesis(hid, {**p.store.get_result(hid), "verdict": "decayed"})
    grave = c.get("/api/graveyard").json()
    assert [g["hyp_id"] for g in grave] == [hid] and grave[0]["cause"] == "decayed"
    d = c.get(f"/api/edge/{hid}").json()
    assert d["registry"]["status"] == "dead" and len(d["deaths"]) == 1
    act = c.get("/api/activity", params={"hours": 24, "bucket": 3600}).json()
    assert sum(a["n"] for a in act) == 300
    assert s["throughput_per_min"] >= 0


def test_dashboard_on_empty_store(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        s = c.get("/api/summary").json()
        assert s["runner"]["state"] == "never"
        assert c.get("/api/edges").json() == []


def test_paper_endpoint_and_detail(client):
    c, p = client
    books = c.get("/api/paper").json()
    alive = c.get("/api/registry", params={"status": "alive"}).json()
    prob = c.get("/api/registry", params={"status": "probation"}).json()  # suivie en paper, une par cellule
    ids = {b["hyp_id"] for b in books}
    assert {r["hyp_id"] for r in alive} <= ids <= {r["hyp_id"] for r in alive + prob}
    cells = {(r["asset_key"], r["family"]) for r in alive + prob}
    assert len(books) == len(alive) + len(cells - {(r["asset_key"], r["family"]) for r in alive})
    s = c.get("/api/summary").json()
    assert s["paper"]["open"] == len(books)
    if books:
        d = c.get(f"/api/edge/{books[0]['hyp_id']}").json()
        assert d["paper"]["id"] == books[0]["id"] and d["paper"]["curve"]["equity"]
