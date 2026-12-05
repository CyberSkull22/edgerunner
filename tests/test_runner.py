import os
import subprocess
import sys
import threading

import pytest

from edgerunner.runner import AlreadyRunningError, Runner, pid_alive, request_stop_file


def test_runs_n_cycles_and_marks_stopped(make_pipeline):
    p = make_pipeline()
    r = Runner(p, sleep=lambda s: None)
    assert r.run(max_cycles=2) == 2
    hb = p.store.get_kv("runner")
    assert hb["state"] == "stopped" and hb["cycles"] == 2
    msgs = [e["message"] for e in p.store.recent_events(200)]
    assert any("démarré" in m for m in msgs) and any("arrêté" in m for m in msgs)


def test_heartbeat_updates_during_collection(make_pipeline):
    """Une collecte initiale longue ne doit pas faire passer le runner pour bloqué."""
    p = make_pipeline()
    stages = []
    p.heartbeat = stages.append
    p.run_cycle()
    assert sum(s.startswith("collect ") for s in stages) == 5


def test_stop_file_stops_loop(make_pipeline):
    p = make_pipeline()
    r = Runner(p, sleep=lambda s: request_stop_file(p.store.data_dir))
    assert r.run() == 1
    assert not (p.store.data_dir / "STOP").exists(), "le fichier STOP doit être nettoyé"


def test_stale_stop_file_cleared_at_start(make_pipeline):
    p = make_pipeline()
    request_stop_file(p.store.data_dir)
    r = Runner(p, sleep=lambda s: None)
    assert r.run(max_cycles=1) == 1


def test_second_instance_refused_while_heartbeat_fresh(make_pipeline):
    p = make_pipeline()
    p.store.set_kv("runner", {"state": "running", "pid": os.getppid(), "ts": 1e12})  # pid vivant
    with pytest.raises(AlreadyRunningError):
        Runner(p, clock=lambda: 1e12 + 10).acquire()


def test_fresh_heartbeat_of_dead_pid_allows_takeover(make_pipeline):
    """Runner tué (terminal fermé, reboot) : on reprend sans attendre stale_after."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert not pid_alive(proc.pid)
    p = make_pipeline()
    p.store.set_kv("runner", {"state": "running", "pid": proc.pid, "ts": 1e12})
    Runner(p, clock=lambda: 1e12 + 10).acquire()
    assert p.store.get_kv("runner")["pid"] == os.getpid()


def test_status_reports_dead_runner(tmp_path, monkeypatch, capsys):
    """Un heartbeat `running` d'un pid mort s'affiche `dead`, pas `running`."""
    import json

    from edgerunner.cli import main
    from edgerunner.storage import Store

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    monkeypatch.setenv("EDGERUNNER_DATA_DIR", str(tmp_path / "d"))
    with Store(tmp_path / "d") as st:
        st.set_kv("runner", {"state": "running", "pid": proc.pid, "ts": 1.0})
    assert main(["status"]) == 0
    runner = json.loads(capsys.readouterr().out)["runner"]
    assert runner["state"] == "dead" and runner["alive"] is False

    with Store(tmp_path / "d") as st:
        st.set_kv("runner", {"state": "running", "pid": os.getpid(), "ts": 1.0})
    assert main(["status"]) == 0
    runner = json.loads(capsys.readouterr().out)["runner"]
    assert runner["state"] == "running" and runner["alive"] is True


def test_pid_alive():
    assert pid_alive(os.getpid())
    assert pid_alive("pas un pid"), "en cas de doute, on considere le runner vivant"


def test_stale_heartbeat_allows_takeover(make_pipeline):
    p = make_pipeline()
    p.store.set_kv("runner", {"state": "running", "pid": os.getpid() + 1, "ts": 0})
    p.store.insert_hypotheses([{"id": "x", "asset_key": "a", "family": "tsmom", "params": {}}])
    p.store.claim_hypotheses(1, 1e9)
    r = Runner(p, clock=lambda: 1e6)
    r.acquire()
    assert p.store.hypothesis_counts() == {"pending": 1}, "les locations orphelines sont reprises"


def test_cycle_exception_does_not_kill_runner(make_pipeline):
    p = make_pipeline()
    calls = {"n": 0}
    orig = p.run_cycle

    def flaky(stop):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return orig(stop)

    p.run_cycle = flaky
    sleeps = []
    r = Runner(p, sleep=sleeps.append)
    assert r.run(max_cycles=2) == 2
    assert any(e["level"] == "error" for e in p.store.recent_events(500))
    assert sleeps, "backoff attendu après un échec"


def test_request_stop_from_other_thread(make_pipeline):
    p = make_pipeline(idle_sleep_seconds=5)
    r = Runner(p, sleep=lambda s: None)
    orig = p.run_cycle

    def cycle_then_stop(stop):
        out = orig(stop)
        threading.Thread(target=r.request_stop).start()
        return out

    p.run_cycle = cycle_then_stop
    t = threading.Thread(target=r.run)
    t.start()
    t.join(timeout=60)
    assert not t.is_alive()
