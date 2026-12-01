"""Boucle 24/7 : arrêt propre, reprise, verrou d'instance unique, backoff sur erreur.

Arrêt possible à tout instant par :
- Ctrl+C / SIGTERM / SIGBREAK (arrêt propre après l'unité de travail courante)
- `edgerunner stop` (crée un fichier STOP dans le data_dir — marche partout, y compris Windows)
- kill brutal : la prochaine exécution reprend grâce aux leases + écritures atomiques.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from typing import Callable

from .pipeline import Pipeline
from .storage import Store

log = logging.getLogger(__name__)

RUNNER_KEY = "runner"


class AlreadyRunningError(RuntimeError):
    pass


def pid_alive(pid) -> bool:
    """Le process `pid` existe-t-il encore ? En cas de doute, répond True (prudence)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return True
    if pid <= 0:
        return False
    if os.name == "nt":
        # NB : os.kill(pid, 0) TERMINE le process sous Windows — on passe par l'API Win32.
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED : existe mais protégé
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


class Runner:
    def __init__(self, pipeline: Pipeline, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep, stale_after: float | None = None):
        self.pipeline = pipeline
        self.store: Store = pipeline.store
        self.s = pipeline.s
        self.clock = clock
        self._sleep = sleep
        self._stop = threading.Event()
        self.stop_file = self.store.data_dir / "STOP"
        self.stale_after = stale_after or max(600.0, 3 * self.s.idle_sleep_seconds)
        self.cycles = 0
        self.pipeline.heartbeat = self.heartbeat

    # -------------------------------------------------------------- control
    def request_stop(self, *_args) -> None:
        if not self._stop.is_set():
            log.info("Arrêt demandé — fin de l'unité de travail en cours…")
        self._stop.set()

    def should_stop(self) -> bool:
        if self.stop_file.exists():
            self._stop.set()
        return self._stop.is_set()

    def heartbeat(self, stage: str, state: str = "running", **extra) -> None:
        self.store.set_kv(RUNNER_KEY, {
            "state": state, "stage": stage, "pid": os.getpid(), "ts": self.clock(),
            "cycles": self.cycles, **extra,
        })

    def acquire(self) -> None:
        hb = self.store.get_kv(RUNNER_KEY)
        now = self.clock()
        busy = hb and hb.get("pid") != os.getpid() and pid_alive(hb.get("pid")) and (
            (hb.get("state") == "running" and now - float(hb.get("ts", 0)) < self.stale_after)
            or hb.get("state") == "maintenance")  # VACUUM en cours : peut durer, le process est vivant
        if busy:  # runner tué (kill, reboot) : pas besoin d'attendre
            raise AlreadyRunningError(
                f"Un runner (pid {hb.get('pid')}) est actif (heartbeat il y a {now - hb['ts']:.0f}s). "
                f"Utilisez `edgerunner stop` ou attendez {self.stale_after:.0f}s.")
        if self.stop_file.exists():
            self.stop_file.unlink(missing_ok=True)
        reclaimed = self.store.reset_running()
        if reclaimed:
            self.store.log_event("info", "runner", f"Reprise : {reclaimed} hypothèses interrompues remises en file")
        self.heartbeat("start")
        self.store.log_event("info", "runner", f"Runner démarré (pid {os.getpid()})")

    def _maintenance(self) -> None:
        """Après une migration de méthodologie, une fois la file vidée : VACUUM (rend au disque
        la place des métriques allégées). Heartbeat 'maintenance' : aucun autre runner ne
        prend la main pendant l'opération, même si elle dure plus que `stale_after`."""
        if not self.store.get_kv("vacuum_due") or self.store.claimable_count(self.clock()) > 0:
            return
        self.heartbeat("vacuum", state="maintenance")
        self.store.log_event("info", "runner", "Maintenance : VACUUM de la base après migration")
        try:
            self.store.set_kv("vacuum_due", None)
            self.store.vacuum()
        except Exception as e:
            log.warning("VACUUM impossible : %s", e)
            self.store.log_event("warning", "runner", f"VACUUM impossible : {e}")
        self.heartbeat("idle")

    def _install_signals(self) -> dict:
        old: dict = {}
        if threading.current_thread() is not threading.main_thread():
            return old
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    old[sig] = signal.signal(sig, self.request_stop)
                except (ValueError, OSError):
                    pass
        return old

    def _interruptible_sleep(self, seconds: float) -> None:
        end = self.clock() + seconds
        while not self.should_stop():
            remaining = end - self.clock()
            if remaining <= 0:
                return
            self._sleep(min(1.0, remaining))

    # ----------------------------------------------------------------- loop
    def run(self, max_cycles: int | None = None) -> int:
        self.acquire()
        old = self._install_signals()
        failures = 0
        try:
            while not self.should_stop():
                try:
                    stats = self.pipeline.run_cycle(self.should_stop)
                    failures = 0
                    ev = stats.get("evaluate", {})
                    log.info("Cycle %d (%ss): collect=%s research=%s eval=%s reval=%s",
                             self.cycles + 1, stats.get("duration_s"), stats.get("collect"),
                             stats.get("research"), {k: ev.get(k) for k in ("evaluated", "errors")},
                             stats.get("revalidate"))
                except Exception as e:
                    failures += 1
                    log.exception("Cycle en échec")
                    self.store.log_event("error", "runner", f"Cycle en échec ({failures}): {type(e).__name__}: {e}")
                self.cycles += 1
                try:
                    self.store.checkpoint()
                except Exception as e:  # base occupée : le checkpoint automatique prendra le relais
                    log.warning("Checkpoint WAL impossible : %s", e)
                self.heartbeat("idle")
                if max_cycles is not None and self.cycles >= max_cycles:
                    break
                if failures:
                    delay = min(self.s.idle_sleep_seconds * 2 ** failures, 3600)
                elif self.pipeline.has_more_work():
                    delay = 0.2
                else:
                    delay = self.pipeline.idle_delay()
                    self._maintenance()
                self._interruptible_sleep(delay)
        finally:
            for sig, handler in old.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass
            self.pipeline.close()
            self.heartbeat("stopped", state="stopped")
            self.stop_file.unlink(missing_ok=True)
            self.store.log_event("info", "runner", f"Runner arrêté après {self.cycles} cycles")
        return self.cycles


def request_stop_file(data_dir) -> None:
    from pathlib import Path

    Path(data_dir, "STOP").write_text(str(time.time()), encoding="utf-8")
