"""Interface en ligne de commande.

    edgerunner run [--once] [--dashboard] [--port 8050]
    edgerunner dashboard [--port 8050]
    edgerunner status
    edgerunner stop
    edgerunner universe
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from logging.handlers import RotatingFileHandler

from .config import load_config


def setup_logging(data_dir, verbose: bool = False) -> None:
    logs = data_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fh = RotatingFileHandler(logs / "edgerunner.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.handlers[:] = [fh, sh]
    for noisy in ("yfinance", "urllib3", "peewee", "ccxt"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _serve_dashboard(cfg, host: str, port: int, background: bool = False):
    import uvicorn

    from .dashboard.app import create_app

    app = create_app(cfg.settings.data_dir, cost_lookup=cfg.settings.costs_bps)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    if background:
        t = threading.Thread(target=server.run, daemon=True, name="dashboard")
        t.start()
        return server
    server.run()
    return server


def cmd_run(args) -> int:
    from .pipeline import Pipeline
    from .runner import AlreadyRunningError, Runner

    cfg = load_config(args.config)
    setup_logging(cfg.settings.data_dir, args.verbose)
    logging.info("Data dir: %s — %d actifs dans l'univers", cfg.settings.data_dir, len(cfg.assets))
    if args.dashboard:
        _serve_dashboard(cfg, args.host, args.port, background=True)
        logging.info("Dashboard: http://%s:%d", args.host, args.port)
    runner = Runner(Pipeline(cfg))
    try:
        runner.run(max_cycles=1 if args.once else None)
    except AlreadyRunningError as e:
        logging.error(str(e))
        return 2
    return 0


def cmd_dashboard(args) -> int:
    cfg = load_config(args.config)
    print(f"Dashboard: http://{args.host}:{args.port}  (data: {cfg.settings.data_dir})")
    _serve_dashboard(cfg, args.host, args.port)
    return 0


def cmd_status(args) -> int:
    from .storage import Store

    cfg = load_config(args.config)
    with Store(cfg.settings.data_dir) as st:
        hb = st.get_kv("runner") or {}
        age = time.time() - hb.get("ts", 0) if hb else None
        out = {
            "data_dir": str(cfg.settings.data_dir),
            "runner": {**hb, "heartbeat_age_s": round(age, 1) if age is not None else None},
            "hypotheses": st.hypothesis_counts(),
            "verdicts": st.verdict_counts(),
            "assets": len(st.list_assets()),
            "top_edges": [
                {k: r.get(k) for k in ("asset_key", "family", "params", "score", "is_sharpe", "oos_sharpe", "dsr")}
                for r in st.top_results("validated", limit=10)
            ],
        }
    print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    return 0


def cmd_edges(args) -> int:
    from .storage import Store

    cfg = load_config(args.config)
    with Store(cfg.settings.data_dir) as st:
        rows = st.registry(status=None if args.all else "alive")
    if not rows:
        print("Registre vide.")
    for r in rows:
        fwd = f"fwd {r['fwd_sharpe']:.2f} ({r['fwd_bars']}b)" if r.get("fwd_bars") else "fwd —"
        print(f"[{r['status']:5s}] {r['asset_key']:28s} {r['family']:20s} {json.dumps(r['params']):45s} "
              f"IS {r['first_is_sharpe'] or 0:5.2f}  OOS {r['first_oos_sharpe'] or 0:5.2f}  {fwd}")
    return 0


def cmd_graveyard(args) -> int:
    from .storage import Store

    cfg = load_config(args.config)
    with Store(cfg.settings.data_dir) as st:
        rows = st.graveyard()
    if not rows:
        print("Cimetière vide : aucun edge validé n'est encore mort.")
    for r in rows:
        died = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["died_at"]))
        print(f"{died}  {r['asset_key']:28s} {r['family']:20s} {json.dumps(r['params']):45s} "
              f"cause={r['cause']:12s} vie={r['lifetime_days']:.1f}j  critères lâchés={','.join(r['failed_checks'] or [])}")
    return 0


def cmd_stop(args) -> int:
    from .runner import request_stop_file

    cfg = load_config(args.config)
    request_stop_file(cfg.settings.data_dir)
    print("Demande d'arrêt envoyée (le runner s'arrête après l'unité de travail en cours).")
    return 0


def cmd_universe(args) -> int:
    cfg = load_config(args.config)
    by: dict[str, list[str]] = {}
    for a in cfg.assets:
        by.setdefault(f"{a.asset_class} ({a.source}, {a.timeframe})", []).append(a.symbol)
    for k, v in by.items():
        print(f"{k:40s} {len(v):3d}  {' '.join(v)}")
    print(f"\nTotal: {len(cfg.assets)} séries")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="edgerunner", description="Recherche automatisée d'edges de trading")
    p.add_argument("--config", help="Fichier YAML de configuration (fusionné avec la config par défaut)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Lance le pipeline 24/7")
    r.add_argument("--once", action="store_true", help="Un seul cycle puis sortie")
    r.add_argument("--dashboard", action="store_true", help="Sert aussi le dashboard")
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=8050)
    r.set_defaults(fn=cmd_run)

    d = sub.add_parser("dashboard", help="Sert le dashboard web")
    d.add_argument("--host", default="127.0.0.1")
    d.add_argument("--port", type=int, default=8050)
    d.set_defaults(fn=cmd_dashboard)

    sub.add_parser("status", help="État JSON").set_defaults(fn=cmd_status)
    sub.add_parser("stop", help="Demande un arrêt propre").set_defaults(fn=cmd_stop)
    e = sub.add_parser("edges", help="Registre des edges validés (vivants ; --all pour tous)")
    e.add_argument("--all", action="store_true")
    e.set_defaults(fn=cmd_edges)
    sub.add_parser("graveyard", help="Cimetière des edges morts").set_defaults(fn=cmd_graveyard)
    sub.add_parser("universe", help="Liste l'univers d'actifs").set_defaults(fn=cmd_universe)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
