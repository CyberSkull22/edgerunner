"""Interface en ligne de commande.

    edgerunner run [--once] [--dashboard] [--port 8050]
    edgerunner dashboard [--port 8050]
    edgerunner status
    edgerunner stop
    edgerunner universe
    edgerunner paper [--all]
    edgerunner prereg [--refresh] [--json]   (piste confirmatoire pré-enregistrée)
    edgerunner discover [--split AAAA-MM-JJ]   (découverte sur une moitié, confirmation sur l'autre)
    edgerunner compact          (allège la base : métriques des rejets + VACUUM)
    edgerunner reset-research   (archive state.db et repart à zéro ; les barres sont gardées)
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

    app = create_app(cfg.settings.data_dir, settings=cfg.settings)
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
    from .prereg import prereg_report
    from .storage import Store

    cfg = load_config(args.config)
    with Store(cfg.settings.data_dir) as st:
        hb = st.get_kv("runner") or {}
        age = time.time() - hb.get("ts", 0) if hb else None
        if hb.get("state") == "running":
            from .runner import pid_alive
            hb["alive"] = pid_alive(hb.get("pid"))
            if not hb["alive"]:
                hb["state"] = "dead"  # tué sans arrêt propre (kill, fermeture de console, reboot)
        out = {
            "data_dir": str(cfg.settings.data_dir),
            "runner": {**hb, "heartbeat_age_s": round(age, 1) if age is not None else None},
            "hypotheses": st.hypothesis_counts(),
            "verdicts": st.verdict_counts(),
            "assets": len(st.list_assets()),
            "methodology": st.get_kv("methodology"),
            "space_exhausted": bool(st.get_kv("space_exhausted")),
            "confirmed_oos": st.watch_count("confirmed"),
            "min_detectable_sharpe": (st.get_kv("lab_power") or {}).get("min_detectable_sharpe"),
            "prereg": prereg_report(st)["counts"],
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
        if not r.get("fwd_bars"):
            fwd = "fwd —"
        elif r.get("fwd_sharpe") is None:  # barres forward, mais trop peu pour un Sharpe
            fwd = f"fwd — ({r['fwd_bars']}b)"
        else:
            fwd = f"fwd {r['fwd_sharpe']:.2f} ({r['fwd_bars']}b)"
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


def cmd_paper(args) -> int:
    from .storage import Store

    cfg = load_config(args.config)
    with Store(cfg.settings.data_dir) as st:
        rows = st.paper_books(status=None if args.all else "open")
    if not rows:
        print("Aucun portefeuille paper (ils s'ouvrent automatiquement pour chaque edge validé vivant).")
    for r in rows:
        sr = f"{r['sharpe']:5.2f}" if r.get("sharpe") is not None else "    —"
        state = r["verdict"] if r["status"] == "open" else f"closed:{r['close_reason']}"
        print(f"[{state:14s}] {r['asset_key']:28s} {r['family']:20s} {json.dumps(r['params']):45s} "
              f"rend {r['equity'] - 1:+7.2%}  SR {sr}  DD {r['max_dd']:6.1%}  {r['n_bars']:4d} barres  "
              f"pos {r['position']:+.2f}")
    return 0


def cmd_watchlist(args) -> int:
    from .storage import Store

    cfg = load_config(args.config)
    with Store(cfg.settings.data_dir) as st:
        rows = st.watchlist(status=args.status, limit=10_000)
    if not args.all and args.status is None:
        rows = [r for r in rows if r["status"] in ("watching", "confirmed")]
    if not rows:
        print("Watchlist vide (elle se remplit avec les meilleurs recalés à chaque cycle).")
    for r in rows:
        t = f"{r['fwd_t']:5.2f}" if r.get("fwd_t") is not None else "    —"
        z = f"{r['z_required']:.2f}" if r.get("z_required") is not None else "—"
        sr = f"{r['fwd_sharpe']:5.2f}" if r.get("fwd_sharpe") is not None else "    —"
        print(f"[{r['status']:9s}] {r['asset_key']:28s} {r['family']:20s} {json.dumps(r['params']):45s} "
              f"gel {str(r['frozen_end'])[:10]}  fwd {r['fwd_bars']:4d} barres  SR {sr}  t {t} (exigé {z})")
    return 0


def cmd_lab(args) -> int:
    """Rapport du labo : entonnoir, puissance, edges confirmés hors échantillon, portefeuille paper."""
    from .lab import lab_report
    from .storage import Store

    cfg = load_config(args.config)
    if args.power:
        from .pipeline import Pipeline
        p = Pipeline(cfg, sources={})
        try:
            p.cache.refresh()
            p.refresh_lab(force=True)
        finally:
            p.close()
            p.store.close()
    with Store(cfg.settings.data_dir) as st:
        rep = lab_report(st)
    if args.json:
        print(json.dumps(rep, indent=2, default=str, ensure_ascii=False))
        return 0
    f = rep["funnel"]
    print(f"Méthodologie : {rep['methodology']}   espace épuisé : {'oui' if rep['space'] else 'non'}")
    print(f"Hypothèses : {f['hypotheses']}")
    print(f"Verdicts   : {f['verdicts']}")
    print(f"Registre   : {f['registry']}   watchlist : {f['watchlist']}   paper : {f['paper']}")
    pw = rep.get("power")
    if pw:
        print(f"\nPuissance (T_IS={pw['t_is']} barres, N_eff={pw['n_eff']:.0f}, {pw['n_cells']} cellules) :")
        cats = list(pw["weights"])
        print("  Sharpe  local  " + "  ".join(f"{c:>8}" for c in cats))
        for r in pw["rows"]:
            print(f"  {r['sharpe']:>6.2f}  {r['p_local']:>5.0%}  " + "  ".join(f"{r['p_detect'][c]:>8.0%}" for c in cats))
        print("  Sharpe détectable à 50 % : " + ", ".join(
            f"{c} {v:.2f}" if v is not None else f"{c} > 3" for c, v in pw["min_detectable_sharpe"].items()))
    else:
        print("\nPuissance : pas encore calculée (au prochain cycle, ou `edgerunner lab --power`)")
    print(f"\nConfirmés hors échantillon : {len(rep['confirmed'])}")
    for c in rep["confirmed"]:
        print(f"  {c['asset_key']} {c['family']} {c['params']} t={c['fwd_t']:.2f} (exigé {c['z_required']:.2f})")
    pc = rep.get("prereg", {}).get("counts") or {}
    if pc:
        print(f"Pré-enregistrées : {pc['registered']} gelées, {pc['supported']} soutenues par l'historique, "
              f"{pc['confirmed']} confirmées forward (`edgerunner prereg`)")
    pf = rep["portfolio"]
    if pf.get("n_days"):
        sr = (f"{pf['sharpe']:.2f}" if pf.get("sharpe") is not None
              else f"— (< {pf.get('min_days', 40)} jours)")
        print(f"\nPortefeuille paper du labo : {pf['n_books']} portefeuilles, {pf['n_days']} jours, "
              f"rendement {pf['total_return']:+.2%}, Sharpe {sr}, max DD {pf['max_dd']:.1%}")
    return 0


def _fmt(v, spec: str = ".2f", none: str = "—") -> str:
    return none if v is None else format(v, spec)


def cmd_bot(args) -> int:
    """Flux pour un bot : positions cibles des stratégies confirmées (live) et pilotes."""
    from .botfeed import bot_dir, bot_report
    from .storage import Store

    cfg = load_config(args.config)
    if args.refresh:  # recalcule le flux maintenant (sans attendre le prochain cycle du runner)
        from .pipeline import Pipeline
        p = Pipeline(cfg, sources={})
        try:
            p.cache.refresh()
            p._sync_baskets()
            p.bot_feed()
        finally:
            p.close()
            p.store.close()
    with Store(cfg.settings.data_dir) as st:
        feed = bot_report(st)
    if args.json:
        print(json.dumps(feed, indent=2, default=str, ensure_ascii=False))
        return 0
    if not feed:
        print("Flux bot pas encore calculé (fin du prochain cycle, ou `edgerunner bot --refresh`).")
        return 0
    print(f"Flux bot du {feed['generated_at']}  ->  {bot_dir(cfg.settings.data_dir) / 'signals.json'}")
    units = feed.get("units") or []
    if not units:
        print("Aucune stratégie éligible : ni confirmée en forward, ni pré-enregistrée soutenue par l'historique.")
    for u in units:
        ev = u.get("evidence") or {}
        flag = " STALE" if u.get("stale") else ""
        err = f"  ERREUR {u['errors'][0]}" if u.get("errors") else ""
        print(f"[{u['tier']:7s}] {u['name']:32s} alloc {u['allocation']:5.1%}  au {str(u.get('as_of'))[:10]}  "
              f"exec {','.join(u.get('execution') or []) or '—':9s} hist {ev.get('hist_verdict') or '—':13s} "
              f"post-pub {ev.get('pub_verdict') or '—':13s} "
              f"fwd {ev.get('fwd_status') or '—'} ({ev.get('fwd_bars') or 0} b){flag}{err}")
        for k, w in (u.get("targets") or {}).items():
            print(f"        {k:30s} {w:+.3f}")
    book = feed.get("book") or {}
    print()
    print(f"Livre agrégé (exposition brute {feed.get('gross', 0):.1%} du capital) :")
    for k, i in book.items():
        print(f"  {i['symbol']:14s} {i['source']:6s} {i['asset_class']:12s} {i['weight']:+.4f}")
    if not book:
        print("  (vide)")
    return 0


def cmd_discover(args) -> int:
    """Découverte sur les barres <= coupure ; propose des hypothèses `discovered` à pré-enregistrer."""
    import pandas as pd

    from .discover import detectable_after, discover, to_yaml
    from .pipeline import Pipeline

    cfg = load_config(args.config)
    split = pd.Timestamp(args.split, tz="UTC")
    p = Pipeline(cfg, sources={})
    try:
        p.cache.refresh()
        p._enrich_carry()
        p._sync_baskets()
        res = discover(p, split, baskets=args.basket or None, top=args.top, min_years_after=args.min_years_after)
        m = p.store.prereg_declared() + len(res["top"])
    finally:
        p.close()
        p.store.close()
    if args.json:
        print(json.dumps(res, indent=2, default=str, ensure_ascii=False))
        return 0
    print(f"Coupure {res['split']} : {res['tried']} essais ; meilleur t attendu sous H0 ≈ {res['t_best_of_null'] or 0:.2f}")
    for line in res["skipped"][:20]:
        print(f"  ignoré : {line}")
    print()
    print(f"{'panier':<28} {'thème':<10} {'famille':<16} {'t':>6} {'SR':>6} {'ans':>5} {'après':>6} {'S50 après':>9}")
    for c in res["candidates"]:
        print(f"{c['asset']:<28} {c['theme']:<10} {c['family']:<16} {c['t']:>6.2f} {c['sharpe']:>6.2f} "
              f"{c['years']:>5.0f} {c['years_after']:>6.0f} {_fmt(detectable_after(c['years_after'], m)):>9}")
    print()
    print("À relire avant de coller dans `preregistered` (chaque ligne relève la barre de toutes) :")
    print()
    print(to_yaml(res))
    return 0


def cmd_prereg(args) -> int:
    """Piste confirmatoire : hypothèses fixées à l'avance, test historique (Holm) et forward."""
    from .prereg import prereg_report
    from .storage import Store

    cfg = load_config(args.config)
    if args.refresh:  # exécute l'étape tout de suite (sans attendre le prochain cycle du runner)
        from .pipeline import Pipeline
        p = Pipeline(cfg, sources={})
        try:
            p.cache.refresh()
            p._enrich_carry()
            p._sync_baskets()
            p.prereg_step()
        finally:
            p.close()
            p.store.close()
    with Store(cfg.settings.data_dir) as st:
        rep = prereg_report(st)
    if args.json:
        print(json.dumps(rep, indent=2, default=str, ensure_ascii=False))
        return 0
    meta, c = rep["meta"], rep["counts"]
    print(f"Hypothèses pré-enregistrées : {rep['declared']} déclarées (+ le portefeuille : m = {rep['holm_m']} "
          f"pour Holm), {c['active']} actives, {c['registered']} gelées")
    if meta:
        print(f"Historique : Holm à {meta['alpha_hist']:.0%} (1er seuil z={meta['z_hist']:.2f})   "
              f"Forward : checkpoints tous les {meta['fwd_min_bars']} barres, {meta['n_looks']} regards, "
              f"z individuel={meta['z_ind']:.2f}, z portefeuille={meta['z_pf']:.2f}")
    print(f"\n{'nom':<18} {'gel':<11} {'ans':>5} {'SR hist':>7} {'t':>6} {'S50':>5}  {'historique':<13} "
          f"{'pub':>7} {'ans':>5} {'SR pub':>6} {'t':>6}  {'post-pub':<13} "
          f"{'fwd':>5} {'SR fwd':>6} {'t fwd':>6}  forward")
    for r in rep["hypotheses"]:
        frozen = (r["frozen_end"] or "")[:10] or "—"
        name = r["name"] + (" (retirée)" if r["status"] == "withdrawn" else "")
        print(f"{name:<18} {frozen:<11} {_fmt(r.get('hist_years'), '.1f'):>5} {_fmt(r.get('hist_sharpe')):>7} "
              f"{_fmt(r.get('hist_t')):>6} {_fmt(r.get('hist_detectable_sharpe')):>5}  {r['hist_verdict']:<13} "
              f"{(r.get('published') or '—'):>7} {_fmt(r.get('pub_years'), '.1f'):>5} {_fmt(r.get('pub_sharpe')):>6} "
              f"{_fmt(r.get('pub_t')):>6}  {r['pub_verdict']:<13} "
              f"{r['fwd_bars']:>5} {_fmt(r.get('fwd_sharpe')):>6} {_fmt(r.get('fwd_t')):>6}  {r['fwd_status']}")
    print("  S50 = Sharpe annuel net détecté une fois sur deux par le test historique ; "
          "pub = publication de l'article qui a fixé les paramètres")
    for name, sh in (rep.get("shrinkage") or {}).items():
        if not sh.get("n"):
            continue
        best = sorted(zip(sh["members"], sh["shrunk"], sh["raw"]), key=lambda x: -x[1])[:3]
        print(f"\n{name} (famille groupée, {sh['n']} actifs) : Sharpe moyen {sh['mu']:.2f}, dispersion vraie "
              f"{sh['tau']:.2f}, shrinkage {sh['shrink']:.0%}")
        print("  meilleurs après shrinkage : " + ", ".join(
            f"{k.split(':')[1]} {s:.2f} (brut {r:.2f})" for k, s, r in best))
    ph = rep.get("portfolio_hist")
    if ph:
        print(f"\nPortefeuille équipondéré, historique : {len(ph['members'])} membres, {ph['years']:.1f} ans, "
              f"Sharpe {ph['sharpe']:.2f}, t {ph['t']:.2f}, p {ph['p']:.4f} -> {ph['verdict']}")
    pp = rep.get("portfolio_pub")
    if pp:
        print(f"Portefeuille équipondéré, post-publication : {len(pp['members'])} membres, {pp['years']:.1f} ans, "
              f"Sharpe {pp['sharpe']:.2f}, t {pp['t']:.2f}, p {pp['p']:.4f} -> {pp['verdict']}")
    pf = rep.get("portfolio")
    if pf:
        print(f"Portefeuille équipondéré, forward : {pf['members']} hypothèses, {pf['bars']} barres, "
              f"rendement {pf['total_return']:+.2%}, Sharpe {_fmt(pf.get('sharpe'))}, "
              f"t {_fmt(pf.get('t'))} (exigé {pf['z_required']:.2f}) -> {pf['status']}")
    fd = rep["fwd_detectable_sharpe"]
    if fd.get("portfolio") is not None:
        print(f"Forward, Sharpe détectable à 50 % au dernier checkpoint : portefeuille {fd['portfolio']:.2f}, "
              f"individuel {fd['individual']:.2f}")
    return 0


def cmd_stop(args) -> int:
    from .runner import request_stop_file

    cfg = load_config(args.config)
    request_stop_file(cfg.settings.data_dir)
    print("Demande d'arrêt envoyée (le runner s'arrête après l'unité de travail en cours).")
    return 0


def _runner_alive(st) -> bool:
    hb = st.get_kv("runner") or {}
    return hb.get("state") == "running" and time.time() - float(hb.get("ts", 0)) < 600


def cmd_compact(args) -> int:
    from .engine import compact_metrics
    from .storage import Store

    cfg = load_config(args.config)
    db = cfg.settings.data_dir / "state.db"
    before = db.stat().st_size if db.exists() else 0
    with Store(cfg.settings.data_dir) as st:
        if _runner_alive(st):
            print("Un runner est actif : `edgerunner stop` d'abord (VACUUM exige un accès exclusif).")
            return 2
        n = st.compact_results(compact_metrics)
        st.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        st.vacuum()
    after = db.stat().st_size
    print(f"{n} résultats compactés ; base {before / 1e6:.1f} Mo -> {after / 1e6:.1f} Mo")
    return 0


def cmd_reset_research(args) -> int:
    """Archive la base (hypothèses, résultats, registre, paper) : à faire après un changement
    de méthodologie, sinon les anciens verdicts — obtenus avec d'autres règles — restent
    mélangés aux nouveaux. Les barres Parquet sont conservées (pas de re-téléchargement)."""
    import shutil

    from .storage import Store

    cfg = load_config(args.config)
    d = cfg.settings.data_dir
    if not (d / "state.db").exists():
        print("Aucune base à archiver.")
        return 0
    with Store(d) as st:
        if _runner_alive(st):
            print("Un runner est actif : `edgerunner stop` d'abord.")
            return 2
        st.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    if not args.yes:
        print(f"Archiverait {d / 'state.db'} (+ journal des edges) dans {d / 'archive'}/<date>/. "
              f"Relancer avec --yes pour confirmer.")
        return 1
    dest = d / "archive" / time.strftime("%Y%m%d-%H%M%S")
    dest.mkdir(parents=True)
    for name in ("state.db", "state.db-wal", "state.db-shm", "edges_journal.jsonl"):
        if (d / name).exists():
            shutil.move(str(d / name), str(dest / name))
    print(f"Base archivée dans {dest}. Le prochain `edgerunner run` repart d'une recherche vierge.")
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
    pp = sub.add_parser("paper", help="Portefeuilles paper des edges validés (ouverts ; --all pour tous)")
    pp.add_argument("--all", action="store_true")
    pp.set_defaults(fn=cmd_paper)
    w = sub.add_parser("watchlist", help="Quasi-edges suivis hors échantillon (barres postérieures au gel)")
    w.add_argument("--all", action="store_true", help="Inclut failed / expired")
    w.add_argument("--status", choices=["watching", "confirmed", "failed", "expired", "pruned"])
    w.set_defaults(fn=cmd_watchlist)
    sub.add_parser("universe", help="Liste l'univers d'actifs").set_defaults(fn=cmd_universe)
    lb = sub.add_parser("lab", help="Rapport du labo : entonnoir, puissance, confirmés, portefeuille paper")
    lb.add_argument("--power", action="store_true", help="recalcule l'analyse de puissance maintenant")
    lb.add_argument("--json", action="store_true", help="sortie JSON complète")
    lb.set_defaults(fn=cmd_lab)
    pr = sub.add_parser("prereg", help="Piste confirmatoire : hypothèses pré-enregistrées, Holm historique, forward")
    pr.add_argument("--refresh", action="store_true", help="exécute l'étape maintenant (gel, tests)")
    pr.add_argument("--json", action="store_true", help="sortie JSON complète")
    pr.set_defaults(fn=cmd_prereg)
    dc = sub.add_parser("discover", help="Découverte sur les barres <= coupure (paniers à historique long)")
    dc.add_argument("--split", default="1995-01-01", help="date de coupure AAAA-MM-JJ (défaut 1995-01-01)")
    dc.add_argument("--basket", action="append", help="panier à explorer (défaut : paniers research)")
    dc.add_argument("--top", type=int, default=5)
    dc.add_argument("--min-years-after", type=float, default=15.0)
    dc.add_argument("--json", action="store_true")
    dc.set_defaults(fn=cmd_discover)
    bt = sub.add_parser("bot", help="Flux pour un bot : positions cibles (live = confirmé, pilot = soutenu)")
    bt.add_argument("--refresh", action="store_true", help="recalcule le flux maintenant")
    bt.add_argument("--json", action="store_true", help="sortie JSON complète (= signals.json)")
    bt.set_defaults(fn=cmd_bot)
    sub.add_parser("compact", help="Allège la base (métriques des rejets) puis VACUUM").set_defaults(fn=cmd_compact)
    rr = sub.add_parser("reset-research", help="Archive la base de recherche et repart à zéro (barres gardées)")
    rr.add_argument("--yes", action="store_true", help="Confirme l'archivage")
    rr.set_defaults(fn=cmd_reset_research)

    args = p.parse_args(argv)
    # Sortie redirigée vers un fichier sous Windows : encodage ANSI (cp1252), qui ne connaît pas
    # « ≥ », « σ »… Un caractère hors table ne doit pas faire planter la commande.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
