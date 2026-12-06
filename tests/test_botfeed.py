"""Couche de sortie pour un bot (botfeed.py) et purge des candidats périmés de la watchlist."""

from __future__ import annotations

import json

import pandas as pd

from edgerunner.botfeed import aggregate, allocate, bot_dir, bot_report, split_key
from edgerunner.collector import SyntheticSource
from edgerunner.config import ConfigError, load_config
from edgerunner.pipeline import Pipeline

SPECS = [
    {"name": "mom", "asset": "synthetic:MOM_A:1d", "family": "tsmom",
     "params": {"lookback": 1, "mode": "long_short"}},
    {"name": "null", "asset": "synthetic:RW_A:1d", "family": "tsmom",
     "params": {"lookback": 20, "mode": "long_short"}},
]


def _cfg(tmp_path, bot=None, symbols=("MOM_A", "RW_A", "RW_B"), signal_symbols=()):
    base = {"data_dir": str(tmp_path / "data"), "seed": 3, "hypotheses_per_cycle": 5, "min_bars": 500,
            "retry_base_delay": 0.0, "claim_chunk": 10, "eval_batch": 1000, "workers": 1,
            "power_refresh_hours": 0, "explore": False,
            # données synthétiques de 2024 : sans ça, tout serait « stale » face à l'horloge réelle
            "bot": {"stale_days": 100_000, **(bot or {})}}
    uni = [{"group": "g", "source": "synthetic", "asset_class": "equity_etf", "timeframes": ["1d"],
            "symbols": list(symbols)}]
    if signal_symbols:
        uni.append({"group": "s", "source": "synthetic", "asset_class": "equity", "timeframes": ["1d"],
                    "symbols": list(signal_symbols), "role": "signal"})
    return load_config(overrides={"settings": base, "sources": {"synthetic": {}}, "universe": uni,
                                  "preregistered": SPECS})


def _pipe(cfg):
    return Pipeline(cfg, sources={"synthetic": SyntheticSource(n_max=2500, phi=0.15)}, sleep=lambda s: None)


# ------------------------------------------------------------------ unitaires
def test_split_key():
    assert split_key("yahoo:SPY:1d") == {"source": "yahoo", "symbol": "SPY", "timeframe": "1d"}
    assert split_key("ccxt:BTC/USDT:4h") == {"source": "ccxt", "symbol": "BTC/USDT", "timeframe": "4h"}


def test_allocation_budgets_never_exceed_one():
    units = [{"tier": "pilot", "targets": {"a": 1.0}}]
    allocate(units, 1.0, 0.25)
    assert units[0]["allocation"] == 0.25          # un pilote seul : un quart du capital, pas tout
    units = [{"tier": "live", "targets": {"a": 1.0}}, {"tier": "pilot", "targets": {"a": -1.0, "b": 0.5}},
             {"tier": "live", "targets": {}}]
    allocate(units, 1.0, 0.25)
    assert abs(sum(u["allocation"] for u in units) - 1.0) < 1e-12
    assert units[0]["allocation"] == 0.8 and units[2]["allocation"] == 0.0   # sans cible : pas de budget
    assert aggregate(units) == {"a": 0.6, "b": 0.1}


def test_invalid_bot_config_rejected(tmp_path):
    try:
        _cfg(tmp_path, bot={"pilot_scale": 2.0})
    except ConfigError:
        return
    raise AssertionError("pilot_scale > live_scale accepté")


# ------------------------------------------------------------------ pipeline
def test_feed_pilot_then_live_and_file_written(tmp_path):
    p = _pipe(_cfg(tmp_path))
    try:
        out = p.run_cycle()
        assert out["bot"]["units"] >= 1
        feed = bot_report(p.store)
        names = {u["name"]: u for u in feed["units"]}
        # mom est soutenue par l'historique mais pas encore confirmée : pilote, taille réduite
        assert names["prereg:mom"]["tier"] == "pilot"
        assert "prereg:null" not in names
        mom = names["prereg:mom"]
        assert set(mom["targets"]) <= {"synthetic:MOM_A:1d"} and mom["execution"] == ["next_open"]
        last = p.cache.get("synthetic:MOM_A:1d").df.index[-1]
        assert pd.Timestamp(mom["as_of"]) == last and not mom["stale"]
        # même calcul que le signal du backtest à la dernière clôture
        from edgerunner.signals import generate_signal
        sig = generate_signal("tsmom", p.cache.get("synthetic:MOM_A:1d").df, SPECS[0]["params"])
        assert mom["targets"].get("synthetic:MOM_A:1d", 0.0) == round(float(sig.iloc[-1]), 6)
        path = bot_dir(p.s.data_dir) / "signals.json"
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert on_disk["signature"] == feed["signature"] and on_disk["schema"] == 1
        hist = (bot_dir(p.s.data_dir) / "signals_history.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(hist) == 1

        # un cycle sans changement n'ajoute rien à l'historique
        p.bot_feed()
        hist = (bot_dir(p.s.data_dir) / "signals_history.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(hist) == 1

        # gel 1300 barres plus tôt -> mom confirmée en forward : elle passe live
        idx = p.cache.get("synthetic:MOM_A:1d").df.index
        p.store.conn.execute("UPDATE prereg SET frozen_end=?, last_bar=NULL", (idx[-1301].isoformat(),))
        p.store.conn.commit()
        p.prereg_step()
        p.bot_feed()
        names = {u["name"]: u for u in bot_report(p.store)["units"]}
        assert names["prereg:mom"]["tier"] == "live"
        assert any("prereg:mom -> live" in e["message"] for e in p.store.recent_events(50))
    finally:
        p.close()
        p.store.close()


def test_pilot_disabled_publishes_nothing_before_confirmation(tmp_path):
    p = _pipe(_cfg(tmp_path, bot={"pilot": False}))
    try:
        p.run_cycle()
        feed = bot_report(p.store)
        assert feed["units"] == [] and feed["book"] == {}
    finally:
        p.close()
        p.store.close()


def test_pilot_cut_after_forward_loss(tmp_path):
    p = _pipe(_cfg(tmp_path))
    try:
        p.run_cycle()
        p.store.conn.execute("UPDATE prereg SET fwd_return=-0.2 WHERE name='mom'")
        p.store.conn.commit()
        p.bot_feed()
        assert "prereg:mom" not in {u["name"] for u in bot_report(p.store)["units"]}
    finally:
        p.close()
        p.store.close()


def test_stale_unit_kept_out_of_book(tmp_path):
    p = _pipe(_cfg(tmp_path, bot={"stale_days": 1}))
    try:
        p.run_cycle()
        feed = bot_report(p.store)
        assert feed["units"] and all(u["stale"] for u in feed["units"])
        assert feed["book"] == {}
    finally:
        p.close()
        p.store.close()


# --------------------------------------------------- purge de la watchlist
def test_watchlist_prunes_never_judged_ineligible(tmp_path):
    p = _pipe(_cfg(tmp_path, signal_symbols=("RW_C",)))
    try:
        p.run_cycle()
        now = p.clock()
        end = p.cache.get("synthetic:RW_A:1d").df.index[-1].isoformat()
        rows = [{"hyp_id": h, "asset_key": a, "family": f, "data_end": end, "dsr": 0.6}
                for h, a, f in (("weak0", "synthetic:RW_A:1d", "day_of_week"),        # a priori faible
                                ("sig0", "synthetic:RW_C:1d", "tsmom"),               # actif role: signal
                                ("ok0", "synthetic:RW_B:1d", "tsmom"),                # éligible
                                ("weak1", "synthetic:RW_B:1d", "rsi_reversion"))]      # faible mais déjà jugé
        p.store.add_watch(rows, now)
        p.store.conn.execute("UPDATE watchlist SET checkpoint=1 WHERE hyp_id='weak1'")
        p.store.conn.commit()
        stats = p.watch_forward()
        status = {r["hyp_id"]: r["status"] for r in p.store.watchlist(limit=100)}
        assert status["weak0"] == "pruned" and status["sig0"] == "pruned"
        assert status["ok0"] == "watching"
        assert status["weak1"] == "watching"   # déjà regardé : on ne l'écarte plus (ce serait tricher)
        assert stats["pruned"] >= 2
    finally:
        p.close()
        p.store.close()


# ------------------------------------------------------- post-publication
def _cfg_pub(tmp_path, published=("2014-01", "2014-01"), bot=None):
    cfg = _cfg(tmp_path, bot=bot)
    for h, d in zip(cfg.settings.preregistered, published):
        h["published"] = d
    return cfg


def test_postpub_test_uses_only_bars_after_publication_and_is_frozen(tmp_path):
    from edgerunner.prereg import prereg_report
    p = _pipe(_cfg_pub(tmp_path))
    try:
        p.run_cycle()
        rows = {r["name"]: r for r in p.store.prereg_rows()}
        mom = rows["mom"]
        assert mom["pub_status"] == "computed" and mom["published"] == "2014-01"
        idx = p.cache.get("synthetic:MOM_A:1d").df.index
        n_after = int(((idx > pd.Timestamp("2014-01-01", tz="UTC")) & (idx <= pd.Timestamp(mom["frozen_end"]))).sum())
        assert 0 < mom["pub_bars"] <= n_after < mom["hist_bars"]
        rep = prereg_report(p.store)
        verdicts = {r["name"]: r["pub_verdict"] for r in rep["hypotheses"]}
        assert verdicts["mom"] == "supported" and verdicts["null"] in ("supported", "not_supported")
        assert rep["portfolio_pub"] is not None and rep["counts"]["pub_supported"] >= 1

        # déplacer la date après coup ne change rien : la date et le test sont figés
        before = (mom["pub_t"], mom["pub_bars"])
        p.s.preregistered[0]["published"] = "2023-01"
        p.store.conn.execute("UPDATE prereg SET last_bar=NULL")
        p.store.conn.commit()
        p.prereg_step()
        mom = {r["name"]: r for r in p.store.prereg_rows()}["mom"]
        assert (mom["pub_t"], mom["pub_bars"]) == before and mom["published"] == "2014-01"

        # dans le flux bot : niveau postpub (au-dessus du pilote)
        p.bot_feed()
        units = {u["name"]: u for u in bot_report(p.store)["units"]}
        assert units["prereg:mom"]["tier"] == "postpub"
    finally:
        p.close()
        p.store.close()


def test_published_added_later_is_filled_once(tmp_path):
    p = _pipe(_cfg(tmp_path))
    try:
        p.run_cycle()
        assert all(r["published"] is None and r["pub_status"] is None for r in p.store.prereg_rows())
        for h in p.s.preregistered:
            h["published"] = "2019-01"
        p.prereg_step()     # aucune nouvelle barre : seul le test post-publication manquant est calculé
        rows = p.store.prereg_rows()
        assert all(r["published"] == "2019-01" and r["pub_status"] == "computed" for r in rows)
    finally:
        p.close()
        p.store.close()


def test_invalid_published_rejected(tmp_path):
    import pytest
    base = {"data_dir": str(tmp_path / "d")}
    spec = {**SPECS[0], "published": "mai 2012"}
    with pytest.raises(ConfigError):
        load_config(overrides={"settings": base, "preregistered": [spec]})
