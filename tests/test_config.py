import pytest

from edgerunner.config import ConfigError, load_config


def test_default_config_loads_diverse_universe():
    cfg = load_config()
    classes = {a.asset_class for a in cfg.assets}
    # diversité : au moins actions, ETF, obligations, matières premières, FX, indices, crypto
    for c in ["equity", "equity_etf", "bond_etf", "commodity_future", "fx", "index", "crypto"]:
        assert c in classes, c
    assert len(cfg.assets) >= 100
    assert len({a.key for a in cfg.assets}) == len(cfg.assets), "clés dupliquées"


def test_every_asset_class_has_a_cost():
    cfg = load_config()
    for a in cfg.tradable_assets:  # les séries « signal » ne sont jamais tradées
        assert a.asset_class in cfg.settings.costs_bps, f"coût manquant pour {a.asset_class}"


def test_default_config_signal_series():
    cfg = load_config()
    signals = [a for a in cfg.assets if a.role == "signal"]
    sources = {a.source for a in signals}
    assert {"yahoo", "derived", "fred", "cftc_cot", "funding"} <= sources
    assert all(a.kind == "series" for a in signals if a.source != "yahoo")
    vix = cfg.asset("yahoo:^VIX:1d")
    assert vix is not None and not vix.tradable  # ^VIX n'est plus une cible
    gold_cot = cfg.asset("cftc_cot:088691:1d")
    assert gold_cot.can_inform({"symbol": "GLD", "asset_class": "commodity_etf"})
    # futures continus Yahoo (roll non ajusté), indices : information seulement, jamais tradés
    for key in ("yahoo:GC=F:1d", "yahoo:ZN=F:1d", "yahoo:^GSPC:1d"):
        assert not cfg.asset(key).tradable, key
    assert cfg.asset("yahoo:GLD:1d").tradable
    # toute cible COT doit être un actif tradable de l'univers
    tradable_tags = {t for a in cfg.assets if a.tradable for t in (a.symbol, a.asset_class, a.group, a.key)}
    for a in cfg.assets:
        if a.source == "cftc_cot":
            assert set(a.targets) <= tradable_tags, (a.symbol, a.targets)
    assert not gold_cot.can_inform({"symbol": "SPY", "asset_class": "equity_etf"})
    funding = cfg.asset("funding:BTC/USDT:1d")
    assert funding.can_inform({"symbol": "ETH/USDT", "asset_class": "crypto"})
    assert not funding.can_inform({"symbol": "SPY", "asset_class": "equity_etf"})


def test_series_cannot_be_traded():
    with pytest.raises(ConfigError):
        load_config(overrides={"universe": [{"source": "fred", "asset_class": "macro", "symbols": ["T10Y2Y"]}]})


def test_invalid_role_rejected():
    with pytest.raises(ConfigError):
        load_config(overrides={"universe": [{"source": "yahoo", "asset_class": "x", "role": "maybe",
                                             "symbols": ["A"]}]})


def test_env_data_dir_override(monkeypatch, tmp_path):
    monkeypatch.setenv("EDGERUNNER_DATA_DIR", str(tmp_path / "x"))
    assert load_config().settings.data_dir == tmp_path / "x"


def test_unknown_setting_rejected():
    with pytest.raises(ConfigError):
        load_config(overrides={"settings": {"not_a_setting": 1}})


def test_invalid_timeframe_rejected():
    with pytest.raises(ConfigError):
        load_config(overrides={"universe": [{"source": "yahoo", "asset_class": "x", "timeframes": ["7m"],
                                             "symbols": ["A"]}]})


def test_invalid_oos_fraction_rejected():
    with pytest.raises(ConfigError):
        load_config(overrides={"settings": {"oos_fraction": 0.9}})


def test_user_file_merges_with_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("settings:\n  thresholds:\n    min_dsr: 0.99\nuniverse:\n"
                 "  - {source: yahoo, asset_class: equity, symbols: [AAPL]}\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.settings.thresholds.min_dsr == 0.99
    assert cfg.settings.thresholds.min_trades == 30  # valeur par défaut conservée
    assert [a.symbol for a in cfg.assets] == ["AAPL"]


def test_disabled_source_removes_its_assets():
    cfg = load_config(overrides={"sources": {"ccxt": {"enabled": False}}})
    assert all(a.source != "ccxt" for a in cfg.assets)
