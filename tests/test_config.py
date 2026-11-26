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
    for a in cfg.assets:
        assert a.asset_class in cfg.settings.costs_bps, f"coût manquant pour {a.asset_class}"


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
