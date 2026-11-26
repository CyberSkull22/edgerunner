# EdgeRunner

Pipeline automatisé de recherche d'edges de trading, multi-actifs, conçu pour tourner 24/7
et être coupé / repris à tout instant.

```
market data collector ─► data processing ─► research engine ─► backtest engine ─► edge evaluation
   (Yahoo + ccxt)          (nettoyage,        (11 familles de     (vectorisé,        (IS/OOS, Deflated
                            qualité, cache)     signaux, bandit)    coûts par classe)   Sharpe, α, forward)
                                     ▲                                                          │
                                     └──────────── revalidation / détection de décroissance ◄──┘
```

## Démarrage rapide

```powershell
pip install -e ".[dev]"
edgerunner universe                 # liste les ~130 séries suivies
edgerunner run --dashboard          # lance le pipeline 24/7 + dashboard sur http://127.0.0.1:8050
edgerunner stop                     # arrêt propre (depuis un autre terminal)
edgerunner status                   # état JSON + top edges
pytest                              # batterie de tests (≈40 s, hors réseau)
pytest -m live                      # smoke tests sur les vraies API
```

Les données vont dans `~/.edgerunner` (surcharge : `EDGERUNNER_DATA_DIR`). **Ne pas les mettre
dans OneDrive** : SQLite + synchro cloud = risque de corruption.

## Univers (diversité)

| Classe | Exemples | Source |
|---|---|---|
| ETF indices US / secteurs / internationaux | SPY, QQQ, XLK, SMH, EWJ, INDA… | Yahoo |
| Actions US | AAPL, NVDA, JPM, XOM… | Yahoo |
| Obligations | TLT, IEF, HYG, TIP… | Yahoo |
| Matières premières (futures) | GC, CL, NG, ZC, KC… | Yahoo |
| Taux (futures) | ZN, ZB, ZF | Yahoo |
| Forex | EURUSD, USDJPY, USDMXN… | Yahoo |
| Indices mondiaux | ^GSPC, ^N225, ^GDAXI, ^VIX… | Yahoo |
| Crypto (1d + 4h) | BTC, ETH, SOL… /USDT | Binance via ccxt |

Modifiable dans un YAML passé via `--config` (fusionné avec `edgerunner/default_config.yaml`).

## Familles de signaux

`tsmom`, `sma_cross`, `zscore_reversion`, `donchian_breakout`, `rsi_reversion`,
`short_term_reversal`, `day_of_week`, `turn_of_month`, `vol_regime`, `trend_low_vol`,
`lead_lag` (signal d'un autre actif, aligné strictement dans le passé).
L'allocation entre familles est adaptative (bandit avec exploration minimale garantie).

## Critères d'un edge « validé »

Sur la partie in-sample (70 %) :
- Sharpe annualisé net de coûts ≥ 0.6 et ≥ 30 trades
- **Deflated Sharpe Ratio ≥ 0.95** — corrige pour le nombre d'essais déjà faits sur l'actif
  (variance des essais estimée de façon robuste, cf. `evaluation.robust_trial_variance`)
- **t-stat de l'alpha ≥ 2** vs buy & hold (sinon ce n'est que du beta)
- profitable sur ≥ 60 % des sous-périodes, max drawdown ≤ 45 %

Puis sur l'out-of-sample (30 % les plus récents) : Sharpe ≥ 0.4.
Ensuite la date de validation est figée : toutes les données arrivées après forment un
**forward test** vierge, réévalué chaque jour → verdict `decayed` si l'edge disparaît.

## Robustesse 24/7

- Chaque hypothèse est commitée individuellement (SQLite WAL) ; ID = hash déterministe → aucun doublon.
- Les hypothèses sont « louées » avant évaluation : après un crash, les locations expirent et sont reprises.
- Écritures Parquet atomiques (`.tmp` + rename) : un kill pendant l'écriture ne corrompt rien.
- Collecte incrémentale, retry + backoff exponentiel persistant par actif ; un actif en panne n'arrête rien.
- Retry différé des hypothèses en erreur, abandon après 3 tentatives.
- Arrêt propre : Ctrl+C, SIGTERM, ou `edgerunner stop` (fichier STOP, marche sous Windows).
- Verrou d'instance unique via heartbeat ; un heartbeat périmé permet la reprise.
- Backpressure : pas de nouvelles hypothèses si la file dépasse `max_pending`.

Pour un vrai 24/7 :
- **Windows** : `scripts/install_windows_task.ps1` (tâche planifiée à l'ouverture de session +
  superviseur `run_forever.ps1`) — désactiver la mise en veille.
- **VPS** : `docker compose up -d` (restart automatique).

## Tests

| Fichier | Ce qui est garanti |
|---|---|
| `test_signals.py` | Pour **chaque famille × chaque jeu de paramètres** (~190 cas) : sortie bornée, sans NaN, **aucun look-ahead** (tronquer ou modifier le futur ne change pas le passé) |
| `test_backtest.py` | décalage d'une barre, coûts ∝ turnover, buy & hold exact |
| `test_evaluation.py` | edges plantés validés, **≤ 2 faux positifs sur 160 marches aléatoires**, beta pur rejeté, échec OOS détecté, DSR pénalise le multiple testing |
| `test_pipeline.py` | cycle complet, **arrêt puis reprise sans perte ni doublon**, **crash (kill -9) récupéré**, collecte incrémentale, forward test, déterminisme par seed |
| `test_runner.py` | fichier STOP, signaux, instance unique, survie aux exceptions |
| `test_collector.py` / `test_processing.py` / `test_storage.py` | normalisation, pagination ccxt, nettoyage, atomicité, leases |
| `test_dashboard.py` | toutes les routes de l'API |
| `test_regression.py` | **golden master** : toute modif qui change les chiffres échoue. Si voulu : `pytest tests/test_regression.py --update-golden` |

La CI GitHub Actions lance la suite sur Ubuntu + Windows à chaque push.
