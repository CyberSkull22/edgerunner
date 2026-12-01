# EdgeRunner

Pipeline automatisé de recherche d'edges de trading, multi-actifs, conçu pour tourner 24/7
et être coupé / repris à tout instant.

```
market data collector ─► data processing ─► research engine ─► backtest engine ─► edge evaluation
   (Yahoo + ccxt…)         (nettoyage,        (14 familles ×      (vectorisé, open   (IS/OOS, DSR, FDR
                            qualité, cache)     overlays, bandit)   t+1, coûts, shorts) global, α NW, fwd)
                                     ▲                                                          │
                                     └──────────── revalidation / détection de décroissance ◄──┤
                                                                                                ▼
                                                                  paper trading des edges vivants (barre par barre)
                                                                  watchlist forward-only des quasi-edges (vrai OOS)
```

## Démarrage rapide

```powershell
pip install -e ".[dev]"
edgerunner universe                 # liste les ~130 séries suivies
edgerunner run --dashboard          # lance le pipeline 24/7 + dashboard sur http://127.0.0.1:8050
edgerunner stop                     # arrêt propre (depuis un autre terminal)
edgerunner status                   # état JSON + top edges
edgerunner watchlist                # quasi-edges jugés sur les seules barres postérieures (--all)
edgerunner compact                  # allège la base (métriques des rejets) + VACUUM
edgerunner reset-research --yes     # archive la base de recherche, repart à zéro (barres gardées)
pytest                              # batterie de tests (≈6 min, hors réseau)
pytest -m live                      # smoke tests sur les vraies API
```

Les données vont dans `~/.edgerunner` (surcharge : `EDGERUNNER_DATA_DIR`). **Ne pas les mettre
dans OneDrive** : SQLite + synchro cloud = risque de corruption.

## Univers (diversité)

| Classe | Exemples | Source |
|---|---|---|
| ETF indices US / facteurs / secteurs / internationaux | SPY, QQQ, MTUM, USMV, XLK, XOP, EWJ, EWW… | Yahoo |
| Actions US | AAPL, NVDA, JPM, XOM… | Yahoo |
| Obligations | TLT, IEF, HYG, TIP, MBB, BWX… | Yahoo |
| Matières premières (ETF) | GLD, SLV, USO, UNG, CORN, DBA, DBC… | Yahoo |
| Forex | EURUSD, USDJPY, USDMXN… | Yahoo |
| Crypto (1d + 4h) | BTC, ETH, SOL… /USDT | Binance via ccxt |
| *Futures (=F) et indices (^)* | *GC, CL, ZN… ; ^GSPC, ^N225…* | *Yahoo — `role: signal`* |

Les **futures continus Yahoo** sont le front-month **non ajusté** (chaque roll crée un faux
rendement) et un **indice** n'est pas un instrument : tous deux ne servent que d'information
(leaders), jamais de cible. L'exposition tradable passe par les ETF.

Modifiable dans un YAML passé via `--config` (fusionné avec `edgerunner/default_config.yaml`).

### Séries « signal seulement » (`role: signal`)

Collectées comme le reste, **jamais tradées** : elles servent de leaders (`lead_lag`) et de
features (`feature_*`). Toutes gratuites, sans clé API ni compte.

| Série | Exemples | Source | Horodatée à… |
|---|---|---|---|
| Volatilité | ^VIX, ^VIX9D, ^VIX3M, ^VIX6M, ^VVIX, ^SKEW, ^MOVE | Yahoo | la clôture |
| Vol implicite par actif | ^OVX → pétrole, ^GVZ → or, ^VXN → Nasdaq (Yahoo), RVXCLS → Russell (FRED) (`targets`) | Yahoo / FRED | la clôture |
| Structure par terme / ratios | ^VIX/^VIX3M, HYG/IEF, XLY/XLP, SPY/TLT, CPER/GLD, GLD/SLV, IWM/SPY, EEM/SPY, XLU/SPY, TIP/IEF | `derived` (séries déjà collectées) | la clôture |
| Macro / taux | T10Y2Y, T10Y3M, BAA10Y, DFII10, T10YIE, DTWEXBGS ; H.15 : DGS5/10/30, DFII5, T5YIE, T5YIFR | FRED (CSV public) | J+1 ouvré |
| Positionnement COT | spéculateurs nets en % de l'OI, 31 marchés | CFTC (API Socrata) | samedi après la publication du vendredi |
| Funding crypto | somme journalière, 12 perpétuels | Binance USDⓈ-M via ccxt | fin de la journée UTC |

Chaque valeur est horodatée **à sa date de publication**, pas à sa date d'observation, puis
alignée sur la cible avec des valeurs strictement antérieures. `targets:` limite les cibles
autorisées (ex. funding → crypto, COT or → GLD/GDX). Une série a besoin de 250 points
pour servir (contre `min_bars` pour une cible). Limite connue : pendant les shutdowns
américains (2013, 2018-19, 2025), les rapports COT sont sortis avec des semaines de retard,
et l'API ne donne pas la date réelle de publication.

## Familles de signaux

`tsmom`, `sma_cross`, `zscore_reversion`, `donchian_breakout`, `rsi_reversion`,
`short_term_reversal`, `day_of_week`, `turn_of_month`, `month_of_year`, `vol_regime`, `trend_low_vol`,
`gap_reversion` (fade des gaps de nuit > k écarts-types, hors crypto), `high_proximity` (proximité
du plus haut / plus bas N barres, George & Hwang), `atr_breakout` (canal de Keltner EMA ± k·ATR),
`lead_lag` (signal d'un autre actif, aligné strictement dans le passé),
`feature_regime` / `feature_zscore` / `feature_trend` (régime, extrême ou variation d'une
série « signal » : courbe des taux, spread de crédit, structure VIX, COT, funding).
L'allocation entre familles est adaptative (bandit avec exploration minimale garantie).

**Overlays** (appliqués à n'importe quelle famille) : filtre `trend200` (longs seulement
au-dessus de la SMA200, shorts en dessous), `low_vol` / `high_vol` (régime de volatilité
réalisée), dimensionnement `voltarget` (exposition ∝ 1/vol, plafonnée à 1). Espace ×8 ; une
hypothèse sans overlay garde son identifiant historique.

## Exécution et coûts

- `execution: next_open` (défaut) : signal calculé à la clôture de t, exécuté à l'**ouverture
  de t+1** ; le gap de nuit reste porté par l'ancienne position. Les signaux purement
  calendaires (jour de semaine, tournant du mois, sans overlay) restent exécutés au close
  (connus à l'avance : ordre MOC). `close` = ancien comportement, optimiste.
- coût aller simple = `costs_bps[classe]` + `slippage_bps`, sur le turnover ;
- **portage des shorts** `short_cost_annual_bps[classe]` (emprunt de titres, funding des
  perpétuels pour la crypto : 10 %/an par défaut) ;
- non modélisé : carry FX (différentiel de taux), impact de marché.
Le paper trading et les courbes du dashboard utilisent exactement les mêmes conventions.

## Critères d'un edge « validé »

Sur la partie in-sample (70 %) :
- Sharpe annualisé net de coûts ≥ 0.6 et ≥ 30 trades
- **Deflated Sharpe Ratio ≥ 0.95** dans la *cellule* (actif × famille). Le nombre d'essais est
  fixé **a priori** sur l'espace de la cellule (paramètres × overlays × leaders possibles), et
  non sur le nombre d'essais déjà faits : le verdict ne dépend pas de l'ordre de tirage. Mais
  ces variantes sont très corrélées : le DSR utilise leur **nombre effectif** d'essais
  indépendants, mesuré une fois par cellule sur 96 variantes (Li & Ji sur la corrélation des
  rendements IS, extrapolé à tout l'espace par une loi puissance, ce qui le surestime : côté
  prudent ; table `cell_neff`). Ex. : `tsmom` sur SPY = 144 variantes ≈ 35 essais
  indépendants. Variance des essais estimée de façon robuste (`evaluation.robust_trial_variance`).
- **FDR global (Benjamini-Hochberg, q = 10 %)** entre toutes les cellules, sur p = 1 − DSR :
  le DSR corrige la sélection *dans* une cellule, le BH le fait de chercher dans ~1 500
  cellules. Sans lui, quelques « edges » par jour sortaient du pur bruit.
- **t-stat de l'alpha ≥ 2** vs buy & hold, erreurs **Newey-West** (une position tenue N barres
  produit des rendements autocorrélés, qui gonflent le t-stat OLS)
- profitable sur ≥ 60 % des sous-périodes, max drawdown ≤ 45 %
- l'actif doit être tradable (`role: trade`)

Puis sur l'out-of-sample (30 % les plus récents) : Sharpe ≥ 0.4.
Ensuite la date de validation est figée : toutes les données arrivées après forment un
**forward test** vierge, réévalué chaque jour → verdict `decayed` si l'edge disparaît.

## Paper trading (étape après validation)

Chaque edge **vivant** du registre reçoit automatiquement un portefeuille fictif (étape `paper`,
en fin de cycle) :
- ouverture sur la dernière barre **clôturée** au moment de l'entrée au registre (pas de rétro-remplissage) ;
- à chaque cycle, les nouvelles barres clôturées sont jouées une à une : P&L de la position détenue,
  puis nouvelle position = signal à la clôture, coûts de la classe d'actif sur le turnover ;
- chaque barre jouée est journalisée (`paper_marks`) et **jamais recalculée**, même si la source révise
  ses prix. Contrairement au forward test, on mesure donc ce qu'on aurait réellement obtenu en direct ;
- verdict paper : `warming` (< `paper.min_bars`), puis `passing` / `inconclusive` / `failing` selon le Sharpe paper ;
- le portefeuille est clos si l'edge meurt, ou coupé si son drawdown dépasse `paper.kill_drawdown`.
  Un edge ressuscité repart sur un nouveau portefeuille.

`edgerunner paper` (`--all` pour les portefeuilles clos), onglet **Paper** du dashboard, API `/api/paper`.
Le verdict paper est informatif : il ne change pas le statut de l'edge au registre.

### Probation

Une hypothèse qui passe **tous** les contrôles (IS, DSR, alpha, cohérence, drawdown, OOS) **sauf le FDR
global** n'est pas un edge : sur des milliers de cellules, il en sort par hasard. Elle reçoit le verdict
`probation`, entre au registre avec le statut `probation` (non compté dans « Edges vivants ») et
reçoit un portefeuille paper comme un edge, mais **un seul par cellule** (actif × famille, le
meilleur DSR IS ; aucun si un edge validé de la cellule a déjà le sien, ou si un portefeuille de
la cellule a été coupé pour drawdown) : les doublons ouverts avant cette règle sont clos
(`cell_duplicate`). Seule la performance réelle future, que rien n'a pu
sur-ajuster, tranchera. Elle devient un edge (`promoted`) si elle passe un jour le FDR global ; elle
est abandonnée (`dropped`, sans passer au cimetière) si un autre contrôle lâche à la revalidation.
Onglet **Probation** du dashboard.

## Vrai test hors échantillon (watchlist forward-only)

Une fois l'espace de recherche exploré, relancer les mêmes tests sur les mêmes données ne peut plus
rien révéler : chaque nouvel essai ne fait qu'ajouter du multiple testing. Ce qui peut encore faire
émerger un edge :

* **de nouvelles barres au fil du temps (vrai test hors échantillon)** → la watchlist ci-dessous, le
  forward test des edges validés et le paper trading ;
* **de nouvelles familles de signaux** → `gap_reversion`, `high_proximity`, `atr_breakout`,
  `month_of_year` ajoutées ; le bandit les explore automatiquement (exploration minimale garantie) ;
* **de nouveaux actifs ou de nouvelles données** → ETF facteurs, secteurs et pays supplémentaires,
  vol implicite par classe d'actifs, ratios macro, taux H.15. Toute nouvelle série de l'univers est
  collectée, puis ses cellules sont ouvertes à la recherche (et comptées dans le FDR global).

La **watchlist** donne une seconde chance, honnête, aux quasi-edges (étape `watch`, avant `paper`) :
- à chaque cycle, les meilleurs recalés (`rejected` / `rejected_oos`, DSR ≥ `watchlist.min_dsr`,
  drawdown OK, actif tradable) entrent jusqu'à `watchlist.max_size` candidats suivis ;
- **un seul candidat par cellule** (actif × famille), celui au meilleur DSR : les variantes d'une
  même cellule sont presque le même pari, elles prendraient des places et feraient monter le seuil
  Bonferroni pour rien. Les doublons déjà suivis mais jamais regardés (avant le 1er checkpoint)
  sont écartés (`pruned`) et sortent du compte : ce choix ne dépend que des données IS ;
- chacun est **gelé à `data_end`**, la fin des données qui ont servi à le sélectionner : seules les
  barres postérieures comptent, et la sélection ne les a jamais vues ;
- jugement uniquement aux checkpoints k·`min_bars` (k = 1…`max_bars`/`min_bars`), sur exactement
  les k·`min_bars` premières barres forward : le nombre de regards est fixé d'avance ;
- `confirmed` si le t-stat Newey-West du rendement forward ≥ z exigé, avec un seuil **Bonferroni sur
  (candidats jamais suivis × checkpoints)** : P(au moins une fausse confirmation) ≤ `alpha` ;
  `failed` si le rendement forward est négatif à un checkpoint ; `expired` au dernier checkpoint
  sans confirmation. Un verdict final n'est jamais réécrit.

`edgerunner watchlist`, onglet **Hors échantillon** du dashboard, API `/api/watchlist`. Comme le
paper, la watchlist est informative : une confirmation est journalisée (événement `watch`) mais ne
modifie pas le registre.

## Robustesse 24/7

- Chaque hypothèse est commitée individuellement (SQLite WAL) ; ID = hash déterministe → aucun doublon.
- Les hypothèses sont « louées » avant évaluation : après un crash, les locations expirent et sont reprises.
- Écritures Parquet atomiques (`.tmp` + rename) : un kill pendant l'écriture ne corrompt rien.
- Collecte incrémentale, retry + backoff exponentiel persistant par actif ; un actif en panne n'arrête rien.
- Retry différé des hypothèses en erreur, abandon après 3 tentatives.
- Arrêt propre : Ctrl+C, SIGTERM, ou `edgerunner stop` (fichier STOP, marche sous Windows).
- Verrou d'instance unique via heartbeat ; un heartbeat périmé permet la reprise.
- Backpressure : pas de nouvelles hypothèses si la file dépasse `max_pending`.

## Performance

- Évaluation **multiprocess** (`workers: 0` = cœurs − 1, max 8) : les workers lisent les barres
  Parquet et ne touchent jamais SQLite ; seul le process principal écrit. Résultats
  identiques au mode séquentiel (testé). ~500 évaluations/s sur 8 cœurs (vs ~140/s en séquentiel).
- Cache des datasets dimensionné à l'univers et versions chargées en une requête par cycle :
  chaque série est préparée une fois par rafraîchissement, au lieu d'être relue à chaque hypothèse.
- Métriques complètes gardées seulement pour `validated` / `rejected_oos` / `decayed` ; pour
  les rejets, version compacte (~10× plus petite). `edgerunner compact` applique ça à une base existante.
- Après un changement de méthodologie, `edgerunner reset-research --yes` archive l'ancienne
  base (verdicts obtenus avec d'autres règles) et repart à zéro sans re-télécharger les barres.

Pour un vrai 24/7 :
- **Windows** : `scripts/install_windows_task.ps1` (tâche planifiée à l'ouverture de session et
  toutes les 10 min + superviseur `run_forever.ps1`) — désactiver la mise en veille.
- **VPS** : `docker compose up -d` (restart automatique).

### Windows : tâche planifiée

Toutes les commandes se lancent **depuis le dossier du projet** (sinon `-File scripts\...` est introuvable) :

```powershell
cd C:\chemin\vers\edgerunner
```

Installer la tâche (une fois, pas besoin de droits admin) — elle démarre à l'ouverture de session,
puis se relance toutes les 10 min si le runner est mort (`-CheckMinutes N` pour changer) :

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_windows_task.ps1
```

Pourquoi le déclencheur périodique : un kill qui emporte aussi le superviseur `run_forever.ps1`
(fermeture de la console qu'ils partagent, code `0xC000013A`) n'est relancé par personne, et
l'option « redémarrer en cas d'échec » du Planificateur ne joue que si la tâche échoue à *démarrer*.
Pas de doublon : une tâche déjà en cours ignore le déclenchement, et un second runner s'arrête (code 2).

Vérifier qu'elle tourne (`Running`) — et `python -m edgerunner status` affiche `"state": "dead"`
si le dernier runner a été tué sans arrêt propre :

```powershell
Get-ScheduledTask -TaskName EdgeRunner | Select-Object TaskName,State
```

La (re)lancer tout de suite, sans attendre le prochain déclenchement :

```powershell
Start-ScheduledTask -TaskName EdgeRunner
```

L'arrêter durablement (sinon le déclencheur périodique le relance) : désactiver la tâche, puis
arrêt propre (fichier STOP, le superviseur voit le code 0 et sort) :

```powershell
Disable-ScheduledTask -TaskName EdgeRunner
```

```powershell
python -m edgerunner stop
```

La réactiver :

```powershell
Enable-ScheduledTask -TaskName EdgeRunner
```

La désinstaller :

```powershell
Unregister-ScheduledTask -TaskName EdgeRunner -Confirm:$false
```

Lancement manuel sans la tâche (dans une fenêtre à garder ouverte) — inutile si la tâche
tourne déjà : la seconde instance s'arrête aussitôt (code 2) et le port 8050 est occupé :

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_forever.ps1 -Dashboard
```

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
| `test_methodology.py` | exécution open t+1 (le gap reste à l'ancienne position), portage des shorts, paper = backtest, Newey-West, BH, overlays sans look-ahead, filtre de pics causal, `propose()` sur espace presque épuisé, actifs `signal` jamais ciblés, essais a priori, FDR global, **parallèle = séquentiel**, `compact` / `reset-research` |
| `test_methodology.py` (watchlist) | sur 300 candidats nuls, ≤ 1 fausse confirmation malgré les regards successifs ; un vrai edge est confirmé ; seules les barres postérieures au gel comptent, la date de gel ne bouge jamais |
| `test_regression.py` | **golden master** : toute modif qui change les chiffres échoue. Si voulu : `pytest tests/test_regression.py --update-golden` |

La CI GitHub Actions lance la suite sur Ubuntu + Windows à chaque push.
