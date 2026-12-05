# EdgeRunner

Mini-labo de recherche quant automatisé : pipeline de recherche d'edges multi-actifs, conçu pour
tourner 24/7 et être coupé / repris à tout instant. Il génère des hypothèses (signaux mono-actif et
stratégies cross-section sur des paniers), les teste avec un contrôle strict du multiple testing,
mesure sa propre puissance de détection, et ne déclare un edge **confirmé** que sur des barres
arrivées après sa sélection.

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
edgerunner lab                      # rapport du labo : entonnoir, puissance, confirmés, portefeuille paper
edgerunner lab --power              # recalcule l'analyse de puissance maintenant
edgerunner bot                     # flux pour un bot : positions cibles (live / pilot) ; --refresh, --json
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
| *Actions US* | *AAPL, NVDA, JPM, XOM…* | *Yahoo — `role: signal`* |
| Obligations | TLT, IEF, HYG, TIP, MBB, BWX… | Yahoo |
| Matières premières (ETF) | GLD, SLV, USO, UNG, CORN, DBA, DBC… | Yahoo |
| Forex | EURUSD, USDJPY, USDMXN… | Yahoo |
| Crypto (1d + 4h) | BTC, ETH, SOL… /USDT | Binance via ccxt |
| *Futures (=F) et indices (^)* | *GC, CL, ZN… ; ^GSPC, ^N225…* | *Yahoo — `role: signal`* |

Les **actions individuelles** ont été choisies aujourd'hui parmi les gagnantes de la décennie
(biais du survivant) : elles ne servent que d'information. L'exposition actions passe par les ETF.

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
| Taux courts (carry FX) | DFF, ECBDFR, SONIA ; OECD 3 mois JPY/AUD/CHF/CAD/NZD/MXN/ZAR | FRED | J+1 ouvré (mensuelles : J+45 ouvrés) |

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

### Cross-section : les paniers

Un pari isolé sur un ETF a rarement un Sharpe assez élevé pour survivre au multiple testing.
Les primes documentées (momentum relatif, carry, low-vol, trend diversifié) se jouent **entre**
actifs. Chaque panier de la section `baskets` (secteurs, pays, styles US, obligations, matières
premières, FX, crypto, multi-actifs) est traité comme un instrument dont les familles choisissent
les poids :

| Famille | Idée | A priori |
|---|---|---|
| `xs_momentum` | long les gagnants sur N barres (saut optionnel du dernier mois), short les perdants | fort |
| `xs_trend` | chaque membre selon le signe de son rendement, poids égaux ou 1/vol | fort |
| `xs_lowvol` | long les membres les moins volatils | fort |
| `xs_carry` | long les portages (différentiels de taux) élevés, short les faibles — paniers FX | fort |
| `xs_reversal` | long les perdants récents | moyen |

Mêmes conventions que le mono-actif : poids calculés à la clôture de t, détenus en t+1, exécution
à l'ouverture, coûts **par membre** (classe d'actifs du membre), portage des shorts, carry FX. Un
membre n'est classé qu'à partir de sa première cotation. L'alpha est mesuré contre le panier
équipondéré. Un « trade » est un rééquilibrage effectif. Les paniers sont des pseudo-actifs
(`basket:<nom>:1d`) : registre, paper, watchlist et dashboard les traitent comme les autres.

## Exécution et coûts

- `execution: next_open` (défaut) : signal calculé à la clôture de t, exécuté à l'**ouverture
  de t+1** ; le gap de nuit reste porté par l'ancienne position. Les signaux purement
  calendaires (jour de semaine, tournant du mois, sans overlay) restent exécutés au close
  (connus à l'avance : ordre MOC). `close` = ancien comportement, optimiste.
- coût aller simple = `costs_bps[classe]` + `slippage_bps`, sur le turnover ;
- **portage des shorts** `short_cost_annual_bps[classe]` (emprunt de titres, funding des
  perpétuels pour la crypto : 10 %/an par défaut) ;
- **carry FX** : différentiel des taux courts (base − cotation), chaque taux pris à sa date de
  publication, crédité par jour calendaire (week-end compris) à la position ;
- un **trade** est une entrée en position ou un retournement, pas un ajustement de taille (sinon le
  dimensionnement `voltarget` fabriquait un trade par barre, une détention apparente d'une barre et
  un t-stat Newey-West surestimé) ;
- non modélisé : impact de marché.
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
- **FDR global pondéré (Benjamini-Hochberg pondéré, q = 10 %)** entre toutes les cellules, sur
  p = 1 − DSR : le DSR corrige la sélection *dans* une cellule, le BH le fait de chercher dans
  ~2 000 cellules. Chaque p est divisé par le poids a priori de sa famille (`priors` : fort ×2,
  moyen ×1, faible ×0,5), normalisé à une moyenne de 1 sur toutes les cellules : le FDR reste
  contrôlé à q (Genovese, Roeder & Wasserman 2006) et la puissance va au momentum, au trend, au
  carry et au low-vol plutôt qu'aux saisonnalités exotiques.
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
- `confirmed` si le t-stat Newey-West du rendement forward ≥ z exigé, avec un seuil **Bonferroni
  pondéré sur (candidats jamais suivis × checkpoints)** : chaque candidat reçoit α·w/W, où w est le
  poids a priori de sa famille (`priors`) et W la somme des poids de tous les candidats comptés.
  P(au moins une fausse confirmation) ≤ `alpha` reste garanti, mais le α va au momentum, au trend,
  au carry et au low-vol (`watchlist.prior_weighted`) ;
- les quasi-edges des familles sous `watchlist.min_prior` (par défaut : les familles « faibles »,
  saisonnalités exotiques, retours à la moyenne) n'entrent plus : chacun coûtait du α à tous les
  autres. Les edges validés et en probation entrent toujours ;
- `failed` si le rendement forward est négatif à un checkpoint ; `expired` au dernier checkpoint
  sans confirmation. Un verdict final n'est jamais réécrit.

`edgerunner watchlist`, onglet **Hors échantillon** du dashboard, API `/api/watchlist`. Comme le
paper, la watchlist est informative : une confirmation est journalisée (événement `watch`) mais ne
modifie pas le registre.

## Le labo : puissance, confirmation, portefeuille

**Analyse de puissance** (une fois par jour, `edgerunner lab`) : des edges de Sharpe connu sont
plantés dans des séries de la taille des vraies (barres IS, N effectif médian, nombre de cellules,
poids a priori) et passent toute la chaîne de contrôles. Résultat : le Sharpe annuel net qu'un edge
doit avoir pour être détecté une fois sur deux, par catégorie d'a priori. Sans ça, « 0 edge » ne
distingue pas « rien à trouver » de « barre trop haute ».

**Confirmation hors échantillon** : les 30 % finaux (OOS) servent de filtre à des millions
d'hypothèses, ce n'est donc plus un hors-échantillon. Les edges validés et en probation entrent en
priorité dans la watchlist : seul un t-stat forward au-dessus du seuil Bonferroni, sur des barres
postérieures au gel, les fait passer **confirmés**. C'est le verdict final du labo.

**Portefeuille paper du labo** : moyenne équipondérée, jour par jour, de tous les portefeuilles
paper actifs. Rien n'y est recalculé. Son Sharpe n'est affiché qu'à partir de 40 jours.

**Fonctionnement autonome** :
- *migration de méthodologie* : quand les règles d'évaluation changent (`METHODOLOGY` dans
  `pipeline.py`), toutes les hypothèses sont remises en file au démarrage et réévaluées par le
  circuit normal, sans perdre registre, watchlist ni paper ; les actifs devenus non tradables sont
  purgés ; un VACUUM rend la place au disque une fois la file vidée (le verrou d'instance tient
  pendant l'opération) ;
- *espace épuisé* : quand un cycle trouve moins de `exhausted_min_new` hypothèses nouvelles, plus
  de tirages pendant `exhausted_recheck_hours` et le runner ne se réveille que toutes les
  `exhausted_sleep_seconds` (collecte, revalidation, watchlist, paper) ; tout nouvel actif ou
  famille rouvre la recherche ;
- *exploration coupée* (`explore: false`, **le défaut**) : plus aucun tirage d'hypothèses. La
  recherche exploratoire ne détecte qu'un Sharpe ≈ 1,8 et chaque hypothèse de plus relève la
  barre ; la découverte passe désormais par la piste pré-enregistrée. La file en attente est vidée,
  et collecte, revalidation, watchlist, piste pré-enregistrée et paper continuent au rythme de
  `exhausted_sleep_seconds`. `explore: true` relance la recherche (pour générer des idées).

Dashboard : carte **Labo** (entonnoir, puissance, courbe du portefeuille paper), API `/api/lab`.

## Piste confirmatoire pré-enregistrée

L'analyse de puissance montre que la recherche exploratoire ne détecte, une fois sur deux, que des
edges de Sharpe net ≈ 1,8 : c'est le prix du DSR (sélection dans la cellule) et du FDR sur ~2 000
cellules. Les primes documentées (momentum, trend, carry, low-vol) sont plutôt à 0,3-0,8. La
recherche est donc aveugle à ce qui a le plus de chances d'exister, et ajouter des hypothèses
n'y change rien (chaque cellule de plus relève la barre).

La piste confirmatoire ne cherche rien. Une dizaine d'hypothèses sont fixées **à l'avance** dans
la section `preregistered` de la config (paramètres canoniques de la littérature, une ligne de
justification chacune) et chacune est **un seul test** :

| Test | Données | Contrôle | Verdict |
|---|---|---|---|
| historique | barres ≤ gel, calculé une fois | Holm à `alpha_hist` (5 %) sur **toutes** les hypothèses jamais déclarées + le portefeuille | `supported` |
| historique portefeuille | moyenne équipondérée des hypothèses actives, chacune jusqu'à son gel ; calculé une fois, quand toutes sont gelées | un test de plus dans la même famille de Holm (m + 1) | `supported` |
| post-publication | barres > `published` (date de l'article qui a fixé les paramètres) et ≤ gel, calculé une fois | Holm à `alpha_hist`, famille à part : toutes les hypothèses + le portefeuille | `supported` |
| forward individuel | barres > gel, checkpoints tous les `fwd_min_bars` (252) jusqu'à `fwd_max_bars` (1 260) | Bonferroni entre hypothèses, seuil séquentiel de Pocock entre checkpoints, à `alpha_fwd`/2 | `confirmed` / `expired` |
| forward portefeuille | moyenne équipondérée de toutes les hypothèses actives | Pocock sur les checkpoints, à `alpha_fwd`/2 | `confirmed` / `expired` |

- **Gel** : à la première date où l'hypothèse a `min_hist_bars` barres avec position. Le test
  historique ne voit que les barres antérieures et n'est jamais recalculé ; un verdict forward
  final n'est jamais réécrit.
- `test: mean` (stratégies long/short) : t-stat Newey-West du rendement net moyen.
  `test: alpha` (long-only, ex. low-vol) : intercept contre le benchmark (panier équipondéré) ;
  en forward, la stratégie est couverte du bêta estimé **avant** le gel.
- **Pas de bricolage** : l'identité d'une hypothèse est (actif, famille, paramètres, test). Modifier
  une ligne crée une nouvelle hypothèse et retire l'ancienne, qui continue de compter dans m :
  ajuster la liste après avoir vu les résultats rend la barre plus haute, jamais plus basse.
- **Puissance** : avec ~10 hypothèses et 10-15 ans d'historique, le Sharpe détecté une fois sur
  deux par le test historique est ≈ 0,7 (colonne `S50` de `edgerunner prereg`). En forward, il
  faut ≈ 1,2 sur 5 ans pour le portefeuille et ≈ 1,5 pour une hypothèse seule : le portefeuille
  est le test le plus puissant.
- **Limite** : la littérature qui a inspiré ces paramètres a vu une partie des années testées.
  Un `supported` historique est un indice fort, pas une preuve ; seul `confirmed` (forward) en est une.
- **Post-publication** (McLean & Pontiff 2016) : les barres postérieures à la publication de
  l'article n'ont jamais été vues par son auteur, c'est un hors-échantillon pour les paramètres,
  disponible tout de suite au lieu d'attendre des années de forward. La date (`published`,
  `AAAA`, `AAAA-MM` ou `AAAA-MM-JJ`) est celle de l'article cité ; elle est figée en base au premier
  calcul et le test n'est jamais refait. Limite : le **choix** des primes est fait aujourd'hui, en
  sachant lesquelles ont survécu ; Holm sur tout ce qui a été déclaré, échecs compris, en limite
  l'effet sans l'annuler. D'où un niveau intermédiaire dans le flux bot (`postpub`), pas `live`.
- **Regards séquentiels** : les checkpoints portent sur des données cumulées (le k-ième contient
  le précédent), donc très corrélés. Le seuil constant de Pocock (calculé exactement, par
  intégration numérique) garantit le même risque que Bonferroni sur les regards, avec une barre
  plus basse : z 2,42 au lieu de 2,58 pour le portefeuille (5 regards). Même règle pour la watchlist.
- Pas d'échec anticipé en forward : un edge de Sharpe 0,7 a une chance sur quatre d'être négatif
  après un an.
- **Portefeuille** : des primes peu corrélées ont, ensemble, un Sharpe bien supérieur à celui de
  chacune. Le portefeuille est donc testé à part, une seule fois, sur l'historique (m + 1) comme
  en forward (moitié du α forward).

### Familles groupées (`xs_pooled`) et shrinkage empirique

Plutôt que de tester une famille mono-actif actif par actif (une cellule chacune, donc un DSR et une
place dans le FDR), `xs_pooled` l'applique à **tous les membres d'un panier**, à poids égaux, et
pose une seule question : *la famille marche-t-elle en moyenne sur ces actifs ?* Paramètres :
`{base: <famille>, ...paramètres de la famille}`. Bases admises : familles qui n'utilisent que
clôture et ouverture (`tsmom`, `sma_cross`, `turn_of_month`…). Elle n'est pas dans le catalogue de la
recherche exploratoire : seule la piste pré-enregistrée l'utilise (ex. `tom_countries`, effet
tournant du mois sur les pays).

Au gel, la famille de base est aussi backtestée sur chaque membre, puis ses Sharpe sont ramenés vers
leur moyenne par **shrinkage empirique** (Bayes empirique : variance vraie entre actifs = variance
observée − bruit 1/années). Résultat dans `edgerunner prereg` : Sharpe moyen de la famille,
dispersion vraie entre actifs, et meilleurs actifs après shrinkage. C'est informatif (les actifs
sont corrélés) : le seul test est celui du portefeuille groupé.

`edgerunner prereg` (`--refresh` exécute l'étape tout de suite), ligne dans `edgerunner lab` et
`status`, API `/api/prereg`. Étape `prereg` du cycle, après la watchlist.

### Leviers de puissance (cf. `docs/recherche-pertinence-edges.md`)

Le goulot est la **puissance** : avec ~16 ans d'ETF, le Sharpe détecté une fois sur deux est
≈ 0,65, alors que les primes réalistes sont à 0,3-0,5. Ce qui a été ajouté pour la relever, sans
toucher au contrôle d'erreur :

- **Historiques longs, jamais tradés** (`role: research`) : FRED H.10 (`fred_long`, change
  quotidien depuis 1971 ; taux courts `fx_carry.research_rates` : DFF, ECB, séries OCDE
  mensuelles), Ken French (`french`, 12 portefeuilles sectoriels US depuis 1926, symbole
  `fichier/colonne`). Ils alimentent des paniers `research: true` (`settings.research_baskets`),
  invisibles de la recherche exploratoire (ni cible, ni leader, ni cellule du FDR). Une source
  `backfill` dont `history_start` recule est recollectée une fois en entier.
- **Jumelles `trade_as`** : `carry_fx_long` teste le carry FX sur 55 ans mais le bot trade
  `carry_fx` (ETF/paires actuels). La jumelle compte dans m (Holm) mais **une seule fois** dans les
  portefeuilles ; le bot l'exécute via la jumelle tradable, avec les coupe-circuits de celle-ci.
- **Familles réservées à la piste pré-enregistrée** (absentes du catalogue exploratoire) :
  `xs_trend_blend` (trend 1-3-12 mois, Hurst-Ooi-Pedersen), `xs_valmom` (value 5 ans + momentum,
  Asness-Moskowitz-Pedersen), `xs_funding_carry` (crypto : long funding bas / court funding haut,
  données `aux` du panier, utilisées seulement à partir de leur horodatage).
- **Procédure forward graphique** (`prereg.fwd_procedure: graph`, Bretz 2009) : départ α/2 au
  portefeuille, α/(2m) à chaque hypothèse ; un portefeuille confirmé rejuge chaque hypothèse à α/m
  sur son plus haut t passé, une hypothèse confirmée cède son α au portefeuille. Jamais plus faible
  que l'ancienne règle (`split`). Une hypothèse aux regards épuisés reste `pending` jusqu'au
  verdict du portefeuille. **Règles figées** (kv `prereg_fwd_rules`) dès qu'un checkpoint forward a
  été jugé : une base existante garde `split` / `equal`.
- **Portefeuille pondéré par l'inverse de la vol** (`fwd_weighting: inv_vol`, vol par barre de
  chaque stratégie, couverte du bêta, estimée sur les barres ≤ gel).
- **A posteriori bayésien du Sharpe** (normal-normal) : a priori par thème (`prior_sharpe`,
  `prior_sd`), segments disjoints : avant publication rétréci de `prepub_haircut` (50 %, McLean &
  Pontiff), après publication, forward. L'effet est celui du test (t / √années : couvert du bêta
  pour un test alpha). Colonne `post` de `edgerunner prereg`. **Ce n'est pas un test** : il sert à
  dimensionner le bot (`bot.sizing: posterior` : budget × min(1, a posteriori / `posterior_ref`)).
- **Alarme d'échec anytime-valid** (e-process, mélange de Robbins sur les rendements forward
  standardisés par blocs de 21 barres) : `fwd_e_neg ≥ 1/e_alpha` (20) coupe un pari pris tôt
  (`bot.e_exit`). Regarder chaque jour ne gonfle pas le risque (inégalité de Ville).
- **Découverte sur une moitié** (`edgerunner discover --split 1995-01-01`) : explore les familles
  de panier sur les paniers longs avec les seules barres ≤ coupure, propose les meilleures (un par
  panier × thème) en YAML avec `discovered: <coupure>`. Collées dans la config, leur test
  historique est ignoré (`n/a`) et seul compte le test après la coupure (mécanique
  post-publication). Rien n'est ajouté automatiquement.

**Coût** : chaque hypothèse déclarée relève la barre de toutes les autres, pour toujours. La
config par défaut passe de 11 à 20 hypothèses ; le prochain cycle (ou `edgerunner prereg
--refresh`) les **déclare définitivement**.

## Sortie pour un bot

Le labo publie à chaque cycle (étape `bot`, après `paper`) **ce qu'il faut détenir après la
dernière clôture**, dans `~/.edgerunner/bot/signals.json` (historique des changements :
`signals_history.jsonl`), `edgerunner bot` et l'API `/api/bot`. Seules deux catégories en sortent :

| Niveau | Condition | Budget |
|---|---|---|
| `live` | confirmé sur des barres postérieures au gel : pré-enregistrée ou portefeuille pré-enregistré `confirmed`, watchlist `confirmed` | `bot.live_scale` (1) |
| `postpub` | pré-enregistrée (ou portefeuille) `supported` par le test post-publication, forward en cours | `bot.postpub_scale` (0,5) |
| `pilot` | pré-enregistrée (ou portefeuille) `supported` par le test historique (Holm) seulement, forward en cours | `bot.pilot_scale` (0,25) |

- `postpub` et `pilot` sont **des paris pris tôt**, assumés comme tels : chacun est retiré si le forward le rend
  `expired` ou si son rendement depuis le gel passe sous `-bot.pilot_max_fwd_loss` (15 %).
  `bot.postpub: false` et `bot.pilot: false` = rien avant une confirmation forward.
- Rien d'autre n'en sort : ni les edges « validés » de la recherche exploratoire, ni la probation,
  ni la watchlist en cours.
- Poids cibles calculés par les fonctions du backtest sur les seules barres clôturées :
  `execution: next_open` (ordre à l'ouverture suivante) ou `close` (signal calendaire, ordre MOC).
  Une stratégie testée en alpha est publiée **couverte du bêta** estimé avant le gel, comme dans
  son test forward (ex. `lowvol_sectors` : long les secteurs peu volatils, court le panier).
- `bot.sizing: posterior` (défaut) : chaque budget est multiplié par min(1, Sharpe a posteriori /
  `bot.posterior_ref`), 0 si l'a posteriori est négatif ; `tiers` = budget plein du niveau. Un pari
  pris tôt est aussi coupé par l'alarme e-process (`bot.e_exit`).
- Budgets normalisés (somme ≤ 1) ; `book` = exposition nette agrégée par instrument, en fraction
  du capital. Une unité dont les données ont plus de `bot.stale_days` jours est marquée `stale` et
  sort du livre ; une unité dont un membre n'a pas pu être calculé n'a aucune cible.
- Le bot reste maître des ordres, de la taille en capital et du risque d'exécution.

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
| `test_xsection.py` | Pour **chaque famille de panier × chaque jeu de paramètres** : poids bornés, exposition brute ≤ 1, **aucun look-ahead** ; membre classé seulement après sa création ; momentum relatif planté capté ; coûts ∝ turnover ; carry au prorata des jours calendaires ; `voltarget` ne gonfle pas les trades |
| `test_lab.py` | paniers dans le pipeline (**parallèle = séquentiel**), carry FX, poids du FDR (moyenne 1), migration sans perte du suivi forward, mode espace épuisé, puissance monotone, portefeuille du labo, watchlist prioritaire pour les validés |
| `test_prereg.py` | Holm ; test historique (chauffe exclue, alpha insensible au bêta, **barres postérieures au gel ignorées**) ; ≤ α de fausses confirmations forward malgré 5 regards ; portefeuille équipondéré ; config invalide refusée ; gel, forward, verdicts finaux jamais réécrits ; **hypothèse retirée toujours comptée** |
| `test_prereg_axes.py` | portefeuille historique calculé une fois et compté dans Holm ; `xs_pooled` = moyenne des signaux des membres, **sans look-ahead** ; shrinkage empirique ; momentum planté retrouvé par membre ; Bonferroni pondéré (somme des α = α) ; filtre d'a priori de la watchlist ; exploration coupée mais étapes forward actives ; Sharpe du labo masqué sous 40 jours |
| `test_regression.py` | **golden master** : toute modif qui change les chiffres échoue. Si voulu : `pytest tests/test_regression.py --update-golden` |

La CI GitHub Actions lance la suite sur Ubuntu + Windows à chaque push.
