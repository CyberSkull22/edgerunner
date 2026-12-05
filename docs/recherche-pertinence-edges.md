# Rendre la recherche d'edges plus pertinente et plus efficace

*Note de recherche, 5 décembre 2026. Point de départ : `edgerunner prereg` du jour.*

## 1. Diagnostic : le goulot, c'est la puissance, pas les idées

État de la piste pré-enregistrée (gel au 2026-12-02) :

| | SR hist | t | S50 |
|---|---|---|---|
| lowvol_sectors | 0,93 | 2,81 | 0,66 → `supported` |
| trend_crypto | 0,71 | 2,05 | 0,88 |
| trend_multi_asset | 0,35 | 1,39 | 0,66 |
| carry_fx | 0,26 | 1,16 | 0,64 |
| momentum (4 paniers) | −0,16 … 0,12 | — | 0,66 |
| **portefeuille** | **0,67** | **2,52 (p = 0,0059)** | — → manqué de peu (seuil Holm 0,05/12 = 0,0042) |

Ce que dit la littérature sur la taille réaliste de ces primes **aujourd'hui** :

- **Décroissance après publication** : en moyenne −26 % hors échantillon et −58 % après
  publication (McLean & Pontiff 2016). Une prime publiée à SR 0,8 vaut plutôt 0,35-0,6.
- **Momentum sectoriel sur ETF** : plusieurs tests hors échantillon récents ne trouvent plus rien
  après ~2010. Ton SR 0,12 est cohérent avec ça.
- **Trend / TSMOM** : sous-performance après la crise de 2008, liée à la corrélation élevée entre
  marchés (Baltas & Kosowski) ; 2022 record (SG Trend +27 %), 2023 à plat, début 2025 négatif.
- **Volatility-managed** : les alphas de Moreira-Muir ne tiennent pas en temps réel
  (Cederburg et al. 2020). Le `voltarget` sert à piloter le risque, ce n'est pas une source d'alpha.

**Conclusion** : avec ~16 ans de données et S50 ≈ 0,65, le labo est réglé pour détecter des primes
au moins deux fois plus fortes que celles qui existent probablement. Ajouter des hypothèses fait
monter la barre. Les seuls leviers réels : **plus d'années de données**, **un SR vrai plus élevé
par hypothèse** (combiner, diversifier) et **une meilleure procédure de test** (même α, plus de puissance).

Rappel : t ≈ SR·√ans. Pour t = 2,64 : SR 0,5 → 28 ans ; SR 0,35 → 57 ans.

---

## 2. Leviers classés (impact / effort)

### A. Allonger l'historique des tests historiques — impact très fort, effort moyen

C'est le levier le plus rentable : passer de 16 à 50 ans divise S50 par ~1,8.
L'idée : garder les ETF pour le **trading** et le **forward**, et faire passer le test
**historique** (et surtout le test **post-publication**) sur des séries longues et gratuites.

| Hypothèse | Série longue gratuite | Gain |
|---|---|---|
| carry_fx, mom_fx, trend_fx | **FRED H.10** : changes quotidiens depuis 1971 (DEXJPUS, DEXUSEU…) + taux courts OECD/FRED déjà collectés | 17 → ~50 ans |
| mom_sectors, lowvol_sectors | **Ken French** : portefeuilles d'industries quotidiens (10/12/17/30/49) depuis 1926 | 16 → ~95 ans ; post-pub 1999 → 27 ans |
| mom_countries, lowvol_countries | French international (pays développés, depuis ~1975, mensuel) | 16 → ~50 ans |
| trend / mom / BAB multi-actifs | **AQR Data Library** (TSMOM, VME, BAB : séries de facteurs publiées) | comparaison / a priori, pas un test indépendant |

Points de vigilance :
- La partie antérieure à la publication a été vue par l'auteur : c'est le **test post-publication
  sur série longue** qui a de la valeur (ex. industry momentum : 1999-2026 = 27 ans jamais vus
  par Moskowitz & Grinblatt).
- Une série de portefeuille d'industries n'a pas les coûts d'un ETF : appliquer les coûts de la
  classe d'actifs.
- Règle « pas de bricolage » : changer la source = nouvelle hypothèse, m augmente. Mieux vaut
  déclarer **une** variante « série longue » par prime, d'un coup, que de les ajouter au fil de l'eau.

### B. Procédure de test : gatekeeping du portefeuille — impact fort, effort faible

Ton portefeuille a p = 0,0059 mais il est mis dans la même famille de Holm que les 11 hypothèses
(seuil 0,0042). Une **procédure séquentielle à séquence fixe (gatekeeping)** contrôle aussi le FWER :
1. tester le portefeuille seul à α ;
2. seulement s'il passe, tester les hypothèses individuelles par Holm à α.

Le portefeuille est l'hypothèse la plus puissante (diversification) et la plus vraisemblable : il
doit passer en premier, pas en position m + 1.

⚠️ **Honnêteté** : choisir cette procédure **maintenant**, après avoir vu p = 0,0059, revient à du
p-hacking sur le test historique déjà calculé. À appliquer seulement à ce qui n'a pas été vu :
le **forward** (aujourd'hui portefeuille à α/2 et individuels à α/2 → portefeuille à α en premier)
et les nouvelles déclarations. Le verdict historique actuel reste `not_supported`.

Autre gain gratuit : pondérer le portefeuille en **risque égal (1/vol)** plutôt qu'en capital
égal. En capital égal, trend_crypto domine la variance et dilue les primes peu volatiles
(obligations, FX). À déclarer comme un nouveau portefeuille.

### C. Hypothèses au SR vrai plus élevé — impact fort, effort moyen

1. **Composites pré-spécifiés par classe d'actifs** (Asness-Moskowitz-Pedersen 2013) : value et
   momentum ont une corrélation d'environ −0,5 entre eux, donc 50/50 donne un SR bien supérieur à
   chacun. Value faisable gratuitement :
   - FX : écart à la PPA / renversement 5 ans du **taux de change réel** (CPI OECD/FRED) ;
   - matières premières : renversement des rendements sur 5 ans ;
   - obligations : rendement réel / pente (DFII10, T10Y2Y déjà collectés).

   Règle de Novy-Marx (2015) : combiner les signaux auxquels on croit, poids fixés à l'avance
   (égaux). **Jamais** choisir une combinaison parce qu'elle backteste bien (biais ≈ choisir
   parmi nᵏ).
2. **Trend multi-vitesses** (Goulding, Harvey & Mazzoleni, JFE 2023) : mélange lent (12 mois) +
   rapide (1-2 mois). Les « points de retournement » représentent environ 35 % du temps, et c'est
   là que le trend lent perd. Un blend fixe 1/3/12 mois est plus robuste qu'un seul horizon.
3. **Crypto carry** (Schmeling, Schrimpf & Todorov, BIS WP 1087, Management Science) : prime
   documentée, et tu **collectes déjà** le funding de 12 perpétuels. Hypothèse naturelle :
   `xs_carry` sur le panier crypto (long faible funding / short fort funding), ou funding comme
   filtre du trend crypto. Prior moyen : la prime se comprime vite quand le capital arrive.
4. **BAB obligataire** (Frazzini-Pedersen ; Durham, NY Fed, SR ≈ 0,8) : court terme levé contre
   long terme (SHY/IEI vs TLT). Contesté (Novy-Marx & Velikov) : prior moyen.
5. **Saisonnalités cross-actifs** (Keloharju, Linnainmaa & Nyberg 2016) : rendement du même mois
   calendaire les années passées, sur pays et matières premières. Les saisonnalités de ces classes
   ne sont pas liées entre elles, donc elles diversifient. Prior faible à moyen.

À **ne pas** ajouter (preuves de disparition) : drift pré-FOMC (disparu après 2015, Kurov et al.),
momentum sectoriel seul, vol-scaling comme alpha.

### D. Remplacer le verdict binaire par un a posteriori — impact moyen-fort, effort moyen

Jensen, Kelly & Pedersen (JF 2023) montrent que la plupart des facteurs se répliquent **une fois
évalués en Bayes hiérarchique**, avec un rétrécissement vers la moyenne de leur thème. Appliqué ici :
- prior par **thème** (momentum, trend, carry, low-vol, saisonnalité) ; moyenne = SR publié ×
  (1 − 0,58) pour la décroissance post-publication ; dispersion estimée sur les hypothèses du thème
  (tu as déjà le shrinkage empirique pour `xs_pooled`) ;
- sortie : P(SR > 0) et E[SR | données] pour chaque hypothèse ;
- **le bot dimensionne par E[SR] a posteriori** (ou par un Kelly fractionnaire sur le posterior)
  au lieu des paliers fixes pilot 0,25 / postpub 0,5 / live 1. Les tests fréquentistes restent les
  garde-fous qui autorisent ou non un budget.

Harvey & Liu (« False (and Missed) Discoveries », 2020) : un seuil de 5 % FWER sur des primes
faibles produit surtout des **faux négatifs**. Leur coût (rater une prime réelle) devrait entrer
dans la décision de dimensionnement, pas seulement le coût des faux positifs.

### E. Forward : tests valides à tout instant (e-processes) — impact moyen, effort moyen

Les checkpoints Pocock fixes (tous les 252 barres) obligent à attendre un an entre deux regards.
Un **e-process** (martingale de test, « safe anytime-valid inference ») autorise un regard chaque
jour avec seuil constant 1/α, quel que soit le nombre de regards. Il confirme plus tôt un edge fort
et permet un arrêt pour échec rigoureux. Il n'existe pas encore de construction publiée pour le
Sharpe : à adapter (rendements agrégés par semaine ou par mois pour gérer l'autocorrélation et les
queues épaisses, mise de type « betting » avec fraction bornée). Le plus utile ici : la watchlist
et la détection de `decayed`.

### F. Réaffecter le moteur exploratoire — impact moyen, effort faible

`explore: false` est juste. Le moteur peut quand même servir :
- **découverte sur une moitié, confirmation sur l'autre** : explorer sur les données ≤ T₀,
  pré-enregistrer automatiquement les 3-5 meilleures cellules (une par thème), et les tester une
  seule fois sur (T₀, gel]. Ça n'a de puissance qu'avec les séries longues du levier A ;
- **estimer les a priori** du levier D : la distribution des SR de toutes les variantes, une fois
  le bruit retiré (variance observée − 1/ans), donne la dispersion vraie des edges dans chaque
  famille.

---

## 3. Points à vérifier dans le code (repérés en passant)

- `tom_countries` : SR 0,18 mais t = 0,00 exactement (test `alpha`). C'est peut-être réel
  (TOM long-only ≈ bêta du panier), mais un t parfaitement nul mérite un test unitaire.
- Colonnes post-publication vides (`n/a`) pour les 11 hypothèses alors que `published` est
  renseigné partout. Le run affiché est probablement antérieur au code non commité : à confirmer
  avec `edgerunner prereg --refresh`.

## 4. Ordre suggéré

1. **B** (gatekeeping forward + portefeuille en risque égal) : quelques heures, gain immédiat sur le forward.
2. **A** (FRED H.10 pour le FX, Ken French pour les industries) : le plus gros gain de puissance.
3. **C1-C3** (composites value+momentum, trend multi-vitesses, crypto carry) : déclarés d'un coup.
4. **D** (posterior + dimensionnement du bot).
5. **E/F** ensuite.

## 5. Ce qui a été implémenté (et ce qui ne l'a pas été)

| Levier | Implémentation | Fichiers |
|---|---|---|
| A | `role: research`, sources `fred_long` / `fred_monthly_long` / `french`, `fx_carry.research_rates`, paniers `research: true`, backfill unique quand `history_start` recule | `collector.py`, `config.py`, `labops.py`, `default_config.yaml` |
| B | procédure graphique (α recyclé portefeuille ↔ hypothèses, tmax contre Pocock, statut `pending`), portefeuille inverse-vol, règles figées au premier regard | `prereg.py`, `config.py` |
| C | familles `xs_trend_blend`, `xs_valmom`, `xs_funding_carry` (réservées au pré-enregistrement) ; 9 hypothèses de plus (7 nouvelles + `trend_bonds`, `lowvol_countries` déjà en config) | `xsection.py`, `signals.py`, `default_config.yaml` |
| D | a posteriori normal-normal par thème, haircut pré-publication, `bot.sizing: posterior` | `prereg.py`, `botfeed.py` |
| E | e-value de Robbins (mélange demi-normal) sur blocs standardisés : alarme d'échec `fwd_e_neg`, sortie du bot | `prereg.py`, `botfeed.py` |
| F | `edgerunner discover --split` + champ `discovered` (historique ignoré, seul l'après-coupure compte) | `discover.py`, `cli.py`, `config.py` |

Vérifications des anomalies du §3 : `tom_countries` t = 0,00 est réel (test alpha : alpha t ≈ 0,002,
moyenne t ≈ 0,73, bêta ≈ 0,18 : le TOM long-only n'est que du bêta). Les colonnes post-publication
vides viennent de lignes créées par l'ancien code : `sync_prereg` remplit `published` au prochain
cycle.

**Simulation sur une copie isolée de la base** (rien n'a été déclaré dans la vraie base) :

- Holm historique `supported` : `lowvol_industries_long` (99 ans, t 3,66), `trend_fx_long`
  (55 ans, t 2,92), `lowvol_sectors` (t 2,82), `mom_industries_long` (t 2,79).
- Mais le post-publication est faible : `mom_industries_long` t 0,77, `trend_fx_long` Sharpe 0,06.
  Exactement le profil McLean & Pontiff : la prime a surtout existé avant d'être publiée.
- `carry_fx_long` : 56 ans, t 1,87 (pas assez). `valmom_commodities` : Sharpe −0,27.
- Portefeuille historique (16 membres) : t 2,45. A posteriori : `lowvol_sectors` 0,54,
  `lowvol_industries_long` 0,21, portefeuille 0,39 ± 0,19.
- Bot : 3 pilotes (`lowvol_sectors`, `mom_sectors` via `mom_industries_long`, `trend_fx` via
  `trend_fx_long`), facteurs de taille ≈ 0,87 / 0,36 / 0,47.
- Seuils : z individuel 3,41 (3,20 après recyclage), z portefeuille 2,42.

**Limites et non fait** :

- Les hypothèses « longues » ont été choisies **après** avoir vu leurs versions ETF : l'historique
  long est indépendant en données, pas en choix. Holm sur tout ce qui a été déclaré limite l'effet.
- m passe de 11 à 20 : chaque seuil individuel monte. C'est le prix ; le portefeuille, lui, n'en
  dépend pas.
- BAB / low-beta non implémenté : les rendements d'ETF incluent le taux sans risque, un long-court
  par maturité de bêta serait contaminé sans série de financement.
- Value FX (PPA) non fait : il faut des séries d'IPC par pays.
- Pays en historique long : seulement mensuel (MSCI / French international) ; pas branché.
- L'e-process suppose une vol connue (vol historique) et des queues sous-gaussiennes : c'est une
  alarme de surveillance, pas le test de confirmation. Pas d'e-process sur la watchlist exploratoire.
- L'a posteriori n'est pas un test : il dimensionne, il ne confirme rien.

## Sources

- Jensen, Kelly & Pedersen, *Is There a Replication Crisis in Finance?* — [NBER w28432](https://nber.org/system/files/working_papers/w28432/w28432.pdf), [AQR](https://www.aqr.com/insights/research/working-paper/is-there-a-replication-crisis-in-finance)
- McLean & Pontiff 2016 — [PDF](https://Www.Gwern.net/doc/economics/2016-mclean.pdf), [CFA digest](https://rpc.cfainstitute.org/research/cfa-digest/2016/06/does-academic-research-destroy-stock-return-predictability-digest-summary)
- Harvey & Liu, *False (and Missed) Discoveries* — [arXiv 2006.04269](https://arxiv.org/pdf/2006.04269) ; *Lucky Factors* — [JFE](https://econpapers.repec.org/RePEc:eee:jfinec:v:141:y:2021:i:2:p:413-435) ; [Evaluating Trading Strategies](https://people.duke.edu/~charvey/Research/Published_Papers/P116_Evaluating_trading_strategies.pdf)
- Novy-Marx, *Backtesting Strategies Based on Multiple Signals* — [NBER w21329](https://www.nber.org/papers/w21329.pdf)
- *The Statistical Limit of Arbitrage* — [Wharton](https://jacobslevycenter.wharton.upenn.edu/wp-content/uploads/2023/06/The-Statistical-Limit-of-Arbitrage.pdf)
- Asness, Moskowitz & Pedersen, *Value and Momentum Everywhere* — [PDF](https://pages.stern.nyu.edu/~lpederse/papers/ValMomEverywhere.pdf)
- Koijen, Moskowitz, Pedersen & Vrugt, *Carry* — [CBS](https://research-api.cbs.dk/ws/files/57294842/lasse_heje_pedersen_et_al_carry_acceptedmanuscript.pdf)
- Hurst, Ooi & Pedersen, *A Century of Evidence on Trend-Following* — [PDF](https://fairmodel.econ.yale.edu/ec439/hurst.pdf) ; Baltas & Kosowski — [Imperial](https://spiral.imperial.ac.uk/bitstream/10044/1/41472/4/SSRN-id2140091.pdf)
- Goulding, Harvey & Mazzoleni, *Momentum Turning Points* — [JFE 2023](https://econpapers.repec.org/RePEc:eee:jfinec:v:149:y:2023:i:3:p:378-406) ; *Breaking Bad Trends* — [PDF](https://people.duke.edu/~charvey/Research/Published_Papers/P167_Breaking_bad_trends.pdf)
- Cederburg et al., volatility-managed portfolios — [Lehigh](https://www.lehigh.edu/~xuy219/research/COWY.pdf)
- Schmeling, Schrimpf & Todorov, *Crypto Carry* — [BIS WP 1087](https://www.bis.org/publ/work1087.pdf)
- Frazzini & Pedersen, *Betting Against Beta* — [NBER](https://www.nber.org/papers/W16601) ; Durham — [NY Fed SR 708](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr708.pdf) ; critique — [Novy-Marx & Velikov](https://mysimon.rochester.edu/novy-marx/research/BABAB.pdf)
- Keloharju, Linnainmaa & Nyberg, *Return Seasonalities* — [NBER w20815](https://www.nber.org/papers/w20815.pdf)
- Kurov, Wolfe & Gilbert, *The Disappearing Pre-FOMC Drift* — [PDF](https://www.skidmore.edu/economics/documents/KurovWolfeGilbert-TheDisappearingPre-FOMC-Announce-Drift-200914.pdf)
- Momentum sur ETF sectoriels — [NAU](https://experts.nau.edu/en/publications/market-states-and-momentum-in-sector-exchange-traded-funds/), [CXO](https://www.cxoadvisory.com/momentum-investing/simple-sector-etf-momentum-strategy-performance/)
- Performance CTA — [Hedgeweek 2022](https://hedgeweek.com/news/trend-followers-turn-leaders-ctas-deliver-record-returns-2022), [AlphaSimplex 2023](https://www.alphasimplex.com/assets/files/2024.01---themes-of-2023---kaminski-and-sun.pdf), [2025](https://www.alternativeswatch.com/2025/06/02/trend-following-hedge-funds-endure-more-pain-societe-generale-indices/)
- E-values / e-backtesting — [SOA 2027](https://www.soa.org/globalassets/assets/files/static-pages/research/arch/2027/arch-2027-iss-1-r-zong-paper.pdf)
- Données — [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), [AQR Data Library](https://www.aqr.com/insights/datasets/about-the-aqr-data-library)
