# PROGRESS.md

> Append-only log. Never delete history; add new entries.

Dernière mise à jour : 2026-12-09 19:00

## Statut global

Étape en cours : **1 / 8 — Collecte** : tickers validés et historiques extraits (2026-12-09) ; reste le contrôle qualité (notebook 01). Avancement estimé : **12 %**.

> Note 2026-12-09 18:30 : sur le PC Bloomberg, les étapes A → F de la PASSATION sont faites (voir « Fait » et « Données extraites »). Repo local : `C:/Users/benjamin.beauchamp/projet_8`. Prochaine action : en bas de fichier.

## ⚠️ PASSATION — À LIRE EN PREMIER (ajouté 2026-12-09 17:00)

> Destinataire : l'instance Claude qui ouvre ce repo sur le **PC équipé du Terminal Bloomberg**.
> Le framework a été construit sur un PC **sans Bloomberg**. Ta mission : la **recherche des tickers**, puis
> (après validation de Ben) l'**extraction des historiques**. Suis les étapes dans l'ordre, sans en sauter.
> Réponds à Ben en français ; code et noms de fichiers en anglais. Relis aussi `CLAUDE.md` (règles complètes).

### Contexte en 5 lignes
- Projet : pricer un strip de 36 options mensuelles sur spark spread DE (`max(P − 2·G − 3, 0)`) par MC, QMC Sobol + Brownian bridge et Kirk, puis comparer.
- Fait : scaffold, `CLAUDE.md`, `README.md`, `config.yaml`, `src/bbg.py` (wrapper blpapi), `src/search_tickers.py`, `src/data_loader.py`, `src/make_bdh_template.py`, `data/bdh_template.xlsx`.
- Pas encore fait : aucun ticker trouvé ni validé, aucune donnée téléchargée, modules de pricing vides (stubs).
- Les données Bloomberg ne doivent **jamais** être commitées (`data/raw/`, `data/processed/`, `outputs/cache/`, `*.xlsx` sauf le template vide sont dans `.gitignore`).
- Ben valide chaque étape : tu proposes, tu attends son OK, tu ne passes pas à la suite seul.

### Étape A — Vérifier le repo et l'environnement
1. `git log --oneline origin/main` doit contenir `8231469 chore: project scaffold` et `6cb8a12 feat: data loader…`.
   Si ces commits manquent, le push depuis le premier PC n'a pas été fait : **arrête-toi et dis-le à Ben**.
2. Identité git : l'identité a été réglée en local sur l'autre PC, elle ne suit pas le repo. Vérifie `git config user.name` / `user.email` ; si c'est vide, demande à Ben avant de committer.
3. Environnement (PowerShell, à la racine du repo) :
   ```
   python --version                     # >= 3.10
   python -m venv .venv
   .venv\Scripts\python -m pip install numpy pandas scipy statsmodels matplotlib pyyaml openpyxl pytest jupyter
   .venv\Scripts\python -m pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi
   ```

### Étape B — Tester la Desktop API Bloomberg
```
.venv\Scripts\python -c "from src import bbg; print(bbg.ref(['SX5E Index'], ['NAME','PX_LAST']))"
```
- OK → un NAME et un PX_LAST s'affichent : passer à l'étape C.
- Échec `Cannot start session on localhost:8194` : vérifier que le Terminal est **connecté** (login), que l'API est activée (`WAPI <GO>`),
  que `netstat -ano | findstr 8194` montre un port LISTENING ; sinon redémarrer le Terminal. Diagnostic observé sur le 1er PC :
  `bbcomm.exe` lancé mais rien n'écoute sur 8194 (IO_ERROR code 8). Si ça bloque encore → **mode B** (étape E) et prévenir Ben.

### Étape C — Rechercher les tickers (AUCUN téléchargement d'historique)
```
.venv\Scripts\python -m src.search_tickers
```
- Lit `data/bloomberg_tickers.csv` (colonne `search_queries`, requêtes séparées par `|`), interroge `//blp/instruments`,
  enrichit avec NAME, SECURITY_DES, EXCH_CODE, CRNCY, FUT_CONT_SIZE, QUOTE_UNITS, PX_LAST.
- Sortie : `outputs/cache/ticker_candidates.csv` (non versionné).
- Si une série n'a pas de bon candidat : reformuler les requêtes dans `data/bloomberg_tickers.csv` et relancer.
  Tu peux aussi tester un ticker précis avec `bbg.ref([...], [...])`. **Ne jamais inventer un ticker** : tout ticker proposé doit venir de la recherche ou avoir été vérifié par `ref`.
- Critères de choix :
  - électricité DE : enchère day-ahead EPEX **baseload** journalière, en EUR/MWh ;
  - TTF : **day-ahead/spot** de préférence au front month générique (sauts de roll) ;
  - Cal+1/2/3 : contrats annuels baseload EEX (DE) et ICE Endex (TTF). Contrats glissants génériques ou contrats datés : présenter les deux options à Ben ;
  - €STR : taux overnight ; courbe : OIS €STR 1A–5A (en attente de la réponse à la question 4) ;
  - EUA Dec : optionnel.

### Étape D — Présenter à Ben, puis STOP
Donne à Ben un tableau par série : `series_id | ticker | NAME | EXCH_CODE | CRNCY | unité | PX_LAST | commentaire`, avec 1–2 candidats par série et ta recommandation.
**Attends sa validation.** Une fois validé : remplir `ticker` et mettre `status = VALIDATED` dans `data/bloomberg_tickers.csv`
(les autres restent `À CONFIRMER`), mettre à jour ce fichier, commit `data: validated Bloomberg tickers`, push.

### Étape E — Mode B (seulement si l'API ne marche pas)
Ouvrir `data/bdh_template.xlsx` dans Excel avec l'add-in Bloomberg et suivre la feuille `instructions`.
Les tickers sont trouvés avec `SECF <GO>`. Exporter chaque série en `data/raw/<series_id>_<YYYYMMDD>.csv`, colonnes `date,PX_LAST`.
Ne jamais committer le classeur une fois rafraîchi.

### Étape F — Après validation des tickers (nouvel OK de Ben requis)
1. `.venv\Scripts\python -m src.data_loader` → un CSV par série dans `data/raw/` (pas de re-téléchargement le même jour) ; logue `n_obs`, première/dernière date, manquants.
2. Remplir la section « Données extraites » ci-dessous (ticker, période, nb d'obs, date d'extraction).
3. Proposer le plan du contrôle qualité (`notebooks/01_data.ipynb` : trous, prix négatifs, rolls, alignement des dates, figure 1) et attendre l'OK.

### Étape G — Moteur de pricing sur données synthétiques (ajouté 2026-12-09 17:30)
- Plan : `docs/superpowers/plans/2026-12-09-pricing-engine-synthetic.md` (7 tâches, TDD, indépendant de Bloomberg).
- **Méthode d'exécution choisie par Ben : subagent-driven** → utiliser le skill `superpowers:subagent-driven-development`
  (un sous-agent implémente chaque tâche, un relecteur la valide avant la suivante, revue globale à la fin).
- Prérequis : le plugin superpowers doit être installé sur ce PC. S'il manque (pas de skills `superpowers:*` disponibles) :
  ```
  claude plugin marketplace add obra/superpowers-marketplace
  claude plugin install superpowers@superpowers-marketplace
  ```
  puis redémarrer Claude Code.
- Ordre : d'abord les étapes A → D (recherche des tickers, puis attente de la validation de Ben). Pendant que Ben valide les tickers,
  proposer de lancer l'étape G ; démarrer seulement sur son OK. L'étape G ne dépend pas des données.
- Décisions du plan (fixing `month_end` par défaut, bridge + OU exact, grille dérivée, paramètres synthétiques, calcul par lots) :
  à recopier dans « Décisions prises » à la tâche 1, comme le plan l'indique.

### Questions encore ouvertes (à poser à Ben avant la Calibration, pas avant)
Voir « Problèmes ouverts » : définition de P_m/G_m, traitement des prix négatifs, courbe d'actualisation.

### Règles à respecter à chaque sous-tâche
Mettre à jour ce fichier (date/heure, Fait + hash, Décisions, Prochaine action) **avant** chaque commit ;
commits conventionnels ; un commit par sous-tâche ; jamais de force-push ; jamais de données brutes ;
fichier append-only (ne rien supprimer, ajouter).

## Checklist

### 1. Collecte
- [x] Vérification de l'environnement (Python 3.11.9, git 2.56.1, blpapi 3.26.11.1)
- [x] Scaffold du repo, venv, requirements, .gitignore, CLAUDE.md, README.md, config.yaml
- [x] `src/bbg.py` (search_instruments, ref, hist)
- [x] `src/search_tickers.py`, `data/bloomberg_tickers.csv` (séries + requêtes de recherche)
- [x] `src/make_bdh_template.py` + `data/bdh_template.xlsx` (mode B)
- [x] Connexion Desktop API localhost:8194 fonctionnelle (testée 2026-12-09, PC Bloomberg)
- [x] Recherche des tickers via //blp/instruments + champs de référence (2026-12-09)
- [x] Validation des tickers par Ben (2026-12-09)
- [x] `src/data_loader.py` (téléchargement unique/jour, logs, lecture API ou export BDH)
- [x] Extraction des historiques 2017 → aujourd'hui (2026-12-09, 14 séries, voir « Données extraites »)
- [x] Contrôle qualité (trous, prix négatifs, rolls) + notebook 01_data (2026-12-09, figure 1)

### 2. Calibration
- [ ] Saisonnalité (harmoniques + dummies jour de semaine)
- [ ] AR(1) → κ, σ, ρ avec erreurs-types
- [ ] Traitement des prix négatifs validé
- [ ] Profil mensuel + courbe forward mensuelle
- [ ] Notebook 02_calibration

### 3. Produit
- [ ] Payoff mensuel, strip de 36 mois, actualisation €STR/swap
- [ ] Définition de P_m, G_m (moyenne mensuelle vs fin de mois) validée

### 4. Kirk
- [ ] Implémentation avec variances effectives OU
- [ ] Tests Kirk(K=0) = Margrabe

### 5. MC
- [ ] Simulation OU exacte, MC simple et antithétique
- [ ] Tests (moyenne OU, σ→0, MC≈Kirk à K=0)

### 6. QMC + bridge
- [ ] Sobol brouillé, puissances de 2
- [ ] Brownian bridge entrelacé + tests de variance
- [ ] QMC sans bridge

### 7. Convergence
- [ ] Prix de référence 2^21 × 4 brouillages
- [ ] RMSE, pentes, N(RMSE ≤ 0,05), temps CPU, figures 3 et 4

### 8. Sensibilités + rapport
- [ ] Grilles K, ρ, T, κ_P ; figure 5
- [ ] Rapport 10–15 pages, README chiffré

## Fait

- 2026-12-09 — Scaffold initial : `CLAUDE.md`, `PROGRESS.md`, `README.md`, `config.yaml`, `requirements.txt`,
  `.gitignore`, `data/bloomberg_tickers.csv`, `src/bbg.py`, `src/search_tickers.py`, `src/make_bdh_template.py`,
  stubs `src/*.py`, notebooks 01–05, `data/bdh_template.xlsx`. Commit : `8231469` (« chore: project scaffold »).
- 2026-12-09 — `src/data_loader.py` : téléchargement des tickers VALIDATED, un CSV par série et par jour, `load_series` commun aux modes A et B. Commit `6cb8a12`.
- 2026-12-09 — Section PASSATION ajoutée en tête de ce fichier pour la reprise sur le PC Bloomberg.
- 2026-12-09 — Plan du moteur de pricing synthétique : `docs/superpowers/plans/2026-12-09-pricing-engine-synthetic.md` (commit `74a3ddc`). Exécution prévue sur le PC Bloomberg en subagent-driven (PASSATION, étape G).

- 2026-12-09 18:00 — PC Bloomberg, étapes A–C : repo cloné dans `projet_8`, venv + blpapi OK, API OK. Bug corrigé dans `src/search_tickers.py` :
  les hits `XXX<cmdty>` étaient passés tels quels à `ref` (tout renvoyait « Unknown/Invalid Security ») ; ajout de `to_ref_ticker` + `tests/test_search_tickers.py`.
  Candidats vérifiés par `ref` et présentés à Ben (tableau repris dans « Données extraites »).
- 2026-12-09 18:30 — Ben a validé les tickers. `data/bloomberg_tickers.csv` : 14 séries VALIDATED ; courbe OIS éclatée en
  `eur_ois_1y` … `eur_ois_5y` (un ticker par ligne, format attendu par le loader) ; `eua_dec` reste À CONFIRMER (optionnel, non extrait).
  Étape F : `python -m src.data_loader` → 14 CSV dans `data/raw/` (git-ignorés, vérifié par `git check-ignore`).
  Identité git locale = celle des commits précédents. Commit « data: validated Bloomberg tickers ».
  Tickers candidats vérifiés par `ref` (voir message à Ben) ; **rien validé**, `data/bloomberg_tickers.csv` inchangé. Pas encore committé (identité git vide sur ce PC).
- 2026-12-09 — Étape G, tâche 1/7 : `src/config.py` (`load_config` partagé, remplace les copies locales de `search_tickers`, `data_loader`, `make_bdh_template`), `src/models.py` (OU 2 facteurs, simulation exacte, `simulate_factors`), `tests/conftest.py`, `tests/test_models.py`, `config.yaml` (sections `product.fixing`, `simulation.batch_log2`, `qmc.clip_eps`, `synthetic`, `tests` ; `model.n_steps` supprimé). Commit « feat: exact two-factor OU model and shared config loader ».
2026-12-09 : Fait — tâche 3/7 produit, grille, marché synthétique : `src/payoff.py` (StripSpec, PriceResult, spread_payoff, prices_from_factors, strip_values, kirk_strip), `src/synthetic.py` (synthetic_spec), `tests/test_payoff.py` (4 tests) ; commit « feat: strip product, grid and synthetic market ». Maturités T_m = temps du dernier pas de grille du mois (cohérent MC/Kirk).

- 2026-12-09 — Tâche 4/7 Monte Carlo : `src/mc.py` (mc_normals, price_mc ; SE sur moyennes de paires en antithétique ; lots 2**batch_log2), `tests/test_mc.py` (7 tests) ; commit « feat: Monte Carlo pricer with antithetic variates » ; suite complète 26 tests verts.

- 2026-12-09 — Tâche 5/7 Brownian bridge : `src/brownian_bridge.py` (bridge_schedule, brownian_bridge, bridge_increments ; ordre terminal puis bissection en largeur, tout n_steps ≥ 1), `tests/test_brownian_bridge.py` (8 tests : Var[W_t]=t, cov=min(s,t), schéma, incréments N(0,1), 1re coordonnée = valeur terminale) ; commit « feat: Brownian bridge with breadth-first construction » ; suite complète 34 tests verts.
- 2026-12-09 — Tâche 6/7 QMC Sobol : `src/qmc.py` (sobol_normals, price_qmc ; scrambles indépendants via SeedSequence.spawn, lots = tirages consécutifs du même moteur, `n_paths` du résultat = points par scramble), `tests/test_qmc.py` (5 tests dont Sobol non puissance de 2 → ValueError) ; commit « feat: scrambled Sobol QMC with optional Brownian bridge » ; suite complète 40 tests verts.

- 2026-12-09 19:00 — Contrôle qualité (sur `main`) : `src/data_quality.py` (coverage, large_gaps, log_return_jumps,
  year_turn_jumps, alignment, monthly_profile) + `tests/test_data_quality.py` (6 tests, données synthétiques) ;
  `notebooks/01_data.ipynb` exécuté → `outputs/tables/data_quality_summary.csv`, `outputs/figures/fig1_series_seasonality.png`.
  Seuils dans `config.yaml` (`data.qc_max_gap_days = 5`, `data.qc_jump_log_return = 0.3`). Commit « feat: data quality checks and figure 1 ».
- 2026-12-09 — Étape G lancée en parallèle (subagent-driven) dans le worktree `C:/Users/benjamin.beauchamp/projet_8-pricing`,
  branche `feat/pricing-engine` (poussée sur origin). Registre SDD : `.superpowers/sdd/2026-12-09-pricing-engine-synthetic/progress.md`
  dans ce worktree (non versionné). La branche sera fusionnée dans `main` à la fin (conflits PROGRESS.md append-only à résoudre).

## Résultats chiffrés obtenus

_(aucun pour l'instant)_

- 2026-12-09 — *paramètres synthétiques* : MC, 6 mois, K=0, 200000 chemins, seed 20261209 : prix 135.970 ± 0.151 (MC simple), 135.941 ± 0.071 (antithétique) ; Kirk/Margrabe = 135.915 (écart < 1 SE dans les deux cas).

- 2026-12-09 — *paramètres synthétiques* — protocole de convergence complet (strip 36 mois, K = 3, H = 2 ;
  référence QMC + pont 2^21 × 4 brouillages ; N = 2^8…2^18 ; R = 20) :
  référence = 732.824 €/MWh (strip) ; Kirk strip = 732.749 ; référence − Kirk = +0.076 (≈ 1e-4 relatif).
  Pentes log-log RMSE : MC −0.48, MC antithétique −0.53, QMC −0.61, QMC + pont −0.68.
  N pour RMSE ≤ 0.05 : QMC ≈ 99 000 (≈ 3.2 s), QMC + pont ≈ 73 000 (≈ 3.2 s) ; MC et MC antithétique : non atteint à 2^18
  (RMSE 0.377 et 0.101). Tables `outputs/tables/convergence_*_synthetic.csv`, figures 3–4 `*_synthetic.png`.
  ⚠️ Divergences signalées à Ben (non retouchées) : (1) pentes QMC loin de −1 (dimension 312, κ_P = 20 → dimension
  effective élevée, payoff = somme de 36 fixings) ; (2) plancher RMSE ≈ 0.02–0.04 à 2^17–2^18 (QMC sans pont remonte
  à 2^18) : probablement l'erreur propre de la référence (4 brouillages), non mesurée dans le tableau ;
  (3) à temps égal le pont n'apporte rien (plus de points nécessaires sans pont, mais chaque point plus rapide).

## Données extraites

Extraction du 2026-12-09 (`data/raw/<series_id>_20261209.csv`, colonnes `date,PX_LAST`, jours de cotation réels) :

| series_id | ticker | NAME (Bloomberg) | période | n_obs | manquants |
|---|---|---|---|---|---|
| power_de_da | LPXBHRBS Index | EPEX Spot Germany Day-Ahead Auction (base) | 2017-01-01 → 2026-12-09 | 3630 | 0 |
| gas_ttf_da | EEDATTF1 Index | PEGAS TTF Spot Day-Ahead | 2017-01-01 → 2026-12-09 | 2958 | 0 |
| power_de_cal1 | ELGBYR1 Index | Germany Power Baseload Forward Year (glissant) | 2017-01-02 → 2026-12-09 | 2590 | 0 |
| power_de_cal2 | ELGBYR2 Index | idem Cal+2 | 2017-01-02 → 2026-12-09 | 2592 | 0 |
| power_de_cal3 | ELGBYR3 Index | idem Cal+3 | 2017-01-02 → 2026-12-09 | 2593 | 0 |
| gas_ttf_cal1 | TTFGCY1 Index | Netherlands TTF Natural Gas Forward Year (glissant) | 2017-01-03 → 2026-12-09 | 2584 | 0 |
| gas_ttf_cal2 | TTFGCY2 Index | idem Cal+2 | 2017-01-02 → 2026-12-09 | 2587 | 0 |
| gas_ttf_cal3 | TTFGCY3 Index | idem Cal+3 | 2017-01-02 → 2026-12-09 | 2587 | 0 |
| estr_on | ESTRON Index | ESTR Volume Weighted Trimmed Mean | 2019-10-01 → 2026-12-08 | 1842 | 0 |
| eur_ois_1y…5y | EESWE1…5 Curncy | EUR SWAP (ESTR) 1Y…5Y | 2019-10-01 → 2026-12-09 | 1831–1852 | 0 |

Contrôle qualité (notebook 01, 2026-12-09) :
- Trous : aucun > 5 jours sauf swaps €STR 3Y–5Y (oct. 2019, Noël 2025) — sans impact (seul le dernier point sert).
- Électricité DA : 28 jours ≤ 0 (0.77 %), répartis 2017–2026 (max 8 en 2020), min −53.87 ; |Δln P| médian 0.158/jour,
  1031 jours avec |Δln P| > 0.3 (volatilité journalière très forte, effets week-end → dummies jour de semaine indispensables).
- Gaz DA : |Δln G| médian 0.023/jour ; 22 sauts > 0.3 (mars 2018 « Beast from the East », crise 2021–2022), réels.
- Alignement : 2958 dates gaz toutes incluses dans les 3630 dates électricité ; 672 dates électricité seules, 99.85 % le week-end.
  Le gaz a des points week-end certaines années seulement (198 samedis, 168 dimanches) → ρ calculé sur dates communes.
- Rolls des génériques Cal (ELGBYR<n>, TTFGCY<n>) : au 1er jour ouvré de janvier ; sauts modérés sauf 2022–2023
  (DE Cal+1 −49 % en janv. 2022, backwardation de crise). Sans impact : seul le niveau à la date de valorisation est utilisé.
- Profil saisonnier mensuel (moyenne 1) — électricité : J 1.04, F 0.92, M 0.85, A 0.75, M 0.78, J 0.89, J 0.97, A 1.10,
  S 1.14, O 1.03, N 1.28, D 1.27 ; gaz : 1.03, 0.95, 0.94, 0.85, 0.80, 0.82, 0.88, 1.02, 1.12, 1.14, 1.20, 1.26.
  Profil influencé par la hausse de 2021–2022 (ratio mensuel/annuel par année, puis moyenne) — à discuter avant calibration
  (option : exclure 2021–2022 ou utiliser la médiane).

Premiers constats (extraction) :
- power_de_da : min −53.87, max 699.44, dernier 181.11 €/MWh ; **28 jours ≤ 0 (0.77 %)** → argument pour `keep_and_shift`.
- gas_ttf_da : min 3.00, max 305.00, dernier 75.70 ; 2958 obs vs 3630 pour l'électricité (pas de cotation séparée le week-end) → alignement des dates à traiter.
- Cal+1 au 2026-12-09 : DE 140.12, TTF 62.66 €/MWh ; courbe TTF Cal très pentue (Cal+2 ≈ 39, Cal+3 ≈ 28.5) — à vérifier au QC. Génériques glissants : sauts au roll de janvier à contrôler.
- Taux au 2026-12-09 : €STR 2.446 %, OIS 1Y–5Y ≈ 2.90–2.91 %.
- Candidats écartés (pour mémoire) : EXAPBDHD (EXAA DE DA), TTFGDAHD (TTF DA), contrats datés ELGBY 27/28/29 et TTFGY 27/28/29 ; EUA : ICEDEU3 Index ou UKO<n> Comdty.

## Décisions prises

- 2026-12-09 — Identité git configurée localement dans le repo (pas en global).
- 2026-12-09 — `.gitignore` exclut tous les `*.xlsx` sauf `data/bdh_template.xlsx` (template vide, sans données).
- 2026-12-09 — BDH du mode B avec `Days=T` (jours de cotation réels, pas de remplissage artificiel).
- 2026-12-09 — Proposition par défaut (à valider) : prix négatifs de l'électricité traités par shift `ln(P + c)`.

- 2026-12-09 — Tickers validés par Ben ; génériques glissants (ELGBYR<n>, TTFGCY<n>) préférés aux contrats datés.
- 2026-12-09 — Courbe OIS stockée en 5 séries `eur_ois_<n>y` ; EUA non extrait (optionnel, À CONFIRMER).
- 2026-12-09 — `src/search_tickers.py` : conversion `XXX<cmdty>` → `XXX Comdty` avant `ref` (`to_ref_ticker`).
- 2026-12-09 — Plan pricing (1) : le pont brownien alimente l'OU exact avec ΔW/sqrt(dt) (z iid N(0,1) par pas).
- 2026-12-09 — Plan pricing (2) : fixing par défaut `month_end` (`product.fixing`) ; question ouverte pour Ben (moyenne mensuelle vs fin de mois).
- 2026-12-09 — Plan pricing (3) : grille n_steps = steps_per_year × n_months / 12, `model.n_steps` supprimé ; mois du pas k = (12k−1)//steps_per_year.
- 2026-12-09 — Plan pricing (4) : actualisation synthétique à taux plat `synthetic.rate`, paiement à T_m.
- 2026-12-09 — Plan pricing (5) : lots de 2**`simulation.batch_log2` chemins ; lots QMC = tirages consécutifs du même moteur Sobol.
- 2026-12-09 20:30 — Ben : « décide pour moi ». Décisions prises par Claude, modifiables par Ben à tout moment :
  (a) fixing P_m/G_m = spot de fin de mois (`product.fixing: month_end`) : comparaison exacte avec Kirk (Q3) ;
  la moyenne mensuelle reste disponible (`monthly_mean`) pour une sensibilité MC/QMC.
  (b) prix négatifs de l'électricité : `keep_and_shift`, modèle sur ln(P + c) avec c > |min P| = 53.87 (valeur de c fixée
  et documentée dans config au moment de la calibration) ; 28 jours ≤ 0 (0.77 %) conservés.
  (c) actualisation : €STR overnight (court terme) + swaps €STR OIS 1Y–5Y, interpolation log-linéaire des facteurs
  d'actualisation, paiement à T_m.
  (d) profil saisonnier mensuel : médiane sur les années des ratios moyenne mensuelle / moyenne annuelle (robuste à la
  crise 2021–2022 sans retirer d'années), renormalisée à moyenne 1.
  (e) courbe TTF Cal+1..3 (62.66 / 38.99 / 28.46) : acceptée telle que cotée (backwardation de marché), à re-vérifier
  au moment de l'extraction suivante.
- 2026-12-09 — Branche `feat/pricing-engine` fusionnée dans `main` (revue finale : prête). Points mineurs reportés au
  plan de Calibration (règle R7 du registre SDD) : graine de la référence disjointe des répétitions QMC ; pente sur la
  moitié haute des N + dispersion entre répétitions ; clés config inutilisées (`qmc.scramble`, `qmc.bridge`,
  `simulation.antithetic`) ; mentionner dans le rapport que les points d'une courbe sont corrélés (préfixes).

## Problèmes ouverts / questions pour Ben

0. 2026-12-09 — Ben : pas de Bloomberg sur ce PC ; le framework est construit ici, la recherche de tickers et l'extraction se feront sur un autre PC équipé du Terminal. Push initial en attente d'authentification GitHub.

1. ~~API Bloomberg indisponible~~ — résolu sur le PC Bloomberg (2026-12-09). Diagnostic historique du 1er PC : `bbcomm.exe` tourne (PID 39032) mais n'écoute pas sur 127.0.0.1:8194
   (`connect event failed`, IO_ERROR code 8). À vérifier : Terminal connecté (login), `WAPI <GO>` → API activée,
   redémarrage de bbcomm (fermer le Terminal, relancer) ou outil « Bloomberg API Diagnostics ».
2. ~~Définition de P_m / G_m~~ — décidé 2026-12-09 : fin de mois (voir Décisions prises (a)).
3. ~~Traitement des prix négatifs~~ — décidé 2026-12-09 : shift (voir (b)).
4. ~~Courbe d'actualisation~~ — décidé 2026-12-09 : €STR OIS (voir (c)).

## Prochaine action exacte

2026-12-09 18:30 : (1) proposer à Ben le plan du contrôle qualité `notebooks/01_data.ipynb` (trous, prix négatifs, rolls des génériques Cal, alignement power 7j/7 vs gaz jours ouvrés, figure 1) et attendre son OK ; (2) sur son OK, lancer l'étape G (plan `docs/superpowers/plans/2026-12-09-pricing-engine-synthetic.md`, subagent-driven), indépendante des données. Mise à jour 2026-12-09 19:00 : QC fait. Étape G en cours (worktree). Prochaine action : finir l'étape G, fusionner
`feat/pricing-engine` dans `main`, puis proposer à Ben le plan de Calibration (et lui poser les questions ouvertes 2–4 + profil saisonnier). Historique : suivre la section PASSATION, étapes A → D (vérif repo/venv, test API, `python -m src.search_tickers`, tableau des tickers à Ben), puis étape G (plan de pricing en subagent-driven) sur OK de Ben.

2026-12-09 : Étape G en cours : tâche 2/7 Kirk.

2026-12-09 : Fait — tâche 2/7 Kirk et Margrabe : `src/kirk.py` (margrabe_price, kirk_price, ou_effective_moments), `tests/test_kirk.py` (6 tests) ; commit « feat: Kirk and Margrabe with OU effective moments » ; suite complète 14 tests verts.
2026-12-09 : Étape G en cours : tâche 3/7 produit/grille.
2026-12-09 : Étape G en cours : tâche 4/7 Monte Carlo.
2026-12-09 : Étape G en cours : tâche 5/7 Brownian bridge.

2026-12-09 : Étape G en cours : tâche 6/7 QMC Sobol.

2026-12-09 : Étape G en cours : tâche 7/7 protocole de convergence.

2026-12-09 : Fait — tâche 7/7 protocole de convergence (code seul) : `src/convergence.py` (price_with, reference_price, run_convergence, loglog_slope, paths_for_target, summarize, plot_convergence, plot_time_to_accuracy, main), `tests/test_convergence.py` (3 tests) ; commit « feat: convergence protocol » ; suite complète 45 tests verts. Run complet non lancé (décision contrôleur R5). Fig. 4 = RMSE vs temps CPU moyen, log-log. Écart référence − Kirk (strip) ajouté en colonnes du tableau récapitulatif.

2026-12-09 : Étape G : lancer le run complet de convergence synthétique (python -m src.convergence), puis revue finale de branche.

2026-12-09 : Fait — run complet de convergence synthétique (commit « feat: convergence protocol with synthetic results »). Prochaine action : revue finale de la branche `feat/pricing-engine`, fusion dans `main`, puis questions à Ben (divergences QMC, fixing, prix négatifs, actualisation, profil saisonnier) avant la Calibration.

2026-12-09 20:30 : Étape G terminée et fusionnée dans `main`. Prochaine action : écrire le plan de Calibration (`src/seasonality.py`, `src/calibration.py` : saisonnalité + AR(1) → κ, σ, ρ avec erreurs standard ; profil mensuel médian ; forwards mensuels = Cal × profil ; courbe €STR/OIS ; spec calibrée) en y intégrant les 4 points mineurs R7, puis le soumettre à Ben avant exécution.

2026-12-09 21:00 : Fait — plan de Calibration rédigé (`docs/superpowers/plans/2026-12-09-calibration.md` : 5 tâches, décisions 1–9 dont shift c = 60, paires AR(1) à un jour, bootstrap OIS Act/360, points R7). Prochaine action : validation du plan par Ben (notamment c = 60 et traitement des week-ends gaz), puis exécution subagent-driven dans un worktree.

## 2026-12-18 — Pivot : plus d'accès Bloomberg, modèle forward sur `SS-OP-Datas.xlsx`

Décisions de Ben (brainstorming, spec `docs/superpowers/specs/2026-12-18-forward-model-design.md`) :
- D1 Périmètre C : modèle forward du Drive (Alexandre, note v3) + protocole de comparaison du repo, deux produits (strip 24 options + asiatique).
- D2 Données C : forwards et vols du classeur, date de valorisation 2026-11-10, historique utilisé uniquement via les rendements
  (incohérence de niveaux : 1re ligne ≈ 0,97–0,99 × courbe, dernière 0,35–0,80 ×) — hypothèse documentée.
- D3 Produit A : HR = 2,11, 24 mois (Déc 2026 → Nov 2028), K = 20 par défaut, pas d'`input()`.
- D4 Modèle B : Heston/CIR (κ, ξ estimés sur variance réalisée) pour Q1 ; Black-76 = même moteur ξ = 0 pour Q2/Q3 ; convergence aussi en Heston.
- D5 Existant C : OU spot + Bloomberg archivés sous le tag `v0-ou-spot` et retirés de `main` ; fig. 1 et `data_quality_summary.csv` conservés.
- D6 Rapport B : nouveau rapport LaTeX dans `report/` (Tectonic, installation à valider).
- Plan de calibration Bloomberg du 2026-12-09 : abandonné.
Vérifications : code Drive relancé tel quel → call 4.4407 / put 21.3114 (K = 20), identique au PDF v3 ; DF(0, T24) = 0.94137 (OIS 2Y ≈ 3.06 %) correct.
Environnement : `.venv` créé (sans blpapi ; JupyterLab non installé, chemins longs Windows) ; 53 tests verts sur l'ancien moteur.
- Plan d'implémentation écrit : `docs/superpowers/plans/2026-12-18-forward-model.md` (17 tâches). Point à valider : κ, ξ non identifiables sur 1 an → cas de base Heston = valeurs du Drive, estimations indicatives.

## 2026-12-18 — Implémentation modèle forward (journal)
- Tâches 1–10 : tag `v0-ou-spot` (6e9be12), branche `feat/forward-model`, moteur OU/Bloomberg retiré ; marché, OIS, corrélation, Black-76 (pont brownien non uniforme), Heston journalier, produits, Kirk + quadrature exacte, MC/QMC génériques, estimateur κ/ξ (62 tests verts).
- Délai 17h : tailles de convergence réduites (Black-76 N = 2^8…2^16, R = 10, référence 2^19×4 ; Heston N = 2^7…2^12, R = 8) ; les 4 calculs tournent en parallèle (temps CPU absolus gonflés, comparaison relative valable).
- Résultats (16h25) : strip Black-76 219,27 ± 0,06 €, Kirk 221,21 € (+0,9 %), Heston 220,11 ± 0,43 € ; call asiatique 4,343 (B76) / 4,379 (Heston). Contrôle Drive : call B76 et put Heston OK, call Heston −0,056 € (≈ 1,3 erreur type, bruit de brouillage). Convergence B76 : pentes MC ≈ −0,5, QMC −0,6/−0,7 ; cible 0,05 atteinte pour l'asiatique (QMC + pont 3 675 vs MC 33 268), non atteinte pour le strip à 2^16 (extrapolé ≈ 3,2e5 QMC + pont vs 1,4e7 MC). Kirk : erreur max +2,3 % (K = 20, ρ = 0,9).
- Rapport : pas de moteur LaTeX (installation de Tectonic refusée) → `src/build_report.py` (HTML → PDF par Chrome headless), chiffres lus dans `outputs/tables`. README et CLAUDE.md mis à jour, notebooks exécutés.
