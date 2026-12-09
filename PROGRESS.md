# PROGRESS.md

> Append-only log. Never delete history; add new entries.

Dernière mise à jour : 2026-12-09 16:50

## Statut global

Étape en cours : **1 / 8 — Collecte** (setup terminé, recherche des tickers bloquée par l'API Bloomberg). Avancement estimé : **5 %**.

## Checklist

### 1. Collecte
- [x] Vérification de l'environnement (Python 3.11.9, git 2.56.1, blpapi 3.26.11.1)
- [x] Scaffold du repo, venv, requirements, .gitignore, CLAUDE.md, README.md, config.yaml
- [x] `src/bbg.py` (search_instruments, ref, hist)
- [x] `src/search_tickers.py`, `data/bloomberg_tickers.csv` (séries + requêtes de recherche)
- [x] `src/make_bdh_template.py` + `data/bdh_template.xlsx` (mode B)
- [ ] Connexion Desktop API localhost:8194 fonctionnelle
- [ ] Recherche des tickers via //blp/instruments + champs de référence
- [ ] Validation des tickers par Ben
- [x] `src/data_loader.py` (téléchargement unique/jour, logs, lecture API ou export BDH)
- [ ] Extraction des historiques 2017 → aujourd'hui
- [ ] Contrôle qualité (trous, prix négatifs, rolls) + notebook 01_data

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
- 2026-12-09 — `src/data_loader.py` : téléchargement des tickers VALIDATED, un CSV par série et par jour, `load_series` commun aux modes A et B.

## Résultats chiffrés obtenus

_(aucun pour l'instant)_

## Données extraites

_(aucune — aucune requête d'historique lancée)_

## Décisions prises

- 2026-12-09 — Identité git configurée localement dans le repo (pas en global).
- 2026-12-09 — `.gitignore` exclut tous les `*.xlsx` sauf `data/bdh_template.xlsx` (template vide, sans données).
- 2026-12-09 — BDH du mode B avec `Days=T` (jours de cotation réels, pas de remplissage artificiel).
- 2026-12-09 — Proposition par défaut (à valider) : prix négatifs de l'électricité traités par shift `ln(P + c)`.

## Problèmes ouverts / questions pour Ben

0. 2026-12-09 — Ben : pas de Bloomberg sur ce PC ; le framework est construit ici, la recherche de tickers et l'extraction se feront sur un autre PC équipé du Terminal. Push initial en attente d'authentification GitHub.

1. **API Bloomberg indisponible** : `bbcomm.exe` tourne (PID 39032) mais n'écoute pas sur 127.0.0.1:8194
   (`connect event failed`, IO_ERROR code 8). À vérifier : Terminal connecté (login), `WAPI <GO>` → API activée,
   redémarrage de bbcomm (fermer le Terminal, relancer) ou outil « Bloomberg API Diagnostics ».
2. Définition de P_m / G_m : moyenne mensuelle des prix simulés ou prix à la fin du mois ?
3. Traitement des prix négatifs : shift (défaut proposé) ou filtrage ?
4. Courbe d'actualisation : €STR OIS (proposé) ou swaps contre Euribor 6M ?

## Prochaine action exacte

Sur le PC Bloomberg : `git pull`, créer le venv, lancer `python -m src.search_tickers`, puis soumettre `outputs/cache/ticker_candidates.csv` à la validation.
