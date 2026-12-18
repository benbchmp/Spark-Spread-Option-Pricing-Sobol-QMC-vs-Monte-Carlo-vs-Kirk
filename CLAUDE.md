# CLAUDE.md — Project guidelines

> Read this file AND `PROGRESS.md` at the start of every session.
> Language: answer Ben in French; code, identifiers and file names in English.

---

## 1. Objective and research questions

Price options on the **German spark spread** (no CO₂ cost), German baseload power forwards (EEX) vs TTF gas
futures (ICE), with several methods, and compare accuracy, convergence speed and CPU time:

- classical Monte Carlo (MC), with and without antithetic variates;
- randomized quasi-Monte Carlo (QMC) with scrambled Sobol, with and without Brownian bridge;
- Kirk's closed-form approximation (strip only).

Since 2026-12-18 (no Bloomberg access): forward-curve model of the team Drive (note v3) on the workbook
`SS-OP-Datas.xlsx`. Spec: `docs/superpowers/specs/2026-12-18-forward-model-design.md`. The old OU spot engine
is archived under tag `v0-ou-spot`.

- **Q1**: price of a strip of 24 monthly spark spread options and of an Asian call/put on the average spread.
- **Q2**: number of scenarios needed for RMSE ≤ 0.05 €/MWh, MC vs QMC (with and without bridge).
- **Q3**: validity domain of Kirk: error as a function of K, ρ, T.

## 2. Product

- 24 delivery months Dec 2026 → Nov 2028; heat rate H = 2.11; default strike K = 20 €/MWh (`product:` in config).
- Monthly spread SS_i = F_P,i(T_i) − H·F_G,i(T_i), fixing T_i = last business day before the delivery month (ACT/365).
- Strip: Σ_i DF(T_i) max(SS_i − K, 0). Asian: DF(T_24) max(mean_i SS_i − K, 0) and the put.
- Valuation date = last history date (2026-11-10). Discounting: €STR OIS bootstrap, log-linear DF.

## 3. Model

```
dF_a / F_a = σ_a sqrt(v_c(a)) dW_a,   d<W_a, W_b> = R_ab dt   (R: 48×48 from daily log-returns)
dv_c = κ_c (1 − v_c) dt + ξ_c sqrt(v_c) dZ_c,  v_c(0) = 1,  c ∈ {P, G}
```

- Black-76 = ξ = 0: exact simulation on the 24 fixing dates (W = L·B), dimension 1 152, optional bridge.
- Heston: Drive daily scheme (22 steps per fixing interval, full truncation, per-month Cholesky of the
  augmented [Z_P, Z_G, alive contracts] matrix), dimension 14 256, no bridge.
- σ_a: workbook 260-day historical vols (P-measure; applied on ACT/365 time — stated limitation).

## 4. Calibration

- R from the 257 daily log-returns of the 48 contracts; PD check (repair by eigenvalue floor if needed).
- Workbook history levels are inconsistent with the forward curve: history used ONLY through returns (decision D2).
- κ, ξ: moment estimator on weekly realised variance (`src/heston_calibration.py`), reported as indicative
  only (not identifiable on one year). Base case = Drive values κ = (2, 1.5), ξ = (0.8, 0.6).

## 5. Kirk

Per month i (Black-76 inputs): total variances σ_P,i² T_i, σ_G,i² T_i, ρ_i = R[P_i, G_i], DF(T_i).
`F2 = H·F_G + K`, `w = H·F_G/F2`, `σ_K² = v_P − 2ρ sqrt(v_P v_G) w + v_G w²`, Black on F_P / F2.
K = 0 must reduce to Margrabe. Exact reference for Q3: Gauss–Hermite quadrature conditional on gas.

## 6. Monte Carlo

- `numpy.random.default_rng(seed)`, seed from config.
- Versions with and without antithetic variates (pairs Z / −Z; N counts paths including antithetics).
- Report price ± standard error (antithetic: SE computed on pair averages).

## 7. Quasi-Monte Carlo

- `scipy.stats.qmc.Sobol(d, scramble=True, seed=...)`, `d` = 1 152 (Black-76) or 14 256 (Heston).
- N must be a power of 2 → raise `ValueError` otherwise (use `random_base2(m)`).
- Normal shocks via `scipy.special.ndtri` (clip u to (ε, 1−ε)).
- **Brownian bridge** coded by hand (`src/brownian_bridge.py`) on the non-uniform fixing grid: order = terminal,
  mid, quarters, … for each of the 48 components, ordered level by level (coordinates 0–47 = terminals, 48–95 = mids, …).
- Correlation applied after the bridge: W = L·B (Cholesky of R). Black-76 only.
- Also run QMC **without bridge** (sequential construction) for comparison.
- Randomized QMC error estimated from independent scrambles.

## 8. Convergence protocol

- Reference: QMC + bridge 2^19 × 4 scrambles (Black-76), QMC 2^15 × 4 (Heston), disjoint seed.
- Black-76: N = 2^8 … 2^16, R = 10; Heston: N = 2^7 … 2^12, R = 8 (reduced for the 2026-12-18 deadline; configurable).
- Metrics: RMSE vs reference, log-log slope (expected ≈ −0.5 MC, closer to −1 QMC), N for RMSE ≤ 0.05 €/MWh,
  CPU time (`time.perf_counter`), work-normalised error (RMSE × time).
- Methods: MC, MC antithetic, QMC no-bridge, QMC bridge.

## 9. Sensitivities

- Kirk vs exact quadrature: K ∈ {0, 3, 10, 20}; ρ ∈ {0.3, 0.5, 0.7, 0.9}; T ∈ {0.25, 1, 2} years.
- Heston: ξ × {0, 0.5, 1, 2}, κ × {0.5, 1, 2}.

## 10. Data

| Sheet of `SS-OP-Datas.xlsx` | Content | Use |
|---|---|---|
| GER-P-FWD | EEX DE baseload monthly fair values (`ELGBM <M><YY> BCFV Index`) | F_P,i(0) |
| GER-G-FWD | ICE TTF monthly futures (`LFT<M><Y> Comdty`, LastTrade / Close) | F_G,i(0) |
| GER-P&G-HP | 258 daily closes of the 48 contracts | returns → R, κ/ξ |
| GER-P&G-HVG | 260-day historical vols (%) | σ_a |
| EUR-ESTR-OIS | €STR OIS par rates 1W → 50Y (%) | discount curve |

Rules:

- **Bloomberg data is NEVER pushed to GitHub** (licence): `data/raw/`, `data/processed/`, Excel files with data are git-ignored.
  Only scripts and aggregated results (figures, tables) are versioned; raw quotes go to `outputs/cache/` (ignored).
- Never invent a ticker.

## 11. Code conventions

- Simple, readable code; short functions with docstrings and type hints.
- No hard-coded parameters: everything in `config.yaml`.
- Fixed seeds; numpy vectorisation (no Python loop over paths).
- Figures: PNG, 300 dpi, `outputs/figures/<explicit_name>.png`. Tables: CSV in `outputs/tables/`.

## 12. Mandatory tests (pytest, synthetic data only — never the workbook)

1. Kirk with K = 0 equals Margrabe (and quadrature equals Margrabe).
2. MC ≈ Kirk within ±3 standard errors when K = 0 (Black-76).
3. Martingale: E[F_a(T_a)] = F_a(0) (Black-76 and Heston).
4. σ → 0 gives the intrinsic payoff.
5. Brownian bridge reproduces Var[W_t] = t and Cov = min(s, t) on a non-uniform grid.
6. Sobol with N not a power of 2 raises an error.
7. Heston with ξ = 0 equals Black-76; mean of v ≈ 1.
8. Asian put-call parity; OIS bootstrap reprices par swaps; ticker parsing; correlation repair.

## 13. Git workflow

- One commit per finished sub-task; conventional messages (`feat:`, `fix:`, `data:`, `docs:`, `test:`, `chore:`).
- Push to `main` on `https://github.com/benbchmp/Spark-Spread-Option-Pricing-Sobol-QMC-vs-Monte-Carlo-vs-Kirk.git` after each validated step.
- Never force-push. Never commit raw data.
- Update `PROGRESS.md` before every commit.

## 14. Working rules

- Re-read CLAUDE.md and PROGRESS.md at session start.
- Propose a plan before any non-trivial step and wait for Ben's OK.
- Do not move to the next step without validation.
- When in doubt about a financial assumption, ask Ben instead of assuming.
- Flag any divergence between results and theoretical expectations.

## 15. Final deliverables

- Reproducible notebooks (01 → 05), thin wrappers over `src/` entry points.
- Report (`report/report.pdf`, built by `python -m src.build_report`).
- Figures: (1) market context; (2) forward curves and simulated spreads; (3) log-log convergence;
  (4) time to accuracy; (5) Kirk error vs K and ρ.
- README with numerical results.

## 16. Limitations to document

- Historical (P-measure) volatility, not implied; κ, ξ not identifiable on one year.
- History / forward-curve level inconsistency (D2); 260-day vs ACT/365 time.
- No jumps / spikes; no plant constraints; no CO₂ cost.
- Sobol loses efficiency in high dimension (Heston: 14 256, no bridge).
