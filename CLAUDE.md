# CLAUDE.md — Project guidelines

> Read this file AND `PROGRESS.md` at the start of every session.
> Language: answer Ben in French; code, identifiers and file names in English.

---

## 1. Objective and research questions

Price a long-dated option on the **German spark spread** (no CO₂ cost) (German baseload power vs TTF gas)
with three methods and compare accuracy, convergence speed and CPU time:

- classical Monte Carlo (MC), with and without antithetic variates;
- randomized quasi-Monte Carlo (QMC) with scrambled Sobol, with and without Brownian bridge;
- Kirk's closed-form approximation.

Research questions:

- **Q1**: price of a strip of 36 monthly spark spread options.
- **Q2**: number of scenarios needed for RMSE ≤ 0.05 €/MWh, MC vs QMC (with and without bridge).
- **Q3**: validity domain of Kirk: error as a function of K, ρ, T.

## 2. Product

- Monthly payoff: `max(P_m − H·G_m − K, 0)` with `H = 2` (heat rate, MWh_gas/MWh_el), `K = 3 €/MWh`.
- 36 consecutive monthly options, starting the month after the valuation date.
- `P_m`, `G_m`: monthly average of simulated spot (weekly grid points falling in month m) — **to be confirmed
  by Ben** (alternative: spot at end of month m). Units: €/MWh for both.
- Valuation date = last available data date.
- Discounting with the €STR / EUR swap curve (log-linear interpolation of discount factors), payment at end of month m.
- All numbers in `config.yaml` (`product:` section).

## 3. Model

For each commodity i ∈ {P, G}:

```
ln S_i(t) = f_i(t) + X_i(t)
dX_i = −κ_i X_i dt + σ_i dW_i,     d⟨W_P, W_G⟩ = ρ dt
```

- `f_i(t)`: deterministic seasonality + level.
- `X_i`: Ornstein–Uhlenbeck factor (equivalently `d ln S = κ(θ(t) − ln S)dt + σ dW`).
- **Exact OU simulation** (no Euler):
  `X(t+Δ) = X(t)·e^{−κΔ} + σ·sqrt((1−e^{−2κΔ})/(2κ))·Z`, with correlated Z built from the exact
  conditional covariance `ρσ_Pσ_G(1−e^{−(κ_P+κ_G)Δ})/(κ_P+κ_G)`.
- Weekly grid, 156 steps (`model.n_steps`, configurable).
- **Forward anchoring**: θ(t) / f_i(t) chosen deterministically so that `E[S_i(t)] = F_i(month(t))`, i.e.
  `f_i(t) = ln F_i(m) − ½·Var[X_i(t)]` (with X(0) = current deviation, its mean term included).
  Monthly forward `F_i(m)` = Cal-year forward × historical monthly seasonal profile normalised to mean 1 within each year.
- **Volatility σ and mean reversion κ are HISTORICAL (P-measure), not implied.** Only the level is
  risk-neutral (anchored on forwards). This is a stated limitation.

## 4. Calibration

- Daily data, 5–8 years (target 2017 → today).
- Deseasonalise ln S: constant + annual harmonics (`model.harmonics`) + linear trend (optional) +
  day-of-week dummies for power (weekends/holidays).
- AR(1) on the residual: `x_{t+1} = a + b·x_t + ε` → `κ = −ln(b)/dt`,
  `σ = sd(ε)·sqrt(2κ/(1−b²))` (exact OU mapping), `dt = 1/365` (calendar days, configurable).
- ρ = correlation of the AR(1) residuals ε_P, ε_G on common dates.
- **Negative power prices**: log is undefined. Default treatment (`data.negative_power_prices`):
  `keep_and_shift` — model ln(P + c) with c > |min P| documented in config; alternative `filter`
  (drop days with P ≤ 0) — report the share of removed days. The choice must be logged in PROGRESS.md
  "Décisions prises" and validated by Ben.
- Report κ, half-life ln2/κ, σ, ρ with standard errors.

## 5. Kirk

Per month m with maturity T_m:

- Effective variances: `v_i = σ_i²(1 − e^{−2κ_i T})/(2κ_i)`.
- Effective covariance: `c = ρσ_Pσ_G(1 − e^{−(κ_P+κ_G)T})/(κ_P+κ_G)`; effective correlation
  `ρ_eff = c / sqrt(v_P v_G)`.
- Kirk: `F2' = H·F_G + K`, `w = H·F_G/F2'`,
  `σ_K² = v_P − 2ρ_eff·sqrt(v_P v_G)·w + v_G·w²` (total variance, no extra T),
  `d1 = [ln(F_P/F2') + ½σ_K²]/σ_K`, `d2 = d1 − σ_K`,
  `price = DF·[F_P N(d1) − F2' N(d2)]`.
- K = 0 must reduce to Margrabe.

## 6. Monte Carlo

- `numpy.random.default_rng(seed)`, seed from config.
- Versions with and without antithetic variates (pairs Z / −Z; N counts paths including antithetics).
- Report price ± standard error (antithetic: SE computed on pair averages).

## 7. Quasi-Monte Carlo

- `scipy.stats.qmc.Sobol(d, scramble=True, seed=...)`, `d = 2 × n_steps`.
- N must be a power of 2 → raise `ValueError` otherwise (use `random_base2(m)`).
- Normal shocks via `scipy.stats.norm.ppf` (clip u to (ε, 1−ε)).
- **Brownian bridge** coded by hand (`src/brownian_bridge.py`): order = terminal, mid, quarters, … for each
  factor, **interleaved**: Sobol coordinate 0 → terminal of P, 1 → terminal of G, 2 → mid of P, 3 → mid of G, …
- Correlation applied to the Brownian increments after the bridge (Cholesky on (P, G)).
- Also run QMC **without bridge** (sequential construction) for comparison.
- Randomized QMC error estimated from independent scrambles.

## 8. Convergence protocol

- Reference price: QMC + bridge, 2^21 paths, mean of 4 independent scrambles.
- N = 2^8 … 2^18; R = 20 independent repetitions (MC seeds / QMC scrambles).
- Metrics: RMSE vs reference, log-log slope (expected ≈ −0.5 MC, closer to −1 QMC), N for RMSE ≤ 0.05 €/MWh,
  CPU time (`time.perf_counter`), work-normalised error (RMSE × time).
- Methods: MC, MC antithetic, QMC no-bridge, QMC bridge.

## 9. Sensitivities

- K ∈ {0, 3, 10, 20}; ρ ∈ {0.3, 0.5, 0.7, 0.9}; T ∈ {1, 3, 5} years; κ_P × {0.5, 1, 2}.
- For each: Kirk vs reference (QMC bridge) error, absolute and relative.

## 10. Data

| Data | Use | Bloomberg ticker | Field | Freq | Period | Status |
|---|---|---|---|---|---|---|
| German power day-ahead baseload (EPEX auction) | calibration κ_P, σ_P, seasonality | LPXBHRBS Index | PX_LAST | daily | 2017→today | VALIDATED |
| TTF day-ahead / spot | calibration κ_G, σ_G, ρ | EEDATTF1 Index | PX_LAST | daily | 2017→today | VALIDATED |
| DE power Cal+1, Cal+2, Cal+3 (EEX) | forward level | ELGBYR1/2/3 Index (rolling) | PX_LAST | daily | 2017→today | VALIDATED |
| TTF Cal+1, Cal+2, Cal+3 (ICE Endex) | forward level | TTFGCY1/2/3 Index (rolling) | PX_LAST | daily | 2017→today | VALIDATED |
| €STR overnight | discounting (short end) | ESTRON Index | PX_LAST | daily | 2019-10→today | VALIDATED |
| EUR swap curve (€STR OIS 1Y–5Y) | discounting | EESWE1…5 Curncy (series eur_ois_1y…5y) | PX_LAST | daily | 2019-10→today | VALIDATED |
| EUA Dec (optional) | context / clean spread | TBD | PX_LAST | daily | 2017→today | À CONFIRMER |

Rules:

- **Never invent a ticker.** Every ticker is found via `//blp/instruments` (`instrumentListRequest`) or
  validated with reference fields (NAME, SECURITY_DES, EXCH_CODE, CRNCY, FUT_CONT_SIZE, …), then marked
  "À CONFIRMER" until Ben validates it. The source of truth is `data/bloomberg_tickers.csv`.
- Prefer TTF day-ahead/spot over a generic front-month future (roll jumps).
- **Bloomberg data is NEVER pushed to GitHub** (licence): `data/raw/`, `data/processed/`, Excel files with data are git-ignored.
  Only extraction scripts, ticker list, and aggregated results (figures, tables) are versioned.
- Each series is downloaded once per day; if today's CSV exists in `data/raw/`, do not re-download (quotas).
- Fallback (mode B) when the API is down: `data/bdh_template.xlsx` with BDH formulas, manual CSV export to `data/raw/`.

## 11. Code conventions

- Simple, readable code; short functions with docstrings and type hints.
- No hard-coded parameters: everything in `config.yaml`.
- Fixed seeds; numpy vectorisation (no Python loop over paths).
- Figures: PNG, 300 dpi, `outputs/figures/<explicit_name>.png`. Tables: CSV in `outputs/tables/`.

## 12. Mandatory tests (pytest, never depend on Bloomberg — synthetic data only)

1. Kirk with K = 0 equals Margrabe.
2. MC ≈ Kirk within ±3 standard errors when K = 0.
3. Simulated OU mean equals the analytical mean.
4. σ → 0 gives the intrinsic payoff.
5. Brownian bridge reproduces Var[W_t] = t at every date.
6. Sobol with N not a power of 2 raises an error.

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

- Reproducible notebooks (01 → 05).
- Report, 10–15 pages (`report/`).
- 5 key figures: (1) series and seasonality; (2) simulated paths; (3) log-log convergence MC / QMC no-bridge /
  QMC bridge; (4) time to reach a given accuracy; (5) Kirk error vs K and ρ.
- README with numerical results.

## 16. Limitations to document

- Historical (P-measure) volatility and mean reversion, not risk-neutral/implied.
- No jumps / spikes on power.
- No plant technical constraints (start-up costs, minimum run time, ramping).
- Sobol loses efficiency when the effective dimension is high (bridge mitigates, does not remove).
- No CO₂ cost (dark/clean spread) unless EUA is added.
