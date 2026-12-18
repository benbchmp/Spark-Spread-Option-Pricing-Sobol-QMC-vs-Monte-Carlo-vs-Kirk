# Forward-curve model on the SS-OP-Datas workbook — Design

Date: 2026-12-18. Status: validated with Ben during brainstorming (answers C, C, A, B, C, B).

## 1. Why

Bloomberg is no longer available. The spot-OU calibration plan (`plans/2026-12-09-calibration.md`) needed
2017→2026 daily spot series that we do not have; it is **abandoned**. A teammate's workbook
`SS-OP-Datas.xlsx` (Drive folder "Project 8") and pricer (`main.py`, `functions.py`, methodology note
v3) provide everything needed for a **forward-curve model**. We merge both works: the Drive model and data,
the repo's comparison framework (MC, antithetic MC, scrambled Sobol QMC ± Brownian bridge, Kirk,
convergence protocol, tests).

## 2. Decisions (Ben, 2026-12-18)

| # | Topic | Decision |
|---|---|---|
| D1 | Scope | One project: Drive forward model + repo comparison protocol, two products (strip + Asian). |
| D2 | Data dating | Use the workbook's forward curves and vols, valuation date = last history date 2026-11-10. History used **only through log-returns** (its levels are inconsistent with the curve: first row ≈ 0.97–0.99 × curve, last row 0.35–0.80 ×; ordering unknown). Stated as an assumption in PROGRESS.md and the report. |
| D3 | Product | Heat rate 2.11, 24 delivery months Dec 2026 → Nov 2028, default strike K = 20 for both products; Kirk grid K ∈ {0, 3, 10, 20}. No `input()`: strike in `config.yaml`. |
| D4 | Model | One engine: Heston/CIR two-factor stochastic volatility (Drive). Black-76 = same engine with ξ = 0. Heston with **estimated κ, ξ** is the pricing model for Q1; Black-76 is the frame for Q2/Q3; convergence is also reported under Heston. |
| D5 | Existing code | Keep generic parts (Kirk/Margrabe, bridge, Sobol, MC, convergence, tests). Replace the OU spot model. Archive OU + Bloomberg code under git tag `v0-ou-spot` and remove it from `main`. Keep `outputs/figures/fig1_series_seasonality.png` and `outputs/tables/data_quality_summary.csv` as market context. |
| D6 | Report | New LaTeX report in `report/` (10–15 pages) reusing the structure and explanations of the Drive note v3; numbers come from generated CSV; compiled with Tectonic (installation to be approved by Ben). |

## 3. Data (`SS-OP-Datas.xlsx`, never committed: `data/raw/`)

| Sheet | Content | Use |
|---|---|---|
| `GER-P-FWD` | EEX DE baseload monthly fair values (`ELGBM <M><YY> BCFV Index`, column `Fair Value`) | F_P,i(0) |
| `GER-G-FWD` | ICE TTF monthly futures (`LFT<M><Y> Comdty`, `LastTrade`, fallback `Close`) | F_G,i(0) |
| `GER-P&G-HP` | 258 daily closes of the 48 contracts | log-returns → R, Heston calibration |
| `GER-P&G-HVG` | 260-day historical vol (%) per contract | σ_a,0 |
| `EUR-ESTR-OIS` | €STR OIS par rates 1W → 50Y (%) | discount curve |

Fixing date of month i = last business day before the delivery month; T_i ACT/365 from 2026-11-10;
payment at T_i (strip) or T_24 (Asian). Discounting: Drive bootstrap (ACT/360, annual fixed legs beyond 1Y,
log-linear DF). Known inconsistency, stated: vols are annualised on 260 trading days but applied on ACT/365
time.

## 4. Model

For contract a (24 power, 24 gas), factor c(a) ∈ {P, G}:

```
dF_a / F_a = σ_a,0 sqrt(v_c(a)) dW_a        d<W_a, W_b> = R_ab dt   (R: 48×48 from daily log-returns)
dv_c = κ_c (1 − v_c) dt + ξ_c sqrt(v_c) dZ_c,   v_c(0) = 1,   corr(Z_P, Z_G) = ρ_vol,  corr(Z_c, W_a) = ℓ_c
```

ρ_vol = ℓ_P = ℓ_G = 0 by default (config). Contracts are frozen at their fixing.

**Simulation schemes**

- **Black-76 (ξ = 0): exact, one step per fixing interval** (24 steps). All 48 independent Brownian
  components B are built on the non-uniform grid {T_1..T_24}; increments are correlated with the full
  48×48 Cholesky factor (dW = L dB; increments of fixed contracts are ignored — the alive sub-block has
  the right correlation). Sobol dimension 48 × 24 = 1 152. **Bridge**: per component on the
  non-uniform grid, coordinates ordered level by level across components (terminal of all 48, then mid
  points of all 48, ...), so the leading Sobol coordinates carry the coarse structure.
- **Heston: daily scheme of the Drive** (22 steps per fixing interval, full truncation on v, exact log
  step given v, per-month Cholesky of the alive block of the 50×50 augmented matrix, dimension 14 256).
  QMC without bridge only (dimension and memory).

**Heston calibration (`heston_calibration.py`).** For each market, front contract (Dec 2026) daily
log-returns; 20-day rolling realised variance, normalised by its mean → v̂_t; AR(1) on v̂ sampled every
5 trading days: `v̂_{t+Δ} = a + b v̂_t + ε`, Δ = 5/260 y. κ = −ln b / Δ, ξ = sd(ε)·sqrt(2κ/(1 − b²))
(CIR around θ = 1, conditional variance evaluated at v = 1). Standard errors: delta method on b,
ξ/sqrt(2n). b ∉ (0, 1) → `ValueError`; config may override (`heston.kappa`, `heston.xi`: `estimated` or a
number). Stated limits: one year of data, measurement noise in realised variance inflates ξ.

## 5. Products and benchmarks

- **Strip**: Σ_i DF(T_i) max(F_P,i(T_i) − H F_G,i(T_i) − K, 0). Benchmark: Kirk per month with
  F_P,i(0), F_G,i(0), total variances σ²_P,i T_i, σ²_G,i T_i, ρ_i = R[P_i, G_i]; Margrabe when K = 0.
- **Asian**: DF(T_24) max(mean_i SS_i − K, 0) and put. No closed form. Check: put-call parity
  Call − Put = DF(T_24)(mean_i SS_i(0) − K).
- **Exact single-option reference for Q3**: two-asset lognormal spread option priced by Gauss–Hermite
  quadrature conditional on G (1-D integral of a Black formula), accurate to ~1e-10; equals Margrabe at
  K = 0.

## 6. Research questions → outputs

| Q | Content | Model | Output |
|---|---|---|---|
| Q1 | Prices: strip (24 options) and Asian call/put, K = 20; Black-76 vs Heston (estimated κ, ξ) vs Heston (Drive placeholders); Kirk strip | both | `pricing_summary.csv`, fig. 2 (forward curves + spread), fig. 2b (simulated paths) |
| Q2 | RMSE vs N (2^8 … 2^18, R = 20) for MC, MC antithetic, QMC, QMC + bridge on both products; slope, N for RMSE ≤ 0.05, CPU time | Black-76 | `convergence_*.csv`, fig. 3 (log-log), fig. 4 (time to accuracy) |
| Q2b | Same, MC vs QMC, N = 2^8 … 2^14, R = 10 | Heston | `convergence_heston_*.csv`, fig. 3b |
| Q3 | Kirk error (abs, rel) vs quadrature over K × ρ ∈ {0.3, 0.5, 0.7, 0.9} × T ∈ {0.25, 1, 2} on a representative month (Dec 2027), plus Kirk vs simulated strip per month | Black-76 | `kirk_validity.csv`, fig. 5 |
| — | Sensitivity of Asian price to ξ_P, ξ_G (×{0, 0.5, 1, 2}) and κ (×{0.5, 1, 2}) | Heston | `heston_sensitivity.csv` |

Reference for Q2: QMC + bridge, 2^20 paths × 4 scrambles (config), seed disjoint from repetitions.
Reference for Q2b: QMC 2^16 × 8 scrambles. Control value: Drive results (Heston placeholders, K = 20, seed 42,
2^16): call 4.4407, put 21.3114 — our Heston must match within its scramble noise (±0.05 call, ±0.25 put);
Black-76 call ≈ 4.348.

## 7. Code layout

`src/market_data.py` (workbook loader + checks), `src/contracts.py` (contract table),
`src/curves.py` (OIS), `src/correlation.py` (returns, R, PD check/repair, augmented matrix, per-month
Cholesky), `src/heston_calibration.py`, `src/forward_model.py` (Black-76 exact and Heston daily
simulation), `src/products.py` (strip, Asian, Kirk strip, quadrature), `src/kirk.py` (OU helpers
removed), `src/brownian_bridge.py` (non-uniform grid), `src/mc.py`, `src/qmc.py`, `src/convergence.py`
(generic over a `Pricer`), `src/run_pricing.py`, `src/run_sensitivities.py`, `src/figures.py`.
Removed from `main`: `models.py`, `payoff.py`, `synthetic.py`, `calibration.py`, `seasonality.py`,
`bbg.py`, `search_tickers.py`, `make_bdh_template.py`, `data_loader.py`, `data_quality.py`,
`data/bdh_template.xlsx`, `data/bloomberg_tickers.csv` and their tests (tag `v0-ou-spot`).
All parameters in `config.yaml`. Notebooks 01–05 are thin wrappers over `src/` (executed with nbconvert;
JupyterLab is not installed because of Windows long paths).

## 8. Tests (synthetic data only, never the workbook)

1. Kirk K = 0 equals Margrabe; quadrature K = 0 equals Margrabe; Kirk vs quadrature small for K small.
2. Black-76 MC strip ≈ Kirk strip within 3 SE at K = 0 (= Margrabe, exact).
3. Martingale: E[F_a(T_a)] = F_a(0) within 3 SE (Black-76 and Heston).
4. σ → 0 gives the intrinsic payoff (strip and Asian).
5. Bridge on a non-uniform grid reproduces Var[W_t] = t and Cov[W_s, W_t] = min(s, t).
6. Sobol with N not a power of 2 raises `ValueError`.
7. Heston with ξ = 0 (daily) equals Black-76 (exact) within 3 SE; mean of v(T) ≈ 1.
8. Asian put-call parity holds pathwise to 1e-10.
9. OIS bootstrap reprices the 1Y–5Y par swaps; DF(0) = 1.
10. Ticker parsing (`ELGBM Z26 BCFV Index`, `LFTZ6 Comdty`) and fixing dates.
11. PD repair returns a unit-diagonal PD matrix; per-month Cholesky blocks reproduce sub-matrices.
12. Heston calibration recovers κ, ξ of a simulated CIR within 3 SE.

## 9. Deliverables

Notebooks 01–05; figures 1–5 (+2b, 3b) in `outputs/figures/`; tables in `outputs/tables/`; LaTeX report
`report/report.pdf`; README with numerical results; CLAUDE.md and PROGRESS.md updated to the new model.

## 10. Limitations (report)

Historical (260-day) vols, not implied; κ, ξ from one year of realised variance; history/curve level
inconsistency (D2); no jumps/spikes; no plant constraints; no CO₂; 260-day vs ACT/365 time; QMC
efficiency lost at dimension 14 256 (Heston); full-truncation Euler bias (checked by halving the step).
