# Spark Spread Option Pricing: Sobol QMC vs Monte Carlo vs Kirk

## Overview

Prices options on the German spark spread `F_P − H·F_G − K` (EEX German baseload power forwards vs ICE TTF gas
futures, heat rate H = 2.11, K = 20 €/MWh) over 24 delivery months (Dec 2026 → Nov 2028), valued on 2026-11-10:

- a **strip of 24 monthly options** `Σ DF(T_i) max(SS_i − K, 0)`;
- an **Asian call / put** on the average of the 24 monthly spreads.

Methods compared: **Monte Carlo** (plain and antithetic), **randomized QMC** (scrambled Sobol, with and without a
**Brownian bridge**) and **Kirk's approximation**. Questions: (Q1) prices; (Q2) number of scenarios for
RMSE ≤ 0.05 €/MWh, MC vs QMC; (Q3) validity domain of Kirk in strike, correlation and maturity.

Full write-up (French): [`report/report.pdf`](report/report.pdf).

## Methodology

- **Model**: each of the 48 monthly contracts is a martingale, `dF/F = σ sqrt(v) dW`, correlated by the 48×48
  matrix of daily log-returns; one CIR variance factor per market (two-factor Heston, team note v3).
  ξ = 0 gives a multi-contract **Black-76** model, simulated exactly on the 24 fixing dates (dimension 1 152).
  Heston uses the daily scheme (22 steps per month, full truncation, dimension 14 256).
- **Discounting**: €STR OIS bootstrap, log-linear discount factors.
- **Kirk**: per month with Black-76 inputs; exact reference by Gauss–Hermite quadrature for Q3.
- **Convergence**: R independent repetitions per N, RMSE vs a high-precision reference with a disjoint seed,
  log-log slope, N and CPU time to reach the target.
- κ, ξ estimated from weekly realised variance (indicative only); base case uses the team's values.

## Data

Bloomberg extraction shared by the team (`SS-OP-Datas.xlsx`: forward curves, 258 daily closes, 260-day historical
vols, €STR OIS curve). **Raw Bloomberg data is not distributed in this repository** (licence): the workbook goes
in `data/raw/` (git-ignored); only aggregated results are published. The previous OU spot-price engine is archived
under tag `v0-ou-spot`.

## Results

<!-- results:start -->
| Quantity | Value |
|---|---|
| Strip — Black-76 QMC + bridge (€) | 219.272 ± 0.059 |
| Strip — Kirk (€) | 221.210 |
| Strip — Heston (€) | 220.114 ± 0.431 |
| Asian call — Black-76 / Heston (€) | 4.343 / 4.379 |
| Asian put — Black-76 / Heston (€) | 21.257 / 21.313 |
| Log-log slope, strip — black76 | MC -0.52 / MC anti -0.51 / QMC -0.66 / QMC+bridge -0.61 |
| N for RMSE ≤ 0.05, strip — black76 | MC 14,206,161 (extrap.) / MC anti 12,029,626 (extrap.) / QMC 452,704 (extrap.) / QMC+bridge 323,942 (extrap.) |
| Log-log slope, asian_call — black76 | MC -0.57 / MC anti -0.51 / QMC -0.69 / QMC+bridge -0.61 |
| N for RMSE ≤ 0.05, asian_call — black76 | MC 33,268 / MC anti 25,403 / QMC 5,725 / QMC+bridge 3,675 |
| Log-log slope, strip — heston | MC -0.37 / QMC -0.48 |
| N for RMSE ≤ 0.05, strip — heston | MC 606,868,393 (extrap.) / QMC 10,578,891 (extrap.) |
| Log-log slope, asian_call — heston | MC -0.33 / QMC -0.50 |
| N for RMSE ≤ 0.05, asian_call — heston | MC 185,135 (extrap.) / QMC 13,183 (extrap.) |
| Max Kirk error (K, ρ, T grid) | +2.29% (K = 20, ρ = 0.9, T = 0.25) |
<!-- results:end -->

"extrap." = log-log line extended beyond the largest N tested (2^16 Black-76, 2^12 Heston). Heston extrapolations are
unreliable: the reference standard error is close to the measured RMSE, which flattens the slopes.
Drive v3 check: Black-76 call and Heston put reproduced within tolerance; Heston call off by 0.056 €, about
1.3 combined standard errors (scramble noise in dimension 14 256).

## Repository structure

```
CLAUDE.md, PROGRESS.md   project guidelines and log
config.yaml              all parameters
docs/superpowers/        design spec and implementation plan
src/                     market_data, curves, correlation, market, brownian_bridge, forward_model, products,
                         kirk, pricer, mc, qmc, heston_calibration, figures, run_pricing, convergence,
                         run_sensitivities, build_notebooks, build_report
notebooks/               01_data → 05_sensitivities (thin wrappers over src/)
tests/                   pytest suite (synthetic data only)
outputs/figures/         PNG figures (300 dpi)
outputs/tables/          CSV result tables
report/                  report.html / report.pdf
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (source .venv/bin/activate elsewhere)
pip install -r requirements.txt
pytest
python -m src.run_pricing         # Q1  (needs data/raw/SS-OP-Datas.xlsx)
python -m src.convergence all     # Q2
python -m src.run_sensitivities   # Q3 + Heston sensitivity
python -m src.build_report        # report/report.pdf (headless Chrome) + this Results section
```

## Limitations

- Historical (P-measure) volatilities, not implied; κ, ξ not identifiable on one year of data.
- History levels inconsistent with the forward curve: history used only through returns.
- 260-day annualised vols applied on ACT/365 time (team convention).
- No jumps or spikes, no plant constraints, no CO₂ cost.
- QMC loses most of its advantage in the 14 256-dimensional Heston simulation without a bridge.
