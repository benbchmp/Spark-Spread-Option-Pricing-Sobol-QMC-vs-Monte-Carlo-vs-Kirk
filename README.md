# Spark Spread Option Pricing: Sobol QMC vs Monte Carlo vs Kirk

## Overview

This project prices a strip of 36 monthly call options on the German spark spread
`max(P − H·G − K, 0)` (German baseload power vs Dutch TTF gas, heat rate H = 2, K = 3 €/MWh)
and compares three methods:

- **Monte Carlo** (with and without antithetic variates),
- **Randomized quasi-Monte Carlo** with scrambled Sobol sequences, with and without a **Brownian bridge**,
- **Kirk's approximation** (closed form).

Questions: (Q1) strip price; (Q2) number of scenarios to reach RMSE ≤ 0.05 €/MWh for MC vs QMC;
(Q3) validity domain of Kirk as a function of strike, correlation and maturity.

## Methodology

- **Model**: log-price = deterministic seasonality + one Ornstein–Uhlenbeck factor per commodity, correlated
  Brownian motions (ρ). Exact OU simulation on a weekly grid (156 steps). Mean level anchored on forward prices
  (Cal forwards × historical monthly profile) so that E[S_t] = F(t).
- **Calibration**: deseasonalisation (annual harmonics + weekday dummies for power), AR(1) on residuals →
  κ, σ, ρ (historical measure).
- **Kirk**: per month, with OU effective variances and effective correlation.
- **QMC**: `scipy.stats.qmc.Sobol` (scrambled), hand-coded Brownian bridge with interleaved dimension ordering.
- **Convergence**: reference = QMC 2^21 paths (4 scrambles); N = 2^8 … 2^18, 20 repetitions; RMSE, log-log slope, CPU time.

## Data

Sourced from Bloomberg (Desktop API `blpapi` or BDH Excel export): EPEX German day-ahead baseload, TTF day-ahead,
EEX German power and ICE Endex TTF Cal forwards, €STR and EUR swap curve, optionally EUA.
**Raw Bloomberg data is not distributed in this repository** (licence). Tickers are listed in
`data/bloomberg_tickers.csv`; only aggregated results are published.

## Results

| Quantity | Value |
|---|---|
| κ_P / κ_G (1/yr) | XXX / XXX |
| σ_P / σ_G | XXX / XXX |
| ρ | XXX |
| Strip price — Kirk (€/MWh) | XXX |
| Strip price — reference QMC (€/MWh) | XXX |
| N for RMSE ≤ 0.05 — MC / MC antithetic / QMC / QMC + bridge | XXX / XXX / XXX / XXX |
| Log-log slope — MC / QMC + bridge | XXX / XXX |
| Max Kirk error (K, ρ, T grid) | XXX |

## Repository structure

```
CLAUDE.md            project guidelines
PROGRESS.md          progress log
config.yaml          all parameters
data/                bloomberg_tickers.csv, bdh_template.xlsx (raw/ and processed/ are git-ignored)
src/                 bbg, data_loader, seasonality, calibration, models, kirk, mc, qmc,
                     brownian_bridge, payoff, convergence
notebooks/           01_data → 05_sensitivities
tests/               pytest suite (synthetic data, no Bloomberg dependency)
outputs/figures/     PNG figures (300 dpi)
outputs/tables/      CSV result tables
report/              final report
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install numpy pandas scipy statsmodels matplotlib pyyaml openpyxl pytest jupyter
# blpapi is distributed by Bloomberg, not PyPI:
pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi
pytest
jupyter notebook notebooks/
```

Data extraction requires a running, logged-in Bloomberg Terminal (Desktop API on `localhost:8194`).
Without API access, use `data/bdh_template.xlsx` in Excel with the Bloomberg add-in and export the CSVs to `data/raw/`.

## Limitations

- Volatility and mean reversion are historical (not risk-neutral / implied).
- No jumps or spikes in the power price process.
- No plant operational constraints (start-up costs, minimum run time).
- Sobol efficiency degrades with high effective dimension.
- Spark spread without CO₂ cost.
