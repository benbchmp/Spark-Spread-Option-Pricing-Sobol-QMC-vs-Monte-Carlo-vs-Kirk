# Forward-curve model (SS-OP-Datas) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Bloomberg/OU spot engine with the Drive multi-contract forward model (Black-76 and Heston/CIR) on `SS-OP-Datas.xlsx`, and produce every deliverable (Q1 prices, Q2 convergence, Q3 Kirk validity, notebooks, report).

**Architecture:** A `Market` object (24 power + 24 gas monthly contracts, vols, 48×48 correlation, OIS discount factors) feeds two simulators that turn standard normals into contract fixings: Black-76 exact on the 24 fixing dates (Brownian bridge optional) and Heston daily (Drive scheme). A `PricingCase` maps normals to discounted path values (strip, Asian call/put, each monthly option); generic MC / scrambled-Sobol QMC pricers and the convergence protocol work on any `PricingCase`. Entry points write CSV tables and PNG figures.

**Tech Stack:** Python 3, numpy, scipy (`stats.qmc.Sobol`, `special.ndtri`), pandas + openpyxl, matplotlib, pytest, nbformat/nbconvert, LaTeX (Tectonic).

**Spec:** `docs/superpowers/specs/2026-12-18-forward-model-design.md`.

---

## Conventions for every task

- Shell: Git Bash. Repo root `ROOT=C:/Users/benjb/python/skema/COMMODITIES/Projet_8/Spark-Spread-Option-Pricing-Sobol-QMC-vs-Monte-Carlo-vs-Kirk`.
  Work happens in the worktree `$ROOT/.worktrees/forward-model` (Task 1). Python is the main checkout venv:
  `PY=$ROOT/.venv/Scripts/python`. All commands run from the worktree root.
- Before each commit append one line to `PROGRESS.md` under the heading `## 2026-12-18 — Implémentation modèle forward (journal)` (created in Task 1), format `- Task N : <what was done> (<tests status>)`.
- Every commit message ends with:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01KRzFhuSB9kSoHHR58iYvjW
  ```
- Never `git add` anything under `data/raw/` or `outputs/cache/`. Tables in `outputs/tables/` never contain raw quotes (forward levels, vols, history): those go to `outputs/cache/` (git-ignored).
- Tests never read the workbook. They use `synthetic_market` (Task 6).

## File map

| File | Status | Responsibility |
|---|---|---|
| `config.yaml` | rewrite | all parameters |
| `requirements.txt` | modify | drop blpapi/statsmodels/jupyter, add nbformat, nbconvert, ipykernel |
| `src/result.py` | create | `PriceResult` |
| `src/brownian_bridge.py` | rewrite | bridge + sequential path on a non-uniform grid |
| `src/curves.py` | create | OIS bootstrap, DF interpolation |
| `src/market_data.py` | create | workbook loader, ticker parsing, contract table |
| `src/correlation.py` | create | returns, R, PD check/repair, augmented matrix, per-month Cholesky |
| `src/market.py` | create | `Market`, `synthetic_market`, `build_market` |
| `src/forward_model.py` | create | `HestonParams`, Black-76 and Heston simulators |
| `src/kirk.py` | modify | Kirk, Margrabe, `call_on_lognormal` (OU helpers removed) |
| `src/products.py` | create | payoffs, Kirk strip, exact quadrature |
| `src/pricer.py` | create | `PricingCase`, `heston_params_from_cfg` |
| `src/mc.py`, `src/qmc.py` | rewrite | generic MC / RQMC pricers |
| `src/heston_calibration.py` | create | κ, ξ moment estimator on realised variance |
| `src/figures.py` | create | style + figures 2, 2b, 5 |
| `src/run_pricing.py` | create | Q1 + calibration + Drive check |
| `src/convergence.py` | rewrite | Q2 protocol (Black-76 and Heston) |
| `src/run_sensitivities.py` | create | Q3 Kirk validity + Heston sensitivity |
| `src/build_notebooks.py` | create | notebooks 01–05 |
| `src/report_tables.py` | create | LaTeX tables from CSV |
| `report/` | create | LaTeX report |
| removed | delete | `models.py payoff.py synthetic.py calibration.py seasonality.py bbg.py search_tickers.py make_bdh_template.py data_loader.py data_quality.py`, their tests, `data/bdh_template.xlsx`, `data/bloomberg_tickers.csv`, synthetic outputs |

---

### Task 1: Archive tag, worktree, journal

**Files:** `.gitignore`, `PROGRESS.md`

- [ ] **Step 1: Tag the OU/Bloomberg state and make sure worktrees are ignored (on `main`)**

```bash
cd $ROOT
git tag -a v0-ou-spot -m "Archive: OU spot model + Bloomberg pipeline (before forward-model pivot)"
grep -qx ".worktrees/" .gitignore || echo ".worktrees/" >> .gitignore
git add .gitignore && git commit -m "chore: ignore .worktrees

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01KRzFhuSB9kSoHHR58iYvjW"
```
(Skip the commit if `.gitignore` did not change.)

- [ ] **Step 2: Create the worktree and copy the workbook (git-ignored)**

```bash
git worktree add .worktrees/forward-model -b feat/forward-model
mkdir -p .worktrees/forward-model/data/raw
cp data/raw/SS-OP-Datas.xlsx .worktrees/forward-model/data/raw/
cd .worktrees/forward-model && git status --short   # expected: empty (xlsx ignored)
```

- [ ] **Step 3: Baseline tests**

Run: `$PY -m pytest -q` → expected `53 passed`.

- [ ] **Step 4: Open the journal in PROGRESS.md and commit**

Append:
```markdown

## 2026-12-18 — Implémentation modèle forward (journal)
- Task 1 : tag `v0-ou-spot`, worktree `feat/forward-model` (53 tests verts sur l'ancien moteur).
```
```bash
git add PROGRESS.md && git commit -m "chore: start forward-model implementation journal" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01KRzFhuSB9kSoHHR58iYvjW"
```

---

### Task 2: Remove the legacy engine, new config and requirements

**Files:** delete legacy files; rewrite `config.yaml`; modify `requirements.txt`, `src/kirk.py`, `tests/test_kirk.py`, `tests/conftest.py`.

- [ ] **Step 1: Delete legacy modules, tests and outputs**

```bash
git rm -q src/models.py src/payoff.py src/synthetic.py src/calibration.py src/seasonality.py \
  src/bbg.py src/search_tickers.py src/make_bdh_template.py src/data_loader.py src/data_quality.py \
  src/mc.py src/qmc.py src/convergence.py \
  tests/test_models.py tests/test_payoff.py tests/test_data_quality.py tests/test_search_tickers.py \
  tests/test_mc.py tests/test_qmc.py tests/test_convergence.py \
  data/bdh_template.xlsx data/bloomberg_tickers.csv \
  outputs/figures/fig3_convergence_loglog_synthetic.png outputs/figures/fig4_time_to_accuracy_synthetic.png \
  outputs/tables/convergence_synthetic.csv outputs/tables/convergence_summary_synthetic.csv
```
Keep `outputs/figures/fig1_series_seasonality.png` and `outputs/tables/data_quality_summary.csv` (market context, D5).
Also delete the `!data/bdh_template.xlsx` exception line from `.gitignore` if present.

- [ ] **Step 2: Rewrite `src/kirk.py`**

```python
"""Kirk's spread option approximation and Margrabe's exchange option.

All variances are total variances over the maturity (no extra factor T).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def call_on_lognormal(f1, f2, total_var, df):
    """Black-type price df*[f1 N(d1) - f2 N(d2)]; intrinsic when total_var = 0."""
    f1, f2, total_var, df = np.broadcast_arrays(*(np.asarray(a, dtype=float)
                                                  for a in (f1, f2, total_var, df)))
    sig = np.sqrt(np.maximum(total_var, 0.0))
    pos = sig > 0
    safe = np.where(pos, sig, 1.0)
    d1 = (np.log(f1 / f2) + 0.5 * safe**2) / safe
    black = f1 * norm.cdf(d1) - f2 * norm.cdf(d1 - safe)
    return df * np.where(pos, black, np.maximum(f1 - f2, 0.0))


def margrabe_price(f1, f2, total_var1, total_var2, rho, df) -> np.ndarray:
    """Exchange option max(S1 - S2, 0); f2 already includes any heat rate."""
    v1, v2, rho = (np.asarray(a, dtype=float) for a in (total_var1, total_var2, rho))
    sigma2 = v1 + v2 - 2.0 * rho * np.sqrt(v1 * v2)
    return call_on_lognormal(f1, f2, sigma2, df)


def kirk_price(f_p, f_g, heat_rate, strike, total_var_p, total_var_g, rho, df) -> np.ndarray:
    """Kirk's approximation for max(P - H*G - K, 0); raises if H*f_g + K <= 0."""
    f_p, f_g, v_p, v_g, rho = (np.asarray(a, dtype=float)
                               for a in (f_p, f_g, total_var_p, total_var_g, rho))
    f2 = heat_rate * f_g + strike
    if np.any(f2 <= 0):
        raise ValueError("Kirk requires heat_rate * f_g + strike > 0")
    w = heat_rate * f_g / f2
    sigma_k2 = v_p - 2.0 * rho * np.sqrt(v_p * v_g) * w + v_g * w**2
    return call_on_lognormal(f_p, f2, sigma_k2, df)
```

- [ ] **Step 3: In `tests/test_kirk.py`** delete `test_effective_rho_tends_to_rho_for_equal_kappas`, `test_effective_rho_zero_at_zero_maturity` and change the import block to:

```python
import numpy as np
import pytest
from scipy.stats import norm

from src.kirk import kirk_price, margrabe_price
```

- [ ] **Step 4: Rewrite `config.yaml`**

```yaml
# Single source of truth for all parameters. No magic numbers in src/.
# Data: SS-OP-Datas.xlsx (Bloomberg extract shared on the team Drive), never committed (data/raw/).

data:
  workbook: data/raw/SS-OP-Datas.xlsx
  valuation_date: null          # null = last date of the price history (2026-11-10)
  sheets:
    power_fwd: GER-P-FWD
    gas_fwd: GER-G-FWD
    ois: EUR-ESTR-OIS
    hist_prices: GER-P&G-HP
    hist_vol: GER-P&G-HVG
  power_suffix: Index
  gas_suffix: Comdty
  day_count: 365.0              # ACT/365 diffusion time
  ois_day_count: 360.0          # ACT/360 OIS accruals

product:
  heat_rate: 2.11
  n_months: 24
  strike_eur_mwh: 20.0

heston:                         # base case = Drive placeholders (estimates are reported, see Task 11)
  kappa: [2.0, 1.5]             # [power, gas]
  xi: [0.8, 0.6]
  rho_vol: 0.0
  leverage: [0.0, 0.0]
  steps_per_month: 22
  calibration:
    block_days: 5
    trading_days_per_year: 260.0
    noise_correction: true

simulation:
  seed: 20261218

qmc:
  seed: 20261219
  reference_seed: 20261220
  clip_eps: 1.0e-12

pricing:
  log2_paths: 16
  n_scrambles: 8
  heston_log2_paths: 15
  heston_n_scrambles: 4
  figure_log2_paths: 12

drive_check:                    # Drive pricer v3, K = 20, Sobol seed 42, 2^16 scenarios
  seed: 42
  log2_paths: 16
  call: 4.4407
  put: 21.3114
  black76_call: 4.3478
  tol_call: 0.05
  tol_put: 0.25

convergence:
  rmse_target_eur_mwh: 0.05
  products: [strip, asian_call]
  black76:
    methods: [mc, mc_antithetic, qmc, qmc_bridge]
    log2_paths_min: 8
    log2_paths_max: 18
    n_repetitions: 20
    reference_log2_paths: 20
    reference_n_scrambles: 4
    reference_bridge: true
    batch_log2: 13
    figure_prefix: ""
  heston:
    methods: [mc, mc_antithetic, qmc]
    log2_paths_min: 8
    log2_paths_max: 14
    n_repetitions: 10
    reference_log2_paths: 16
    reference_n_scrambles: 8
    reference_bridge: false
    batch_log2: 11
    figure_prefix: "b"

sensitivities:
  strike: [0.0, 3.0, 10.0, 20.0]
  rho: [0.3, 0.5, 0.7, 0.9]
  maturity_years: [0.25, 1.0, 2.0]
  kirk_month_index: 12          # Dec 2027
  xi_multiplier: [0.0, 0.5, 1.0, 2.0]
  kappa_multiplier: [0.5, 1.0, 2.0]
  heston_log2_paths: 14
  heston_n_scrambles: 4

outputs:
  figures_dir: outputs/figures
  tables_dir: outputs/tables
  cache_dir: outputs/cache
  dpi: 300

tests:
  n_sigma: 3.0
  n_months_small: 6
  log2_paths_mc: 16
```

- [ ] **Step 5: requirements**

```bash
sed -i '/blpapi/d;/statsmodels/d;/^jupyter$/d;/Bloomberg index/d;/--index-url/d' requirements.txt
printf "nbformat\nnbconvert\nipykernel\n" >> requirements.txt
$PY -m pip install -q nbformat nbconvert ipykernel
```
If `pip install` fails on a Windows long path, report it and continue (notebooks are Task 16).

- [ ] **Step 6: Run tests**

Run: `$PY -m pytest -q` → expected: `test_kirk.py` (4) and `test_brownian_bridge.py` pass, nothing else collected.

- [ ] **Step 7: Commit** (`PROGRESS.md` line first)

```bash
git add -A && git commit -m "chore: remove OU/Bloomberg engine (archived in v0-ou-spot), new config" -m "<trailers>"
```

---

### Task 3: PriceResult and Brownian bridge on a non-uniform grid

**Files:** create `src/result.py`; rewrite `src/brownian_bridge.py`, `tests/test_brownian_bridge.py`.

- [ ] **Step 1: Write the failing tests** — replace `tests/test_brownian_bridge.py`:

```python
"""Tests for the Brownian bridge and the sequential path on a non-uniform grid."""
import numpy as np
import pytest

from src.brownian_bridge import bridge_schedule, brownian_bridge, brownian_path

TIMES = np.array([0.05, 0.13, 0.2, 0.45, 0.5, 0.9, 1.3, 2.0])


@pytest.mark.parametrize("build", [brownian_bridge, brownian_path])
def test_variance_equals_t_on_non_uniform_grid(build):  # mandatory test 5
    z = np.random.default_rng(0).standard_normal((200_000, TIMES.size))
    np.testing.assert_allclose(build(z, TIMES).var(axis=0), TIMES, rtol=0.02)


@pytest.mark.parametrize("build", [brownian_bridge, brownian_path])
def test_covariance_is_min_s_t(build):
    W = build(np.random.default_rng(1).standard_normal((200_000, TIMES.size)), TIMES)
    assert np.isclose(np.cov(W[:, 2], W[:, 6])[0, 1], TIMES[2], rtol=0.03)


def test_first_coordinate_drives_terminal_value():
    z = np.random.default_rng(3).standard_normal((1000, TIMES.size))
    W = brownian_bridge(z, TIMES)
    np.testing.assert_allclose(W[:, -1], np.sqrt(TIMES[-1]) * z[:, 0])
    z2 = z.copy()
    z2[:, 1:] = 0.0
    np.testing.assert_allclose(brownian_bridge(z2, TIMES)[:, -1], W[:, -1])


def test_trailing_axes_are_independent_components():
    z = np.random.default_rng(4).standard_normal((50, TIMES.size, 3))
    W = brownian_bridge(z, TIMES)
    np.testing.assert_allclose(W[:, :, 1], brownian_bridge(z[:, :, 1], TIMES))


def test_schedule_terminal_then_mid():
    sch = bridge_schedule(24)
    assert sch[0] == (24, 0, -1) and sch[1] == (12, 0, 24) and len(sch) == 24
    assert sorted(t for t, _, _ in sch) == list(range(1, 25))


def test_rejects_non_increasing_times():
    with pytest.raises(ValueError):
        brownian_bridge(np.zeros((2, 3)), [0.1, 0.1, 0.2])
```

- [ ] **Step 2: Run** `$PY -m pytest tests/test_brownian_bridge.py -q` → FAIL (`ImportError: brownian_path`).

- [ ] **Step 3: Implement** — `src/result.py`:

```python
"""Result container shared by the Monte Carlo and quasi-Monte Carlo pricers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PriceResult:
    """Discounted prices and standard errors (one per value column), paths per estimate, CPU s."""
    price: np.ndarray
    stderr: np.ndarray
    n_paths: int
    seconds: float
```

`src/brownian_bridge.py`:

```python
"""Hand-coded Brownian bridge on a possibly non-uniform time grid.

Position j along axis 1 of the normals drives the j-th point of `bridge_schedule`
(terminal value first, then mid points breadth-first), so the leading Sobol
coordinates fix the coarse structure of the path. Extra trailing axes are
independent Brownian components.
"""
from collections import deque

import numpy as np


def bridge_schedule(n_steps: int) -> list[tuple[int, int, int]]:
    """Construction order as (target, left, right) grid indices in 0..n_steps.

    The first entry is the terminal point (n_steps, 0, -1); then index intervals
    are bisected breadth-first. Works for any n_steps >= 1; length is n_steps.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    schedule = [(n_steps, 0, -1)]
    queue = deque([(0, n_steps)])
    while queue:
        left, right = queue.popleft()
        if right - left > 1:
            mid = (left + right) // 2
            schedule.append((mid, left, right))
            queue.append((left, mid))
            queue.append((mid, right))
    return schedule


def _grid(times, n_steps: int) -> np.ndarray:
    """[0, t_1, ..., t_n] after checking 0 < t_1 < ... < t_n."""
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size != n_steps:
        raise ValueError(f"need {n_steps} times, got shape {t.shape}")
    grid = np.concatenate(([0.0], t))
    if np.any(np.diff(grid) <= 0):
        raise ValueError("times must be positive and strictly increasing")
    return grid


def brownian_path(z: np.ndarray, times) -> np.ndarray:
    """Sequential construction W(t_k) = sum_{j<=k} sqrt(t_j - t_{j-1}) z_j along axis 1."""
    t = _grid(times, z.shape[1])
    shape = (1, -1) + (1,) * (z.ndim - 2)
    return np.cumsum(np.sqrt(np.diff(t)).reshape(shape) * z, axis=1)


def brownian_bridge(z: np.ndarray, times) -> np.ndarray:
    """Brownian values W(t_1..t_n) along axis 1 of z (n_paths, n_steps, ...), bridge order."""
    n_steps = z.shape[1]
    t = _grid(times, n_steps)
    W = np.zeros((z.shape[0], n_steps + 1) + z.shape[2:])
    for j, (target, left, right) in enumerate(bridge_schedule(n_steps)):
        if right < 0:
            W[:, target] = np.sqrt(t[target]) * z[:, j]
            continue
        tl, tm, tr = t[left], t[target], t[right]
        w = (tm - tl) / (tr - tl)
        W[:, target] = ((1.0 - w) * W[:, left] + w * W[:, right]
                        + np.sqrt((tm - tl) * (tr - tm) / (tr - tl)) * z[:, j])
    return W[:, 1:]
```

- [ ] **Step 4: Run** `$PY -m pytest tests/test_brownian_bridge.py -q` → 8 passed.
- [ ] **Step 5: Commit** `feat: Brownian bridge on a non-uniform grid, PriceResult`.

---

### Task 4: OIS curve

**Files:** create `src/curves.py`, `tests/test_curves.py`.

- [ ] **Step 1: Failing tests** — `tests/test_curves.py`:

```python
"""Tests for the EUR OIS bootstrap (synthetic quotes)."""
import numpy as np
import pandas as pd
import pytest

from src.curves import bootstrap_ois, discount_factor, tenor_to_years

QUOTES = pd.DataFrame({"Tenor": ["1W", "3M", "6M", "1Y", "18M", "2Y", "3Y", "4Y", "5Y", "7Y"],
                       "Yield": [2.0, 2.1, 2.2, 2.5, 2.6, 2.8, 3.0, 3.1, 3.2, 3.4]})
TAU = 365.0 / 360.0


def test_tenor_to_years():
    assert tenor_to_years("1W") == pytest.approx(1 / 52)
    assert tenor_to_years("18M") == pytest.approx(1.5)
    assert tenor_to_years(" 2y ") == 2.0
    with pytest.raises(ValueError):
        tenor_to_years("2D")


def test_short_end_is_zero_coupon():
    mats, dfs = bootstrap_ois(QUOTES)
    i = int(np.flatnonzero(np.isclose(mats, 1.0))[0])
    assert dfs[i] == pytest.approx(1 / (1 + 0.025 * TAU))


def test_reprices_annual_par_swaps():  # spec test 9
    mats, dfs = bootstrap_ois(QUOTES)
    for n, r in [(2, 0.028), (3, 0.030), (4, 0.031), (5, 0.032)]:
        d = [float(discount_factor(k, mats, dfs)) for k in range(1, n + 1)]
        assert r * TAU * sum(d) + d[-1] == pytest.approx(1.0, abs=1e-12)


def test_stops_at_first_missing_year_and_skips_broken_tenors():
    mats, _ = bootstrap_ois(QUOTES)
    assert mats.max() == 5.0 and 1.5 not in mats


def test_discount_factor_interpolation():
    mats, dfs = bootstrap_ois(QUOTES)
    assert float(discount_factor(0.0, mats, dfs)) == 1.0
    grid = discount_factor(np.linspace(0, 5, 50), mats, dfs)
    assert np.all(np.diff(grid) < 0)
    with pytest.raises(ValueError):
        discount_factor(6.0, mats, dfs)
```

- [ ] **Step 2: Run** → FAIL (module missing).
- [ ] **Step 3: Implement** `src/curves.py`:

```python
"""EUR OIS (ESTR) discount curve: bootstrap and log-linear interpolation (Drive pricer v3)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def tenor_to_years(tenor) -> float:
    """'1W' -> 1/52, '3M' -> 0.25, '2Y' -> 2."""
    m = re.fullmatch(r"\s*(\d+)\s*([WMY])\s*", str(tenor).upper())
    if m is None:
        raise ValueError(f"unknown tenor {tenor!r}")
    return int(m.group(1)) / {"W": 52.0, "M": 12.0, "Y": 1.0}[m.group(2)]


def bootstrap_ois(quotes: pd.DataFrame, day_count: float = 365.0,
                  ois_day_count: float = 360.0) -> tuple[np.ndarray, np.ndarray]:
    """Discount factors from OIS par rates (columns Tenor, Yield in %).

    Maturity <= 1Y: one payment, DF = 1 / (1 + S T tau). Maturity > 1Y: annual fixed legs,
    whole years only, DF_n = (1 - S tau sum_{k<n} DF_k) / (1 + S tau); stops at the first
    missing year. tau = day_count / ois_day_count. Returns increasing maturities and DFs.
    """
    q = pd.DataFrame({"t": [tenor_to_years(x) for x in quotes["Tenor"]],
                      "r": quotes["Yield"].to_numpy(dtype=float) / 100.0}).sort_values("t")
    tau = day_count / ois_day_count
    mats, dfs = [], []
    for t, r in q[q["t"] <= 1.0 + 1e-9].itertuples(index=False):
        mats.append(t)
        dfs.append(1.0 / (1.0 + r * t * tau))
    if not mats or abs(mats[-1] - 1.0) > 1e-9:
        raise ValueError("the OIS quotes must contain the 1Y tenor")
    annual = [dfs[-1]]
    next_year = 2
    for t, r in q[q["t"] > 1.0 + 1e-9].itertuples(index=False):
        if abs(t - round(t)) > 1e-9:
            continue
        if int(round(t)) != next_year:
            break
        df = (1.0 - r * tau * sum(annual)) / (1.0 + r * tau)
        annual.append(df)
        mats.append(t)
        dfs.append(df)
        next_year += 1
    return np.array(mats), np.array(dfs)


def discount_factor(t, maturities: np.ndarray, dfs: np.ndarray) -> np.ndarray:
    """DF(0, t) by log-linear interpolation with DF(0, 0) = 1; raises outside [0, last pillar]."""
    t = np.asarray(t, dtype=float)
    if np.any(t < 0) or np.any(t > maturities[-1]):
        raise ValueError("maturity outside the OIS curve")
    grid = np.concatenate(([0.0], maturities))
    return np.exp(np.interp(t, grid, np.concatenate(([0.0], np.log(dfs)))))
```

- [ ] **Step 4: Run** → 5 passed. **Step 5: Commit** `feat: EUR OIS bootstrap and discount factors`.

---

### Task 5: Workbook loader and contract table

**Files:** create `src/market_data.py`, `tests/test_market_data.py`.

- [ ] **Step 1: Failing tests**:

```python
"""Tests for ticker parsing and the contract table (synthetic workbook content)."""
import pandas as pd
import pytest

from src.market_data import build_contract_table, parse_delivery_month, resolve_path

VAL = pd.Timestamp("2026-11-10")


def _raw():
    power = [f"ELGBM {m} BCFV Index" for m in ("Z26", "F27", "G27")]
    gas = [f"{m} Comdty" for m in ("LFTZ6", "LFTF7", "LFTG7")]
    hist = pd.DataFrame(100.0, index=pd.bdate_range("2026-10-01", periods=30), columns=power + gas)
    return {"power_fwd": pd.Series([100.0, 110.0, 105.0], index=power),
            "gas_fwd": pd.Series([40.0, 45.0, 44.0], index=gas),
            "hist_prices": hist, "hist_vol": pd.Series(0.5, index=power + gas), "ois": None}


@pytest.mark.parametrize("ticker,expected", [("ELGBM Z26 BCFV Index", "2026-12-01"),
                                             ("LFTZ6 Comdty", "2026-12-01"),
                                             ("LFTF7 Comdty", "2027-01-01"),
                                             ("ELGBM X28 BCFV Index", "2028-11-01")])
def test_parse_delivery_month(ticker, expected):  # spec test 10
    assert parse_delivery_month(ticker, VAL) == pd.Timestamp(expected)


def test_parse_rejects_unknown_ticker():
    with pytest.raises(ValueError):
        parse_delivery_month("FOO Index", VAL)


def test_contract_table_fixings_and_times():
    t = build_contract_table(_raw(), VAL, 3, "Index", "Comdty", 365.0)
    assert list(t["fixing_date"]) == [pd.Timestamp(d) for d in ("2026-11-30", "2026-12-31", "2027-01-29")]
    assert t["time_to_fixing"].iloc[0] == pytest.approx(20 / 365)
    assert list(t["power_fwd"]) == [100.0, 110.0, 105.0] and list(t["gas_fwd"]) == [40.0, 45.0, 44.0]


def test_contract_table_requires_enough_months():
    with pytest.raises(ValueError):
        build_contract_table(_raw(), VAL, 4, "Index", "Comdty", 365.0)


def test_resolve_path_is_case_insensitive(tmp_path):
    (tmp_path / "SS-OP-Datas.xlsx").write_bytes(b"x")
    assert resolve_path(tmp_path / "SS-OP-DATAS.xlsx").name == "SS-OP-Datas.xlsx"
    with pytest.raises(FileNotFoundError):
        resolve_path(tmp_path / "missing.xlsx")
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `src/market_data.py`:

```python
"""Read the SS-OP-Datas workbook and build the table of monthly power/gas contract pairs."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

MONTH_CODES = {"F": 1, "G": 2, "H": 3, "J": 4, "K": 5, "M": 6,
               "N": 7, "Q": 8, "U": 9, "V": 10, "X": 11, "Z": 12}


def resolve_path(path) -> Path:
    """Return path, or a case-insensitive match in the same folder."""
    p = Path(path)
    if p.exists():
        return p
    if p.parent.exists():
        for candidate in p.parent.iterdir():
            if candidate.name.lower() == p.name.lower():
                return candidate
    raise FileNotFoundError(f"workbook not found: {path} (put SS-OP-Datas.xlsx in data/raw/)")


def _curve(book: pd.ExcelFile, sheet: str, suffix: str, field: str, fallback: str | None = None):
    raw = book.parse(sheet)
    raw["Ticker"] = raw["Ticker"].astype(str).str.strip()
    raw = raw[raw["Ticker"].str.endswith(suffix)].set_index("Ticker")
    s = pd.to_numeric(raw[field], errors="coerce")
    if fallback is not None and fallback in raw.columns:
        s = s.fillna(pd.to_numeric(raw[fallback], errors="coerce"))
    return s.dropna()


def load_workbook(path, sheets: dict, power_suffix: str, gas_suffix: str) -> dict:
    """power_fwd, gas_fwd (ticker -> EUR/MWh), ois (Tenor, Yield %), hist_prices (ascending
    dates x tickers), hist_vol (ticker -> annualised vol, decimal)."""
    book = pd.ExcelFile(resolve_path(path))
    ois = book.parse(sheets["ois"])[["Tenor", "Yield"]].dropna()
    ois["Yield"] = pd.to_numeric(ois["Yield"], errors="coerce")
    hist = book.parse(sheets["hist_prices"])
    hist = hist.rename(columns={hist.columns[0]: "Date"})
    hist["Date"] = pd.to_datetime(hist["Date"])
    hist = hist.set_index("Date").sort_index().apply(pd.to_numeric, errors="coerce")
    hist.columns = [str(c).strip() for c in hist.columns]
    vol = book.parse(sheets["hist_vol"])
    vol = pd.to_numeric(vol.set_index(vol.columns[0])[vol.columns[1]], errors="coerce").dropna() / 100.0
    vol.index = vol.index.astype(str).str.strip()
    return {"power_fwd": _curve(book, sheets["power_fwd"], power_suffix, "Fair Value"),
            "gas_fwd": _curve(book, sheets["gas_fwd"], gas_suffix, "LastTrade", "Close"),
            "ois": ois.dropna().reset_index(drop=True), "hist_prices": hist, "hist_vol": vol}


def parse_delivery_month(ticker: str, valuation_date: pd.Timestamp) -> pd.Timestamp:
    """'ELGBM Z26 BCFV Index' -> 2026-12-01; 'LFTZ6 Comdty' -> first Dec with year digit 6
    not before the valuation year."""
    m = re.search(r"([FGHJKMNQUVXZ])(\d{1,2})\b", ticker)
    if m is None:
        raise ValueError(f"cannot read the delivery month of {ticker!r}")
    digits = m.group(2)
    if len(digits) == 2:
        year = 2000 + int(digits)
    else:
        year = valuation_date.year
        while year % 10 != int(digits):
            year += 1
    return pd.Timestamp(year=year, month=MONTH_CODES[m.group(1)], day=1)


def build_contract_table(raw: dict, valuation_date: pd.Timestamp, n_months: int,
                         power_suffix: str, gas_suffix: str, day_count: float) -> pd.DataFrame:
    """First n_months delivery months quoted for both power and gas in every sheet.

    Fixing = last business day before the delivery month; time_to_fixing ACT/day_count.
    Raises if fewer than n_months pairs exist or a contract has already fixed.
    """
    def available(suffix: str, fwd: pd.Series) -> dict:
        return {parse_delivery_month(t, valuation_date): t for t in raw["hist_prices"].columns
                if t.endswith(suffix) and t in fwd.index and t in raw["hist_vol"].index}

    power, gas = available(power_suffix, raw["power_fwd"]), available(gas_suffix, raw["gas_fwd"])
    months = sorted(set(power) & set(gas))[:n_months]
    if len(months) < n_months:
        raise ValueError(f"only {len(months)} of {n_months} monthly power/gas pairs are available")
    rows = []
    for month in months:
        p, g = power[month], gas[month]
        fixing = month - pd.offsets.BDay(1)
        rows.append({"delivery_month": month, "fixing_date": fixing,
                     "time_to_fixing": (fixing - valuation_date).days / day_count,
                     "power_ticker": p, "gas_ticker": g,
                     "power_fwd": float(raw["power_fwd"][p]), "gas_fwd": float(raw["gas_fwd"][g]),
                     "power_vol": float(raw["hist_vol"][p]), "gas_vol": float(raw["hist_vol"][g])})
    table = pd.DataFrame(rows)
    if (table["time_to_fixing"] <= 0).any():
        raise ValueError("a contract has already fixed at the valuation date")
    return table
```

- [ ] **Step 4: Run** → 8 passed. **Step 5: Commit** `feat: workbook loader and contract table`.

---

### Task 6: Correlation tools and the Market object

**Files:** create `src/correlation.py`, `src/market.py`, `tests/test_correlation.py`, `tests/test_market.py`; modify `tests/conftest.py`.

- [ ] **Step 1: Failing tests** — `tests/test_correlation.py`:

```python
"""Tests for returns, correlation repair, augmented matrix and per-month Cholesky blocks."""
import numpy as np
import pandas as pd

from src.correlation import (augmented_correlation, correlation_matrix, log_returns,
                             min_eigenvalue, monthly_cholesky_blocks, repair_correlation)


def test_log_returns_drop_incomplete_dates():
    p = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [1.0, 1.0, 1.0, 2.0]})
    r = log_returns(p)
    assert len(r) == 2 and np.isclose(r["a"].iloc[0], np.log(2.0))


def test_correlation_matrix_matches_numpy():
    r = pd.DataFrame(np.random.default_rng(0).standard_normal((300, 4)))
    c = correlation_matrix(r)
    np.testing.assert_allclose(c, np.corrcoef(r.to_numpy(), rowvar=False), atol=1e-12)
    assert np.all(np.diag(c) == 1.0) and np.array_equal(c, c.T)


def test_repair_returns_unit_diagonal_pd():  # spec test 11
    bad = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    assert min_eigenvalue(bad) < 0
    good = repair_correlation(bad)
    assert min_eigenvalue(good) > 0 and np.allclose(np.diag(good), 1.0)


def test_augmented_layout():
    a = augmented_correlation(np.eye(4), n_power=2, rho_vol=0.3, leverage=(0.1, -0.2))
    assert a.shape == (6, 6) and a[0, 1] == 0.3
    assert np.all(a[0, 2:4] == 0.1) and np.all(a[0, 4:] == 0) and np.all(a[1, 4:] == -0.2)


def test_monthly_blocks_reproduce_submatrices():  # spec test 11
    rng = np.random.default_rng(1)
    x = rng.standard_normal((500, 6))
    aug = augmented_correlation(np.corrcoef(x, rowvar=False), n_power=3)
    blocks = monthly_cholesky_blocks(aug, n_months=3)
    alive, L = blocks[1]
    assert list(alive) == [1, 2, 4, 5]
    idx = np.r_[0, 1, 2 + alive]
    np.testing.assert_allclose(L @ L.T, aug[np.ix_(idx, idx)], atol=1e-12)
```

`tests/test_market.py`:

```python
"""Tests for the Market container and the synthetic market used by all other tests."""
import dataclasses

import numpy as np
import pytest

from src.market import Market, synthetic_market


def test_synthetic_market_shapes_and_correlation():
    m = synthetic_market(n_months=4, rho_pg=0.6)
    assert m.n_months == 4 and m.forwards.shape == (8,) and m.corr.shape == (8, 8)
    assert np.all(np.linalg.eigvalsh(m.corr) > 0)
    assert all(np.isclose(m.corr[i, 4 + i], 0.6) for i in range(4))


def test_market_rejects_inconsistent_inputs():
    m = synthetic_market(n_months=3)
    with pytest.raises(ValueError):
        dataclasses.replace(m, forwards=m.forwards[:5])
    with pytest.raises(ValueError):
        dataclasses.replace(m, fixing_times=m.fixing_times[::-1])
```

Replace `tests/conftest.py`:

```python
"""Shared pytest fixtures (synthetic data only, never the workbook)."""
import pytest

from src.config import load_config
from src.market import synthetic_market


@pytest.fixture(scope="session")
def cfg() -> dict:
    """Project configuration."""
    return load_config()


@pytest.fixture(scope="session")
def market(cfg):
    """Small synthetic market (n_months_small months)."""
    return synthetic_market(n_months=cfg["tests"]["n_months_small"])
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `src/correlation.py`:

```python
"""Log-returns, correlation matrix (check / repair), augmented matrix and per-month Cholesky."""
from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log-returns on the dates where every contract has a price."""
    clean = prices.dropna(how="any")
    return np.log(clean / clean.shift(1)).dropna(how="any")


def correlation_matrix(returns: pd.DataFrame) -> np.ndarray:
    """Pearson correlation, exactly symmetric with a unit diagonal."""
    c = np.corrcoef(returns.to_numpy(), rowvar=False)
    c = 0.5 * (c + c.T)
    np.fill_diagonal(c, 1.0)
    return c


def min_eigenvalue(matrix: np.ndarray) -> float:
    """Smallest eigenvalue of the symmetric part."""
    m = np.asarray(matrix, dtype=float)
    return float(np.linalg.eigvalsh(0.5 * (m + m.T)).min())


def repair_correlation(matrix: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Floor the eigenvalues, rebuild and rescale to a unit diagonal."""
    m = np.asarray(matrix, dtype=float)
    w, v = np.linalg.eigh(0.5 * (m + m.T))
    r = v @ np.diag(np.maximum(w, floor)) @ v.T
    s = 1.0 / np.sqrt(np.diag(r))
    r = r * np.outer(s, s)
    r = 0.5 * (r + r.T)
    np.fill_diagonal(r, 1.0)
    return r


def augmented_correlation(price_corr: np.ndarray, n_power: int, rho_vol: float = 0.0,
                          leverage: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Correlation of [Z_P, Z_G, W_1..W_d]: variance shocks first, then the d forwards
    (power contracts first). leverage = (corr(Z_P, W_power), corr(Z_G, W_gas))."""
    d = price_corr.shape[0]
    a = np.eye(d + 2)
    a[0, 1] = a[1, 0] = rho_vol
    a[2:, 2:] = price_corr
    a[0, 2:2 + n_power] = a[2:2 + n_power, 0] = leverage[0]
    a[1, 2 + n_power:] = a[2 + n_power:, 1] = leverage[1]
    return a


def monthly_cholesky_blocks(augmented: np.ndarray, n_months: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each month m: (alive contract indices, Cholesky factor of [Z_P, Z_G, alive])."""
    blocks = []
    for m in range(n_months):
        alive = np.r_[np.arange(m, n_months), n_months + np.arange(m, n_months)]
        idx = np.r_[0, 1, 2 + alive]
        blocks.append((alive, np.linalg.cholesky(augmented[np.ix_(idx, idx)])))
    return blocks
```

`src/market.py`:

```python
"""Market container (contracts, vols, correlation, discount factors) and its builders."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.correlation import correlation_matrix, log_returns, min_eigenvalue, repair_correlation
from src.curves import bootstrap_ois, discount_factor
from src.market_data import build_contract_table, load_workbook


@dataclass(frozen=True)
class Market:
    """Contract order everywhere: power months 0..M-1, then gas months 0..M-1."""
    fixing_times: np.ndarray       # (M,) years
    forwards: np.ndarray           # (2M,) EUR/MWh
    vols: np.ndarray               # (2M,) annualised
    corr: np.ndarray               # (2M, 2M)
    discount_factors: np.ndarray   # (M,) DF(0, T_i)
    heat_rate: float
    labels: tuple = ()

    def __post_init__(self):
        for name in ("fixing_times", "forwards", "vols", "corr", "discount_factors"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))
        m = self.fixing_times.size
        if (self.forwards.shape != (2 * m,) or self.vols.shape != (2 * m,)
                or self.corr.shape != (2 * m, 2 * m) or self.discount_factors.shape != (m,)):
            raise ValueError("inconsistent market shapes")
        if np.any(np.diff(np.r_[0.0, self.fixing_times]) <= 0):
            raise ValueError("fixing times must be positive and increasing")
        if np.any(self.forwards <= 0) or np.any(self.vols < 0):
            raise ValueError("forwards must be > 0 and vols >= 0")

    @property
    def n_months(self) -> int:
        return self.fixing_times.size


def synthetic_market(n_months: int = 6, f_p: float = 100.0, f_g: float = 40.0,
                     vol_p: float = 0.4, vol_g: float = 0.5, rho_pg: float = 0.5,
                     rho_term: float = 0.8, rate: float = 0.02, heat_rate: float = 2.0) -> Market:
    """Flat curves, monthly fixings, corr = [[1, rho_pg], [rho_pg, 1]] kron rho_term^|i-j|."""
    t = (np.arange(n_months) + 1) / 12.0
    a = rho_term ** np.abs(np.subtract.outer(np.arange(n_months), np.arange(n_months)))
    corr = np.kron(np.array([[1.0, rho_pg], [rho_pg, 1.0]]), a)
    return Market(t, np.r_[np.full(n_months, f_p), np.full(n_months, f_g)],
                  np.r_[np.full(n_months, vol_p), np.full(n_months, vol_g)], corr,
                  np.exp(-rate * t), heat_rate, tuple(f"m{i + 1}" for i in range(n_months)))


def build_market(cfg: dict) -> tuple[Market, dict]:
    """Market from the workbook; info holds valuation date, contract table, returns, eigen check."""
    d = cfg["data"]
    raw = load_workbook(d["workbook"], d["sheets"], d["power_suffix"], d["gas_suffix"])
    val = (pd.Timestamp(d["valuation_date"]) if d["valuation_date"]
           else raw["hist_prices"].index.max())
    table = build_contract_table(raw, val, cfg["product"]["n_months"], d["power_suffix"],
                                 d["gas_suffix"], d["day_count"])
    tickers = list(table["power_ticker"]) + list(table["gas_ticker"])
    returns = log_returns(raw["hist_prices"][tickers])
    corr = correlation_matrix(returns)
    lam = min_eigenvalue(corr)
    repaired = lam <= 1e-10
    if repaired:
        corr = repair_correlation(corr)
    mats, dfs = bootstrap_ois(raw["ois"], d["day_count"], d["ois_day_count"])
    t = table["time_to_fixing"].to_numpy(dtype=float)
    market = Market(t, np.r_[table["power_fwd"], table["gas_fwd"]],
                    np.r_[table["power_vol"], table["gas_vol"]], corr,
                    discount_factor(t, mats, dfs), cfg["product"]["heat_rate"],
                    tuple(m.strftime("%b %Y") for m in table["delivery_month"]))
    info = {"valuation_date": val, "contracts": table, "returns": returns,
            "min_eigenvalue": lam, "repaired": repaired, "ois": (mats, dfs)}
    return market, info
```

- [ ] **Step 4: Run** `$PY -m pytest -q` → all pass.
- [ ] **Step 5: Check against the Drive run on the real workbook (not a test)**

```bash
$PY -c "
from src.config import load_config; from src.market import build_market
m, i = build_market(load_config())
print(i['valuation_date'].date(), m.labels[0], m.labels[-1], len(i['returns']))
print(round(m.fixing_times[-1], 4), round(m.discount_factors[-1], 6), round(i['min_eigenvalue'], 6), i['repaired'])"
```
Expected: `2026-11-10 Dec 2026 Nov 2028 257` and `1.9753 0.94137 0.000347 False`. Any difference: stop and report.

- [ ] **Step 6: Commit** `feat: correlation tools and Market container`.

---

### Task 7: Forward model (Black-76 exact and Heston daily)

**Files:** create `src/forward_model.py`, `tests/test_forward_model.py`.

- [ ] **Step 1: Failing tests**:

```python
"""Tests for the Black-76 and Heston forward simulators (synthetic market)."""
import dataclasses

import numpy as np
import pytest

from src.forward_model import (HestonParams, black76_dimension, black76_fixings,
                               heston_dimension, heston_fixings)
from src.market import synthetic_market


def _z(n, d, seed=0):
    return np.random.default_rng(seed).standard_normal((n, d))


@pytest.mark.parametrize("bridge", [False, True])
def test_black76_martingale(market, cfg, bridge):  # spec test 3
    f = black76_fixings(market, _z(2**16, black76_dimension(market)), bridge)
    se = f.std(axis=0, ddof=1) / np.sqrt(f.shape[0])
    assert np.all(np.abs(f.mean(axis=0) - market.forwards) < cfg["tests"]["n_sigma"] * se)


@pytest.mark.parametrize("bridge", [False, True])
def test_black76_log_covariance(market, bridge):
    M = market.n_months
    x = np.log(black76_fixings(market, _z(2**17, black76_dimension(market), 1), bridge))
    expected = market.vols[0] * market.vols[M + 3] * market.corr[0, M + 3] * market.fixing_times[0]
    assert np.cov(x[:, 0], x[:, M + 3])[0, 1] == pytest.approx(expected, rel=0.1)


def test_black76_zero_vol_returns_forwards(market):  # spec test 4
    flat = dataclasses.replace(market, vols=np.zeros_like(market.vols))
    f = black76_fixings(flat, _z(8, black76_dimension(flat)), True)
    np.testing.assert_allclose(f, np.tile(market.forwards, (8, 1)))


def test_heston_dimension():
    m = synthetic_market(n_months=3)
    assert heston_dimension(m, 4) == 4 * ((2 + 6) + (2 + 4) + (2 + 2))


def test_heston_martingale_and_mean_variance(cfg):  # spec tests 3 and 7
    m = synthetic_market(n_months=3)
    p = HestonParams(kappa=(2.0, 1.5), xi=(0.8, 0.6), steps_per_month=8)
    f, v = heston_fixings(m, p, _z(2**15, heston_dimension(m, 8), 2))
    se = f.std(axis=0, ddof=1) / np.sqrt(f.shape[0])
    assert np.all(np.abs(f.mean(axis=0) - m.forwards) < cfg["tests"]["n_sigma"] * se)
    np.testing.assert_allclose(v.mean(axis=0), 1.0, atol=0.03)


def test_heston_zero_vol_of_vol_keeps_variance_at_one():
    m = synthetic_market(n_months=2)
    p = HestonParams(kappa=(2.0, 1.5), xi=(0.0, 0.0), steps_per_month=3)
    _, v = heston_fixings(m, p, _z(16, heston_dimension(m, 3), 3))
    np.testing.assert_allclose(v, 1.0)


def test_rejects_wrong_dimension(market):
    with pytest.raises(ValueError):
        black76_fixings(market, _z(4, 7), False)
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `src/forward_model.py`:

```python
"""Multi-contract forward model: Black-76 (exact on the fixing dates) and Heston/CIR (daily).

dF_a / F_a = sigma_a sqrt(v_c(a)) dW_a, d<W_a, W_b> = R_ab dt, contract frozen at its fixing.
Black-76: v = 1. Heston: dv_c = kappa_c (1 - v_c) dt + xi_c sqrt(v_c) dZ_c, v_c(0) = 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.brownian_bridge import brownian_bridge, brownian_path
from src.correlation import augmented_correlation, monthly_cholesky_blocks
from src.market import Market


@dataclass(frozen=True)
class HestonParams:
    kappa: tuple[float, float]               # (power, gas)
    xi: tuple[float, float]
    rho_vol: float = 0.0
    leverage: tuple[float, float] = (0.0, 0.0)
    steps_per_month: int = 22


def black76_dimension(market: Market) -> int:
    """Normals per path: 2M independent Brownian components on M fixing dates."""
    return market.n_months * 2 * market.n_months


def black76_fixings(market: Market, z: np.ndarray, bridge: bool) -> np.ndarray:
    """F_a(T_a) for every contract (n, 2M) from normals z (n, M * 2M).

    z is read as (n, M, 2M): axis 1 = fixing date (bridge=False) or bridge-schedule position
    (bridge=True; the first 2M coordinates are the terminal values of all components, the next
    2M their mid points, ...), axis 2 = independent component B_c. W = L B with L the Cholesky
    factor of R, so Cov(W_a(s), W_b(t)) = R_ab min(s, t). Exact:
    log F_a(T_a) = log F_a(0) - sigma_a^2 T_a / 2 + sigma_a W_a(T_a).
    """
    M = market.n_months
    if z.ndim != 2 or z.shape[1] != black76_dimension(market):
        raise ValueError(f"expected normals of shape (n, {black76_dimension(market)})")
    z3 = z.reshape(z.shape[0], M, 2 * M)
    B = brownian_bridge(z3, market.fixing_times) if bridge else brownian_path(z3, market.fixing_times)
    L = np.linalg.cholesky(market.corr)
    rows = np.stack([np.arange(M), M + np.arange(M)], axis=1)       # P_m and G_m fix at T_m
    W = np.einsum("nmc,mkc->nmk", B, L[rows])                        # (n, M, 2)
    W = np.concatenate([W[:, :, 0], W[:, :, 1]], axis=1)             # contract order
    T = np.tile(market.fixing_times, 2)
    return market.forwards * np.exp(-0.5 * market.vols**2 * T + market.vols * W)


def heston_dimension(market: Market, steps_per_month: int) -> int:
    """Normals per path: at each step 2 variance shocks + one per alive contract."""
    M = market.n_months
    return steps_per_month * sum(2 + 2 * (M - m) for m in range(M))


def heston_fixings(market: Market, params: HestonParams,
                   z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Daily scheme of the Drive pricer: (fixings (n, 2M), v at the last fixing (n, 2)).

    Each fixing interval is cut into steps_per_month equal steps; per step the normals
    [Z_P, Z_G, alive contracts] are correlated with that month's Cholesky block. Forwards:
    exact log step given v_k; variance: full-truncation Euler (Lord et al., 2010).
    """
    M, steps = market.n_months, params.steps_per_month
    if z.ndim != 2 or z.shape[1] != heston_dimension(market, steps):
        raise ValueError(f"expected normals of shape (n, {heston_dimension(market, steps)})")
    blocks = monthly_cholesky_blocks(
        augmented_correlation(market.corr, M, params.rho_vol, params.leverage), M)
    kappa, xi = np.asarray(params.kappa, float), np.asarray(params.xi, float)
    base_var = market.vols**2
    factor = np.r_[np.zeros(M, dtype=int), np.ones(M, dtype=int)]
    periods = np.diff(np.r_[0.0, market.fixing_times])
    n = z.shape[0]
    log_f = np.tile(np.log(market.forwards), (n, 1))
    v = np.ones((n, 2))
    pos = 0
    for m, (alive, L) in enumerate(blocks):
        dt, LT = periods[m] / steps, L.T
        width, bv, fac = LT.shape[0], base_var[alive], factor[alive]
        for _ in range(steps):
            shocks = z[:, pos:pos + width] @ LT
            pos += width
            vp = np.maximum(v, 0.0)
            inst = bv * vp[:, fac]
            log_f[:, alive] += -0.5 * inst * dt + np.sqrt(inst * dt) * shocks[:, 2:]
            v = v + kappa * (1.0 - vp) * dt + xi * np.sqrt(vp * dt) * shocks[:, :2]
    return np.exp(log_f), np.maximum(v, 0.0)
```

- [ ] **Step 4: Run** `$PY -m pytest tests/test_forward_model.py -q` → 9 passed.
- [ ] **Step 5: Commit** `feat: Black-76 and Heston forward simulators`.

---

### Task 8: Products, Kirk strip and exact quadrature

**Files:** create `src/products.py`, `tests/test_products.py`.

- [ ] **Step 1: Failing tests**:

```python
"""Tests for payoffs, Kirk strip and the Gauss-Hermite spread-option reference."""
import numpy as np
import pytest

from src.kirk import kirk_price, margrabe_price
from src.products import (PRODUCTS, asian_forward_value, kirk_strip, product_values,
                          spread_option_quadrature, value_columns)


def test_columns(market):
    cols = value_columns(market.n_months)
    assert cols[:3] == list(PRODUCTS) and cols[-1] == f"month_{market.n_months:02d}"


def test_intrinsic_at_forwards(market):  # spec test 4
    v = product_values(market, market.forwards[None, :], strike=3.0)
    ss = 100.0 - 2.0 * 40.0
    assert v[0, 0] == pytest.approx(np.sum(market.discount_factors * (ss - 3.0)))
    assert v[0, 1] == pytest.approx(market.discount_factors[-1] * (ss - 3.0)) and v[0, 2] == 0.0
    np.testing.assert_allclose(v[0, 3:], market.discount_factors * (ss - 3.0))


def test_asian_put_call_parity_pathwise(market):  # spec test 8
    f = market.forwards * np.exp(0.3 * np.random.default_rng(0).standard_normal((1000, 2 * market.n_months)))
    v = product_values(market, f, strike=20.0)
    M = market.n_months
    avg = (f[:, :M] - market.heat_rate * f[:, M:]).mean(axis=1)
    np.testing.assert_allclose(v[:, 1] - v[:, 2], market.discount_factors[-1] * (avg - 20.0), atol=1e-10)
    assert asian_forward_value(market, 20.0) == pytest.approx(market.discount_factors[-1] * (20.0 - 20.0))


def test_kirk_strip_zero_strike_is_margrabe(market):
    M = market.n_months
    T = market.fixing_times
    expected = margrabe_price(market.forwards[:M], market.heat_rate * market.forwards[M:],
                              market.vols[:M]**2 * T, market.vols[M:]**2 * T,
                              np.diag(market.corr[:M, M:]), market.discount_factors)
    np.testing.assert_allclose(kirk_strip(market, 0.0), expected, rtol=1e-12)


def test_quadrature_equals_margrabe_at_zero_strike():  # spec test 1
    q = spread_option_quadrature(150.0, 66.0, 2.11, 0.0, 0.06, 0.2, 0.56, 0.95)
    assert q == pytest.approx(float(margrabe_price(150.0, 2.11 * 66.0, 0.06, 0.2, 0.56, 0.95)), rel=1e-12)


def test_kirk_close_to_quadrature_for_small_strike():
    args = (150.16, 65.96, 2.11, 3.0, 0.237**2 * 1.05, 0.437**2 * 1.05, 0.9, 0.97)
    assert float(kirk_price(*args)) == pytest.approx(spread_option_quadrature(*args), rel=1e-2)
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `src/products.py`:

```python
"""Products on the simulated fixings, Kirk benchmark and exact two-asset reference."""
from __future__ import annotations

import numpy as np

from src.kirk import call_on_lognormal, kirk_price
from src.market import Market

PRODUCTS = ("strip", "asian_call", "asian_put")


def value_columns(n_months: int) -> list[str]:
    """Column names of product_values: the three products, then each monthly option."""
    return list(PRODUCTS) + [f"month_{i + 1:02d}" for i in range(n_months)]


def spark_spreads(market: Market, fixings: np.ndarray) -> np.ndarray:
    """SS_i = F_P,i(T_i) - H F_G,i(T_i), shape (n, M)."""
    M = market.n_months
    return fixings[:, :M] - market.heat_rate * fixings[:, M:]


def product_values(market: Market, fixings: np.ndarray, strike: float) -> np.ndarray:
    """Discounted path values (n, 3 + M): strip (paid at each T_i), Asian call and put on the
    average spread (paid at T_M), then each monthly option."""
    ss = spark_spreads(market, fixings)
    monthly = market.discount_factors * np.maximum(ss - strike, 0.0)
    avg, df = ss.mean(axis=1), market.discount_factors[-1]
    return np.column_stack([monthly.sum(axis=1), df * np.maximum(avg - strike, 0.0),
                            df * np.maximum(strike - avg, 0.0), monthly])


def asian_forward_value(market: Market, strike: float) -> float:
    """Call - put of the Asian option = DF(T_M) (mean_i forward spread - K)."""
    M = market.n_months
    fwd = market.forwards[:M] - market.heat_rate * market.forwards[M:]
    return float(market.discount_factors[-1] * (fwd.mean() - strike))


def kirk_strip(market: Market, strike: float) -> np.ndarray:
    """Kirk price of each monthly option (Black-76 inputs: sigma^2 T, rho_i = R[P_i, G_i])."""
    M, T = market.n_months, market.fixing_times
    return kirk_price(market.forwards[:M], market.forwards[M:], market.heat_rate, strike,
                      market.vols[:M]**2 * T, market.vols[M:]**2 * T,
                      np.diag(market.corr[:M, M:]), market.discount_factors)


def spread_option_quadrature(f_p: float, f_g: float, heat_rate: float, strike: float,
                             total_var_p: float, total_var_g: float, rho: float, df: float,
                             n_nodes: int = 64) -> float:
    """Exact price of max(P - H G - K, 0) for jointly lognormal martingales P, G.

    Gauss-Hermite on the gas shock x: G = f_g exp(-v_G/2 + sqrt(v_G) x); given x, P is
    lognormal with mean f_p exp(rho sqrt(v_P) x - rho^2 v_P / 2) and variance (1 - rho^2) v_P.
    """
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / np.sqrt(2.0 * np.pi)
    sp, sg = np.sqrt(total_var_p), np.sqrt(total_var_g)
    g = f_g * np.exp(-0.5 * total_var_g + sg * x)
    p_mean = f_p * np.exp(rho * sp * x - 0.5 * rho**2 * total_var_p)
    k_x = heat_rate * g + strike
    safe = np.where(k_x > 0, k_x, 1.0)
    vals = np.where(k_x > 0, call_on_lognormal(p_mean, safe, (1.0 - rho**2) * total_var_p, 1.0),
                    p_mean - k_x)
    return float(df * np.sum(w * vals))
```

- [ ] **Step 4: Run** → 6 passed. **Step 5: Commit** `feat: products, Kirk strip and quadrature reference`.

---

### Task 9: PricingCase, generic MC and QMC

**Files:** create `src/pricer.py`, `src/mc.py`, `src/qmc.py`, `tests/test_pricer.py`.

- [ ] **Step 1: Failing tests**:

```python
"""Tests for PricingCase and the generic MC / RQMC pricers (synthetic market)."""
import numpy as np
import pytest
from scipy.stats import qmc

from src.forward_model import HestonParams
from src.market import synthetic_market
from src.mc import price_mc
from src.pricer import PricingCase, heston_params_from_cfg
from src.products import kirk_strip
from src.qmc import price_qmc, sobol_normals


def test_sobol_requires_power_of_two():  # mandatory test 6
    with pytest.raises(ValueError):
        sobol_normals(qmc.Sobol(8, scramble=True, seed=0), 1000, 1e-12)


def test_mc_matches_kirk_at_zero_strike(market, cfg):  # mandatory test 2
    case = PricingCase(market, 0.0)
    r = price_mc(case, 2 ** cfg["tests"]["log2_paths_mc"], cfg["simulation"]["seed"], False, 14)
    assert abs(r.price[0] - kirk_strip(market, 0.0).sum()) < cfg["tests"]["n_sigma"] * r.stderr[0]


@pytest.mark.parametrize("bridge", [False, True])
def test_qmc_matches_kirk_at_zero_strike(market, cfg, bridge):
    case = PricingCase(market, 0.0)
    r = price_qmc(case, 2**12, cfg["qmc"]["seed"], bridge, 12, cfg["qmc"]["clip_eps"], n_scrambles=8)
    assert abs(r.price[0] - kirk_strip(market, 0.0).sum()) < cfg["tests"]["n_sigma"] * r.stderr[0] + 1e-3


def test_heston_zero_xi_matches_kirk(cfg):  # spec test 7
    m = synthetic_market(n_months=3)
    case = PricingCase(m, 0.0, "heston", HestonParams((2.0, 1.5), (0.0, 0.0), steps_per_month=4))
    r = price_mc(case, 2**15, 1, False, 13)
    assert abs(r.price[0] - kirk_strip(m, 0.0).sum()) < cfg["tests"]["n_sigma"] * r.stderr[0]


def test_antithetic_halves_are_mirrored(market):
    r = price_mc(PricingCase(market, 3.0), 2**10, 5, True, 9)
    assert np.all(np.isfinite(r.stderr)) and r.n_paths == 2**10
    with pytest.raises(ValueError):
        price_mc(PricingCase(market, 3.0), 2**10 + 1, 5, True, 9)


def test_qmc_batching_and_seed_type_do_not_change_price(market):
    case = PricingCase(market, 3.0)
    a = price_qmc(case, 2**10, 5, True, 10, 1e-12)
    b = price_qmc(case, 2**10, np.random.SeedSequence(5), True, 6, 1e-12)
    np.testing.assert_allclose(a.price, b.price, rtol=1e-12)


def test_heston_bridge_and_unknown_model_raise(market, cfg):
    with pytest.raises(ValueError):
        PricingCase(market, 3.0, "heston", heston_params_from_cfg(cfg)).values(np.zeros((1, 1)), True)
    with pytest.raises(ValueError):
        PricingCase(market, 3.0, "sabr").dimension()
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `src/pricer.py`:

```python
"""PricingCase: market + strike + model -> discounted path values from standard normals."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.forward_model import (HestonParams, black76_dimension, black76_fixings,
                               heston_dimension, heston_fixings)
from src.market import Market
from src.products import product_values, value_columns

MODELS = ("black76", "heston")


def heston_params_from_cfg(cfg: dict, kappa_mult: float = 1.0, xi_mult: float = 1.0) -> HestonParams:
    """HestonParams from config.yaml (heston section), with optional multipliers."""
    h = cfg["heston"]
    return HestonParams(kappa=tuple(kappa_mult * k for k in h["kappa"]),
                        xi=tuple(xi_mult * x for x in h["xi"]), rho_vol=h["rho_vol"],
                        leverage=tuple(h["leverage"]), steps_per_month=h["steps_per_month"])


@dataclass(frozen=True)
class PricingCase:
    market: Market
    strike: float
    model: str = "black76"
    heston: HestonParams | None = None

    def _params(self) -> HestonParams:
        if self.heston is None:
            raise ValueError("Heston parameters are missing")
        return self.heston

    def dimension(self) -> int:
        """Number of standard normals per path."""
        if self.model == "black76":
            return black76_dimension(self.market)
        if self.model == "heston":
            return heston_dimension(self.market, self._params().steps_per_month)
        raise ValueError(f"unknown model {self.model!r}; expected one of {MODELS}")

    def fixings(self, z: np.ndarray, bridge: bool) -> np.ndarray:
        """Contract fixings (n, 2M)."""
        if self.model == "black76":
            return black76_fixings(self.market, z, bridge)
        if self.model != "heston":
            raise ValueError(f"unknown model {self.model!r}; expected one of {MODELS}")
        if bridge:
            raise ValueError("the Brownian bridge is only implemented for Black-76")
        return heston_fixings(self.market, self._params(), z)[0]

    def values(self, z: np.ndarray, bridge: bool) -> np.ndarray:
        """Discounted path values (n, 3 + M), columns = self.columns()."""
        return product_values(self.market, self.fixings(z, bridge), self.strike)

    def columns(self) -> list[str]:
        return value_columns(self.market.n_months)
```

`src/mc.py`:

```python
"""Plain and antithetic Monte Carlo on any PricingCase."""
from __future__ import annotations

import time

import numpy as np

from src.pricer import PricingCase
from src.result import PriceResult


def price_mc(case: PricingCase, n_paths: int, seed: int | np.random.SeedSequence,
             antithetic: bool, batch_log2: int) -> PriceResult:
    """MC prices of every value column, in batches of 2**batch_log2 paths.

    n_paths counts all paths (antithetic ones included); the stderr is computed on the iid
    units: the paths, or the n_paths/2 pair averages when antithetic.
    """
    start = time.perf_counter()
    batch = 2 ** batch_log2
    if antithetic and (n_paths % 2 or batch % 2):
        raise ValueError("antithetic sampling needs an even n_paths and batch_log2 >= 1")
    rng, dim = np.random.default_rng(seed), case.dimension()
    s1 = s2 = 0.0
    n_units = 0
    for done in range(0, n_paths, batch):
        size = min(batch, n_paths - done)
        if antithetic:
            half = rng.standard_normal((size // 2, dim))
            v = case.values(np.concatenate([half, -half]), bridge=False)
            u = 0.5 * (v[:size // 2] + v[size // 2:])
        else:
            u = case.values(rng.standard_normal((size, dim)), bridge=False)
        s1, s2, n_units = s1 + u.sum(axis=0), s2 + (u**2).sum(axis=0), n_units + u.shape[0]
    mean = s1 / n_units
    var = np.maximum(s2 / n_units - mean**2, 0.0) * n_units / (n_units - 1)
    return PriceResult(mean, np.sqrt(var / n_units), n_paths, time.perf_counter() - start)
```

`src/qmc.py`:

```python
"""Randomized quasi-Monte Carlo (scrambled Sobol) on any PricingCase."""
from __future__ import annotations

import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from src.pricer import PricingCase
from src.result import PriceResult


def sobol_normals(engine: qmc.Sobol, n_paths: int, clip_eps: float) -> np.ndarray:
    """Next n_paths Sobol points mapped to N(0, 1); n_paths must be a power of 2."""
    if n_paths < 1 or n_paths & (n_paths - 1):
        raise ValueError(f"Sobol needs n_paths to be a power of 2, got {n_paths}")
    u = engine.random(n_paths)
    np.clip(u, clip_eps, 1.0 - clip_eps, out=u)
    return ndtri(u, out=u)


def _one_scramble(case: PricingCase, n_paths: int, seed, bridge: bool, batch_log2: int,
                  clip_eps: float) -> np.ndarray:
    engine = qmc.Sobol(d=case.dimension(), scramble=True, seed=np.random.default_rng(seed))
    batch = min(n_paths, 2 ** batch_log2)
    total = 0.0
    for _ in range(n_paths // batch):
        total = total + case.values(sobol_normals(engine, batch, clip_eps), bridge).sum(axis=0)
    return total / n_paths


def price_qmc(case: PricingCase, n_paths: int, seed: int | np.random.SeedSequence, bridge: bool,
              batch_log2: int, clip_eps: float, n_scrambles: int = 1) -> PriceResult:
    """Mean over independent scrambles of n_paths points; stderr from their spread (NaN if 1)."""
    start = time.perf_counter()
    if n_paths < 1 or n_paths & (n_paths - 1):
        raise ValueError(f"Sobol needs n_paths to be a power of 2, got {n_paths}")
    if n_scrambles < 1:
        raise ValueError(f"n_scrambles must be >= 1, got {n_scrambles}")
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    means = np.array([_one_scramble(case, n_paths, c, bridge, batch_log2, clip_eps)
                      for c in ss.spawn(n_scrambles)])
    se = (means.std(axis=0, ddof=1) / np.sqrt(n_scrambles) if n_scrambles > 1
          else np.full(means.shape[1], np.nan))
    return PriceResult(means.mean(axis=0), se, n_paths, time.perf_counter() - start)
```

- [ ] **Step 4: Run** `$PY -m pytest -q` → all pass.
- [ ] **Step 5: Commit** `feat: PricingCase and generic MC / RQMC pricers`.

---

### Task 10: Heston κ, ξ estimator

**Files:** create `src/heston_calibration.py`, `tests/test_heston_calibration.py`.

Method (stated in the report as indicative): non-overlapping blocks of `block_days` daily returns,
realised variance per block normalised to mean 1 (x_t). Moments: γ0 = Var(x), γ1 = lag-1 autocov.
Gaussian measurement noise of a block mean of squares: variance q(1 + var_v), q = 2/block_days, so
var_v = (γ0 − q)/(1 + q) (q = 0 without correction); b = γ1/var_v; κ = −ln b/Δ, Δ = block/260;
ξ = sqrt(2κ var_v) (CIR stationary variance ξ²θ/(2κ), θ = 1). SE: se(b) = sqrt((1 − b²)/n),
se(κ) = se(b)/(bΔ), se(ξ) = ξ·sqrt((se(κ)/(2κ))² + 1/(2n)). Raises when var_v ≤ 0 or b ∉ (0, 1).
Known issue (checked 2026-12-18): with one year of data the estimates are very noisy
(κ_P ≈ 29 ± 10, ξ_P ≈ 7.9; κ_G ≈ 12 ± 6, ξ_G ≈ 6.0), and even 40 synthetic years do not recover
κ reliably, so the base case keeps the Drive values and the estimates are reported only.

- [ ] **Step 1: Failing tests**:

```python
"""Tests for the realised-variance moment estimator of kappa and xi."""
import numpy as np
import pytest

from src.heston_calibration import estimate_heston


def _returns_from_ar1(b, n_blocks, block, seed):
    """Returns whose block mean of squares equals an AR(1) series exactly (no sampling noise)."""
    rng = np.random.default_rng(seed)
    x = np.empty(n_blocks)
    x[0] = 1.0
    for t in range(1, n_blocks):
        x[t] = 1.0 + b * (x[t - 1] - 1.0) + 0.1 * rng.standard_normal()
    x = np.maximum(x, 0.05)
    return np.repeat(np.sqrt(x), block) * rng.choice([-1.0, 1.0], size=n_blocks * block)


def test_recovers_b_without_noise():  # spec test 12
    e = estimate_heston(_returns_from_ar1(0.9, 20_000, 5, 0), 5, 260.0, noise_correction=False)
    assert abs(e.b - 0.9) < 0.01
    assert e.kappa == pytest.approx(-np.log(e.b) / (5 / 260))
    assert e.xi == pytest.approx(np.sqrt(2 * e.kappa * e.var_v))
    assert e.n_blocks == 20_000 and e.kappa_se > 0 and e.xi_se > 0


def test_raises_when_not_mean_reverting():
    r = np.repeat(np.sqrt(np.tile([0.5, 1.5], 200)), 5)   # alternating: b < 0
    with pytest.raises(ValueError):
        estimate_heston(r, 5, 260.0, noise_correction=False)
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `src/heston_calibration.py`:

```python
"""Indicative estimate of the CIR variance parameters (kappa, xi) from daily returns."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HestonEstimate:
    kappa: float
    kappa_se: float
    xi: float
    xi_se: float
    b: float
    var_v: float
    n_blocks: int


def estimate_heston(log_returns: np.ndarray, block_days: int, trading_days_per_year: float,
                    noise_correction: bool = True) -> HestonEstimate:
    """Moment estimator on non-overlapping realised variances normalised to mean 1.

    var_v = (g0 - q) / (1 + q) with q = 2 / block_days (Gaussian sampling noise of a block mean
    of squared returns) or 0; b = g1 / var_v; kappa = -ln(b) / dt; xi = sqrt(2 kappa var_v).
    Raises ValueError when var_v <= 0 or b is not in (0, 1).
    """
    r = np.asarray(log_returns, dtype=float)
    n = r.size // block_days
    rv = (r[:n * block_days] ** 2).reshape(n, block_days).mean(axis=1)
    x = rv / rv.mean() - 1.0
    x = x - x.mean()
    g0, g1 = float(np.mean(x**2)), float(np.mean(x[1:] * x[:-1]))
    q = 2.0 / block_days if noise_correction else 0.0
    var_v = (g0 - q) / (1.0 + q)
    if var_v <= 0:
        raise ValueError(f"variance of the latent variance not identified (var_v = {var_v:.3g})")
    b = g1 / var_v
    if not 0.0 < b < 1.0:
        raise ValueError(f"AR(1) coefficient b = {b:.3g} is not in (0, 1)")
    dt = block_days / trading_days_per_year
    kappa = -np.log(b) / dt
    xi = np.sqrt(2.0 * kappa * var_v)
    b_se = np.sqrt((1.0 - b**2) / n)
    kappa_se = b_se / (b * dt)
    xi_se = xi * np.sqrt((kappa_se / (2.0 * kappa)) ** 2 + 1.0 / (2.0 * n))
    return HestonEstimate(float(kappa), float(kappa_se), float(xi), float(xi_se), float(b),
                          float(var_v), int(n))
```

- [ ] **Step 4: Run** → 2 passed. **Step 5: Commit** `feat: indicative Heston kappa/xi estimator`.

---

### Task 11: Figures module and Q1 pricing run

**Files:** create `src/figures.py`, `src/run_pricing.py`.

- [ ] **Step 1: Implement** `src/figures.py`:

```python
"""Shared figure style and the market, simulation and Kirk figures (PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.market import Market

GRID, AXIS = "#e6e6e6", "#8a8a8a"
BLUE, ORANGE, GREEN, GOLD, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#c0392b"


def style_axes(ax: plt.Axes) -> None:
    """Recessive grid, muted axes, no top/right spines."""
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=AXIS)


def save(fig: plt.Figure, path: str | Path, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


def _month_ticks(ax: plt.Axes, market: Market) -> None:
    x = np.arange(market.n_months)[::3]
    ax.set_xticks(x, [market.labels[i] for i in x], rotation=45, ha="right")


def plot_forward_curves(market: Market, path: str | Path, dpi: int) -> None:
    """Figure 2: power forwards, H x gas forwards and forward spark spread by delivery month."""
    M, H = market.n_months, market.heat_rate
    x, fp, fg = np.arange(M), market.forwards[:M], market.forwards[M:]
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="white")
    ax.plot(x, fp, color=BLUE, lw=2, marker="o", ms=5, label="Électricité DE base $F_{P,i}(0)$")
    ax.plot(x, H * fg, color=ORANGE, lw=2, marker="o", ms=5, label=f"{H} × gaz TTF $F_{{G,i}}(0)$")
    ax.plot(x, fp - H * fg, color=GREEN, lw=2, marker="o", ms=5, label="spark spread forward")
    ax.axhline(0.0, color=AXIS, lw=1)
    _month_ticks(ax, market)
    ax.set(ylabel="€/MWh", title="Courbes forward à la date de valorisation et spark spread")
    style_axes(ax)
    ax.legend(frameon=False)
    save(fig, path, dpi)


def plot_simulated_spreads(market: Market, fixings: dict[str, np.ndarray], path: str | Path,
                           dpi: int) -> None:
    """Figure 2b: fan (5-95 %, 25-75 %, median) of the simulated spread at each fixing."""
    M, H = market.n_months, market.heat_rate
    x = np.arange(M)
    fwd = market.forwards[:M] - H * market.forwards[M:]
    fig, axes = plt.subplots(1, len(fixings), figsize=(6.5 * len(fixings), 5), sharey=True,
                             facecolor="white")
    for ax, (name, f) in zip(np.atleast_1d(axes), fixings.items()):
        q = np.percentile(f[:, :M] - H * f[:, M:], [5, 25, 50, 75, 95], axis=0)
        ax.fill_between(x, q[0], q[4], color=BLUE, alpha=0.15, lw=0, label="5–95 %")
        ax.fill_between(x, q[1], q[3], color=BLUE, alpha=0.30, lw=0, label="25–75 %")
        ax.plot(x, q[2], color=BLUE, lw=2, label="médiane")
        ax.plot(x, fwd, color=ORANGE, lw=1.5, ls="--", label="forward")
        _month_ticks(ax, market)
        ax.set(title=name, ylabel="Spark spread au fixing (€/MWh)")
        style_axes(ax)
    np.atleast_1d(axes)[0].legend(frameon=False)
    save(fig, path, dpi)


def plot_kirk_validity(grid: pd.DataFrame, path: str | Path, dpi: int) -> None:
    """Figure 5: Kirk relative error vs strike, one line per rho, one panel per maturity."""
    mats = sorted(grid["maturity"].unique())
    colors = [BLUE, GREEN, GOLD, RED, ORANGE]
    fig, axes = plt.subplots(1, len(mats), figsize=(5.5 * len(mats), 4.8), sharey=True,
                             facecolor="white")
    for ax, t in zip(np.atleast_1d(axes), mats):
        for color, rho in zip(colors, sorted(grid["rho"].unique())):
            d = grid[(grid["maturity"] == t) & (grid["rho"] == rho)].sort_values("strike")
            ax.plot(d["strike"], 100 * d["rel_error"], color=color, lw=2, marker="o", ms=6,
                    label=f"ρ = {rho}")
        ax.axhline(0.0, color=AXIS, lw=1)
        ax.set(title=f"T = {t:g} an", xlabel="Strike K (€/MWh)")
        style_axes(ax)
    np.atleast_1d(axes)[0].set_ylabel("Erreur relative de Kirk (%)")
    np.atleast_1d(axes)[0].legend(frameon=False)
    save(fig, path, dpi)
```

- [ ] **Step 2: Implement** `src/run_pricing.py`:

```python
"""Q1: strip and Asian prices (Black-76, Heston), Kirk strip, calibration report, Drive check.

Run: python -m src.run_pricing
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.figures import plot_forward_curves, plot_simulated_spreads
from src.heston_calibration import estimate_heston
from src.market import Market, build_market
from src.pricer import PricingCase, heston_params_from_cfg
from src.products import PRODUCTS, asian_forward_value, kirk_strip
from src.qmc import price_qmc
from src.result import PriceResult


def calibrate(info: dict, cfg: dict) -> pd.DataFrame:
    """Indicative kappa, xi per market from the front contract (status column if not identified)."""
    c, table, rows = cfg["heston"]["calibration"], info["contracts"], []
    for name, ticker in (("power", table["power_ticker"].iloc[0]), ("gas", table["gas_ticker"].iloc[0])):
        row = {"market": name, "contract": ticker}
        try:
            e = estimate_heston(info["returns"][ticker].to_numpy(), c["block_days"],
                                c["trading_days_per_year"], c["noise_correction"])
            row.update(dataclasses.asdict(e), feller=bool(2 * e.kappa >= e.xi**2), status="ok")
        except ValueError as err:
            row["status"] = f"not identified: {err}"
        rows.append(row)
    return pd.DataFrame(rows)


def model_cases(market: Market, cfg: dict, calib: pd.DataFrame) -> dict[str, PricingCase]:
    """black76, heston_drive (config) and heston_estimated (if both markets were identified)."""
    k, base = cfg["product"]["strike_eur_mwh"], heston_params_from_cfg(cfg)
    cases = {"black76": PricingCase(market, k), "heston_drive": PricingCase(market, k, "heston", base)}
    if (calib["status"] == "ok").all():
        est = dataclasses.replace(base, kappa=tuple(calib["kappa"]), xi=tuple(calib["xi"]))
        cases["heston_estimated"] = PricingCase(market, k, "heston", est)
    return cases


def price_case(case: PricingCase, cfg: dict, seed=None, log2=None, scrambles=None) -> PriceResult:
    """RQMC price: Black-76 with bridge, Heston without; sizes from the pricing section."""
    p, black = cfg["pricing"], case.model == "black76"
    log2 = log2 or (p["log2_paths"] if black else p["heston_log2_paths"])
    scrambles = scrambles or (p["n_scrambles"] if black else p["heston_n_scrambles"])
    batch = cfg["convergence"]["black76" if black else "heston"]["batch_log2"]
    return price_qmc(case, 2**log2, cfg["qmc"]["seed"] if seed is None else seed, black, batch,
                     cfg["qmc"]["clip_eps"], scrambles)


def summary_table(market: Market, cases: dict, results: dict, strike: float) -> pd.DataFrame:
    """One row per model x product, plus Kirk strip and Asian parity check."""
    fwd, rows = asian_forward_value(market, strike), []
    for name, res in results.items():
        cols = cases[name].columns()
        for p in PRODUCTS:
            i = cols.index(p)
            rows.append({"model": name, "product": p, "price": res.price[i], "stderr": res.stderr[i],
                         "n_paths": res.n_paths, "seconds": res.seconds})
        gap = res.price[cols.index("asian_call")] - res.price[cols.index("asian_put")] - fwd
        rows.append({"model": name, "product": "asian_parity_gap", "price": gap})
    rows.append({"model": "kirk", "product": "strip", "price": float(kirk_strip(market, strike).sum())})
    rows.append({"model": "forward", "product": "asian_call_minus_put", "price": fwd})
    return pd.DataFrame(rows)


def monthly_table(market: Market, cases: dict, results: dict, strike: float) -> pd.DataFrame:
    """Per month: T, DF, rho_i, Kirk and simulated price of each monthly option (no raw quotes)."""
    M = market.n_months
    out = pd.DataFrame({"month": market.labels, "maturity": market.fixing_times,
                        "discount_factor": market.discount_factors,
                        "rho_pg": np.diag(market.corr[:M, M:]), "kirk": kirk_strip(market, strike)})
    for name, res in results.items():
        cols = cases[name].columns()
        idx = [cols.index(f"month_{i + 1:02d}") for i in range(M)]
        out[name], out[f"{name}_stderr"] = res.price[idx], res.stderr[idx]
    out["black76_minus_kirk"] = out["black76"] - out["kirk"]
    return out


def drive_check(cases: dict, results: dict, cfg: dict) -> pd.DataFrame:
    """Reproduce the Drive v3 numbers: Heston placeholders, 2^16 Sobol points, one scramble."""
    d = cfg["drive_check"]
    res = price_case(cases["heston_drive"], cfg, seed=d["seed"], log2=d["log2_paths"], scrambles=1)
    cols = cases["heston_drive"].columns()
    b76 = results["black76"].price[cols.index("asian_call")]
    rows = [("heston_call", res.price[cols.index("asian_call")], d["call"], d["tol_call"]),
            ("heston_put", res.price[cols.index("asian_put")], d["put"], d["tol_put"]),
            ("black76_call", b76, d["black76_call"], d["tol_call"])]
    df = pd.DataFrame(rows, columns=["quantity", "ours", "drive_v3", "tolerance"])
    df["diff"] = df["ours"] - df["drive_v3"]
    df["pass"] = df["diff"].abs() <= df["tolerance"]
    return df


def main() -> None:
    cfg = load_config()
    tables, figures, cache = (Path(cfg["outputs"][k]) for k in ("tables_dir", "figures_dir", "cache_dir"))
    for folder in (tables, figures, cache):
        folder.mkdir(parents=True, exist_ok=True)
    dpi, strike = cfg["outputs"]["dpi"], cfg["product"]["strike_eur_mwh"]
    market, info = build_market(cfg)
    info["contracts"].to_csv(cache / "market_inputs.csv", index=False)       # raw quotes: cache only
    calib = calibrate(info, cfg)
    calib.to_csv(tables / "heston_calibration.csv", index=False)
    print(calib.to_string(index=False))
    cases = model_cases(market, cfg, calib)
    results = {}
    for name, case in cases.items():
        results[name] = price_case(case, cfg)
        print(f"{name}: {results[name].seconds:.0f} s")
    summary = summary_table(market, cases, results, strike)
    summary.to_csv(tables / "pricing_summary.csv", index=False)
    monthly_table(market, cases, results, strike).to_csv(tables / "pricing_monthly.csv", index=False)
    check = drive_check(cases, results, cfg)
    check.to_csv(tables / "drive_check.csv", index=False)
    print(summary.to_string(index=False))
    print(check.to_string(index=False))
    plot_forward_curves(market, figures / "fig2_forward_curves.png", dpi)
    n = 2 ** cfg["pricing"]["figure_log2_paths"]
    rng = np.random.default_rng(cfg["simulation"]["seed"])
    sims = {"Black-76": cases["black76"].fixings(rng.standard_normal((n, cases["black76"].dimension())), False),
            "Heston (κ, ξ du Drive)": cases["heston_drive"].fixings(
                rng.standard_normal((n, cases["heston_drive"].dimension())), False)}
    plot_simulated_spreads(market, sims, figures / "fig2b_simulated_spreads.png", dpi)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run** `$PY -m src.run_pricing` (expect ~5–10 min; run in background if needed).
  Expected: `drive_check.csv` all `pass = True`; Black-76 Asian call ≈ 4.35; Heston Drive call ≈ 4.44,
  put ≈ 21.31; parity gaps ≈ 0 (|gap| < 3 × stderr); `black76_minus_kirk` small (Kirk error at K = 20).
  If a check fails: stop, use superpowers:systematic-debugging, report to Ben before changing anything.
- [ ] **Step 4: Look at both figures** (Read the PNG files) and check legibility.
- [ ] **Step 5: Run** `$PY -m pytest -q` → all pass.
- [ ] **Step 6: Commit** (tables + figures + code) `feat: Q1 pricing run, Heston calibration report, Drive check`.

---

### Task 12: Convergence protocol (Q2, Q2b)

**Files:** create `src/convergence.py`, `tests/test_convergence.py`.

- [ ] **Step 1: Failing tests**:

```python
"""Tests for the convergence protocol helpers (synthetic market)."""
import numpy as np
import pandas as pd

from src.convergence import loglog_slope, paths_for_target, run_convergence, summarize
from src.market import synthetic_market
from src.pricer import PricingCase


def test_loglog_slope_exact():
    n = 2.0 ** np.arange(8, 15)
    assert np.isclose(loglog_slope(n, 3 * n**-0.5), -0.5)


def test_paths_for_target_interpolates_and_nan():
    n, r = np.array([256.0, 1024.0]), np.array([0.2, 0.1])
    assert np.isclose(paths_for_target(n, r, 0.1414213562), 512.0, rtol=1e-6)
    assert np.isnan(paths_for_target(n, r, 0.01))


def test_run_convergence_smoke(cfg):
    case = PricingCase(synthetic_market(n_months=2), 3.0)
    methods = ("mc", "mc_antithetic", "qmc", "qmc_bridge")
    df = run_convergence(case, cfg, [6, 7], 2, methods, 7, ("strip", "asian_call"))
    assert len(df) == 4 * 2 * 2 * 2 and set(df["product"]) == {"strip", "asian_call"}
    assert (df.groupby(["product", "method"])["price"].nunique() == 4).all()


def _hand_runs() -> pd.DataFrame:
    rows = [("mc", 8, 256, r, "strip", 100 + d, 1.0) for r, d in enumerate([0.2, -0.2])]
    rows += [("mc", 10, 1024, r, "strip", 100 + d, 4.0) for r, d in enumerate([0.1, -0.1])]
    return pd.DataFrame(rows, columns=["method", "log2_n", "n_paths", "rep", "product", "price", "seconds"])


def test_summarize_hand_built():
    out = summarize(_hand_runs(), {"strip": 100.0}, target=0.1414213562)
    assert np.allclose(out["rmse"], [0.2, 0.1]) and np.allclose(out["slope"], -0.5)
    assert np.allclose(out["n_for_target"], 512.0, rtol=1e-6)
    assert np.allclose(out["seconds_for_target"], 2.0, rtol=1e-6)
    assert (out["product"] == "strip").all()
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `src/convergence.py`:

```python
"""Convergence protocol (Q2): RMSE vs an RQMC reference, log-log slopes, time to accuracy.

Run: python -m src.convergence [black76|heston|all]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.figures import AXIS, BLUE, GOLD, GREEN, ORANGE, RED, save, style_axes
from src.market import build_market
from src.mc import price_mc
from src.pricer import PricingCase, heston_params_from_cfg
from src.qmc import price_qmc
from src.result import PriceResult

METHODS = ("mc", "mc_antithetic", "qmc", "qmc_bridge")
COLORS = {"mc": BLUE, "mc_antithetic": ORANGE, "qmc": GREEN, "qmc_bridge": GOLD}
LABELS = {"mc": "MC", "mc_antithetic": "MC antithétique", "qmc": "QMC Sobol",
          "qmc_bridge": "QMC Sobol + pont brownien"}
PRODUCT_LABELS = {"strip": "strip de 24 options mensuelles", "asian_call": "call asiatique"}
MODEL_LABELS = {"black76": "Black-76", "heston": "Heston"}


def price_with(method: str, case: PricingCase, n_paths: int, seed, cfg: dict,
               batch_log2: int) -> PriceResult:
    """Price every value column with one of METHODS (seed: int or SeedSequence)."""
    if method in ("mc", "mc_antithetic"):
        return price_mc(case, n_paths, seed, method == "mc_antithetic", batch_log2)
    if method in ("qmc", "qmc_bridge"):
        return price_qmc(case, n_paths, seed, method == "qmc_bridge", batch_log2, cfg["qmc"]["clip_eps"])
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")


def run_convergence(case: PricingCase, cfg: dict, log2_paths, n_repetitions: int, methods,
                    batch_log2: int, products) -> pd.DataFrame:
    """Every method x N x repetition; repetition r uses child r of SeedSequence(simulation.seed)
    for MC methods and of SeedSequence(qmc.seed) for QMC methods (same child at every N)."""
    cols = case.columns()
    idx = {p: cols.index(p) for p in products}
    rows = []
    for method in methods:
        key = "simulation" if method.startswith("mc") else "qmc"
        children = np.random.SeedSequence(cfg[key]["seed"]).spawn(n_repetitions)
        for m in log2_paths:
            for rep, child in enumerate(children):
                res = price_with(method, case, 2**m, child, cfg, batch_log2)
                rows += [(method, m, 2**m, rep, p, float(res.price[i]), res.seconds) for p, i in idx.items()]
    return pd.DataFrame(rows, columns=["method", "log2_n", "n_paths", "rep", "product", "price", "seconds"])


def loglog_slope(n_paths: np.ndarray, rmse: np.ndarray) -> float:
    """OLS slope of log(rmse) on log(n)."""
    return float(np.polyfit(np.log(n_paths), np.log(rmse), 1)[0])


def paths_for_target(n_paths: np.ndarray, rmse: np.ndarray, target: float) -> float:
    """N at the first crossing of rmse <= target (log-log interpolation); nan if never."""
    hit = np.flatnonzero(rmse <= target)
    if hit.size == 0:
        return float("nan")
    i = int(hit[0])
    if i == 0:
        return float(n_paths[0])
    x0, x1 = np.log(n_paths[i - 1]), np.log(n_paths[i])
    y0, y1 = np.log(rmse[i - 1]), np.log(rmse[i])
    return float(np.exp(x0 + (np.log(target) - y0) * (x1 - x0) / (y1 - y0)))


def _summarize_one(runs: pd.DataFrame, reference: float, target: float) -> pd.DataFrame:
    runs = runs.assign(sq=(runs["price"] - reference) ** 2)
    g = runs.groupby(["method", "n_paths"], as_index=False).agg(
        log2_n=("log2_n", "first"), rmse=("sq", lambda s: float(np.sqrt(s.mean()))),
        mean_seconds=("seconds", "mean"))
    g["rmse_x_time"] = g["rmse"] * g["mean_seconds"]
    extra = []
    for method, d in g.groupby("method"):
        d = d.sort_values("n_paths")
        n, r, t = d["n_paths"].to_numpy(float), d["rmse"].to_numpy(), d["mean_seconds"].to_numpy()
        n_t = paths_for_target(n, r, target)
        sec = float(np.exp(np.interp(np.log(n_t), np.log(n), np.log(t)))) if np.isfinite(n_t) else float("nan")
        extra.append((method, loglog_slope(n, r), n_t, sec))
    extra = pd.DataFrame(extra, columns=["method", "slope", "n_for_target", "seconds_for_target"])
    out = g.merge(extra, on="method")
    out["method"] = pd.Categorical(out["method"], categories=METHODS, ordered=True)
    return out.sort_values(["method", "n_paths"]).reset_index(drop=True)


def summarize(runs: pd.DataFrame, reference: dict, target: float) -> pd.DataFrame:
    """Per product x method x N: rmse, mean_seconds, rmse_x_time, slope, n/seconds for target."""
    parts = []
    for product, d in runs.groupby("product", sort=False):
        s = _summarize_one(d, reference[product], target)
        s.insert(0, "product", product)
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def _plot(summary: pd.DataFrame, xcol: str, path: Path, dpi: int, target: float, title: str,
          xlabel: str, guide: bool) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor="white")
    for method in METHODS:
        d = summary[summary["method"] == method]
        if d.empty:
            continue
        ax.plot(d[xcol], d["rmse"], color=COLORS[method], lw=2, marker="o", ms=7,
                label=f"{LABELS[method]} (pente {d['slope'].iloc[0]:.2f})")
    if guide:
        first = summary[summary["method"] == summary["method"].iloc[0]]
        n = first["n_paths"].to_numpy(float)
        ax.plot(n, first["rmse"].iloc[0] * (n / n[0]) ** -0.5, "--", color=AXIS, lw=1.5, label="guide $N^{-1/2}$")
    ax.axhline(target, color=RED, lw=1.5, ls=":", label=f"cible {target} €/MWh")
    ax.set(xscale="log", yscale="log", xlabel=xlabel, ylabel="RMSE vs référence (€/MWh)", title=title)
    style_axes(ax)
    ax.legend(frameon=False)
    save(fig, path, dpi)


def run_protocol(case: PricingCase, cfg: dict, section: str, out_tables: Path, out_figures: Path) -> pd.DataFrame:
    """Reference, runs, summary, 2 tables and 2 figures per product for one model section."""
    c, conv = cfg["convergence"][section], cfg["convergence"]
    products, target, dpi = tuple(conv["products"]), conv["rmse_target_eur_mwh"], cfg["outputs"]["dpi"]
    ref = price_qmc(case, 2 ** c["reference_log2_paths"], cfg["qmc"]["reference_seed"],
                    c["reference_bridge"], c["batch_log2"], cfg["qmc"]["clip_eps"], c["reference_n_scrambles"])
    cols = case.columns()
    reference = {p: float(ref.price[cols.index(p)]) for p in products}
    runs = run_convergence(case, cfg, range(c["log2_paths_min"], c["log2_paths_max"] + 1),
                           c["n_repetitions"], tuple(c["methods"]), c["batch_log2"], products)
    summary = summarize(runs, reference, target)
    summary["reference"] = summary["product"].map(reference)
    summary["reference_stderr"] = summary["product"].map({p: float(ref.stderr[cols.index(p)]) for p in products})
    runs.to_csv(out_tables / f"convergence_{section}.csv", index=False)
    summary.to_csv(out_tables / f"convergence_summary_{section}.csv", index=False)
    pre = c["figure_prefix"]
    for p in products:
        s = summary[summary["product"] == p]
        name = f"{MODEL_LABELS[section]}, {PRODUCT_LABELS[p]}"
        _plot(s, "n_paths", out_figures / f"fig3{pre}_convergence_{section}_{p}.png", dpi, target,
              f"Convergence — {name}", "Nombre de chemins N", True)
        _plot(s, "mean_seconds", out_figures / f"fig4{pre}_time_to_accuracy_{section}_{p}.png", dpi, target,
              f"Temps pour une précision donnée — {name}", "Temps CPU moyen (s)", False)
    print(summary.drop_duplicates(["product", "method"])[
        ["product", "method", "slope", "n_for_target", "seconds_for_target"]].to_string(index=False))
    return summary


def main() -> None:
    cfg = load_config()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    market, _ = build_market(cfg)
    k = cfg["product"]["strike_eur_mwh"]
    cases = {"black76": PricingCase(market, k),
             "heston": PricingCase(market, k, "heston", heston_params_from_cfg(cfg))}
    tables, figures = Path(cfg["outputs"]["tables_dir"]), Path(cfg["outputs"]["figures_dir"])
    for section in (cases if which == "all" else [which]):
        run_protocol(cases[section], cfg, section, tables, figures)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3b: Run** `$PY -m pytest tests/test_convergence.py -q` → 4 passed.
- [ ] **Step 4: Run Black-76 protocol in the background** `$PY -m src.convergence black76` (≈ 20–30 min).
  Expected: MC and antithetic slopes ≈ −0.5; QMC slopes < −0.5, QMC + bridge the steepest;
  `n_for_target` QMC + bridge ≪ MC. Anything else: flag to Ben (CLAUDE.md rule), do not "fix" by tuning.
- [ ] **Step 5: Run Heston protocol** `$PY -m src.convergence heston` (≈ 15–25 min). Expected: QMC
  gains small or none (dimension 14 256) — this is a result, not a bug.
- [ ] **Step 6: Read the 8 figures; Commit** code + tables + figures `feat: convergence protocol on the forward model (Q2)`.

---

### Task 13: Kirk validity and Heston sensitivity (Q3)

**Files:** create `src/run_sensitivities.py`, `tests/test_sensitivities.py`.

- [ ] **Step 1: Failing test**:

```python
"""Test for the Kirk validity grid (synthetic market)."""
from src.market import synthetic_market
from src.run_sensitivities import kirk_validity_grid


def test_kirk_grid_zero_strike_is_exact(cfg):
    m = synthetic_market(n_months=14)
    g = kirk_validity_grid(m, cfg)
    assert len(g) == 4 * 4 * 3
    assert (g.loc[g["strike"] == 0.0, "rel_error"].abs() < 1e-10).all()
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `src/run_sensitivities.py`:

```python
"""Q3: Kirk error vs exact quadrature over (K, rho, T); Heston sensitivity to kappa and xi.

Run: python -m src.run_sensitivities
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config
from src.figures import plot_kirk_validity
from src.kirk import kirk_price
from src.market import Market, build_market
from src.pricer import PricingCase, heston_params_from_cfg
from src.products import PRODUCTS, spread_option_quadrature
from src.qmc import price_qmc


def kirk_validity_grid(market: Market, cfg: dict) -> pd.DataFrame:
    """Kirk vs quadrature for the representative month's forwards and vols, DF = 1."""
    s, M = cfg["sensitivities"], market.n_months
    i = s["kirk_month_index"]
    fp, fg = market.forwards[i], market.forwards[M + i]
    sp, sg, h = market.vols[i], market.vols[M + i], market.heat_rate
    rows = []
    for t in s["maturity_years"]:
        for rho in s["rho"]:
            for k in s["strike"]:
                exact = spread_option_quadrature(fp, fg, h, k, sp**2 * t, sg**2 * t, rho, 1.0)
                kirk = float(kirk_price(fp, fg, h, k, sp**2 * t, sg**2 * t, rho, 1.0))
                rows.append({"maturity": t, "rho": rho, "strike": k, "exact": exact, "kirk": kirk,
                             "abs_error": kirk - exact, "rel_error": (kirk - exact) / exact})
    return pd.DataFrame(rows)


def heston_sensitivity(market: Market, cfg: dict) -> pd.DataFrame:
    """Products under Heston with xi (both markets) and kappa (both markets) scaled."""
    s, k = cfg["sensitivities"], cfg["product"]["strike_eur_mwh"]
    grid = [("xi", m, heston_params_from_cfg(cfg, xi_mult=m)) for m in s["xi_multiplier"]]
    grid += [("kappa", m, heston_params_from_cfg(cfg, kappa_mult=m)) for m in s["kappa_multiplier"]]
    rows = []
    for param, mult, params in grid:
        case = PricingCase(market, k, "heston", params)
        res = price_qmc(case, 2 ** s["heston_log2_paths"], cfg["qmc"]["seed"], False,
                        cfg["convergence"]["heston"]["batch_log2"], cfg["qmc"]["clip_eps"],
                        s["heston_n_scrambles"])
        cols = case.columns()
        row = {"parameter": param, "multiplier": mult}
        for p in PRODUCTS:
            row[p], row[f"{p}_stderr"] = res.price[cols.index(p)], res.stderr[cols.index(p)]
        rows.append(row)
        print(row)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    tables, figures = Path(cfg["outputs"]["tables_dir"]), Path(cfg["outputs"]["figures_dir"])
    market, _ = build_market(cfg)
    grid = kirk_validity_grid(market, cfg)
    grid.to_csv(tables / "kirk_validity.csv", index=False)
    plot_kirk_validity(grid, figures / "fig5_kirk_error.png", cfg["outputs"]["dpi"])
    print(grid.pivot_table(index=["maturity", "rho"], columns="strike", values="rel_error").round(4))
    heston_sensitivity(market, cfg).to_csv(tables / "heston_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests** → pass. **Run** `$PY -m src.run_sensitivities` (≈ 5–10 min).
  Expected: Kirk error 0 at K = 0, grows with K and ρ (≈ +1.5 % at K = 20, ρ = 0.9, T ≈ 1);
  Heston prices increase with ξ; ξ × 0 equals Black-76 within noise.
- [ ] **Step 5: Read fig5; Commit** `feat: Kirk validity and Heston sensitivity (Q3)`.

---

### Task 14: Notebooks 01–05

**Files:** create `src/build_notebooks.py`; overwrite `notebooks/0[1-5]_*.ipynb`.

- [ ] **Step 1: Implement** `src/build_notebooks.py`:

```python
"""Build the five thin notebooks that display the outputs of the src/ entry points.

Run: python -m src.build_notebooks, then execute them with nbconvert (see Task 14).
"""
from pathlib import Path

import nbformat as nbf

SETUP = ("import os\nif os.path.basename(os.getcwd()) == 'notebooks':\n    os.chdir('..')\n"
         "import pandas as pd\nfrom IPython.display import Image, display\n"
         "T, F = 'outputs/tables/', 'outputs/figures/'")

NOTEBOOKS = {
    "01_data.ipynb": [
        ("md", "# 01 — Données\nClasseur `SS-OP-Datas.xlsx` (non versionné). Forwards et vols du classeur, "
               "date de valorisation = dernière date d'historique ; l'historique ne sert qu'aux rendements "
               "(hypothèse D2 de la spec)."),
        ("code", SETUP),
        ("code", "from src.config import load_config\nfrom src.market import build_market\n"
                 "market, info = build_market(load_config())\n"
                 "print(f\"Valorisation : {info['valuation_date']:%d/%m/%Y}\")\n"
                 "print(f\"{market.n_months} mois : {market.labels[0]} -> {market.labels[-1]}, "
                 "T_24 = {market.fixing_times[-1]:.4f} an, DF(T_24) = {market.discount_factors[-1]:.6f}\")\n"
                 "print(f\"{len(info['returns'])} rendements journaliers, min valeur propre de R = "
                 "{info['min_eigenvalue']:.6f}, réparée : {info['repaired']}\")"),
        ("code", "display(Image(F + 'fig2_forward_curves.png'))"),
        ("md", "Contexte historique (ancien jeu Bloomberg spot, archivé sous le tag `v0-ou-spot`) :"),
        ("code", "display(Image(F + 'fig1_series_seasonality.png'))"),
    ],
    "02_calibration.ipynb": [
        ("md", "# 02 — Calibration\nR : corrélation des rendements des 48 contrats. κ, ξ : estimateur des "
               "moments sur variance réalisée hebdomadaire (indicatif ; le cas de base garde les valeurs du Drive)."),
        ("code", SETUP),
        ("code", "pd.read_csv(T + 'heston_calibration.csv')"),
    ],
    "03_pricing.ipynb": [
        ("md", "# 03 — Prix (Q1)\nRégénérer : `python -m src.run_pricing`."),
        ("code", SETUP),
        ("code", "pd.read_csv(T + 'pricing_summary.csv')"),
        ("code", "pd.read_csv(T + 'pricing_monthly.csv')"),
        ("code", "pd.read_csv(T + 'drive_check.csv')"),
        ("code", "display(Image(F + 'fig2b_simulated_spreads.png'))"),
    ],
    "04_convergence.ipynb": [
        ("md", "# 04 — Convergence (Q2)\nRégénérer : `python -m src.convergence all`."),
        ("code", SETUP),
        ("code", "cols = ['product', 'method', 'slope', 'n_for_target', 'seconds_for_target']\n"
                 "for m in ('black76', 'heston'):\n"
                 "    display(pd.read_csv(T + f'convergence_summary_{m}.csv').drop_duplicates(['product', 'method'])[cols])"),
        ("code", "for name in ('fig3_convergence_black76_strip', 'fig3_convergence_black76_asian_call',\n"
                 "             'fig4_time_to_accuracy_black76_strip', 'fig3b_convergence_heston_asian_call'):\n"
                 "    display(Image(F + name + '.png'))"),
    ],
    "05_sensitivities.ipynb": [
        ("md", "# 05 — Validité de Kirk et sensibilités (Q3)\nRégénérer : `python -m src.run_sensitivities`."),
        ("code", SETUP),
        ("code", "g = pd.read_csv(T + 'kirk_validity.csv')\n"
                 "g.pivot_table(index=['maturity', 'rho'], columns='strike', values='rel_error').round(4)"),
        ("code", "display(Image(F + 'fig5_kirk_error.png'))"),
        ("code", "pd.read_csv(T + 'heston_sensitivity.csv')"),
    ],
}


def build(folder: str = "notebooks") -> None:
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                    for kind, src in cells]
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, Path(folder) / name)


if __name__ == "__main__":
    build()
```

- [ ] **Step 2: Build and execute**

```bash
$PY -m src.build_notebooks
$PY -m jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```
Expected: 5 notebooks executed without error. Check notebook 01 output shows no raw forward table.

- [ ] **Step 3: Commit** `docs: notebooks 01-05 on the forward model`.

---

### Task 15: Project docs (CLAUDE.md, README, PROGRESS)

**Files:** modify `CLAUDE.md`, `README.md`, `PROGRESS.md`.

- [ ] **Step 1: CLAUDE.md** — replace sections 1–5, 7, 9, 10, 12, 15, 16 with the content of the spec
  (sections 2–8 and 10 of `docs/superpowers/specs/2026-12-18-forward-model-design.md`), keeping
  sections 6, 8, 11, 13, 14 unchanged except: Q1 = strip of 24 options + Asian option; Q2 reference =
  QMC + bridge 2^20 × 4 (Black-76), QMC 2^16 × 8 (Heston); section 10 "Data" becomes the workbook table
  of spec §3 with the rule kept verbatim: "**Bloomberg data is NEVER pushed to GitHub** (licence)".
  Mandatory tests list = spec §8.
- [ ] **Step 2: README.md** — sections: objective; data (workbook not versioned, where to put it);
  install (`pip install -r requirements.txt`); run (`python -m src.run_pricing`, `python -m src.convergence all`,
  `python -m src.run_sensitivities`, notebooks); **results** copied from the generated CSVs: Q1 table
  (Black-76 / Heston prices ± SE, Kirk strip, Drive check), Q2 table (slope, N for RMSE ≤ 0.05, seconds
  per method and product), Q3 (Kirk error range); figures list; limitations (spec §10).
- [ ] **Step 3: PROGRESS.md** — append the summary of results and the open points.
- [ ] **Step 4: Run** `$PY -m pytest -q` → all pass. **Commit** `docs: CLAUDE.md, README with results`.

---

### Task 16: LaTeX report

**Files:** create `src/report_tables.py`, `report/report.tex`, `report/.gitignore` (`*.aux *.log *.out *.toc`).

- [ ] **Step 1: Ask Ben to approve installing Tectonic** (`winget install TectonicProject.Tectonic`,
  or the GitHub release zip into `%LOCALAPPDATA%\tectonic`). Without approval, stop after Step 3.
- [ ] **Step 2: Implement** `src/report_tables.py` (no extra dependency):

```python
"""Write LaTeX tables (report/tables/*.tex) from the CSV outputs."""
from pathlib import Path

import pandas as pd

T, OUT = Path("outputs/tables"), Path("report/tables")


def to_tabular(df: pd.DataFrame, fmt: dict) -> str:
    """Booktabs tabular; fmt maps column -> format string."""
    head = " & ".join(c.replace("_", r"\_") for c in df.columns) + r" \\"
    body = [" & ".join(fmt.get(c, "{}").format(v) if pd.notna(v) else "--" for c, v in row.items())
            .replace("_", r"\_") + r" \\" for _, row in df.iterrows()]
    return "\n".join([r"\begin{tabular}{" + "l" * 2 + "r" * (len(df.columns) - 2) + "}", r"\toprule",
                      head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(T / "pricing_summary.csv")[["model", "product", "price", "stderr"]]
    (OUT / "pricing.tex").write_text(to_tabular(s, {"price": "{:.4f}", "stderr": "{:.4f}"}), encoding="utf-8")
    for m in ("black76", "heston"):
        c = pd.read_csv(T / f"convergence_summary_{m}.csv").drop_duplicates(["product", "method"])
        c = c[["product", "method", "slope", "n_for_target", "seconds_for_target"]]
        (OUT / f"convergence_{m}.tex").write_text(
            to_tabular(c, {"slope": "{:.2f}", "n_for_target": "{:,.0f}", "seconds_for_target": "{:.2f}"}),
            encoding="utf-8")
    k = pd.read_csv(T / "kirk_validity.csv")
    k = k.pivot_table(index=["maturity", "rho"], columns="strike", values="rel_error").reset_index()
    k.columns = [str(c) for c in k.columns]
    (OUT / "kirk.tex").write_text(to_tabular(k, {c: "{:.2%}" for c in k.columns[2:]}).replace("%", r"\%"),
                                  encoding="utf-8")
    h = pd.read_csv(T / "heston_calibration.csv")
    keep = [c for c in ("market", "status", "kappa", "kappa_se", "xi", "xi_se") if c in h.columns]
    (OUT / "heston_calibration.tex").write_text(
        to_tabular(h[keep], {c: "{:.2f}" for c in keep[2:]}), encoding="utf-8")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Write `report/report.tex`** (French, 10–15 pages, `article`, `booktabs`, `graphicx`,
  `amsmath`, `hyperref`; figures `\includegraphics{../outputs/figures/...}`; tables `\input{tables/...}`;
  every number in the text comes from a generated table — no hand-typed result). Sections, reusing
  the structure and explanations of the Drive note v3 (`drive_import/report_heston_qmc_v3.pdf`):
  1. Introduction et questions (Q1–Q3); 2. Données et hypothèses (classeur, D2 incohérence de niveaux,
  vols 260 j vs ACT/365, courbe OIS; fig. 2); 3. Modèle (Black-76 multi-contrats, Heston/CIR, Cholesky
  par mois, ξ = 0 ⇒ Black-76); 4. Méthodes numériques (MC, antithétique, Sobol brouillé, pont brownien
  sur grille non uniforme, ordonnancement des coordonnées, dimension 1 152 vs 14 256); 5. Kirk et
  référence exacte par quadrature; 6. Résultats Q1 (`pricing.tex`, fig. 2b, contrôle Drive);
  7. Résultats Q2 (`convergence_*.tex`, fig. 3, 4, 3b); 8. Résultats Q3 (`kirk.tex`, fig. 5, sensibilité
  Heston); 9. Calibration Heston indicative et ses limites (`heston_calibration.tex`); 10. Limites
  (spec §10); 11. Conclusion; Références (Kirk 1995, Margrabe 1978, Glasserman 2003, Lord et al. 2010,
  Owen 1997, Heston 1993).
- [ ] **Step 4: Build** `$PY -m src.report_tables && cd report && tectonic report.tex` → `report/report.pdf`
  10–15 pages. Read the PDF pages to check figures/tables render.
- [ ] **Step 5: Commit** `docs: LaTeX report` (tex, tables, pdf).

---

### Task 17: Finish the branch

- [ ] **Step 1:** `$PY -m pytest -q` → all pass; `git status` clean; `git log --stat main..HEAD -- data` shows no raw data.
- [ ] **Step 2:** Use superpowers:finishing-a-development-branch. Ask Ben before merging into `main`
  and before `git push origin main --tags` (tag `v0-ou-spot` included). Never force-push.

---

## Self-review notes

- Spec coverage: §3 data → Tasks 5–6; §4 model → 7, calibration → 10 (with the base-case change below);
  §5 products → 8; §6 Q1 → 11, Q2/Q2b → 12, Q3 + sensitivities → 13; §7 layout → all; §8 tests 1–12 →
  Tasks 3–10; §9 deliverables → 11–16; D5 archive → 1–2.
- **Change vs spec D4, to validate with Ben:** the realised-variance estimator cannot identify κ, ξ
  on one year of data (power κ ≈ 29 ± 10, ξ ≈ 7.9; gas κ ≈ 12 ± 6, ξ ≈ 6.0; a 40-year synthetic test
  does not recover κ either). The plan therefore prices Heston with the Drive values (κ = 2/1.5,
  ξ = 0.8/0.6) as the base case, also prices "heston_estimated" when identified, reports the estimates
  as indicative, and covers the uncertainty with the κ, ξ sensitivity grid.
- Raw quotes stay out of versioned tables (`market_inputs.csv` → `outputs/cache/`).
