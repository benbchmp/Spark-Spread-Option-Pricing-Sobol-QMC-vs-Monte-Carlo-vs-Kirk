# Calibration on Bloomberg Data — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Calibrate the two-factor OU model on the Bloomberg series (seasonality + AR(1) → κ, σ, ρ with standard errors), build the real monthly forward curve and the €STR/OIS discount curve, price the 36-month strip with calibrated inputs (Q1), and rerun the convergence protocol on the calibrated strip (Q2), folding in the four deferred review items (ruling R7).

**Architecture:** Three new single-purpose modules feed the existing engine unchanged: `src/seasonality.py` (deseasonalisation design matrix + OLS), `src/calibration.py` (AR(1)→OU mapping, ρ, shift for negative power prices), `src/market.py` (valuation date, monthly forwards, OIS bootstrap, log-linear discount factors). `src/calibrated.py` assembles a `StripSpec` and writes the Q1 tables and figure 2. The only engine change is a grid offset in `StripSpec` so the strip starts at the first month after the valuation date.

**Tech Stack:** Python ≥ 3.10, numpy, pandas, scipy, matplotlib, pyyaml, pytest (same venv).

**Spec:** `CLAUDE.md` (§2, 3, 4, 8, 10, 11, 12, 16) and the decisions dated 2026-12-09 20:30 in `PROGRESS.md` "Décisions prises" (a)–(e).

## Global Constraints

- No hard-coded parameter in `src/`: every number from `config.yaml` (maths constants excepted).
- Tests never read `data/raw/` nor import `blpapi`: they build synthetic pandas series with known parameters.
- Bloomberg data is never committed; only aggregated tables (`outputs/tables/*.csv`) and figures are versioned.
- Vectorised numpy; no Python loop over paths. Short functions, docstrings, type hints, English identifiers.
- Figures PNG 300 dpi (`outputs.dpi`) in `outputs/figures/`; tables CSV in `outputs/tables/`. Power blue `#257de0`, gas orange `#f47230`, one y-axis per chart, French labels (report figures).
- Before every commit: append to `PROGRESS.md` (never rewrite lines). Conventional commits. Never force-push.
- Run tests with `.venv\Scripts\python -m pytest` from the repo root.
- Results that contradict theory are flagged to Ben in PROGRESS.md, never tuned away.

## Decisions taken in this plan (log in PROGRESS.md "Décisions prises" in Task 1)

1. **Grid offset.** Valuation date 2026-12-09 is not a month start. `StripSpec.start_offset_steps = round(days_to_end_of_valuation_month / 365 × steps_per_year)` stub steps precede month 0 (3 for 2026-12-09: 22 days). Stub steps belong to month −1 and carry no payoff; `n_steps = start_offset_steps + steps_per_year × n_months / 12`. Default 0 leaves every synthetic result unchanged.
2. **Negative power prices (`keep_and_shift`).** The model simulates `S_P = P + c` (lognormal), with `c = data.power_shift_eur_mwh = 60.0` (> |min P| = 53.87; checked in code). Payoff `max(P − H·G − K, 0) = max(S_P − H·G − (K + c), 0)`: the calibrated spec uses power forwards `F_P + c` and strike `K + c`; payoff and Kirk code are unchanged.
3. **Deseasonalisation.** `ln(price)` (power: `ln(P + c)`) regressed by OLS on: constant, linear trend (years), `model.harmonics` = 2 annual harmonic pairs (period `model.day_count` days), and for power 6 day-of-week dummies (Monday = base). Holidays are not modelled (limitation).
4. **AR(1) on residuals, irregular calendars.** Only pairs of observations exactly one calendar day apart are used (power: all days; gas: weekday-to-next-day pairs, plus weekend points where they exist). `dt = 1 / model.day_count`. `κ = −ln b / dt`, `σ = sd(ε)·sqrt(2κ/(1−b²))`, half-life `ln 2 / κ`. `b ≥ 1` or `b ≤ 0` → `ValueError` (no OU mapping).
5. **Standard errors.** `se_κ = se_b / (b·dt)` (delta method); `se_σ ≈ σ / sqrt(2n)` (b uncertainty ignored, stated); ρ = corr(ε_P, ε_G) on dates where both have a one-day pair, `se_ρ = (1 − ρ²)/sqrt(n − 2)`.
6. **Initial state.** `x0` = last fitted residual of each factor at the valuation date (CLAUDE.md §3). With forward anchoring it has no effect on prices; it is kept because the spec asks for it.
7. **Monthly forwards.** Months start the month after the valuation date; month m in calendar year `Y0 + k` takes `Cal+k` (k = 1, 2, 3) × seasonal profile of its calendar month. Profile = median over years of (monthly mean / annual mean), renormalised to mean 1 (`model.seasonal_profile_agg: median`). Equal month weights (not hour-weighted) — stated limitation.
8. **Discount curve.** Rates are in percent. As-of value = last observation ≤ valuation date (error if older than `data.qc_max_gap_days`). Nodes: `DF(1/365) = 1/(1 + r_ON/100 · 1/360)`; OIS n = 1…5 years bootstrapped with annual fixed accruals `α = 365/360`: `DF(n) = (1 − s_n α Σ_{i<n} DF(i)) / (1 + s_n α)`. `DF(0) = 1`; log-linear interpolation in t (years) between nodes, flat-forward extrapolation beyond 5 years. Payment at `T_m` (month-end grid time).
9. **R7 items.** (i) reference seed `convergence.reference_seed` disjoint from `qmc.seed`; (ii) summary adds `slope_upper` (fit on N ≥ 2^⌈(min+max)/2⌉) and `rep_sd` (std of prices across repetitions); (iii) dead keys `qmc.scramble`, `qmc.bridge`, `simulation.antithetic` deleted; (iv) the report states that points of one curve are correlated (N-prefixes) — PROGRESS.md note only.

## Review Focus

1. Power shift `c ≤ −min(P)` → `ValueError` naming the minimum, never a NaN log. Test in Task 2.
2. Gas series with missing weekends: AR(1) must use only one-day pairs; a synthetic business-day OU must still recover κ. Test in Task 2.
3. Residual with `b ≥ 1` (unit root, e.g. a random walk) → `ValueError`, not a negative or NaN κ. Test in Task 2.
4. A rate series without a value on the valuation date (ESTRON ends 2026-12-08) → as-of previous value; a series stale by more than `qc_max_gap_days` → `ValueError`. Test in Task 3.
5. Valuation date on the last day of a month → `start_offset_steps == 0` and month 0 = next month. Test in Task 3.

---

### Task 1: Grid offset in `StripSpec` + R7 convergence fixes

**Files:** Modify `src/payoff.py`, `src/convergence.py`, `config.yaml`; Test: `tests/test_payoff.py`, `tests/test_convergence.py`.

**Interfaces:**
- Produces: `StripSpec.start_offset_steps: int = 0` (new last field, default 0). `n_steps = start_offset_steps + steps_per_year·n_months/12` (same integer check). `month_of_step` = −1 for steps `k ≤ start_offset_steps`, else `(12·(k − offset) − 1) // steps_per_year`. `month_end_steps`, `maturities`, `prices_from_factors` (stub steps use month-0 forwards), `strip_values` (monthly_mean windows exclude stub steps) follow.
- Produces: `run_protocol(spec: StripSpec, cfg: dict, log2_paths: list[int], n_repetitions: int, out_tables: Path, out_figures: Path, tag: str) -> pd.DataFrame` writing `convergence_{tag}.csv`, `convergence_summary_{tag}.csv`, `fig3_convergence_loglog_{tag}.png`, `fig4_time_to_accuracy_{tag}.png`; `main()` accepts `--spec synthetic|calibrated` (calibrated imports `calibrated_spec_from_data` from Task 4 lazily; until Task 4 exists, only `synthetic` is wired and `calibrated` raises `NotImplementedError`).
- Produces: `summarize(...)` adds columns `slope_upper`, `rep_sd`. `reference_price` uses `cfg["convergence"]["reference_seed"]`.

- [ ] **Step 1: Failing tests**

```python
def test_offset_grid(cfg):                       # tests/test_payoff.py
    s = dataclasses.replace(synthetic_spec(cfg, n_months=12), start_offset_steps=3)
    assert s.n_steps == 55
    assert (s.month_of_step[:3] == -1).all() and s.month_of_step[3] == 0
    assert s.month_end_steps[0] == 7 and np.isclose(s.maturities[0], 7 / 52)
    assert s.month_end_steps[-1] == 55

def test_offset_mc_matches_kirk(cfg):
    s = dataclasses.replace(synthetic_spec(cfg, n_months=6, strike=0.0), start_offset_steps=3)
    s = dataclasses.replace(s, discount_factors=np.exp(-cfg["synthetic"]["rate"] * s.maturities))
    r = price_mc(s, cfg["tests"]["n_paths_mc"], 1, antithetic=True, batch_log2=15)
    assert abs(r.price - kirk_strip(s).sum()) < cfg["tests"]["n_sigma"] * r.stderr

def test_offset_monthly_mean_excludes_stub(cfg):  # zero vol: monthly mean = forward
    s = dataclasses.replace(synthetic_spec(cfg, n_months=6, sigma_scale=0.0),
                            start_offset_steps=3, fixing="monthly_mean")
    v = strip_values(s, np.zeros((4, s.n_steps, 2)))
    assert np.allclose(v, kirk_strip(dataclasses.replace(s, fixing="month_end")).sum())

def test_summarize_upper_slope_and_rep_sd():     # tests/test_convergence.py, reuse _hand_runs()
    out = summarize(_hand_runs(), reference=100.0, target=0.1414213562)
    assert {"slope_upper", "rep_sd"} <= set(out.columns)
    assert np.allclose(out["rep_sd"], [0.2 * np.sqrt(2), 0.1 * np.sqrt(2)])

def test_reference_seed_disjoint(cfg):
    assert cfg["convergence"]["reference_seed"] != cfg["qmc"]["seed"]
```

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_payoff.py tests/test_convergence.py -v` → new tests FAIL.
- [ ] **Step 3: Implement.** `config.yaml`: add `convergence.reference_seed: 20261210`; delete `qmc.scramble`, `qmc.bridge`, `simulation.antithetic`. `slope_upper`: OLS on points with `log2_n ≥ ceil((log2_min + log2_max)/2)` of that method (nan if < 2 points). `rep_sd`: `std(ddof=1)` of prices per method × N. Existing synthetic outputs keep the tag `synthetic`.
- [ ] **Step 4: Run** full suite → PASS (all 53 previous tests unchanged).
- [ ] **Step 5: PROGRESS.md** (decisions 1–9 of this plan in "Décisions prises") **+ commit** `feat: grid offset and convergence protocol fixes (R7)`; push.

---

### Task 2: Seasonality and OU calibration

**Files:** Create `src/seasonality.py`, `src/calibration.py`, `tests/test_calibration.py`; Modify `src/data_quality.py` (profile aggregation), `config.yaml`.

**Interfaces:**
- Consumes: `OUParams`, `TwoFactorParams` (`src/models.py`).
- Produces (`src/seasonality.py`):
  - `design_matrix(index: pd.DatetimeIndex, harmonics: int, day_count: float, trend: bool, weekday_dummies: bool) -> pd.DataFrame`
  - `deseasonalize(log_s: pd.Series, harmonics: int, day_count: float, trend: bool, weekday_dummies: bool) -> tuple[pd.Series, pd.Series]` → (residual, OLS coefficients).
- Produces (`src/data_quality.py`): `monthly_profile(s: pd.Series, agg: str = "mean") -> pd.Series` (`"mean"` | `"median"` across years; unknown → `ValueError`).
- Produces (`src/calibration.py`):
  - `@dataclass(frozen=True) OUFit: kappa, sigma, half_life, se_kappa, se_sigma, b, n: int, residuals: pd.Series` (residuals = AR(1) ε indexed by the later date of each pair).
  - `shifted_log_power(p: pd.Series, shift: float) -> pd.Series` (`ValueError` if `shift ≤ −p.min()`).
  - `fit_ar1(x: pd.Series, dt: float) -> OUFit` (one-day pairs only; `ValueError` if `b ≥ 1` or `b ≤ 0`).
  - `fit_rho(eps_p: pd.Series, eps_g: pd.Series) -> tuple[float, float, int]` (ρ, se, n on common dates).
  - `@dataclass(frozen=True) Calibration: params: TwoFactorParams, power: OUFit, gas: OUFit, rho_se: float, rho_n: int, shift: float`
  - `calibrate(power: pd.Series, gas: pd.Series, cfg: dict) -> Calibration` (x0 = last deseasonalised residual of each factor).
- Config: `model.trend: true`, `model.seasonal_profile_agg: median`, `data.power_shift_eur_mwh: 60.0`.

- [ ] **Step 1: Failing tests** — helper `_simulate_ou_daily(kappa, sigma, n_days, seed, start="2017-01-01")` (exact daily OU, dt = 1/365) in the test file.

```python
def test_fit_ar1_recovers_ou():
    x = _simulate_ou_daily(20.0, 2.0, 3000, 0)
    f = fit_ar1(x, 1 / 365)
    assert abs(f.kappa - 20.0) < 3 * f.se_kappa and abs(f.sigma - 2.0) / 2.0 < 0.05
    assert np.isclose(f.half_life, np.log(2) / f.kappa)

def test_fit_ar1_business_days_only():           # Review Focus 2
    x = _simulate_ou_daily(3.0, 0.6, 3000, 1)
    f = fit_ar1(x[x.index.day_of_week < 5], 1 / 365)
    assert abs(f.kappa - 3.0) < 3 * f.se_kappa

def test_fit_ar1_unit_root_raises():             # Review Focus 3
    rw = pd.Series(np.cumsum(np.random.default_rng(2).normal(size=3000)),
                   index=pd.date_range("2017-01-01", periods=3000))
    with pytest.raises(ValueError):
        fit_ar1(rw, 1 / 365)

def test_shift_must_exceed_min():                # Review Focus 1
    p = pd.Series([50.0, -53.87, 80.0], index=pd.date_range("2020-01-01", periods=3))
    with pytest.raises(ValueError, match="53.87"):
        shifted_log_power(p, 53.0)
    assert np.isfinite(shifted_log_power(p, 60.0)).all()

def test_deseasonalize_removes_harmonics_and_weekdays():
    idx = pd.date_range("2017-01-01", periods=2000)
    t = np.arange(2000) / 365.0
    s = pd.Series(4 + 0.3 * np.sin(2 * np.pi * t) + 0.2 * (idx.day_of_week >= 5), index=idx)
    res, _ = deseasonalize(s, harmonics=2, day_count=365.0, trend=True, weekday_dummies=True)
    assert np.abs(res).max() < 1e-8

def test_fit_rho_recovers_correlation():
    rng = np.random.default_rng(3); z = rng.normal(size=(5000, 2))
    idx = pd.date_range("2017-01-01", periods=5000)
    a = pd.Series(z[:, 0], index=idx); b = pd.Series(0.6 * z[:, 0] + 0.8 * z[:, 1], index=idx)
    rho, se, n = fit_rho(a, b[::2])              # partial overlap
    assert n == 2500 and abs(rho - 0.6) < 3 * se

def test_monthly_profile_median():
    idx = pd.date_range("2017-01-01", "2019-12-31")
    s = pd.Series(1.0, index=idx); s[(idx.year == 2018) & (idx.month == 1)] = 10.0
    assert np.isclose(monthly_profile(s, "median")[1] / monthly_profile(s, "median")[2], 1.0)
```

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_calibration.py -v` → FAIL.
- [ ] **Step 3: Implement** (decisions 2–6). Design matrix columns: `const`, `trend` (years since first date), `cos_k`, `sin_k` for k = 1..harmonics, `dow_1..dow_6` when `weekday_dummies`. OLS with `np.linalg.lstsq`. `fit_ar1`: build pairs where `index.diff() == 1 day`, regress `x_t` on `[1, x_{t−1}]`, `se_b` from the OLS covariance. `calibrate`: power residual from `shifted_log_power(power, shift)` with weekday dummies, gas from `ln(gas)` without; ρ from the two `OUFit.residuals`.
- [ ] **Step 4: Run** full suite → PASS.
- [ ] **Step 5: PROGRESS.md + commit** `feat: seasonality and OU calibration with standard errors`; push.

---

### Task 3: Market data — valuation date, monthly forwards, OIS discount curve

**Files:** Create `src/market.py`, `tests/test_market.py`; Modify `config.yaml`.

**Interfaces:**
- Consumes: `monthly_profile` (Task 2).
- Produces (`src/market.py`):
  - `asof(s: pd.Series, date: pd.Timestamp, max_gap_days: int) -> float` (last value ≤ date; `ValueError` if none or older than `max_gap_days`).
  - `start_offset_steps(valuation: pd.Timestamp, steps_per_year: int, day_count: float) -> int` (decision 1).
  - `monthly_forwards(cal: dict[int, float], profile: pd.Series, valuation: pd.Timestamp, n_months: int) -> pd.DataFrame` index = first day of each month (month after valuation onward), column `forward`; `cal` maps calendar year → Cal price; missing year → `ValueError`.
  - `ois_nodes(on_rate_pct: float, swap_rates_pct: list[float], accrual: float) -> tuple[np.ndarray, np.ndarray]` → (t in years, DF), including `(0, 1)`.
  - `discount_factors(nodes_t: np.ndarray, nodes_df: np.ndarray, t: np.ndarray) -> np.ndarray` (log-linear; flat-forward extrapolation beyond last node).
- Config: section `market:` with `power_cal_series: [power_de_cal1, power_de_cal2, power_de_cal3]`, `gas_cal_series: [gas_ttf_cal1, gas_ttf_cal2, gas_ttf_cal3]`, `on_series: estr_on`, `swap_series: [eur_ois_1y, eur_ois_2y, eur_ois_3y, eur_ois_4y, eur_ois_5y]`, `money_market_basis: 360.0`.

- [ ] **Step 1: Failing tests**

```python
def test_asof_previous_value_and_stale():         # Review Focus 4
    s = pd.Series([2.4, 2.5], index=pd.to_datetime(["2026-12-07", "2026-12-08"]))
    assert asof(s, pd.Timestamp("2026-12-09"), 5) == 2.5
    with pytest.raises(ValueError):
        asof(s, pd.Timestamp("2026-12-20"), 5)

def test_offset_steps():                          # Review Focus 5
    assert start_offset_steps(pd.Timestamp("2026-12-09"), 52, 365.0) == 3
    assert start_offset_steps(pd.Timestamp("2026-11-30"), 52, 365.0) == 0

def test_monthly_forwards_average_to_cal():
    prof = pd.Series(np.linspace(0.8, 1.2, 12), index=range(1, 13)); prof /= prof.mean()
    f = monthly_forwards({2027: 100.0, 2028: 90.0, 2029: 80.0}, prof, pd.Timestamp("2026-12-09"), 36)
    assert f.index[0] == pd.Timestamp("2027-01-01") and len(f) == 36
    assert np.allclose(f["forward"].groupby(f.index.year).mean(), [100.0, 90.0, 80.0])

def test_ois_flat_curve():
    t, df = ois_nodes(2.0, [2.0] * 5, 365 / 360)
    assert np.isclose(df[t == 1.0][0], 1 / (1 + 0.02 * 365 / 360))
    assert np.isclose(df[t == 5.0][0], (1 + 0.02 * 365 / 360) ** -5, rtol=1e-10)

def test_log_linear_interpolation():
    t = np.array([0.0, 1.0, 2.0]); df = np.array([1.0, 0.98, 0.95])
    assert np.isclose(discount_factors(t, df, np.array([1.5]))[0], np.sqrt(0.98 * 0.95))
    assert discount_factors(t, df, np.array([3.0]))[0] < 0.95
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (decisions 1, 7, 8). **Step 4: Run** full suite → PASS.
- [ ] **Step 5: PROGRESS.md + commit** `feat: monthly forwards and OIS discount curve`; push.

---

### Task 4: Calibrated strip, Q1 pricing tables and figure 2

**Files:** Create `src/calibrated.py`, `tests/test_calibrated.py`; Modify `src/convergence.py` (wire `--spec calibrated`).

**Interfaces:**
- Consumes: `calibrate` (Task 2), `market.*` (Task 3), `StripSpec(start_offset_steps)`, `run_protocol(spec, ..., tag)` (Task 1), `kirk_strip`, `price_mc`, `price_qmc`, `reference_price`, `load_series`.
- Produces (`src/calibrated.py`):
  - `build_spec(calib: Calibration, forwards: pd.DataFrame, discount: tuple[np.ndarray, np.ndarray], valuation: pd.Timestamp, cfg: dict) -> StripSpec` — `forwards` columns `power`, `gas`; power forwards `+ calib.shift`, strike `K + calib.shift` (decision 2); discount factors at `spec.maturities`.
  - `calibrated_spec_from_data(cfg: dict) -> tuple[StripSpec, dict]` — loads series, valuation date = last date common to all six Cal series, returns the spec and a dict of DataFrames: `params`, `forwards`, `discount`.
  - `main()` — writes `outputs/tables/calibration_params.csv` (factor, κ, se_κ, half-life days, σ, se_σ, b, n, x0; ρ row with se and n; shift c), `monthly_forwards.csv`, `discount_curve.csv` (nodes and DF at each T_m), `strip_price_calibrated.csv` (Kirk strip, reference QMC+bridge price ± se, MC antithetic 2^18 ± se, all in €/MWh; per-month Kirk prices with P/G forwards and DF), and `outputs/figures/fig2_simulated_paths.png` (2 panels, power and gas: 20 simulated weekly paths in light colour, forward curve and 5–95 % band of 2^14 paths; original price units, i.e. power `S_P − c`).

- [ ] **Step 1: Failing tests** (synthetic `Calibration` and forward/discount objects built in the test, no data):

```python
def test_shift_invariance_with_kirk(cfg):
    """Pricing P = S - c with shifted spec equals Kirk on the shifted inputs; at c = 0 equals base."""
    calib = _fake_calibration(cfg, shift=0.0)
    s0 = build_spec(calib, _flat_forwards(6, 90.0, 35.0), _flat_curve(0.02), pd.Timestamp("2026-11-30"), _cfg6(cfg))
    base = synthetic_spec(cfg, n_months=6)
    assert np.allclose(kirk_strip(s0), kirk_strip(base))

def test_shifted_spec_uses_f_plus_c_and_k_plus_c(cfg):
    s = build_spec(_fake_calibration(cfg, shift=60.0), _flat_forwards(6, 90.0, 35.0), _flat_curve(0.02),
                   pd.Timestamp("2026-12-09"), _cfg6(cfg))
    assert np.allclose(s.forwards[:, 0], 150.0) and np.isclose(s.strike, cfg["product"]["strike_eur_mwh"] + 60.0)
    assert s.start_offset_steps == 3 and s.discount_factors.shape == (6,)

def test_shifted_mc_matches_kirk(cfg):
    s = build_spec(_fake_calibration(cfg, shift=60.0), _flat_forwards(6, 90.0, 35.0), _flat_curve(0.02),
                   pd.Timestamp("2026-12-09"), _cfg6(cfg))
    r = price_mc(s, cfg["tests"]["n_paths_mc"], 7, antithetic=True, batch_log2=15)
    assert abs(r.price - kirk_strip(s).sum()) < cfg["tests"]["n_sigma"] * r.stderr + 0.02 * kirk_strip(s).sum()
```

(`_fake_calibration` wraps `synthetic` params in a `Calibration`; `_flat_forwards`, `_flat_curve`, `_cfg6` (n_months = 6) are test helpers. The last tolerance includes Kirk's approximation error at K + c = 63, which is no longer small.)

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** full suite → PASS.
- [ ] **Step 5: Run on real data** (controller, local only): `.venv\Scripts\python -m src.calibrated`. Check and report: κ, half-life, σ with se for both factors; ρ; c; forwards vs Cal; DF(5y); Kirk vs reference on the calibrated strip. **Flag to Ben** any κ_G or half-life that looks implausible (crisis regime), any Kirk error > 1 %, any negative or NaN forward.
- [ ] **Step 6: PROGRESS.md** ("Résultats chiffrés obtenus": calibrated parameters with se, strip price Q1 by method) **+ commit** `feat: calibrated strip pricing and figure 2` (tables + figure only; never `data/`); push.

---

### Task 5: Convergence runs (synthetic rerun + calibrated) — controller

**Files:** outputs only (`outputs/tables/convergence*_{synthetic,calibrated}.csv`, `outputs/figures/fig3_*_{synthetic,calibrated}.png`, `fig4_*`).

- [ ] **Step 1:** Background: `.venv\Scripts\python -m src.convergence --spec synthetic` (new columns, disjoint reference seed), then `--spec calibrated`.
- [ ] **Step 2:** Check: MC slopes ≈ −0.5; QMC slope and `slope_upper` per method; N for RMSE ≤ 0.05 per method (Q2); reference − Kirk. Flag divergences to Ben.
- [ ] **Step 3: PROGRESS.md** (Q2 table for both specs; R7 (iv) note: points of one curve share N-prefixes, so they are correlated) **+ commit** `feat: convergence results on calibrated strip`; push.

---

## Out of scope (later plans)

Sensitivities grid and figure 5 (CLAUDE.md §9, Q3), notebooks 02–05, report, README results, EUA / clean spread.
