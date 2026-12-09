# Pricing Engine on Synthetic Data — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the full pricing engine (exact two-factor OU, Kirk, MC ± antithetic, scrambled Sobol QMC ± Brownian bridge, 36-month strip, convergence protocol) and the 6 mandatory tests, running on synthetic parameters so that calibrated Bloomberg parameters can be plugged in later without code changes.

**Architecture:** Pure numpy/scipy modules, one responsibility per file. A `StripSpec` dataclass carries everything a pricer needs (OU params, monthly forwards, discount factors, H, K, grid). MC and QMC differ only in how they produce the standard normal tensor `z` of shape `(n_paths, n_steps, 2)`; a single pathwise function turns `z` into discounted strip values. Synthetic parameters live in `config.yaml` (`synthetic:`), replaced later by calibration output.

**Tech Stack:** Python ≥ 3.10, numpy (`default_rng`, `SeedSequence`), scipy (`stats.qmc.Sobol`, `stats.norm`), pandas, matplotlib, pyyaml, pytest.

**Spec:** `CLAUDE.md` (sections 2, 3, 5, 6, 7, 8, 11, 12). Read it first.

## Global Constraints

- No hard-coded parameter in `src/`: every number comes from `config.yaml` (constants of the maths like 0.5, 2 excepted).
- Seeds fixed and taken from config; repetitions derive child seeds with `np.random.SeedSequence(seed).spawn(R)`.
- Vectorised numpy; no Python loop over paths (loops over time steps / batches / bridge levels are fine).
- Short functions, docstrings, type hints; code and names in English.
- Tests never import `blpapi` nor read `data/raw/`; they use `synthetic_spec`.
- Figures: PNG 300 dpi in `outputs/figures/`; tables: CSV in `outputs/tables/`.
- Before every commit: update `PROGRESS.md` (timestamp, "Fait" with files, "Prochaine action"); append only. Conventional commit messages; push to `main` at the end of each task; never force-push; never commit data.
- Run tests with `.venv\Scripts\python -m pytest` from the repo root.

## Decisions taken in this plan (log them in PROGRESS.md "Décisions prises" in Task 1)

1. **Bridge + exact OU:** the bridge builds Brownian paths `W` on the grid; the OU exact scheme is fed `Z_k = ΔW_k / sqrt(Δt)` (iid N(0,1) exactly), then correlated with the exact conditional 2×2 covariance. Distribution is exact; the bridge only reorders which Sobol coordinates drive which variation.
2. **Fixing:** `product.fixing` ∈ {`month_end`, `monthly_mean`}, default `month_end` (open question to Ben). Kirk comparisons and all convergence/sensitivity runs use `month_end` so that Kirk and simulation price the same payoff.
3. **Grid:** `n_steps = steps_per_year × n_months / 12` (must be an integer, else `ValueError`); `model.n_steps` is removed from config (156 = 52 × 36 / 12 is derived). Step k is at `t_k = k / steps_per_year`; step k ≥ 1 belongs to month `m = (12·k − 1) // steps_per_year` (0-based), i.e. month m covers `(m/12, (m+1)/12]`. Month-end step = last step of the month; `T_m = t` of that step.
4. **Discounting for synthetic runs:** flat continuously-compounded rate `synthetic.rate`, payment at `T_m`. The €STR curve replaces it in a later plan.
5. **Memory:** pricers run in batches of `2**simulation.batch_log2` paths; QMC batches are consecutive draws of the same `Sobol` engine (identical result to a single draw).

## Review Focus

1. κ → 0 (e.g. 1e-10): `(1 − e^{−2κT})/(2κ)` must tend to `T` without NaN/inf — use `np.expm1`. Test in Task 1.
2. ρ = ±1: 2×2 Cholesky of the exact covariance is singular; must not raise and must give perfectly (anti)correlated shocks. Test in Task 1.
3. Kirk with `H·F_G + K ≤ 0` (negative strike): log undefined → `ValueError`, not NaN. Test in Task 2.
4. Antithetic with odd `n_paths` → `ValueError`. Test in Task 4.
5. `norm.ppf` on a Sobol point equal to 0 or 1 → ±inf; clip to `(qmc.clip_eps, 1 − qmc.clip_eps)`; all normals finite. Test in Task 6.

---

### Task 1: Config, OU model and exact two-factor simulation

**Files:**
- Create: `src/config.py`, `tests/conftest.py`, `tests/test_models.py`
- Modify: `config.yaml`, `src/models.py`, `src/search_tickers.py`, `src/data_loader.py`, `src/make_bdh_template.py` (use `src.config.load_config`, delete their local copies), `PROGRESS.md`

**Interfaces:**
- Produces:
  - `src/config.py`: `load_config(path: str = "config.yaml") -> dict`
  - `src/models.py`:
    - `@dataclass(frozen=True) class OUParams: kappa: float; sigma: float`
    - `@dataclass(frozen=True) class TwoFactorParams: power: OUParams; gas: OUParams; rho: float; x0: tuple[float, float] = (0.0, 0.0)`
    - `ou_mean(x0: float, kappa: float, t: np.ndarray | float) -> np.ndarray | float` = `x0·e^{−κt}`
    - `ou_var(kappa: float, sigma: float, t) -> same` = `σ²(1 − e^{−2κt})/(2κ)`, κ→0 limit `σ²t`
    - `ou_cov(params: TwoFactorParams, t) -> same` = `ρσ_Pσ_G(1 − e^{−(κ_P+κ_G)t})/(κ_P+κ_G)`
    - `simulate_factors(params: TwoFactorParams, dt: float, z: np.ndarray) -> np.ndarray` — `z` shape `(n_paths, n_steps, 2)` iid N(0,1); returns `X` shape `(n_paths, n_steps + 1, 2)`, `X[:, 0] = x0`.

- [ ] **Step 1: Edit `config.yaml`**
  Delete `model.n_steps`. Add:
  ```yaml
  product:
    fixing: month_end          # month_end | monthly_mean (open question to Ben)
  simulation:
    batch_log2: 15
  qmc:
    clip_eps: 1.0e-12
  synthetic:                    # placeholder parameters until calibration (Task "Calibration")
    power: {kappa: 20.0, sigma: 2.0, forward: 90.0}
    gas:   {kappa: 3.0,  sigma: 0.6, forward: 35.0}
    rho: 0.5
    rate: 0.02
  tests:
    n_paths_mc: 200000
    n_sigma: 3.0
    n_months_small: 6
  ```
  (merge into the existing sections, don't duplicate keys).

- [ ] **Step 2: Write `tests/conftest.py`** with a session fixture `cfg` returning `load_config()`.

- [ ] **Step 3: Write the failing tests in `tests/test_models.py`**

```python
def test_ou_var_small_kappa_limit():
    assert np.isclose(ou_var(1e-10, 2.0, 3.0), 4.0 * 3.0, rtol=1e-8)

def test_simulated_ou_mean_matches_analytic(cfg):          # mandatory test 3
    p = TwoFactorParams(OUParams(20.0, 2.0), OUParams(3.0, 0.6), 0.5, x0=(0.4, -0.2))
    rng = np.random.default_rng(cfg["simulation"]["seed"])
    z = rng.standard_normal((100_000, 26, 2)); dt = 1 / 52
    X = simulate_factors(p, dt, z)
    t = 26 * dt
    for i, (x0, op) in enumerate([(0.4, p.power), (-0.2, p.gas)]):
        se = np.sqrt(ou_var(op.kappa, op.sigma, t) / 100_000)
        assert abs(X[:, -1, i].mean() - ou_mean(x0, op.kappa, t)) < 4 * se
        assert np.isclose(X[:, -1, i].var(), ou_var(op.kappa, op.sigma, t), rtol=0.02)

def test_simulated_terminal_covariance_matches_analytic(cfg):
    # same p, z as above; np.cov(X[:, -1, 0], X[:, -1, 1])[0, 1] ≈ ou_cov(p, t) within rtol=0.03

def test_rho_one_gives_identical_shocks():
    p = TwoFactorParams(OUParams(5.0, 1.0), OUParams(5.0, 1.0), 1.0)
    z = np.random.default_rng(0).standard_normal((1000, 10, 2))
    X = simulate_factors(p, 1 / 52, z)
    assert np.all(np.isfinite(X)) and np.allclose(X[..., 0], X[..., 1])
```

- [ ] **Step 4: Run** `.venv\Scripts\python -m pytest tests/test_models.py -v` → FAIL (ImportError).

- [ ] **Step 5: Implement `src/config.py` and `src/models.py`.**
  Exact step (constant dt): `X_{k+1} = e^{−κΔ}X_k + ε_k` with `ε_k ~ N(0, Σ)`, `Σ = [[ou_var_P(Δ), ou_cov(Δ)], [ou_cov(Δ), ou_var_G(Δ)]]`. Use the explicit 2×2 Cholesky so ρ = ±1 does not raise:
  ```python
  a = sqrt(v_p); b = c / a; d = sqrt(max(v_g - b * b, 0.0))
  eps_p = a * z[..., 0]; eps_g = b * z[..., 0] + d * z[..., 1]
  ```
  Use `-np.expm1(-x)` for `1 − e^{−x}` and divide by κ only when κ > 0 (κ = 0 → `σ²t`). If `v_p = 0` (σ = 0, used by the zero-vol test) set `b = 0` instead of dividing.

- [ ] **Step 6: Run** the tests → PASS. Run the whole suite → PASS.

- [ ] **Step 7: Update PROGRESS.md** (decisions 1–5 above, files, next action) **and commit**
  `git add config.yaml src/config.py src/models.py src/search_tickers.py src/data_loader.py src/make_bdh_template.py tests/ PROGRESS.md`
  `git commit -m "feat: exact two-factor OU model and shared config loader"`; `git push`.

---

### Task 2: Kirk and Margrabe

**Files:** Modify `src/kirk.py`; Create `tests/test_kirk.py`

**Interfaces:**
- Consumes: `TwoFactorParams`, `ou_var`, `ou_cov` (Task 1).
- Produces:
  - `margrabe_price(f1, f2, total_var1, total_var2, rho, df) -> np.ndarray` (exchange option on `f1` vs `f2`, `f2` already includes H).
  - `kirk_price(f_p, f_g, heat_rate, strike, total_var_p, total_var_g, rho, df) -> np.ndarray` — vectorised over arrays; raises `ValueError` if any `heat_rate·f_g + strike ≤ 0`; if `σ_K² = 0` returns `df·max(f_p − H·f_g − K, 0)`.
  - `ou_effective_moments(params: TwoFactorParams, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]` → `(var_p, var_g, rho_eff)`; `rho_eff = ou_cov/sqrt(var_p·var_g)`.

Kirk formula exactly as CLAUDE.md §5 (total variances, no extra T). In `ou_effective_moments`, when `var_p·var_g = 0` return `rho_eff = 0` (no 0/0).

- [ ] **Step 1: Failing tests**

```python
def test_kirk_zero_strike_equals_margrabe():                 # mandatory test 1
    f_p = np.array([90.0, 50.0]); f_g = np.array([35.0, 30.0]); H = 2.0
    vp = np.array([0.1, 0.3]); vg = np.array([0.05, 0.2]); rho = np.array([0.5, 0.9]); df = np.array([0.98, 0.95])
    np.testing.assert_allclose(kirk_price(f_p, f_g, H, 0.0, vp, vg, rho, df),
                               margrabe_price(f_p, H * f_g, vp, vg, rho, df), rtol=1e-12)

def test_margrabe_known_value():
    # f1=f2=100, var1=var2=0.04, rho=0 -> sigma^2=0.08; price = 100*(2N(sqrt(.08)/2)-1)
    expected = 100 * (2 * norm.cdf(np.sqrt(0.08) / 2) - 1)
    assert np.isclose(margrabe_price(100.0, 100.0, 0.04, 0.04, 0.0, 1.0), expected, rtol=1e-12)

def test_kirk_zero_variance_is_intrinsic():
    assert np.isclose(kirk_price(90.0, 35.0, 2.0, 3.0, 0.0, 0.0, 0.5, 0.9), 0.9 * 17.0)

def test_kirk_rejects_nonpositive_effective_strike():
    with pytest.raises(ValueError):
        kirk_price(90.0, 35.0, 2.0, -80.0, 0.1, 0.1, 0.5, 1.0)

def test_effective_rho_tends_to_rho_for_equal_kappas():
    p = TwoFactorParams(OUParams(3.0, 1.0), OUParams(3.0, 0.5), 0.7)
    _, _, r = ou_effective_moments(p, np.array([0.5, 3.0]))
    np.testing.assert_allclose(r, 0.7, rtol=1e-12)
```

- [ ] **Step 2: Run** `pytest tests/test_kirk.py -v` → FAIL.
- [ ] **Step 3: Implement** in `src/kirk.py`.
- [ ] **Step 4: Run** → PASS; full suite → PASS.
- [ ] **Step 5: PROGRESS.md + commit** `feat: Kirk and Margrabe with OU effective moments`; push.

---

### Task 3: Product, grid, synthetic market and pathwise strip value

**Files:** Modify `src/payoff.py`; Create `src/synthetic.py`, `tests/test_payoff.py`

**Interfaces:**
- Consumes: `TwoFactorParams`, `OUParams`, `ou_mean`, `ou_var`, `simulate_factors` (Task 1); `ou_effective_moments`, `kirk_price` (Task 2).
- Produces in `src/payoff.py`:
  - `@dataclass(frozen=True) class StripSpec: params: TwoFactorParams; forwards: np.ndarray  # (n_months, 2) [power, gas]; discount_factors: np.ndarray  # (n_months,); heat_rate: float; strike: float; steps_per_year: int; n_months: int; fixing: str` with properties `n_steps: int` (raises `ValueError` if not integer, see Decision 3), `dt: float`, `month_of_step: np.ndarray` (shape `(n_steps,)` for steps 1..n), `maturities: np.ndarray` (`T_m`, shape `(n_months,)`).
  - `@dataclass class PriceResult: price: float; stderr: float; n_paths: int; seconds: float`
  - `spread_payoff(p: np.ndarray, g: np.ndarray, heat_rate: float, strike: float) -> np.ndarray`
  - `prices_from_factors(spec: StripSpec, X: np.ndarray) -> np.ndarray` — `(n_paths, n_steps, 2)` prices at steps 1..n: `S = F_month · exp(X − ou_mean − ½ou_var)` per factor (so `E[S_t] = F`).
  - `strip_values(spec: StripSpec, z: np.ndarray) -> np.ndarray` — `(n_paths,)` discounted sum over months of the payoff; fixing `month_end` uses the price at the month-end step, `monthly_mean` the average over the month's steps.
  - `kirk_strip(spec: StripSpec) -> np.ndarray` — `(n_months,)` Kirk prices at `T_m` (requires `fixing == "month_end"`, else `ValueError`).
- Produces in `src/synthetic.py`:
  - `synthetic_spec(cfg: dict, n_months: int | None = None, strike: float | None = None, rho: float | None = None, sigma_scale: float = 1.0, kappa_power_mult: float = 1.0) -> StripSpec` — flat forwards, `df_m = exp(−rate·T_m)`, defaults from `product:`/`model:`/`synthetic:`.

- [ ] **Step 1: Failing tests**

```python
def test_n_steps_and_month_mapping(cfg):
    s = synthetic_spec(cfg)                                  # 36 months, 52 steps/yr
    assert s.n_steps == 156
    m = s.month_of_step
    assert m[0] == 0 and m[-1] == 35 and np.all(np.diff(m) >= 0)
    assert set(np.bincount(m)) <= {4, 5}
    assert np.isclose(s.maturities[-1], 3.0)

def test_non_integer_grid_raises(cfg):
    with pytest.raises(ValueError):
        synthetic_spec(cfg, n_months=5).n_steps              # 52*5/12 not integer

def test_simulated_prices_match_forwards(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    z = np.random.default_rng(1).standard_normal((200_000, s.n_steps, 2))
    S = prices_from_factors(s, simulate_factors(s.params, s.dt, z))
    np.testing.assert_allclose(S[:, -1].mean(axis=0), s.forwards[-1], rtol=0.01)

def test_zero_vol_gives_intrinsic_strip(cfg):                # mandatory test 4
    s = synthetic_spec(cfg, sigma_scale=0.0)
    z = np.random.default_rng(2).standard_normal((16, s.n_steps, 2))
    intrinsic = s.discount_factors * np.maximum(s.forwards[:, 0] - s.heat_rate * s.forwards[:, 1] - s.strike, 0)
    np.testing.assert_allclose(strip_values(s, z), intrinsic.sum(), rtol=1e-12)
    np.testing.assert_allclose(kirk_strip(s), intrinsic, rtol=1e-12)
```

- [ ] **Step 2: Run** `pytest tests/test_payoff.py -v` → FAIL.
- [ ] **Step 3: Implement** `src/payoff.py`, `src/synthetic.py` (month mapping formula from Decision 3, integer arithmetic only).
- [ ] **Step 4: Run** → PASS; full suite → PASS.
- [ ] **Step 5: PROGRESS.md + commit** `feat: strip product, grid and synthetic market`; push.

---

### Task 4: Monte Carlo (plain and antithetic)

**Files:** Modify `src/mc.py`; Create `tests/test_mc.py`

**Interfaces:**
- Consumes: `StripSpec`, `PriceResult`, `strip_values`, `kirk_strip` (Task 3).
- Produces:
  - `mc_normals(rng: np.random.Generator, n_paths: int, n_steps: int, antithetic: bool) -> np.ndarray` `(n_paths, n_steps, 2)`; antithetic → first half `z`, second half `−z`; odd `n_paths` with antithetic → `ValueError`.
  - `price_mc(spec: StripSpec, n_paths: int, seed: int | np.random.SeedSequence, antithetic: bool, batch_log2: int) -> PriceResult` — batches of `2**batch_log2` paths (each batch even); stderr from path values, or from pair averages when antithetic; `seconds` = `time.perf_counter` around the whole call.

- [ ] **Step 1: Failing tests**

```python
@pytest.mark.parametrize("antithetic", [False, True])
def test_mc_matches_kirk_at_zero_strike(cfg, antithetic):     # mandatory test 2
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"], strike=0.0)
    r = price_mc(s, cfg["tests"]["n_paths_mc"], cfg["simulation"]["seed"], antithetic, cfg["simulation"]["batch_log2"])
    assert abs(r.price - kirk_strip(s).sum()) < cfg["tests"]["n_sigma"] * r.stderr

def test_antithetic_odd_paths_raises():
    with pytest.raises(ValueError):
        mc_normals(np.random.default_rng(0), 11, 4, antithetic=True)

def test_mc_reproducible_with_same_seed(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    a = price_mc(s, 4096, 7, False, 10); b = price_mc(s, 4096, 7, False, 10)
    assert a.price == b.price and a.stderr > 0

def test_antithetic_reduces_stderr(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    assert price_mc(s, 2**14, 3, True, 12).stderr < price_mc(s, 2**14, 3, False, 12).stderr
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: PROGRESS.md** (record MC price ± SE vs Kirk for the 6-month K=0 case under "Résultats chiffrés", labelled *synthetic*) **+ commit** `feat: Monte Carlo pricer with antithetic variates`; push.

---

### Task 5: Brownian bridge

**Files:** Modify `src/brownian_bridge.py`; Create `tests/test_brownian_bridge.py`

**Interfaces:**
- Produces:
  - `bridge_schedule(n_steps: int) -> list[tuple[int, int, int]]` — construction order of `(target, left, right)` grid indices in 0..n_steps (index 0 = time 0, W=0); first entry `(n_steps, 0, -1)` = terminal (no right point); then breadth-first bisection of index intervals; works for any `n_steps ≥ 1` (not only powers of 2). Length = `n_steps`.
  - `brownian_bridge(z: np.ndarray, dt: float) -> np.ndarray` — `z` `(n_paths, n_steps)`, column j used for `bridge_schedule[j]`; returns `W` at steps 1..n `(n_paths, n_steps)`.
  - `bridge_increments(z: np.ndarray, dt: float) -> np.ndarray` — `diff(W, prepend=0)/sqrt(dt)`, iid N(0,1).

Algorithm (not determined by the signature):
```python
# schedule: queue = [(0, n)]; first emit (n, 0, -1)
# while queue: (l, r) = pop front; if r - l > 1: m = (l + r) // 2; emit (m, l, r); push (l, m), (m, r)
# fill: W[n] = sqrt(n*dt) * z[:, 0]
#       W[m] = ((r-m)*W[l] + (m-l)*W[r])/(r-l) + sqrt((m-l)*(r-m)*dt/(r-l)) * z[:, j]
```

- [ ] **Step 1: Failing tests**

```python
@pytest.mark.parametrize("n_steps", [156, 7, 1])
def test_bridge_variance_equals_t(n_steps):                  # mandatory test 5
    z = np.random.default_rng(0).standard_normal((200_000, n_steps)); dt = 1 / 52
    W = brownian_bridge(z, dt)
    t = dt * np.arange(1, n_steps + 1)
    np.testing.assert_allclose(W.var(axis=0), t, rtol=0.02)

def test_bridge_covariance_is_min_s_t():
    z = np.random.default_rng(1).standard_normal((200_000, 8)); W = brownian_bridge(z, 1.0)
    assert np.isclose(np.cov(W[:, 2], W[:, 6])[0, 1], 3.0, rtol=0.03)

def test_schedule_starts_with_terminal_then_mid():
    sch = bridge_schedule(156)
    assert sch[0] == (156, 0, -1) and sch[1] == (78, 0, 156) and len(sch) == 156
    assert sorted(t for t, _, _ in sch) == list(range(1, 157))

def test_bridge_increments_are_standard_normal():
    z = np.random.default_rng(2).standard_normal((100_000, 20)); e = bridge_increments(z, 1 / 52)
    np.testing.assert_allclose(e.std(axis=0), 1.0, rtol=0.02)
    assert abs(np.corrcoef(e[:, 3], e[:, 11])[0, 1]) < 0.02
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: PROGRESS.md + commit** `feat: Brownian bridge with breadth-first construction`; push.

---

### Task 6: Scrambled Sobol QMC (with / without bridge)

**Files:** Modify `src/qmc.py`; Create `tests/test_qmc.py`

**Interfaces:**
- Consumes: `bridge_increments`, `bridge_schedule` (Task 5); `StripSpec`, `PriceResult`, `strip_values`, `kirk_strip` (Task 3).
- Produces:
  - `sobol_normals(engine: scipy.stats.qmc.Sobol, n_paths: int, n_steps: int, bridge: bool, clip_eps: float, dt: float) -> np.ndarray` `(n_paths, n_steps, 2)`; `n_paths` not a power of 2 → `ValueError`. Draw with `engine.random(n_paths)` (consecutive calls continue the sequence), `u = clip(u, eps, 1−eps)`, `g = norm.ppf(u)`.
    Coordinate mapping (both modes interleaved): coordinate `2j` → power, `2j+1` → gas, for `j = 0..n_steps−1`.
    - `bridge=False`: `j` = time step j (sequential construction).
    - `bridge=True`: `j` = j-th entry of `bridge_schedule`, then `bridge_increments` per factor.
  - `price_qmc(spec: StripSpec, n_paths: int, seed: int | np.random.SeedSequence, bridge: bool, batch_log2: int, clip_eps: float, n_scrambles: int = 1) -> PriceResult` — `Sobol(d=2*n_steps, scramble=True, seed=child)` per scramble (children from `SeedSequence(seed).spawn(n_scrambles)`); batches of `min(n_paths, 2**batch_log2)` from the same engine; `price` = mean over scrambles; `stderr` = std over scrambles / sqrt(n_scrambles) (`nan` if 1).

- [ ] **Step 1: Failing tests**

```python
def test_sobol_requires_power_of_two():                      # mandatory test 6
    eng = qmc.Sobol(8, scramble=True, seed=0)
    with pytest.raises(ValueError):
        sobol_normals(eng, 1000, 4, False, 1e-12, 1 / 52)

@pytest.mark.parametrize("bridge", [False, True])
def test_sobol_normals_finite_and_standard(bridge):
    g = sobol_normals(qmc.Sobol(2 * 26, scramble=True, seed=1), 2**14, 26, bridge, 1e-12, 1 / 52)
    assert np.all(np.isfinite(g)); np.testing.assert_allclose(g.std(axis=0), 1.0, rtol=0.03)

def test_batched_equals_single_draw(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    a = price_qmc(s, 2**10, 5, True, 10, 1e-12); b = price_qmc(s, 2**10, 5, True, 6, 1e-12)
    assert np.isclose(a.price, b.price, rtol=1e-12)

@pytest.mark.parametrize("bridge", [False, True])
def test_qmc_matches_kirk_at_zero_strike(cfg, bridge):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"], strike=0.0)
    r = price_qmc(s, 2**14, cfg["qmc"]["seed"], bridge, 14, cfg["qmc"]["clip_eps"], n_scrambles=8)
    assert abs(r.price - kirk_strip(s).sum()) < cfg["tests"]["n_sigma"] * r.stderr + 1e-3
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: PROGRESS.md + commit** `feat: scrambled Sobol QMC with optional Brownian bridge`; push.

---

### Task 7: Convergence protocol, tables and figures 3–4 (synthetic run)

**Files:** Modify `src/convergence.py`; Create `tests/test_convergence.py`; outputs `outputs/tables/convergence_synthetic.csv`, `outputs/tables/convergence_summary_synthetic.csv`, `outputs/figures/fig3_convergence_loglog_synthetic.png`, `outputs/figures/fig4_time_to_accuracy_synthetic.png`

**Interfaces:**
- Consumes: `price_mc` (Task 4), `price_qmc` (Task 6), `synthetic_spec` (Task 3), `load_config` (Task 1).
- Produces:
  - `METHODS = ("mc", "mc_antithetic", "qmc", "qmc_bridge")`
  - `price_with(method: str, spec: StripSpec, n_paths: int, seed, cfg: dict) -> PriceResult`
  - `reference_price(spec: StripSpec, cfg: dict) -> PriceResult` — QMC + bridge, `2**convergence.reference_log2_paths`, `convergence.reference_n_scrambles` scrambles.
  - `run_convergence(spec: StripSpec, cfg: dict, log2_paths: list[int], n_repetitions: int) -> pd.DataFrame` columns `method, log2_n, n_paths, rep, price, seconds`; repetition seeds from `SeedSequence(seed).spawn(n_repetitions)`.
  - `loglog_slope(n_paths: np.ndarray, rmse: np.ndarray) -> float` (OLS on log-log).
  - `paths_for_target(n_paths: np.ndarray, rmse: np.ndarray, target: float) -> float` — log-log linear interpolation at first crossing; `nan` if never reached.
  - `summarize(runs: pd.DataFrame, reference: float, target: float) -> pd.DataFrame` — per method×n: `rmse, mean_seconds, rmse_x_time`; per method: `slope, n_for_target, seconds_for_target`.
  - `plot_convergence(summary, path)`, `plot_time_to_accuracy(summary, path)` (300 dpi from `outputs.dpi`).
  - `main()` — synthetic spec, full protocol from `convergence:` config, writes the 2 tables and 2 figures.

- [ ] **Step 1: Failing tests**

```python
def test_loglog_slope_exact():
    n = 2.0 ** np.arange(8, 15); assert np.isclose(loglog_slope(n, 3 * n**-0.5), -0.5)

def test_paths_for_target_interpolates_and_nan():
    n = np.array([256.0, 1024.0]); r = np.array([0.2, 0.1])
    assert np.isclose(paths_for_target(n, r, 0.1414213562), 512.0, rtol=1e-6)
    assert np.isnan(paths_for_target(n, r, 0.01))

def test_run_convergence_smoke(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    df = run_convergence(s, cfg, log2_paths=[6, 7], n_repetitions=2)
    assert len(df) == 4 * 2 * 2 and set(df["method"]) == set(METHODS)
    assert df.groupby("method")["price"].nunique().min() > 1   # repetitions really differ
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: Run the full synthetic protocol** `.venv\Scripts\python -m src.convergence` (long: reference 2^21 × 4 scrambles and up to 2^18 × 20 reps × 4 methods; run in background). Check: MC slopes ≈ −0.5; QMC + bridge slope steeper than QMC without bridge; reference − Kirk strip difference reported. **Flag any divergence to Ben instead of tuning.**
- [ ] **Step 6: PROGRESS.md** (slopes, N for RMSE ≤ 0.05, seconds, reference price, Kirk strip — all labelled *synthetic parameters*) **+ commit** `feat: convergence protocol with synthetic results`; push. Tables/figures are aggregated results → versioned.

---

## Out of scope (later plans, after Bloomberg data)

Calibration (`seasonality.py`, `calibration.py`), real forward curve and seasonal profile, €STR/swap discounting, sensitivities grid (CLAUDE.md §9), notebooks 01–05, report.
