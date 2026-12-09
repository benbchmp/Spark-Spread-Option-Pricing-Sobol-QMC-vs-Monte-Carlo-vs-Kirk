"""Strip of monthly spark spread options: grid, pathwise payoff and Kirk benchmark."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.kirk import kirk_price, ou_effective_moments
from src.models import TwoFactorParams, ou_mean, ou_var, simulate_factors

_MONTHS_PER_YEAR = 12


@dataclass(frozen=True)
class StripSpec:
    """Strip definition: model, flat/forward curve, discounting and time grid."""

    params: TwoFactorParams
    forwards: np.ndarray          # (n_months, 2) [power, gas]
    discount_factors: np.ndarray  # (n_months,)
    heat_rate: float
    strike: float
    steps_per_year: int
    n_months: int
    fixing: str                   # "month_end" | "monthly_mean"

    @property
    def n_steps(self) -> int:
        """Number of grid steps; the grid must contain a whole number of steps."""
        total = self.steps_per_year * self.n_months
        if total % _MONTHS_PER_YEAR:
            raise ValueError(
                f"steps_per_year*n_months = {total} is not a multiple of 12: non-integer grid")
        return total // _MONTHS_PER_YEAR

    @property
    def dt(self) -> float:
        """Grid step in years."""
        return 1.0 / self.steps_per_year

    @property
    def month_of_step(self) -> np.ndarray:
        """Month index (0-based) of each step 1..n_steps (integer arithmetic)."""
        k = np.arange(1, self.n_steps + 1)
        return (_MONTHS_PER_YEAR * k - 1) // self.steps_per_year

    @property
    def month_end_steps(self) -> np.ndarray:
        """Step number (1-based) of the last step of each month."""
        return np.searchsorted(self.month_of_step, np.arange(self.n_months), side="right")

    @property
    def maturities(self) -> np.ndarray:
        """Payment/fixing time T_m (years) of each month: its month-end step time."""
        return self.month_end_steps * self.dt


@dataclass
class PriceResult:
    """Price estimate with its standard error and cost."""

    price: float
    stderr: float
    n_paths: int
    seconds: float


def spread_payoff(p: np.ndarray, g: np.ndarray, heat_rate: float, strike: float) -> np.ndarray:
    """max(P - H*G - K, 0)."""
    return np.maximum(p - heat_rate * g - strike, 0.0)


def prices_from_factors(spec: StripSpec, X: np.ndarray) -> np.ndarray:
    """Prices at steps 1..n_steps, shape (n_paths, n_steps, 2), with E[S_t] = F_month(t).

    X is the simulated factor array (n_paths, n_steps + 1, 2) including the initial point.
    """
    n = spec.n_steps
    t = np.arange(1, n + 1) * spec.dt
    p, g = spec.params.power, spec.params.gas
    shift = np.stack([
        ou_mean(spec.params.x0[0], p.kappa, t) + 0.5 * ou_var(p.kappa, p.sigma, t),
        ou_mean(spec.params.x0[1], g.kappa, t) + 0.5 * ou_var(g.kappa, g.sigma, t),
    ], axis=-1)
    fwd = spec.forwards[spec.month_of_step]
    return fwd * np.exp(X[:, 1:] - shift)


def strip_values(spec: StripSpec, z: np.ndarray) -> np.ndarray:
    """Discounted strip value of each path, shape (n_paths,)."""
    S = prices_from_factors(spec, simulate_factors(spec.params, spec.dt, z))
    if spec.fixing == "month_end":
        fixed = S[:, spec.month_end_steps - 1]
    elif spec.fixing == "monthly_mean":
        month = spec.month_of_step
        starts = np.searchsorted(month, np.arange(spec.n_months), side="left")
        counts = np.diff(np.append(starts, month.size))
        fixed = np.add.reduceat(S, starts, axis=1) / counts[None, :, None]
    else:
        raise ValueError(f"unknown fixing: {spec.fixing!r}")
    payoff = spread_payoff(fixed[..., 0], fixed[..., 1], spec.heat_rate, spec.strike)
    return payoff @ spec.discount_factors


def kirk_strip(spec: StripSpec) -> np.ndarray:
    """Kirk price of each monthly option at its maturity, shape (n_months,)."""
    if spec.fixing != "month_end":
        raise ValueError("Kirk requires fixing == 'month_end'")
    var_p, var_g, rho = ou_effective_moments(spec.params, spec.maturities)
    return kirk_price(spec.forwards[:, 0], spec.forwards[:, 1], spec.heat_rate, spec.strike,
                      var_p, var_g, rho, spec.discount_factors)
