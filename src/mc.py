"""Plain and antithetic Monte Carlo pricing of the spark-spread strip."""
from __future__ import annotations

import time

import numpy as np

from src.payoff import PriceResult, StripSpec, strip_values


def mc_normals(rng: np.random.Generator, n_paths: int, n_steps: int,
               antithetic: bool) -> np.ndarray:
    """iid N(0,1) shocks of shape (n_paths, n_steps, 2).

    With antithetic=True the first half is z and the second half is -z.
    """
    if not antithetic:
        return rng.standard_normal((n_paths, n_steps, 2))
    if n_paths % 2:
        raise ValueError(f"antithetic sampling needs an even n_paths, got {n_paths}")
    half = rng.standard_normal((n_paths // 2, n_steps, 2))
    return np.concatenate([half, -half], axis=0)


def _batch_units(spec: StripSpec, rng: np.random.Generator, size: int,
                 antithetic: bool) -> np.ndarray:
    """Independent estimator units of one batch: path values, or pair averages if antithetic."""
    v = strip_values(spec, mc_normals(rng, size, spec.n_steps, antithetic))
    if antithetic:
        half = size // 2
        return 0.5 * (v[:half] + v[half:])
    return v


def price_mc(spec: StripSpec, n_paths: int, seed: int | np.random.SeedSequence,
             antithetic: bool, batch_log2: int) -> PriceResult:
    """Monte Carlo price of the strip, in batches of 2**batch_log2 paths.

    n_paths counts all paths (antithetic ones included). The standard error is computed on
    the iid units: the paths, or the n_paths/2 pair averages when antithetic.
    """
    start = time.perf_counter()
    if antithetic and n_paths % 2:
        raise ValueError(f"antithetic sampling needs an even n_paths, got {n_paths}")
    batch = 2 ** batch_log2
    if antithetic and batch % 2:
        raise ValueError("batch size must be even for antithetic sampling (batch_log2 >= 1)")
    rng = np.random.default_rng(seed)
    units = [_batch_units(spec, rng, min(batch, n_paths - done), antithetic)
             for done in range(0, n_paths, batch)]
    u = np.concatenate(units)
    stderr = float(u.std(ddof=1) / np.sqrt(u.size))
    return PriceResult(price=float(u.mean()), stderr=stderr, n_paths=n_paths,
                       seconds=time.perf_counter() - start)
