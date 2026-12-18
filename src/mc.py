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
