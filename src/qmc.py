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
