"""Scrambled Sobol randomized quasi-Monte Carlo pricing of the spark-spread strip."""
from __future__ import annotations

import time

import numpy as np
from scipy.stats import norm, qmc

from src.brownian_bridge import bridge_increments
from src.payoff import PriceResult, StripSpec, strip_values


def sobol_normals(engine: qmc.Sobol, n_paths: int, n_steps: int, bridge: bool,
                  clip_eps: float, dt: float) -> np.ndarray:
    """N(0,1) shocks of shape (n_paths, n_steps, 2) from the next n_paths Sobol points.

    Coordinate 2j drives power and 2j+1 gas, where j is the time step (bridge=False) or
    the j-th entry of the Brownian-bridge schedule (bridge=True).
    """
    if n_paths < 1 or n_paths & (n_paths - 1):
        raise ValueError(f"Sobol needs n_paths to be a power of 2, got {n_paths}")
    u = np.clip(engine.random(n_paths), clip_eps, 1.0 - clip_eps)
    g = norm.ppf(u)
    if not bridge:
        return g.reshape(n_paths, n_steps, 2)
    return np.stack([bridge_increments(g[:, f::2], dt) for f in range(2)], axis=2)


def _one_scramble(spec: StripSpec, n_paths: int, seed: np.random.SeedSequence,
                  bridge: bool, batch_log2: int, clip_eps: float) -> float:
    """Mean strip value over n_paths points of one independently scrambled Sobol sequence."""
    engine = qmc.Sobol(d=2 * spec.n_steps, scramble=True, seed=np.random.default_rng(seed))
    batch = min(n_paths, 2 ** batch_log2)
    total = 0.0
    for _ in range(n_paths // batch):
        z = sobol_normals(engine, batch, spec.n_steps, bridge, clip_eps, spec.dt)
        total += float(strip_values(spec, z).sum())
    return total / n_paths


def price_qmc(spec: StripSpec, n_paths: int, seed: int | np.random.SeedSequence,
              bridge: bool, batch_log2: int, clip_eps: float,
              n_scrambles: int = 1) -> PriceResult:
    """Randomized QMC price: mean over independent scrambles, stderr from their spread.

    n_paths is the number of points per scramble (a power of 2); the stderr is NaN
    when n_scrambles == 1.
    """
    start = time.perf_counter()
    if n_paths < 1 or n_paths & (n_paths - 1):
        raise ValueError(f"Sobol needs n_paths to be a power of 2, got {n_paths}")
    if n_scrambles < 1:
        raise ValueError(f"n_scrambles must be >= 1, got {n_scrambles}")
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    children = ss.spawn(n_scrambles)
    means = np.array([_one_scramble(spec, n_paths, c, bridge, batch_log2, clip_eps)
                      for c in children])
    stderr = float(means.std(ddof=1) / np.sqrt(n_scrambles)) if n_scrambles > 1 else float("nan")
    return PriceResult(price=float(means.mean()), stderr=stderr, n_paths=n_paths,
                       seconds=time.perf_counter() - start)
