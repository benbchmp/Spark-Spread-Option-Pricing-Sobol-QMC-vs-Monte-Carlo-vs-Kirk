"""Hand-coded Brownian bridge (terminal, mid, quarters, ... breadth-first).

Column j of the normal matrix drives the j-th point of `bridge_schedule`, so that
the leading (best-stratified) Sobol coordinates fix the coarse path structure.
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


def brownian_bridge(z: np.ndarray, dt: float) -> np.ndarray:
    """Build Brownian values W at steps 1..n from iid normals z (n_paths, n_steps)."""
    n_paths, n_steps = z.shape
    W = np.zeros((n_paths, n_steps + 1))
    for j, (target, left, right) in enumerate(bridge_schedule(n_steps)):
        if right < 0:
            W[:, target] = np.sqrt(n_steps * dt) * z[:, j]
            continue
        span, a, b = right - left, target - left, right - target
        mean = (b * W[:, left] + a * W[:, right]) / span
        W[:, target] = mean + np.sqrt(a * b * dt / span) * z[:, j]
    return W[:, 1:]


def bridge_increments(z: np.ndarray, dt: float) -> np.ndarray:
    """Standardised increments diff(W, prepend=0)/sqrt(dt), iid N(0,1)."""
    return np.diff(brownian_bridge(z, dt), axis=1, prepend=0.0) / np.sqrt(dt)
