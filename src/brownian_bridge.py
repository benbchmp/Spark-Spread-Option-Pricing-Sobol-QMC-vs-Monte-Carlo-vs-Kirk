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
