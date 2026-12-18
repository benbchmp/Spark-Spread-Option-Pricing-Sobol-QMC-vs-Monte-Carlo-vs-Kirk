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
