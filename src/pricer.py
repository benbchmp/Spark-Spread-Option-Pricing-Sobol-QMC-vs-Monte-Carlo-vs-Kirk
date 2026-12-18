"""PricingCase: market + strike + model -> discounted path values from standard normals."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.forward_model import (HestonParams, black76_dimension, black76_fixings,
                               heston_dimension, heston_fixings)
from src.market import Market
from src.products import product_values, value_columns

MODELS = ("black76", "heston")


def heston_params_from_cfg(cfg: dict, kappa_mult: float = 1.0, xi_mult: float = 1.0) -> HestonParams:
    """HestonParams from config.yaml (heston section), with optional multipliers."""
    h = cfg["heston"]
    return HestonParams(kappa=tuple(kappa_mult * k for k in h["kappa"]),
                        xi=tuple(xi_mult * x for x in h["xi"]), rho_vol=h["rho_vol"],
                        leverage=tuple(h["leverage"]), steps_per_month=h["steps_per_month"])


@dataclass(frozen=True)
class PricingCase:
    market: Market
    strike: float
    model: str = "black76"
    heston: HestonParams | None = None

    def _params(self) -> HestonParams:
        if self.heston is None:
            raise ValueError("Heston parameters are missing")
        return self.heston

    def dimension(self) -> int:
        """Number of standard normals per path."""
        if self.model == "black76":
            return black76_dimension(self.market)
        if self.model == "heston":
            return heston_dimension(self.market, self._params().steps_per_month)
        raise ValueError(f"unknown model {self.model!r}; expected one of {MODELS}")

    def fixings(self, z: np.ndarray, bridge: bool) -> np.ndarray:
        """Contract fixings (n, 2M)."""
        if self.model == "black76":
            return black76_fixings(self.market, z, bridge)
        if self.model != "heston":
            raise ValueError(f"unknown model {self.model!r}; expected one of {MODELS}")
        if bridge:
            raise ValueError("the Brownian bridge is only implemented for Black-76")
        return heston_fixings(self.market, self._params(), z)[0]

    def values(self, z: np.ndarray, bridge: bool) -> np.ndarray:
        """Discounted path values (n, 3 + M), columns = self.columns()."""
        return product_values(self.market, self.fixings(z, bridge), self.strike)

    def columns(self) -> list[str]:
        return value_columns(self.market.n_months)
