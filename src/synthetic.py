"""Synthetic market (flat forwards) built from config.yaml for tests and validation."""
from __future__ import annotations

import dataclasses

import numpy as np

from src.models import OUParams, TwoFactorParams
from src.payoff import StripSpec


def synthetic_spec(cfg: dict, n_months: int | None = None, strike: float | None = None,
                   rho: float | None = None, sigma_scale: float = 1.0,
                   kappa_power_mult: float = 1.0) -> StripSpec:
    """Build a StripSpec with flat forwards; arguments override config defaults.

    sigma_scale multiplies both volatilities; kappa_power_mult multiplies kappa_P only.
    """
    syn, prod = cfg["synthetic"], cfg["product"]
    n_months = prod["n_months"] if n_months is None else n_months
    params = TwoFactorParams(
        power=OUParams(syn["power"]["kappa"] * kappa_power_mult, syn["power"]["sigma"] * sigma_scale),
        gas=OUParams(syn["gas"]["kappa"], syn["gas"]["sigma"] * sigma_scale),
        rho=syn["rho"] if rho is None else rho,
    )
    forwards = np.tile([syn["power"]["forward"], syn["gas"]["forward"]], (n_months, 1))
    spec = StripSpec(
        params=params, forwards=forwards, discount_factors=np.ones(n_months),
        heat_rate=prod["heat_rate"],
        strike=prod["strike_eur_mwh"] if strike is None else strike,
        steps_per_year=cfg["model"]["steps_per_year"], n_months=n_months, fixing=prod["fixing"],
    )
    if (spec.steps_per_year * n_months) % 12:       # maturities need an integer grid
        return dataclasses.replace(spec, discount_factors=np.full(n_months, np.nan))
    return dataclasses.replace(spec, discount_factors=np.exp(-syn["rate"] * spec.maturities))
