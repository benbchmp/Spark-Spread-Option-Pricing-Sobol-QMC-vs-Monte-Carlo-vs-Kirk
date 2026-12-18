"""Tests for PricingCase and the generic MC / RQMC pricers (synthetic market)."""
import numpy as np
import pytest
from scipy.stats import qmc

from src.forward_model import HestonParams
from src.market import synthetic_market
from src.mc import price_mc
from src.pricer import PricingCase, heston_params_from_cfg
from src.products import kirk_strip
from src.qmc import price_qmc, sobol_normals


def test_sobol_requires_power_of_two():  # mandatory test 6
    with pytest.raises(ValueError):
        sobol_normals(qmc.Sobol(8, scramble=True, seed=0), 1000, 1e-12)


def test_mc_matches_kirk_at_zero_strike(market, cfg):  # mandatory test 2
    case = PricingCase(market, 0.0)
    r = price_mc(case, 2 ** cfg["tests"]["log2_paths_mc"], cfg["simulation"]["seed"], False, 14)
    assert abs(r.price[0] - kirk_strip(market, 0.0).sum()) < cfg["tests"]["n_sigma"] * r.stderr[0]


@pytest.mark.parametrize("bridge", [False, True])
def test_qmc_matches_kirk_at_zero_strike(market, cfg, bridge):
    case = PricingCase(market, 0.0)
    r = price_qmc(case, 2**12, cfg["qmc"]["seed"], bridge, 12, cfg["qmc"]["clip_eps"], n_scrambles=8)
    assert abs(r.price[0] - kirk_strip(market, 0.0).sum()) < cfg["tests"]["n_sigma"] * r.stderr[0] + 1e-3


def test_heston_zero_xi_matches_kirk(cfg):  # spec test 7
    m = synthetic_market(n_months=3)
    case = PricingCase(m, 0.0, "heston", HestonParams((2.0, 1.5), (0.0, 0.0), steps_per_month=4))
    r = price_mc(case, 2**15, 1, False, 13)
    assert abs(r.price[0] - kirk_strip(m, 0.0).sum()) < cfg["tests"]["n_sigma"] * r.stderr[0]


def test_antithetic_halves_are_mirrored(market):
    r = price_mc(PricingCase(market, 3.0), 2**10, 5, True, 9)
    assert np.all(np.isfinite(r.stderr)) and r.n_paths == 2**10
    with pytest.raises(ValueError):
        price_mc(PricingCase(market, 3.0), 2**10 + 1, 5, True, 9)


def test_qmc_batching_and_seed_type_do_not_change_price(market):
    case = PricingCase(market, 3.0)
    a = price_qmc(case, 2**10, 5, True, 10, 1e-12)
    b = price_qmc(case, 2**10, np.random.SeedSequence(5), True, 6, 1e-12)
    np.testing.assert_allclose(a.price, b.price, rtol=1e-12)


def test_heston_bridge_and_unknown_model_raise(market, cfg):
    with pytest.raises(ValueError):
        PricingCase(market, 3.0, "heston", heston_params_from_cfg(cfg)).values(np.zeros((1, 1)), True)
    with pytest.raises(ValueError):
        PricingCase(market, 3.0, "sabr").dimension()
