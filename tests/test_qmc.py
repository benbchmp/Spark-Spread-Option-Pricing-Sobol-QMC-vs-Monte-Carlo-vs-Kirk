"""Tests for scrambled Sobol QMC pricing."""
import numpy as np
import pytest
from scipy.stats import qmc

from src.payoff import kirk_strip
from src.qmc import price_qmc, sobol_normals
from src.synthetic import synthetic_spec


def test_sobol_requires_power_of_two():                      # mandatory test 6
    eng = qmc.Sobol(8, scramble=True, seed=0)
    with pytest.raises(ValueError):
        sobol_normals(eng, 1000, 4, False, 1e-12, 1 / 52)


@pytest.mark.parametrize("bridge", [False, True])
def test_sobol_normals_finite_and_standard(bridge):
    g = sobol_normals(qmc.Sobol(2 * 26, scramble=True, seed=1), 2**14, 26, bridge, 1e-12, 1 / 52)
    assert g.shape == (2**14, 26, 2)
    assert np.all(np.isfinite(g))
    np.testing.assert_allclose(g.std(axis=0), 1.0, rtol=0.03)


def test_batched_equals_single_draw(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    a = price_qmc(s, 2**10, 5, True, 10, 1e-12)
    b = price_qmc(s, 2**10, 5, True, 6, 1e-12)
    assert np.isclose(a.price, b.price, rtol=1e-12)


@pytest.mark.parametrize("bridge", [False, True])
def test_qmc_matches_kirk_at_zero_strike(cfg, bridge):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"], strike=0.0)
    r = price_qmc(s, 2**14, cfg["qmc"]["seed"], bridge, 14, cfg["qmc"]["clip_eps"], n_scrambles=8)
    assert abs(r.price - kirk_strip(s).sum()) < cfg["tests"]["n_sigma"] * r.stderr + 1e-3


def test_seedsequence_seed_equals_int_seed(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    a = price_qmc(s, 2**8, 5, True, 8, 1e-12, n_scrambles=2)
    b = price_qmc(s, 2**8, np.random.SeedSequence(5), True, 8, 1e-12, n_scrambles=2)
    assert a.price == b.price


def test_requires_positive_scrambles(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    with pytest.raises(ValueError):
        price_qmc(s, 2**8, 5, True, 8, 1e-12, n_scrambles=0)
