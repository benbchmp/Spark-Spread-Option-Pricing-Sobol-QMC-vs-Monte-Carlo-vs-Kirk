"""Tests of the plain and antithetic Monte Carlo pricer."""
import numpy as np
import pytest

from src.mc import mc_normals, price_mc
from src.payoff import kirk_strip
from src.synthetic import synthetic_spec


@pytest.mark.parametrize("antithetic", [False, True])
def test_mc_matches_kirk_at_zero_strike(cfg, antithetic):  # mandatory test 2
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"], strike=0.0)
    r = price_mc(s, cfg["tests"]["n_paths_mc"], cfg["simulation"]["seed"], antithetic,
                 cfg["simulation"]["batch_log2"])
    assert abs(r.price - kirk_strip(s).sum()) < cfg["tests"]["n_sigma"] * r.stderr


def test_antithetic_odd_paths_raises():
    with pytest.raises(ValueError):
        mc_normals(np.random.default_rng(0), 11, 4, antithetic=True)


def test_antithetic_halves_are_opposite():
    z = mc_normals(np.random.default_rng(0), 10, 4, antithetic=True)
    assert z.shape == (10, 4, 2)
    np.testing.assert_array_equal(z[5:], -z[:5])


def test_mc_reproducible_with_same_seed(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    a = price_mc(s, 4096, 7, False, 10)
    b = price_mc(s, 4096, 7, False, 10)
    assert a.price == b.price and a.stderr > 0


def test_mc_accepts_seed_sequence(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    a = price_mc(s, 2048, np.random.SeedSequence(5), True, 9)
    b = price_mc(s, 2048, np.random.SeedSequence(5), True, 9)
    assert a.price == b.price and a.n_paths == 2048 and a.seconds > 0


def test_antithetic_reduces_stderr(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    assert (price_mc(s, 2**14, 3, True, 12).stderr
            < price_mc(s, 2**14, 3, False, 12).stderr)
