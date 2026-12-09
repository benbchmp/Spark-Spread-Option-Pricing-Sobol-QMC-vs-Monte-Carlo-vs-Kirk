import numpy as np

from src.models import OUParams, TwoFactorParams, ou_cov, ou_mean, ou_var, simulate_factors

N = 100_000
DT = 1 / 52
P = TwoFactorParams(OUParams(20.0, 2.0), OUParams(3.0, 0.6), 0.5, x0=(0.4, -0.2))


def _simulate(cfg):
    rng = np.random.default_rng(cfg["simulation"]["seed"])
    z = rng.standard_normal((N, 26, 2))
    return simulate_factors(P, DT, z)


def test_ou_var_small_kappa_limit():
    assert np.isclose(ou_var(1e-10, 2.0, 3.0), 4.0 * 3.0, rtol=1e-8)


def test_ou_var_zero_kappa_and_arrays():
    t = np.array([0.5, 1.0])
    assert np.allclose(ou_var(0.0, 2.0, t), 4.0 * t)
    assert ou_var(3.0, 0.0, 1.0) == 0.0


def test_simulated_ou_mean_matches_analytic(cfg):  # mandatory test 3
    X = _simulate(cfg)
    assert X.shape == (N, 27, 2)
    assert np.all(X[:, 0] == np.array(P.x0))
    t = 26 * DT
    for i, (x0, op) in enumerate([(0.4, P.power), (-0.2, P.gas)]):
        se = np.sqrt(ou_var(op.kappa, op.sigma, t) / N)
        assert abs(X[:, -1, i].mean() - ou_mean(x0, op.kappa, t)) < 4 * se
        assert np.isclose(X[:, -1, i].var(), ou_var(op.kappa, op.sigma, t), rtol=0.02)


def test_simulated_terminal_covariance_matches_analytic(cfg):
    X = _simulate(cfg)
    c = np.cov(X[:, -1, 0], X[:, -1, 1])[0, 1]
    assert np.isclose(c, ou_cov(P, 26 * DT), rtol=0.03)


def test_rho_one_gives_identical_shocks():
    p = TwoFactorParams(OUParams(5.0, 1.0), OUParams(5.0, 1.0), 1.0)
    z = np.random.default_rng(0).standard_normal((1000, 10, 2))
    X = simulate_factors(p, 1 / 52, z)
    assert np.all(np.isfinite(X)) and np.allclose(X[..., 0], X[..., 1])


def test_zero_vol_is_deterministic_decay():
    p = TwoFactorParams(OUParams(5.0, 0.0), OUParams(3.0, 0.0), 0.5, x0=(1.0, 2.0))
    z = np.random.default_rng(0).standard_normal((5, 4, 2))
    X = simulate_factors(p, 0.1, z)
    assert np.all(np.isfinite(X))
    assert np.allclose(X[:, -1, 0], np.exp(-5.0 * 0.4))
    assert np.allclose(X[:, -1, 1], 2.0 * np.exp(-3.0 * 0.4))
