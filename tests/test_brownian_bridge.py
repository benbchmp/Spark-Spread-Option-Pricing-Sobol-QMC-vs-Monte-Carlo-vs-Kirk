"""Tests for the hand-coded Brownian bridge."""
import numpy as np
import pytest

from src.brownian_bridge import bridge_increments, bridge_schedule, brownian_bridge


@pytest.mark.parametrize("n_steps", [156, 7, 1])
def test_bridge_variance_equals_t(n_steps):  # mandatory test 5
    z = np.random.default_rng(0).standard_normal((200_000, n_steps))
    dt = 1 / 52
    W = brownian_bridge(z, dt)
    t = dt * np.arange(1, n_steps + 1)
    np.testing.assert_allclose(W.var(axis=0), t, rtol=0.02)


def test_bridge_covariance_is_min_s_t():
    z = np.random.default_rng(1).standard_normal((200_000, 8))
    W = brownian_bridge(z, 1.0)
    assert np.isclose(np.cov(W[:, 2], W[:, 6])[0, 1], 3.0, rtol=0.03)


def test_schedule_starts_with_terminal_then_mid():
    sch = bridge_schedule(156)
    assert sch[0] == (156, 0, -1) and sch[1] == (78, 0, 156) and len(sch) == 156
    assert sorted(t for t, _, _ in sch) == list(range(1, 157))


def test_bridge_increments_are_standard_normal():
    z = np.random.default_rng(2).standard_normal((100_000, 20))
    e = bridge_increments(z, 1 / 52)
    np.testing.assert_allclose(e.std(axis=0), 1.0, rtol=0.02)
    assert abs(np.corrcoef(e[:, 3], e[:, 11])[0, 1]) < 0.02
    np.testing.assert_allclose(e.mean(axis=0), 0.0, atol=0.02)


def test_first_coordinate_drives_terminal_value():
    z = np.random.default_rng(3).standard_normal((1000, 16))
    dt = 0.25
    W = brownian_bridge(z, dt)
    np.testing.assert_allclose(W[:, -1], np.sqrt(16 * dt) * z[:, 0])
    z2 = z.copy()
    z2[:, 1:] = 0.0  # other coordinates only shape the path, not its end
    np.testing.assert_allclose(brownian_bridge(z2, dt)[:, -1], W[:, -1])


def test_increments_sum_to_terminal():
    z = np.random.default_rng(4).standard_normal((50, 10))
    e = bridge_increments(z, 0.1)
    np.testing.assert_allclose(np.sqrt(0.1) * e.sum(axis=1), np.sqrt(1.0) * z[:, 0])
