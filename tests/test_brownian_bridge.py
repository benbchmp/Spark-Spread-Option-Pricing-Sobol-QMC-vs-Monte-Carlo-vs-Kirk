"""Tests for the Brownian bridge and the sequential path on a non-uniform grid."""
import numpy as np
import pytest

from src.brownian_bridge import bridge_schedule, brownian_bridge, brownian_path

TIMES = np.array([0.05, 0.13, 0.2, 0.45, 0.5, 0.9, 1.3, 2.0])


@pytest.mark.parametrize("build", [brownian_bridge, brownian_path])
def test_variance_equals_t_on_non_uniform_grid(build):  # mandatory test 5
    z = np.random.default_rng(0).standard_normal((200_000, TIMES.size))
    np.testing.assert_allclose(build(z, TIMES).var(axis=0), TIMES, rtol=0.02)


@pytest.mark.parametrize("build", [brownian_bridge, brownian_path])
def test_covariance_is_min_s_t(build):
    W = build(np.random.default_rng(1).standard_normal((200_000, TIMES.size)), TIMES)
    assert np.isclose(np.cov(W[:, 2], W[:, 6])[0, 1], TIMES[2], rtol=0.03)


def test_first_coordinate_drives_terminal_value():
    z = np.random.default_rng(3).standard_normal((1000, TIMES.size))
    W = brownian_bridge(z, TIMES)
    np.testing.assert_allclose(W[:, -1], np.sqrt(TIMES[-1]) * z[:, 0])
    z2 = z.copy()
    z2[:, 1:] = 0.0
    np.testing.assert_allclose(brownian_bridge(z2, TIMES)[:, -1], W[:, -1])


def test_trailing_axes_are_independent_components():
    z = np.random.default_rng(4).standard_normal((50, TIMES.size, 3))
    W = brownian_bridge(z, TIMES)
    np.testing.assert_allclose(W[:, :, 1], brownian_bridge(z[:, :, 1], TIMES))


def test_schedule_terminal_then_mid():
    sch = bridge_schedule(24)
    assert sch[0] == (24, 0, -1) and sch[1] == (12, 0, 24) and len(sch) == 24
    assert sorted(t for t, _, _ in sch) == list(range(1, 25))


def test_rejects_non_increasing_times():
    with pytest.raises(ValueError):
        brownian_bridge(np.zeros((2, 3)), [0.1, 0.1, 0.2])
