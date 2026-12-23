import numpy as np
import pytest

from probability_simulations import coupons
from probability_simulations.mc import monte_carlo


def test_known_values() -> None:
    assert coupons.expected_draws(1) == 1.0
    assert coupons.expected_draws(2) == pytest.approx(3.0)
    assert coupons.variance_draws(2) == pytest.approx(2.0)
    assert coupons.expected_draws(50) == pytest.approx(224.96, abs=0.01)


@pytest.mark.parametrize("n", [1, 5, 20, 50])
def test_simulation_mean(n: int) -> None:
    rng = np.random.default_rng(n)
    result = monte_carlo(coupons.simulate(n, 100_000, rng))
    assert abs(result.z_score(coupons.expected_draws(n))) < 4


def test_simulation_variance() -> None:
    rng = np.random.default_rng(1)
    draws = coupons.simulate(20, 200_000, rng)
    assert draws.var(ddof=1) == pytest.approx(coupons.variance_draws(20), rel=0.03)


def test_direct_simulation_has_same_mean() -> None:
    rng = np.random.default_rng(2)
    n = 10
    direct = monte_carlo(coupons.simulate_direct(n, 20_000, rng, max_draws=400))
    assert abs(direct.z_score(coupons.expected_draws(n))) < 4


def test_collection_needs_at_least_n_draws() -> None:
    rng = np.random.default_rng(3)
    assert coupons.simulate(8, 10_000, rng).min() >= 8
