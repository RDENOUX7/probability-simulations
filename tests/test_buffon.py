import numpy as np
import pytest

from probability_simulations import buffon
from probability_simulations.mc import monte_carlo


def test_crossing_probability() -> None:
    assert buffon.crossing_probability(1.0, 2.0) == pytest.approx(1 / np.pi)
    assert buffon.crossing_probability(1.0, 1.0) == pytest.approx(2 / np.pi)
    with pytest.raises(ValueError):
        buffon.crossing_probability(3.0, 2.0)


def test_random_sines_are_uniform_directions() -> None:
    rng = np.random.default_rng(0)
    sines = buffon.random_sines(200_000, rng)
    assert sines.shape == (200_000,)
    assert sines.min() >= 0 and sines.max() <= 1
    # Pour θ uniforme sur [0, π/2] : E[sin θ] = 2/π.
    assert abs(monte_carlo(sines).z_score(2 / np.pi)) < 4


@pytest.mark.parametrize(("needle", "spacing"), [(1.0, 2.0), (1.0, 1.0), (0.3, 1.0)])
def test_simulation_matches_formula(needle: float, spacing: float) -> None:
    rng = np.random.default_rng(int(10 * needle + spacing))
    crossing = monte_carlo(buffon.simulate(200_000, rng, needle, spacing))
    assert abs(crossing.z_score(buffon.crossing_probability(needle, spacing))) < 4


def test_pi_estimate() -> None:
    rng = np.random.default_rng(4)
    crossing = monte_carlo(buffon.simulate(1_000_000, rng, 1.0, 1.0))
    pi_hat = buffon.estimate_pi(crossing, 1.0, 1.0)
    assert abs(pi_hat.z_score(np.pi)) < 4
    assert pi_hat.ci_high - pi_hat.ci_low < 0.02
