import numpy as np
import pytest

from probability_simulations import secretary
from probability_simulations.mc import monte_carlo


def test_known_values() -> None:
    # n = 3, r = 1 : on gagne dans 3 ordres sur 6, donc 1/2.
    assert secretary.exact_probability(1, 3) == pytest.approx(0.5)
    assert secretary.exact_probability(0, 10) == pytest.approx(0.1)


def test_small_case_by_enumeration() -> None:
    from itertools import permutations

    n, r = 5, 2
    wins = 0
    orders = list(permutations(range(n)))
    for order in orders:
        threshold = max(order[:r])
        chosen = next((v for v in order[r:] if v > threshold), None)
        wins += chosen == n - 1
    assert secretary.exact_probability(r, n) == pytest.approx(wins / len(orders))


def test_optimal_threshold_tends_to_one_over_e() -> None:
    n = 1000
    r = secretary.optimal_threshold(n)
    assert r / n == pytest.approx(1 / np.e, abs=0.002)
    assert secretary.exact_probability(r, n) == pytest.approx(1 / np.e, abs=0.002)


@pytest.mark.parametrize(("r", "n"), [(0, 10), (3, 10), (9, 10), (37, 100)])
def test_simulation_matches_formula(r: int, n: int) -> None:
    rng = np.random.default_rng(r + n)
    result = monte_carlo(secretary.simulate(r, n, 100_000, rng))
    assert abs(result.z_score(secretary.exact_probability(r, n))) < 4


def test_invalid_threshold() -> None:
    with pytest.raises(ValueError):
        secretary.exact_probability(10, 10)
    with pytest.raises(ValueError):
        secretary.simulate(-1, 10, 5, np.random.default_rng(0))
