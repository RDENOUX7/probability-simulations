from itertools import pairwise

import numpy as np
import pytest

from probability_simulations.birthday import (
    approximate_probability,
    exact_probability,
    simulate,
    smallest_group_for,
)
from probability_simulations.mc import monte_carlo


def test_known_values() -> None:
    """Valeurs de référence du paradoxe."""

    assert exact_probability(23) == pytest.approx(0.507297, abs=1e-6)
    assert exact_probability(50) == pytest.approx(0.970374, abs=1e-6)
    assert exact_probability(0) == 0.0
    assert exact_probability(1) == 0.0


def test_23_people_are_enough_for_50_percent() -> None:
    assert smallest_group_for(0.5) == 23
    assert exact_probability(22) < 0.5 < exact_probability(23)


def test_pigeonhole_principle() -> None:
    """Avec plus de personnes que de jours, une coïncidence est certaine."""

    assert exact_probability(366) == 1.0


def test_small_calendar_by_enumeration() -> None:
    """Vérification par énumération complète sur un calendrier de 4 jours."""

    days, n = 4, 3
    grid = np.array(np.meshgrid(*[range(days)] * n)).reshape(n, -1).T
    has_match = [len(set(row)) < n for row in grid]

    assert exact_probability(n, days) == pytest.approx(np.mean(has_match))


@pytest.mark.parametrize("n_people", [10, 23, 40, 60])
def test_simulation_matches_exact_value(n_people: int) -> None:
    """La simulation est compatible avec la formule exacte (|z| < 4)."""

    matches = simulate(n_people, 200_000, np.random.default_rng(n_people))

    assert abs(monte_carlo(matches).z_score(exact_probability(n_people))) < 4


def test_approximation_is_close() -> None:
    """L'approximation par les paires s'écarte d'au plus 0,0104 (vers n = 33)."""

    for n in range(2, 80):
        assert abs(approximate_probability(n) - exact_probability(n)) < 0.011


def test_probability_increases_with_group_size() -> None:
    values = [exact_probability(n) for n in range(100)]

    assert all(a <= b for a, b in pairwise(values))
