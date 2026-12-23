from itertools import product

import numpy as np
import pytest

from probability_simulations import birthday, near_birthdays
from probability_simulations.mc import monte_carlo


def brute_force(n: int, k: int, days: int) -> float:
    """Énumère les days^n affectations possibles sur un petit calendrier."""

    close = 0
    total = 0
    for b in product(range(days), repeat=n):
        total += 1
        for i in range(n):
            for j in range(i + 1, n):
                gap = abs(b[i] - b[j])
                if min(gap, days - gap) <= k:
                    close += 1
                    break
            else:
                continue
            break
    return close / total


@pytest.mark.parametrize(("n", "k", "days"), [(3, 1, 10), (4, 1, 12), (3, 2, 11)])
def test_formula_by_enumeration(n: int, k: int, days: int) -> None:
    assert near_birthdays.exact_probability(n, k, days) == pytest.approx(
        brute_force(n, k, days)
    )


def test_k_zero_is_classic_birthday_problem() -> None:
    for n in (2, 10, 23, 50):
        assert near_birthdays.exact_probability(n, 0) == pytest.approx(
            birthday.exact_probability(n)
        )


def test_known_thresholds() -> None:
    assert near_birthdays.smallest_group_for(0.5, 0) == 23
    assert near_birthdays.smallest_group_for(0.5, 1) == 14
    assert near_birthdays.smallest_group_for(0.5, 7) == 7


def test_no_room_means_certain() -> None:
    # 10 personnes espacées d'au moins 2 jours demandent 30 jours.
    assert near_birthdays.exact_probability(10, 2, days=29) == 1.0
    assert near_birthdays.exact_probability(1, 5) == 0.0


@pytest.mark.parametrize(("n", "k"), [(10, 1), (5, 7), (20, 0)])
def test_simulation_matches_formula(n: int, k: int) -> None:
    rng = np.random.default_rng(100 * n + k)
    result = monte_carlo(near_birthdays.simulate(n, k, 200_000, rng))
    assert abs(result.z_score(near_birthdays.exact_probability(n, k))) < 4


def test_wrap_around_new_year() -> None:
    rng = np.random.default_rng(0)
    # Calendrier de 3 jours, 2 personnes, k = 1 : tous les jours sont voisins.
    assert near_birthdays.simulate(2, 1, 1000, rng, days=3).all()
