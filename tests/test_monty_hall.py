import numpy as np
import pytest

from probability_simulations.mc import monte_carlo
from probability_simulations.monty_hall import (
    exact_probabilities,
    simulate,
    simulate_ignorant_host,
)

N_GAMES = 200_000


@pytest.mark.parametrize("n_doors", [3, 4, 10, 100])
def test_simulation_matches_exact_probabilities(n_doors: int) -> None:
    """La simulation est compatible avec la formule exacte (|z| < 4)."""

    rng = np.random.default_rng(n_doors)
    stay, switch = simulate(N_GAMES, rng, n_doors)
    p_stay, p_switch = exact_probabilities(n_doors)

    assert abs(monte_carlo(stay).z_score(p_stay)) < 4
    assert abs(monte_carlo(switch).z_score(p_switch)) < 4


def test_exactly_one_strategy_wins_each_game() -> None:
    """Avec un animateur qui sait, garder et changer ne gagnent jamais ensemble."""

    stay, switch = simulate(10_000, np.random.default_rng(0))

    np.testing.assert_array_equal(stay ^ switch, np.ones(10_000, dtype=bool))


def test_ignorant_host_gives_one_half() -> None:
    rng = np.random.default_rng(1)
    stay, switch = simulate_ignorant_host(N_GAMES, rng)

    assert abs(monte_carlo(stay).z_score(0.5)) < 4
    assert abs(monte_carlo(switch).z_score(0.5)) < 4
    # Environ un tiers des parties est annulé (l'animateur dévoile la voiture)
    assert stay.size / N_GAMES == pytest.approx(2 / 3, abs=0.01)


def test_exact_probabilities() -> None:
    assert exact_probabilities(3) == pytest.approx((1 / 3, 2 / 3))
    assert exact_probabilities(100) == pytest.approx((0.01, 0.99))

    with pytest.raises(ValueError):
        exact_probabilities(2)


@pytest.mark.parametrize("ignorant", [False, True])
def test_interval_coverage_over_many_repetitions(ignorant: bool) -> None:
    """
    Un « non » isolé ne prouve pas une erreur : un IC à 95 % manque la vraie
    valeur une fois sur vingt. On vérifie donc la couverture sur 200
    répétitions indépendantes de 20 000 parties.
    """

    covered = []
    for seed in range(200):
        rng = np.random.default_rng(1_000 + seed)
        if ignorant:
            _, switch = simulate_ignorant_host(20_000, rng)
            exact = 0.5
        else:
            _, switch = simulate(20_000, rng)
            exact = 2 / 3
        covered.append(monte_carlo(switch).contains(exact))

    # Erreur Monte Carlo sur la couverture : sqrt(0,95 × 0,05 / 200) ≈ 0,015
    assert abs(np.mean(covered) - 0.95) < 4 * 0.0155
