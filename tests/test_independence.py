from fractions import Fraction

import numpy as np

from probability_simulations import independence
from probability_simulations.mc import monte_carlo


def test_coins_pairwise_but_not_mutually_independent() -> None:
    p = independence.coin_events_exact()
    for x, y in [("A", "B"), ("A", "C"), ("B", "C")]:
        assert p[x + y] == p[x] * p[y] == Fraction(1, 4)
    assert p["ABC"] == Fraction(1, 4)
    assert p["A"] * p["B"] * p["C"] == Fraction(1, 8)


def test_coin_simulation() -> None:
    rng = np.random.default_rng(0)
    a, b, c = independence.simulate_coins(200_000, rng)
    assert abs(monte_carlo(a & c).z_score(0.25)) < 4
    assert abs(monte_carlo(a & b & c).z_score(0.25)) < 4
    # Si A et B sont vrais, C l'est forcément.
    assert c[a & b].all()


def test_shared_birthdays() -> None:
    rng = np.random.default_rng(1)
    d = 10  # petit calendrier pour que les intersections soient fréquentes
    e12, e13, e23 = independence.simulate_shared_birthdays(400_000, rng, days=d)
    assert abs(monte_carlo(e12 & e13).z_score(1 / d**2)) < 4
    assert abs(monte_carlo(e12 & e13 & e23).z_score(1 / d**2)) < 4
    assert (e23[e12 & e13]).all()
