"""Indépendance deux à deux contre indépendance mutuelle.

Trois événements A, B, C sont :
- indépendants DEUX À DEUX si P(A ∩ B) = P(A) P(B), et de même pour (A, C)
  et (B, C) ;
- MUTUELLEMENT indépendants s'il faut EN PLUS P(A ∩ B ∩ C) = P(A) P(B) P(C).

La première propriété n'entraîne pas la seconde.

Exemple 1, deux pièces équilibrées :
    A = « la pièce 1 donne pile », B = « la pièce 2 donne pile »,
    C = « les deux pièces donnent le même côté ».
Chaque paire est indépendante (probabilité 1/4 = 1/2 × 1/2), mais A et B
ensemble imposent C : P(A ∩ B ∩ C) = 1/4 au lieu de 1/8.

Exemple 2, lié au paradoxe des anniversaires, avec 3 personnes :
    E_ij = « les personnes i et j ont le même anniversaire ».
P(E_12 ∩ E_13) = 1/d² = P(E_12) P(E_13) : indépendance deux à deux.
Mais E_12 et E_13 imposent E_23 : P(E_12 ∩ E_13 ∩ E_23) = 1/d² ≠ 1/d³.
C'est pourquoi l'approximation qui traite les n(n-1)/2 paires comme
indépendantes n'est qu'une approximation.
"""

from fractions import Fraction
from itertools import combinations, product

import numpy as np
from numpy.typing import NDArray

BoolArray = NDArray[np.bool_]
Events = tuple[BoolArray, BoolArray, BoolArray]


def coin_events_exact() -> dict[str, Fraction]:
    """Probabilités exactes, par énumération des 4 issues équiprobables."""

    outcomes = list(product([0, 1], repeat=2))
    events = {
        "A": lambda c1, c2: c1 == 1,
        "B": lambda c1, c2: c2 == 1,
        "C": lambda c1, c2: c1 == c2,
    }

    def probability(names: tuple[str, ...]) -> Fraction:
        hits = sum(all(events[e](*o) for e in names) for o in outcomes)
        return Fraction(hits, len(outcomes))

    result = {}
    for size in (1, 2, 3):
        for names in combinations("ABC", size):
            result["".join(names)] = probability(names)
    return result


def simulate_coins(n_trials: int, rng: np.random.Generator) -> Events:
    """Indicatrices de A, B, C sur n_trials lancers des deux pièces."""

    coins = rng.integers(2, size=(n_trials, 2))
    a = coins[:, 0] == 1
    b = coins[:, 1] == 1
    c = coins[:, 0] == coins[:, 1]
    return a, b, c


def simulate_shared_birthdays(
    n_trials: int, rng: np.random.Generator, days: int = 365
) -> Events:
    """Indicatrices de E_12, E_13, E_23 pour des groupes de 3 personnes."""

    b = rng.integers(days, size=(n_trials, 3))
    return b[:, 0] == b[:, 1], b[:, 0] == b[:, 2], b[:, 1] == b[:, 2]
