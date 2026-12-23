"""Anniversaires proches : deux personnes nées à k jours près ou moins.

Question de modélisation : sur 10 personnes, quelle est la probabilité que
deux d'entre elles aient leurs anniversaires à ±1 jour près ?

Modèle :
- d = 365 jours, anniversaires indépendants et uniformes ;
- calendrier CIRCULAIRE : le 31 décembre et le 1er janvier sont voisins ;
- « proches » signifie un écart circulaire inférieur ou égal à k jours
  (k = 0 redonne le paradoxe des anniversaires classique).

Formule exacte (Naus, 1974). La probabilité qu'aucune paire ne soit
proche vaut

    P(aucune paire proche) = (d - n k - 1)! / (d^(n-1) × (d - n (k + 1))!)

Idée du dénombrement : on fixe l'anniversaire de la première personne (le
cercle n'a alors plus de symétrie). Chacun des n anniversaires « réserve »
k jours interdits derrière lui ; il reste d - n k - 1 jours libres à
répartir, ce qui donne des arrangements de n - 1 objets parmi d - n k - 1
emplacements. Pour k = 0, on retrouve 365 × 364 × ... / 365^n.

Les factorielles sont calculées en logarithme (fonction gamma) pour éviter
les débordements.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

DAYS = 365

BoolArray = NDArray[np.bool_]


def exact_probability(n_people: int, k: int, days: int = DAYS) -> float:
    """P(au moins deux anniversaires à k jours près ou moins)."""

    if n_people < 0 or k < 0:
        raise ValueError("n et k doivent être positifs.")

    if n_people < 2:
        return 0.0

    if n_people * (k + 1) > days:
        return 1.0  # pas assez de place pour espacer tout le monde

    log_none = (
        gammaln(days - n_people * k)  # (d - nk - 1)!
        - (n_people - 1) * np.log(days)
        - gammaln(days - n_people * (k + 1) + 1)  # (d - n(k+1))!
    )

    return float(1.0 - np.exp(log_none))


def smallest_group_for(probability: float, k: int, days: int = DAYS) -> int:
    """Plus petit n tel que la probabilité dépasse le seuil."""

    n = 2
    while exact_probability(n, k, days) < probability:
        n += 1
    return n


def simulate(
    n_people: int, k: int, n_trials: int, rng: np.random.Generator, days: int = DAYS
) -> BoolArray:
    """
    True pour chaque groupe contenant deux anniversaires à k jours près.

    On trie chaque ligne : la paire la plus proche est forcément formée de
    deux voisins dans l'ordre trié, y compris le dernier et le premier en
    faisant le tour du calendrier.
    """

    if n_people < 2:
        return np.zeros(n_trials, dtype=bool)

    birthdays = np.sort(rng.integers(days, size=(n_trials, n_people)), axis=1)
    gaps = np.diff(birthdays, axis=1)
    wrap = birthdays[:, 0] + days - birthdays[:, -1]

    close: BoolArray = (gaps.min(axis=1) <= k) | (wrap <= k)
    return close
