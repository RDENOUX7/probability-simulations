"""Le paradoxe des anniversaires.

Parmi n personnes (anniversaires indépendants et uniformes sur 365 jours,
sans 29 février), quelle est la probabilité qu'au moins deux partagent le
même jour ?

On passe par le complémentaire : « tous les anniversaires sont différents ».
La première personne a 365 jours possibles, la deuxième 364 sur 365, etc. :

    P(tous différents) = 365/365 × 364/365 × ... × (365 - n + 1)/365

    P(au moins une coïncidence) = 1 - P(tous différents)

Le paradoxe : il suffit de 23 personnes pour dépasser 50 %. L'intuition
compare n à 365, alors que ce qui compte est le nombre de PAIRES,
n(n - 1)/2, soit déjà 253 paires pour 23 personnes. D'où l'approximation

    P ≈ 1 - exp(-n(n - 1) / (2 × 365)).
"""

import numpy as np
from numpy.typing import NDArray

BoolArray = NDArray[np.bool_]

DAYS = 365


def exact_probability(n_people: int, days: int = DAYS) -> float:
    """Probabilité exacte qu'au moins deux personnes partagent un anniversaire."""

    if n_people < 0 or days < 1:
        raise ValueError("Paramètres invalides.")

    if n_people > days:
        return 1.0  # principe des tiroirs

    # Produit calculé en logarithmes : plus stable que de multiplier
    # des dizaines de facteurs proches de 1.
    factors = (days - np.arange(n_people)) / days
    all_different = float(np.exp(np.sum(np.log(factors))))

    return 1.0 - all_different


def approximate_probability(n_people: int, days: int = DAYS) -> float:
    """Approximation 1 - exp(-n(n-1) / 2d), fondée sur le nombre de paires."""

    return float(1.0 - np.exp(-n_people * (n_people - 1) / (2 * days)))


def smallest_group_for(probability: float, days: int = DAYS) -> int:
    """Plus petit n tel que P(au moins une coïncidence) >= probability."""

    if not 0.0 < probability <= 1.0:
        raise ValueError("La probabilité doit être dans ]0, 1].")

    n = 1
    while exact_probability(n, days) < probability:
        n += 1

    return n


def simulate(n_people: int, n_trials: int, rng: np.random.Generator, days: int = DAYS) -> BoolArray:
    """
    Simule n_trials groupes de n_people personnes, sans boucle sur les groupes.

    Chaque ligne d'un tableau (n_trials, n_people) est un groupe. Après tri de
    chaque ligne, une coïncidence existe si deux valeurs consécutives sont égales.
    """

    if n_people < 2:
        return np.zeros(n_trials, dtype=bool)

    birthdays = np.sort(rng.integers(days, size=(n_trials, n_people)), axis=1)

    return np.any(np.diff(birthdays, axis=1) == 0, axis=1)
