"""Le collectionneur de coupons.

Une collection compte n images. Chaque achat donne une image au hasard,
uniformément. Combien d'achats faut-il, en moyenne, pour avoir toute la
collection ?

Quand on possède déjà k - 1 images différentes, une nouvelle image arrive
avec probabilité p_k = (n - k + 1) / n à chaque achat. Le nombre d'achats
pour l'obtenir suit une loi géométrique d'espérance 1 / p_k. Le temps total
est la somme de ces n attentes indépendantes :

    E[T]   = n × (1 + 1/2 + ... + 1/n) = n H_n ≈ n ln n
    Var(T) = n² × (1 + 1/4 + ... + 1/n²) - n H_n

Pour n = 50, il faut en moyenne 225 achats : les dernières images coûtent
cher (la dernière demande à elle seule 50 achats en moyenne).
"""

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


def expected_draws(n: int) -> float:
    """E[T] = n H_n."""

    if n < 1:
        raise ValueError("Il faut au moins une image.")

    return float(n * np.sum(1.0 / np.arange(1, n + 1)))


def variance_draws(n: int) -> float:
    """Var(T) = n² sum 1/i² - n H_n."""

    if n < 1:
        raise ValueError("Il faut au moins une image.")

    i = np.arange(1, n + 1)

    return float(n**2 * np.sum(1.0 / i**2) - n * np.sum(1.0 / i))


def simulate(n: int, n_trials: int, rng: np.random.Generator) -> IntArray:
    """
    Nombre d'achats pour compléter la collection, sur n_trials collections.

    On tire directement les n temps d'attente géométriques de chaque
    collection : un tableau (n_trials, n) dont on somme les lignes.
    """

    if n < 1:
        raise ValueError("Il faut au moins une image.")

    probabilities = (n - np.arange(n)) / n

    return rng.geometric(probabilities, size=(n_trials, n)).sum(axis=1).astype(np.int64)


def simulate_direct(
    n: int, n_trials: int, rng: np.random.Generator, max_draws: int = 1000
) -> IntArray:
    """
    Version directe : on tire vraiment les achats, sans passer par les lois
    géométriques. Sert à vérifier que la décomposition donne la même loi.

    Tableau (n_trials, max_draws) d'images tirées ; pour chaque image, on
    repère son premier achat. La collection est complète au dernier de ces
    premiers achats.
    """

    if n < 1:
        raise ValueError("Il faut au moins une image.")

    draws = rng.integers(n, size=(n_trials, max_draws))
    hits = draws[:, :, None] == np.arange(n)
    if not hits.any(axis=1).all():
        raise RuntimeError("max_draws trop petit : une collection est incomplète.")

    first_purchase: IntArray = hits.argmax(axis=1).astype(np.int64)

    completed: IntArray = first_purchase.max(axis=1) + 1
    return completed
