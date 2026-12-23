"""Le problème du secrétaire (ou du mariage).

n candidats sont reçus un par un, dans un ordre aléatoire. Après chaque
entretien, il faut accepter ou refuser définitivement le candidat. On ne
connaît que le classement relatif des candidats déjà vus. Le but est de
choisir le MEILLEUR.

Stratégie à seuil r : refuser les r premiers (phase d'observation), puis
accepter le premier candidat meilleur que tous ceux vus jusque-là. Si aucun
ne se présente, on échoue.

Le meilleur est en position i (probabilité 1/n). Il est choisi si le meilleur
des i - 1 premiers se trouve dans la phase d'observation, ce qui arrive avec
probabilité r / (i - 1). D'où

    P(r, n) = (r / n) × sum_{i = r + 1}^{n} 1 / (i - 1),   et P(0, n) = 1 / n.

Pour n grand, avec r = x n, P ≈ -x ln x, maximale pour x = 1/e : il faut
observer 37 % des candidats, et l'on choisit alors le meilleur avec une
probabilité 1/e ≈ 0,368, quel que soit le nombre de candidats.
"""

import numpy as np
from numpy.typing import NDArray

BoolArray = NDArray[np.bool_]


def exact_probability(r: int, n: int) -> float:
    """Probabilité de choisir le meilleur avec un seuil r parmi n candidats."""

    if n < 1 or not 0 <= r < n:
        raise ValueError("Il faut n >= 1 et 0 <= r < n.")

    if r == 0:
        return 1.0 / n

    i = np.arange(r + 1, n + 1)

    return float(r / n * np.sum(1.0 / (i - 1)))


def optimal_threshold(n: int) -> int:
    """Seuil r qui maximise la probabilité exacte."""

    return int(np.argmax([exact_probability(r, n) for r in range(n)]))


def simulate(r: int, n: int, n_trials: int, rng: np.random.Generator) -> BoolArray:
    """
    Simule n_trials recrutements, sans boucle sur les recrutements.

    Chaque ligne d'un tableau (n_trials, n) contient les valeurs des candidats
    dans leur ordre d'arrivée. Renvoie True quand le meilleur est choisi.
    """

    if n < 1 or not 0 <= r < n:
        raise ValueError("Il faut n >= 1 et 0 <= r < n.")

    values = rng.random((n_trials, n))
    best = values.max(axis=1)

    if r == 0:
        first_is_best: BoolArray = values[:, 0] == best
        return first_is_best

    threshold = values[:, :r].max(axis=1)
    later = values[:, r:]
    better = later > threshold[:, None]

    found = better.any(axis=1)
    chosen = later[np.arange(n_trials), np.argmax(better, axis=1)]

    success: BoolArray = found & (chosen == best)
    return success
