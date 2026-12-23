"""Le problème de Monty Hall, simulé sans aucune boucle sur les parties.

Règles classiques (3 portes) : une voiture est derrière une porte, des chèvres
derrière les autres. Le joueur choisit une porte. L'animateur, qui SAIT où est
la voiture, ouvre une autre porte cachant une chèvre. Le joueur peut garder sa
porte ou changer.

- Garder gagne si le premier choix était le bon : probabilité 1/3.
- Changer gagne dans tous les autres cas : probabilité 2/3.

Deux variantes :

- n portes : l'animateur ouvre n - 2 portes à chèvre et n'en laisse qu'une.
  Garder gagne avec 1/n, changer avec (n - 1)/n.
- Animateur ignorant : il ouvre au hasard une des deux autres portes. Si elle
  cache la voiture, la partie est annulée. Parmi les parties restantes, garder
  et changer gagnent chacun avec 1/2 : l'information apportée par l'animateur
  dépend de ce qu'il sait.
"""

import numpy as np
from numpy.typing import NDArray

BoolArray = NDArray[np.bool_]


def exact_probabilities(n_doors: int = 3) -> tuple[float, float]:
    """(P(gagner en gardant), P(gagner en changeant)) avec un animateur qui sait."""

    if n_doors < 3:
        raise ValueError("Il faut au moins 3 portes.")

    return 1 / n_doors, (n_doors - 1) / n_doors


def simulate(
    n_games: int, rng: np.random.Generator, n_doors: int = 3
) -> tuple[BoolArray, BoolArray]:
    """
    Simule n_games parties avec un animateur qui sait où est la voiture.

    Renvoie deux tableaux booléens : victoire en gardant, victoire en changeant.
    """

    if n_doors < 3:
        raise ValueError("Il faut au moins 3 portes.")

    car = rng.integers(n_doors, size=n_games)
    choice = rng.integers(n_doors, size=n_games)

    # Porte laissée fermée par l'animateur (en plus de celle du joueur) :
    # - si le joueur a la voiture, une autre porte au hasard (toutes cachent une chèvre) ;
    # - sinon, l'animateur est obligé de laisser la porte de la voiture.
    offset = rng.integers(1, n_doors, size=n_games)
    random_other_door = (choice + offset) % n_doors
    remaining_door = np.where(choice == car, random_other_door, car)

    stay_wins = choice == car
    switch_wins = remaining_door == car

    return stay_wins, switch_wins


def simulate_ignorant_host(
    n_games: int, rng: np.random.Generator
) -> tuple[BoolArray, BoolArray]:
    """
    Simule l'animateur qui ne sait pas (3 portes) : il ouvre au hasard l'une
    des deux autres portes. Les parties où il dévoile la voiture sont retirées.

    Renvoie les victoires en gardant et en changeant, sur les parties conservées.
    """

    car = rng.integers(3, size=n_games)
    choice = rng.integers(3, size=n_games)

    opened = (choice + rng.integers(1, 3, size=n_games)) % 3
    remaining_door = 3 - choice - opened  # les trois portes sont 0, 1, 2

    kept = opened != car

    return (choice == car)[kept], (remaining_door == car)[kept]
