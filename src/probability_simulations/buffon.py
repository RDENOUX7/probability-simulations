"""L'aiguille de Buffon : estimer π en lançant des aiguilles.

Un parquet est formé de lattes de largeur d. On lance une aiguille de
longueur l <= d. Elle coupe une ligne avec probabilité

    P = 2 l / (π d),   d'où   π = 2 l / (d P).

En estimant P par la proportion p̂ d'aiguilles qui coupent une ligne, on
obtient l'estimateur π̂ = 2 l / (d p̂).

Simulation : on tire la distance y du centre de l'aiguille à la ligne la
plus proche, uniforme sur [0, d/2], et son angle θ avec les lignes.
L'aiguille coupe la ligne si y <= (l/2) sin θ.

Pour ne pas utiliser π afin de l'estimer, on ne tire pas θ uniformément
sur [0, π/2] : on tire un point uniforme dans le quart de disque unité (par
rejet dans le carré) et sin θ = v / sqrt(u² + v²).

Intervalle de confiance de π̂ par la méthode delta : si g(p) = 2l / (d p),
alors erreur standard(π̂) ≈ |g'(p̂)| × erreur standard(p̂) = π̂ × es(p̂) / p̂.
"""

import numpy as np
from numpy.typing import NDArray

from probability_simulations.mc import MonteCarloResult

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float64]


def crossing_probability(needle: float, spacing: float) -> float:
    """P = 2 l / (π d), pour l <= d."""

    if not 0 < needle <= spacing:
        raise ValueError("Il faut 0 < l <= d.")

    return 2 * needle / (np.pi * spacing)


def random_sines(n: int, rng: np.random.Generator) -> FloatArray:
    """
    sin θ pour n directions uniformes dans [0, π/2], sans utiliser π.

    Points uniformes dans le carré [0, 1]², rejet de ceux hors du quart de
    disque : la direction des points conservés est uniforme.
    """

    sines = np.empty(0)

    while sines.size < n:
        points = rng.random((2 * (n - sines.size) + 16, 2))
        radius = np.hypot(points[:, 0], points[:, 1])
        inside = (radius > 0) & (radius <= 1)
        sines = np.concatenate([sines, points[inside, 1] / radius[inside]])

    return sines[:n]


def simulate(
    n_needles: int, rng: np.random.Generator, needle: float = 1.0, spacing: float = 2.0
) -> BoolArray:
    """True pour chaque aiguille qui coupe une ligne."""

    if not 0 < needle <= spacing:
        raise ValueError("Il faut 0 < l <= d.")

    distances = rng.uniform(0.0, spacing / 2, size=n_needles)

    return distances <= needle / 2 * random_sines(n_needles, rng)


def estimate_pi(
    crossing: MonteCarloResult, needle: float = 1.0, spacing: float = 2.0
) -> MonteCarloResult:
    """π̂ = 2l / (d p̂), avec un intervalle par la méthode delta."""

    p = crossing.estimate

    if p <= 0:
        raise ValueError("Aucune aiguille ne coupe de ligne : π̂ est indéfini.")

    pi_hat = 2 * needle / (spacing * p)
    std_error = pi_hat * crossing.std_error / p
    z = (crossing.ci_high - crossing.estimate) / crossing.std_error

    return MonteCarloResult(
        estimate=pi_hat,
        std_error=std_error,
        ci_low=pi_hat - z * std_error,
        ci_high=pi_hat + z * std_error,
        n_samples=crossing.n_samples,
        confidence=crossing.confidence,
    )
