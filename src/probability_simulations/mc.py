"""Outil Monte Carlo commun à tout le projet.

Une simulation Monte Carlo produit N réalisations indépendantes X_1, ..., X_N
d'une variable aléatoire X (par exemple 1 si le joueur gagne, 0 sinon).
L'estimateur de E[X] est la moyenne empirique

    X̄ = (X_1 + ... + X_N) / N.

Par le théorème central limite, X̄ suit approximativement une loi normale
centrée sur E[X], d'écart-type σ / √N. On en déduit :

- l'erreur standard  s / √N, où s est l'écart-type empirique ;
- l'intervalle de confiance à 95 %  X̄ ± 1,96 × s / √N.

L'erreur décroît en 1 / √N : pour gagner un chiffre de précision, il faut
100 fois plus de simulations.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class MonteCarloResult:
    """Résultat d'une estimation Monte Carlo."""

    estimate: float
    std_error: float
    ci_low: float
    ci_high: float
    n_samples: int
    confidence: float

    def contains(self, value: float) -> bool:
        """Vrai si la valeur théorique tombe dans l'intervalle de confiance."""

        return self.ci_low <= value <= self.ci_high

    def z_score(self, value: float) -> float:
        """
        Écart entre l'estimation et une valeur théorique, en erreurs standard.

        |z| <= 1,96 équivaut à « la valeur est dans l'IC à 95 % ». Dans les
        tests automatiques, on exige |z| < 4 : un IC à 95 % échouerait par
        hasard une fois sur vingt, alors que |z| >= 4 n'arrive par hasard
        qu'environ 6 fois sur 100 000.
        """

        if self.std_error == 0.0:
            return 0.0 if value == self.estimate else float("inf")

        return (self.estimate - value) / self.std_error

    def __str__(self) -> str:
        return (
            f"{self.estimate:.5f} ± {self.std_error:.5f} "
            f"(IC à {self.confidence:.0%} : [{self.ci_low:.5f}, {self.ci_high:.5f}], "
            f"N = {self.n_samples})"
        )


def _z_value(confidence: float) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError("Le niveau de confiance doit être dans ]0, 1[.")

    return float(norm.ppf(0.5 + confidence / 2))


def monte_carlo(samples: ArrayLike, confidence: float = 0.95) -> MonteCarloResult:
    """
    Estimation, erreur standard et intervalle de confiance à partir des
    réalisations indépendantes d'une simulation.
    """

    values = np.asarray(samples, dtype=np.float64).ravel()

    if values.size < 2:
        raise ValueError("Il faut au moins deux réalisations.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Les réalisations doivent être finies.")

    estimate = float(values.mean())
    std_error = float(values.std(ddof=1) / np.sqrt(values.size))
    half_width = _z_value(confidence) * std_error

    return MonteCarloResult(
        estimate=estimate,
        std_error=std_error,
        ci_low=estimate - half_width,
        ci_high=estimate + half_width,
        n_samples=int(values.size),
        confidence=confidence,
    )


def running_estimate(
    samples: ArrayLike, confidence: float = 0.95
) -> tuple[FloatArray, FloatArray]:
    """
    Estimation et demi-largeur de l'intervalle de confiance après 1, 2, ..., N
    réalisations, calculées en une seule passe (sommes cumulées).

    Sert à tracer les graphiques de convergence.
    """

    values = np.asarray(samples, dtype=np.float64).ravel()
    counts = np.arange(1, values.size + 1, dtype=np.float64)

    means = np.cumsum(values) / counts
    mean_of_squares = np.cumsum(values**2) / counts

    with np.errstate(invalid="ignore", divide="ignore"):
        variances = (mean_of_squares - means**2) * counts / (counts - 1)
        half_widths = _z_value(confidence) * np.sqrt(np.maximum(variances, 0.0) / counts)

    half_widths[0] = np.nan  # une seule réalisation : variance indéfinie

    return means, half_widths
