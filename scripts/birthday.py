"""
Paradoxe des anniversaires : formule exacte, approximation et simulation
pour des groupes de 2 à 70 personnes.

Sortie : docs/figures/birthday.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from probability_simulations.birthday import (
    approximate_probability,
    exact_probability,
    simulate,
    smallest_group_for,
)
from probability_simulations.mc import monte_carlo

FIGURE_PATH = Path(__file__).resolve().parents[1] / "docs" / "figures" / "birthday.png"
N_TRIALS = 20_000
SEED = 0


def main() -> None:
    rng = np.random.default_rng(SEED)
    sizes = np.arange(2, 71)

    exact = np.array([exact_probability(int(n)) for n in sizes])
    approximate = np.array([approximate_probability(int(n)) for n in sizes])
    results = [monte_carlo(simulate(int(n), N_TRIALS, rng)) for n in sizes]

    estimates = np.array([r.estimate for r in results])
    half_widths = np.array([(r.ci_high - r.ci_low) / 2 for r in results])
    inside = sum(r.contains(p) for r, p in zip(results, exact, strict=True))
    threshold = smallest_group_for(0.5)

    print(f"Plus petit groupe pour dépasser 50 % : n = {threshold} "
          f"(P = {exact_probability(threshold):.4f})")
    for n in [10, 23, 30, 50, 70]:
        r = results[n - 2]
        print(f"  n = {n:>2} : exact {exact_probability(n):.4f}, simulé {r}")
    print(f"Formule exacte dans l'IC à 95 % : {inside} groupes sur {len(sizes)} "
          f"(attendu : environ {0.95 * len(sizes):.0f})")

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(sizes, exact, color="black", linewidth=2, label="Formule exacte")
    ax.plot(sizes, approximate, color="tab:orange", linestyle="--",
            label=r"Approximation $1 - e^{-n(n-1)/730}$")
    ax.errorbar(sizes, estimates, yerr=half_widths, fmt="o", markersize=3,
                color="tab:blue",
                label=f"Simulation ({N_TRIALS:_} groupes par n, IC à 95 %)".replace("_", " "))

    ax.axhline(0.5, color="gray", linestyle=":")
    ax.axvline(threshold, color="gray", linestyle=":")
    ax.annotate(f"n = {threshold} : P = {exact_probability(threshold):.3f}",
                xy=(threshold, 0.5), xytext=(threshold + 4, 0.38),
                arrowprops={"arrowstyle": "->"})

    ax.set_xlabel("Nombre de personnes n")
    ax.set_ylabel("Probabilité qu'au moins deux partagent un anniversaire")
    ax.set_title("Paradoxe des anniversaires")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)
    print(f"\nFigure : {FIGURE_PATH}")


if __name__ == "__main__":
    main()
