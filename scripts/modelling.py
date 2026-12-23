"""Exercice de modélisation : anniversaires proches, et indépendance.

1. Sur 10 personnes, probabilité que deux anniversaires soient à ±1 jour
   près (calendrier circulaire de 365 jours), formule exacte de Naus contre
   simulation, puis courbes pour k = 0, 1 et 7 jours.
2. Indépendance deux à deux sans indépendance mutuelle : deux pièces, puis
   trois personnes et leurs anniversaires.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from probability_simulations import independence, near_birthdays
from probability_simulations.mc import monte_carlo

SEED = 0
N_TRIALS = 200_000
FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"


def main() -> None:
    rng = np.random.default_rng(SEED)
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Anniversaires proches
    print("1. Dix personnes, anniversaires à ±1 jour près")
    exact = near_birthdays.exact_probability(10, 1)
    result = monte_carlo(near_birthdays.simulate(10, 1, N_TRIALS, rng))
    verdict = "oui" if result.contains(exact) else "non"
    print(f"   formule exacte : {exact:.4f}")
    print(f"   simulation     : {result}")
    print(f"   z = {result.z_score(exact):+.2f}, formule dans l'IC à 95 % : {verdict}")
    print(f"   (même jour exact : {near_birthdays.exact_probability(10, 0):.4f})\n")

    print("   Plus petit groupe pour dépasser 50 % :")
    for k, label in [(0, "même jour"), (1, "±1 jour"), (7, "±7 jours")]:
        print(f"     {label:<10} n = {near_birthdays.smallest_group_for(0.5, k)}")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sizes = np.arange(2, 41)
    colors = {0: "black", 1: "tab:blue", 7: "tab:orange"}
    for k, label in [(0, "même jour (k = 0)"), (1, "±1 jour"), (7, "±7 jours")]:
        curve = [near_birthdays.exact_probability(int(n), k) for n in sizes]
        ax.plot(sizes, curve, color=colors[k], lw=2, label=f"{label} : formule")
        points = sizes[::3]
        sims = [
            monte_carlo(near_birthdays.simulate(int(n), k, 20_000, rng)) for n in points
        ]
        ax.errorbar(
            points,
            [s.estimate for s in sims],
            yerr=[s.ci_high - s.estimate for s in sims],
            fmt="o",
            ms=4,
            color=colors[k],
        )
    ax.axhline(0.5, color="gray", ls=":")
    ax.plot([], [], "o", color="gray", label="simulations (IC à 95 %)")
    ax.set(
        xlabel="Nombre de personnes n",
        ylabel="P(au moins deux anniversaires proches)",
        title="Anniversaires à k jours près (calendrier circulaire)",
    )
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "near_birthdays.png", dpi=150)
    plt.close(fig)

    # 2. Indépendance
    print("\n2. Deux pièces : A = pièce 1 pile, B = pièce 2 pile, C = même côté")
    p = independence.coin_events_exact()
    a, b, c = independence.simulate_coins(N_TRIALS, rng)
    simulated = {
        "AB": a & b,
        "AC": a & c,
        "BC": b & c,
        "ABC": a & b & c,
    }
    for name, hits in simulated.items():
        product_ = np.prod([float(p[e]) for e in name])
        print(
            f"   P({name:<3}) exacte = {p[name]!s:<4} "
            f"simulée = {monte_carlo(hits).estimate:.4f}   "
            f"produit des P = {product_:.4f}"
        )
    print("   -> indépendants deux à deux, mais PAS mutuellement (1/4 ≠ 1/8)")

    print("\n3. Trois personnes : E_ij = « i et j ont le même anniversaire »")
    e12, e13, e23 = independence.simulate_shared_birthdays(2_000_000, rng)
    d = 365
    both = e12 & e13
    print(f"   P(E12) = P(E13) = P(E23) = 1/d = {1 / d:.5f}")
    pair = monte_carlo(both)
    print(
        f"   P(E12 ∩ E13) : simulée {pair.estimate:.2e} ± "
        f"{pair.ci_high - pair.estimate:.1e}, exacte 1/d² = {1 / d**2:.2e}"
    )
    print(
        f"   Parmi les {int(both.sum())} groupes où E12 et E13 sont vrais, "
        f"E23 est vrai {int(e23[both].sum())} fois"
    )
    print(
        f"   => P(E12 ∩ E13 ∩ E23) = 1/d² = {1 / d**2:.2e}, "
        f"et non P(E12) P(E13) P(E23) = 1/d³ = {1 / d**3:.2e}"
    )
    print("   -> les coïncidences de paires ne sont pas mutuellement indépendantes")

    print(f"\nFigure : {FIGURES / 'near_birthdays.png'}")


if __name__ == "__main__":
    main()
