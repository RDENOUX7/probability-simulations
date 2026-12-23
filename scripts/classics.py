"""Secrétaire, collectionneur de coupons et aiguille de Buffon.

Pour chaque problème : formule exacte, estimation Monte Carlo avec son
intervalle à 95 %, et écart en erreurs standard. Deux figures :
la probabilité du secrétaire en fonction du seuil, et la loi du nombre
d'achats du collectionneur.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from probability_simulations import buffon, coupons, secretary
from probability_simulations.mc import MonteCarloResult, monte_carlo

SEED = 0
N_TRIALS = 200_000
FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"


def line(name: str, exact: float, result: MonteCarloResult) -> str:
    z = result.z_score(exact)
    verdict = "oui" if result.contains(exact) else "non"
    return (
        f"{name:<34} {exact:>10.4f} {result.estimate:>10.4f} "
        f"± {result.ci_high - result.estimate:<8.4f} {z:>+6.2f}  {verdict}"
    )


def main() -> None:
    rng = np.random.default_rng(SEED)
    FIGURES.mkdir(parents=True, exist_ok=True)

    print(
        f"{'Problème':<34} {'Exact':>10} {'Simulé':>10}   {'IC 95 %':<8} {'z':>6}  Dans l'IC"
    )

    # Secrétaire
    for n in (10, 100):
        r = secretary.optimal_threshold(n)
        result = monte_carlo(secretary.simulate(r, n, N_TRIALS, rng))
        print(
            line(
                f"Secrétaire n = {n}, r = {r}",
                secretary.exact_probability(r, n),
                result,
            )
        )

    # Coupons
    for n in (10, 50):
        result = monte_carlo(coupons.simulate(n, N_TRIALS, rng))
        print(
            line(f"Coupons n = {n} (E[T] = n H_n)", coupons.expected_draws(n), result)
        )

    # Buffon
    crossing = monte_carlo(buffon.simulate(1_000_000, rng, needle=1.0, spacing=1.0))
    print(
        line(
            "Buffon P = 2l/(πd), l = d", buffon.crossing_probability(1.0, 1.0), crossing
        )
    )
    print(line("Buffon π estimé", np.pi, buffon.estimate_pi(crossing, 1.0, 1.0)))

    # Figure 1 : secrétaire, probabilité en fonction du seuil
    n = 50
    thresholds = np.arange(n)
    exact = [secretary.exact_probability(int(r), n) for r in thresholds]
    sampled = thresholds[::4]
    results = [monte_carlo(secretary.simulate(int(r), n, 20_000, rng)) for r in sampled]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(thresholds / n, exact, color="black", lw=2, label="Formule exacte (n = 50)")
    ax.errorbar(
        sampled / n,
        [res.estimate for res in results],
        yerr=[res.ci_high - res.estimate for res in results],
        fmt="o",
        ms=4,
        color="tab:blue",
        label="Simulation (20 000 recrutements, IC à 95 %)",
    )
    x = np.linspace(1e-3, 1, 300)
    ax.plot(x, -x * np.log(x), "--", color="tab:orange", label="Limite n → ∞ : −x ln x")
    ax.axvline(1 / np.e, color="gray", ls=":")
    ax.axhline(1 / np.e, color="gray", ls=":")
    ax.annotate(
        "optimum : r / n = 1/e ≈ 0,368\net P ≈ 1/e",
        (1 / np.e, 1 / np.e),
        xytext=(0.12, 0.10),
        arrowprops={"arrowstyle": "->"},
    )
    ax.set(
        xlabel="Part des candidats observés sans choisir (r / n)",
        ylabel="Probabilité de choisir le meilleur",
        title="Problème du secrétaire",
    )
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "secretary.png", dpi=150)
    plt.close(fig)

    # Figure 2 : coupons, loi du nombre d'achats
    n = 50
    draws = coupons.simulate(n, N_TRIALS, rng)
    mean = coupons.expected_draws(n)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(
        draws,
        bins=list(range(int(draws.min()), 600, 5)),
        density=True,
        color="tab:blue",
        alpha=0.7,
        label=f"Simulation ({N_TRIALS:_} collections)".replace("_", " "),
    )
    ax.axvline(mean, color="black", lw=2, label=rf"$E[T] = n\,H_n$ = {mean:.1f}")
    ax.axvline(
        n * np.log(n),
        color="tab:orange",
        ls="--",
        label=rf"$n \ln n$ = {n * np.log(n):.1f}",
    )
    ax.set(
        xlabel="Nombre d'achats pour compléter la collection",
        ylabel="Densité",
        title="Collectionneur de coupons (n = 50 images)",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "coupons.png", dpi=150)
    plt.close(fig)

    print(
        f"\nFigures : {FIGURES / 'secretary.png'}\n          {FIGURES / 'coupons.png'}"
    )


if __name__ == "__main__":
    main()
