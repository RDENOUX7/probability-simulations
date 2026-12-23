"""Convergence des estimations Monte Carlo et tableau de synthèse.

Pour chaque simulation du projet :
- une courbe de convergence : estimation après N réalisations et son
  intervalle à 95 %, qui se resserre autour de la valeur exacte ;
- la demi-largeur relative de l'intervalle en fonction de N, comparée à la
  pente théorique 1/√N ;
- une ligne du tableau de synthèse (formule exacte, estimation, IC, z),
  enregistré dans docs/synthesis.md.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from probability_simulations import birthday, buffon, coupons, monty_hall, secretary
from probability_simulations.mc import monte_carlo, running_estimate

SEED = 0
N = 200_000
N_BUFFON = 1_000_000
ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"

FloatArray = NDArray[np.float64]


@dataclass
class Experiment:
    name: str
    formula: str
    exact: float
    samples: FloatArray
    # Buffon : on estime p, puis on transforme en π̂ = c / p (méthode delta).
    transform_constant: float | None = None


def spaced(value: int) -> str:
    """12345678 -> '12 345 678'."""

    return f"{value:_}".replace("_", " ")


def build_experiments(rng: np.random.Generator) -> list[Experiment]:
    stay, switch = monty_hall.simulate(N, rng)
    _, ignorant_switch = monty_hall.simulate_ignorant_host(N, rng)
    p_stay, p_switch = monty_hall.exact_probabilities()

    return [
        Experiment("Monty Hall, rester", "$`1/3`$", p_stay, stay.astype(float)),
        Experiment("Monty Hall, changer", "$`2/3`$", p_switch, switch.astype(float)),
        Experiment(
            "Monty Hall ignorant, changer",
            "$`1/2`$",
            0.5,
            ignorant_switch.astype(float),
        ),
        Experiment(
            "Anniversaires, n = 23",
            "$`1 - \\prod_{k<n} (365-k)/365`$",
            birthday.exact_probability(23),
            birthday.simulate(23, N, rng).astype(float),
        ),
        Experiment(
            "Secrétaire, n = 100, r = 37",
            "$`\\frac{r}{n} \\sum_{i>r} \\frac{1}{i-1}`$",
            secretary.exact_probability(37, 100),
            secretary.simulate(37, 100, N, rng).astype(float),
        ),
        Experiment(
            "Coupons, n = 50",
            "$`n H_n`$",
            coupons.expected_draws(50),
            coupons.simulate(50, N, rng).astype(float),
        ),
        Experiment(
            "Buffon, π (l = d)",
            "$`2l / (d\\,P)`$",
            float(np.pi),
            buffon.simulate(N_BUFFON, rng, needle=1.0, spacing=1.0).astype(float),
            transform_constant=2.0,
        ),
    ]


def running(exp: Experiment) -> tuple[FloatArray, FloatArray]:
    """Estimation courante et demi-largeur, transformées pour Buffon."""

    means, half_widths = running_estimate(exp.samples)

    if exp.transform_constant is None:
        return means, half_widths

    with np.errstate(divide="ignore", invalid="ignore"):
        pi_hat = np.where(means > 0, exp.transform_constant / means, np.nan)
        return pi_hat, pi_hat * half_widths / means


def final(exp: Experiment) -> tuple[float, float]:
    """Estimation finale et demi-largeur à 95 %."""

    result = monte_carlo(exp.samples)
    if exp.transform_constant is not None:
        result = buffon.estimate_pi(result, needle=1.0, spacing=1.0)
    return result.estimate, result.ci_high - result.estimate


def plot_convergence(experiments: list[Experiment]) -> Path:
    shown = [e for e in experiments if "rester" not in e.name]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    for ax, exp in zip(axes.flat, shown, strict=True):
        estimate, half_width = running(exp)
        n = np.arange(1, estimate.size + 1)
        keep = n >= 20

        ax.fill_between(
            n[keep],
            (estimate - half_width)[keep],
            (estimate + half_width)[keep],
            color="tab:blue",
            alpha=0.25,
            label="IC à 95 %",
        )
        ax.plot(n[keep], estimate[keep], color="tab:blue", lw=1, label="Estimation")
        ax.axhline(exp.exact, color="black", ls="--", lw=1.2, label="Valeur exacte")
        ax.set_xscale("log")
        ax.set_title(exp.name)
        ax.set_xlabel("Nombre de réalisations N")
        ax.grid(alpha=0.3)

        # Zoom vertical : la bande à N = 1000 occupe toute la hauteur.
        span = 1.2 * half_width[999]
        ax.set_ylim(exp.exact - span, exp.exact + span)

    axes.flat[0].legend(loc="upper right")
    fig.suptitle("Convergence des estimations Monte Carlo", fontsize=14)
    fig.tight_layout()

    path = FIGURES / "convergence.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_error_rate(experiments: list[Experiment]) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for exp in experiments:
        _, half_width = running(exp)
        n = np.arange(1, half_width.size + 1)
        keep = n >= 100
        ax.loglog(n[keep], (half_width / exp.exact)[keep], lw=1.2, label=exp.name)

    n_ref = np.array([1e2, N_BUFFON])
    ax.loglog(n_ref, 3 / np.sqrt(n_ref), "k--", lw=1.5, label=r"pente $1/\sqrt{N}$")

    ax.set(
        xlabel="Nombre de réalisations N",
        ylabel="Demi-largeur relative de l'IC à 95 %",
        title="L'erreur Monte Carlo décroît en 1/√N",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()

    path = FIGURES / "error_rate.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def synthesis(experiments: list[Experiment]) -> tuple[str, int]:
    rows = [
        "| Simulation | Formule | Exact | Estimation | IC à 95 % | z | Dans l'IC | N |",
        "|---|---|---|---|---|---|---|---|",
    ]
    hits = 0

    for exp in experiments:
        estimate, half_width = final(exp)
        std_error = half_width / 1.959964
        z = (estimate - exp.exact) / std_error
        inside = abs(estimate - exp.exact) <= half_width
        hits += inside
        rows.append(
            f"| {exp.name} | {exp.formula} | {exp.exact:.4f} | {estimate:.4f} "
            f"| ± {half_width:.4f} | {z:+.2f} | {'oui' if inside else 'non'} "
            f"| {spaced(exp.samples.size)} |"
        )

    return "\n".join(rows) + "\n", hits


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    experiments = build_experiments(rng)

    table, hits = synthesis(experiments)
    (ROOT / "docs" / "synthesis.md").write_text(
        "# Synthèse : formules exactes contre Monte Carlo\n\n"
        f"Graine {SEED}. Généré par `scripts/convergence.py`.\n\n" + table,
        encoding="utf-8",
    )
    print(table)
    print(
        f"Formule dans l'IC à 95 % : {hits} simulations sur {len(experiments)} "
        f"(attendu : environ {0.95 * len(experiments):.1f})\n"
    )

    print("N nécessaire pour une précision relative de 1 % (IC à 95 %) :")
    for exp in experiments:
        _, half_width = final(exp)
        relative = half_width / exp.exact
        needed = exp.samples.size * (relative / 0.01) ** 2
        print(f"  {exp.name:<30} {spaced(round(needed)):>12}")

    print(f"\nFigures : {plot_convergence(experiments)}")
    print(f"          {plot_error_rate(experiments)}")
    print(f"Tableau : {ROOT / 'docs' / 'synthesis.md'}")


if __name__ == "__main__":
    main()
