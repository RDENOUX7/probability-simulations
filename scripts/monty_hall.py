"""Résultats de Monty Hall : simulation contre formule exacte.

La colonne « écart » donne la distance entre la simulation et la valeur
exacte, en nombre d'erreurs standard. Un intervalle à 95 % correspond à un
écart inférieur à 1,96 : par construction, il manque la vraie valeur environ
une fois sur vingt, même quand tout est correct. Une vérification qui échoue
de temps en temps est donc normale ; c'est la couverture sur de nombreuses
répétitions qui doit être proche de 95 % (voir tests/test_monty_hall.py).
"""

import numpy as np

from probability_simulations.mc import MonteCarloResult, monte_carlo
from probability_simulations.monty_hall import (
    exact_probabilities,
    simulate,
    simulate_ignorant_host,
)

N_GAMES = 1_000_000
SEED = 0


def print_row(configuration: str, strategy: str, exact: float, result: MonteCarloResult) -> None:
    gap = (result.estimate - exact) / result.std_error
    print(f"{configuration:<32} {strategy:<8} {exact:>7.4f} {result.estimate:>9.4f} "
          f"[{result.ci_low:.4f}, {result.ci_high:.4f}] {gap:>+7.2f} "
          f"{'oui' if result.contains(exact) else 'non':>9}")


def main() -> None:
    rng = np.random.default_rng(SEED)

    print(f"Monty Hall, {N_GAMES:,} parties par configuration\n".replace(",", " "))
    print(f"{'Configuration':<32} {'Stratégie':<8} {'Exact':>7} {'Simulé':>9} "
          f"{'IC à 95 %':>18} {'Écart':>7} {'Dans l IC':>9}")

    for n_doors in [3, 10, 100]:
        stay, switch = simulate(N_GAMES, rng, n_doors)
        p_stay, p_switch = exact_probabilities(n_doors)
        configuration = f"{n_doors} portes, animateur qui sait"
        print_row(configuration, "garder", p_stay, monte_carlo(stay))
        print_row(configuration, "changer", p_switch, monte_carlo(switch))

    stay, switch = simulate_ignorant_host(N_GAMES, rng)
    print_row("3 portes, animateur ignorant", "garder", 0.5, monte_carlo(stay))
    print_row("3 portes, animateur ignorant", "changer", 0.5, monte_carlo(switch))

    print(f"\nAnimateur ignorant : {stay.size:,} parties conservées sur {N_GAMES:,} "
          f"(il a dévoilé la voiture dans les autres).".replace(",", " "))
    print("Écart = (simulé - exact) / erreur standard. Un IC à 95 % manque la vraie "
          "valeur\nune fois sur vingt par construction : un « non » isolé est "
          "attendu de temps en temps.")


if __name__ == "__main__":
    main()
