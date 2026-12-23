import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from probability_simulations.mc import monte_carlo, running_estimate


def test_bernoulli_estimate_and_standard_error() -> None:
    """Pour une Bernoulli(p), l'erreur standard vaut sqrt(p(1-p)/N)."""

    rng = np.random.default_rng(0)
    p, n = 0.3, 100_000
    samples = rng.random(n) < p

    result = monte_carlo(samples)

    assert result.contains(p)
    assert result.std_error == pytest.approx(np.sqrt(p * (1 - p) / n), rel=0.02)
    assert result.ci_low < result.estimate < result.ci_high


def test_interval_width_matches_confidence_level() -> None:
    """Demi-largeur = z × erreur standard, avec z ≈ 1,96 à 95 % et 2,576 à 99 %."""

    samples = np.random.default_rng(1).normal(size=1_000)

    for confidence, z in [(0.95, 1.959964), (0.99, 2.575829)]:
        result = monte_carlo(samples, confidence)
        half_width = (result.ci_high - result.ci_low) / 2

        assert half_width == pytest.approx(z * result.std_error, rel=1e-5)


def test_coverage_is_close_to_95_percent() -> None:
    """
    Propriété fondamentale : sur de nombreuses simulations indépendantes,
    l'intervalle à 95 % contient la vraie valeur environ 95 % du temps.

    Vectorisé : 4 000 simulations de 1 000 tirages chacune, en un seul tableau.
    """

    rng = np.random.default_rng(2)
    p, n_samples, n_repeats = 0.2, 1_000, 4_000
    draws = rng.random((n_repeats, n_samples)) < p

    means = draws.mean(axis=1)
    std_errors = draws.std(axis=1, ddof=1) / np.sqrt(n_samples)
    covered = np.abs(means - p) <= 1.959964 * std_errors

    # Erreur Monte Carlo sur la couverture elle-même : sqrt(0,95 × 0,05 / 4000) ≈ 0,0034
    assert abs(covered.mean() - 0.95) < 4 * 0.0035


def test_running_estimate_ends_at_final_estimate() -> None:
    samples = np.random.default_rng(3).exponential(size=5_000)

    means, half_widths = running_estimate(samples)
    final = monte_carlo(samples)

    assert means[-1] == pytest.approx(final.estimate)
    assert half_widths[-1] == pytest.approx((final.ci_high - final.ci_low) / 2)
    assert np.isnan(half_widths[0])


def test_half_width_decreases_like_one_over_sqrt_n() -> None:
    """Multiplier N par 100 divise la demi-largeur par environ 10."""

    samples = np.random.default_rng(4).random(100_000) < 0.5
    _, half_widths = running_estimate(samples)

    assert half_widths[999] / half_widths[99_999] == pytest.approx(10.0, rel=0.05)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        monte_carlo([1.0])

    with pytest.raises(ValueError):
        monte_carlo([1.0, np.inf])

    with pytest.raises(ValueError):
        monte_carlo([1.0, 2.0], confidence=1.5)


@given(
    values=st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False), min_size=2, max_size=200
    )
)
@settings(max_examples=100)
def test_running_estimate_matches_direct_means(values: list[float]) -> None:
    """Propriété : les moyennes cumulées égalent les moyennes calculées directement."""

    means, _ = running_estimate(values)
    expected = [np.mean(values[: k + 1]) for k in range(len(values))]

    np.testing.assert_allclose(means, expected, rtol=1e-9, atol=1e-6)


def test_z_score() -> None:
    result = monte_carlo(np.random.default_rng(5).normal(size=10_000))

    assert result.z_score(result.estimate) == 0.0
    assert result.z_score(result.ci_high) == pytest.approx(-1.959964, rel=1e-5)
    assert abs(result.z_score(0.0)) < 4
