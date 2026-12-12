from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from causal_ml_treatment_optimization.data.synthetic import (
    EffectShape,
    OutcomeKind,
    SyntheticConfig,
    generate_synthetic,
)


def test_reproducibility_and_observed_schema() -> None:
    config = SyntheticConfig(n_samples=300, seed=28, assignment="observational", hidden_confounding=1.0)
    sample = generate_synthetic(config)
    repeat = generate_synthetic(config)
    augmented = generate_synthetic(replace(config, n_irrelevant=3))
    different = generate_synthetic(replace(config, seed=29))

    pd.testing.assert_frame_equal(sample.observed.features, repeat.observed.features)
    pd.testing.assert_frame_equal(
        sample.observed.features, augmented.observed.features.iloc[:, :4]
    )
    assert augmented.observed.features.columns.tolist() == [
        "x0", "x1", "x2", "group", "irrelevant_0", "irrelevant_1", "irrelevant_2"
    ]
    assert isinstance(augmented.observed.features["group"].dtype, pd.CategoricalDtype)
    assert {field.name for field in fields(sample.observed)} == {
        "features", "treatment", "outcome", "randomized_propensity"
    }
    assert sample.observed.randomized_propensity is None
    assert sample.observed.treatment.dtype == np.int8
    assert sample.observed.outcome.dtype == np.float64
    for other in (repeat, augmented):
        np.testing.assert_array_equal(sample.observed.treatment, other.observed.treatment)
        np.testing.assert_array_equal(sample.observed.outcome, other.observed.outcome)
        np.testing.assert_array_equal(sample.truth.cate, other.truth.cate)
        np.testing.assert_array_equal(sample.truth.propensity, other.truth.propensity)
    assert not sample.observed.features.equals(different.observed.features)


@pytest.mark.parametrize("outcome", ["binary", "continuous"])
@pytest.mark.parametrize("effect", ["constant", "linear", "nonlinear", "sparse"])
def test_effect_shapes_and_outcome_bounds(outcome: OutcomeKind, effect: EffectShape) -> None:
    sample = generate_synthetic(SyntheticConfig(n_samples=800, outcome=outcome, effect=effect))
    x = sample.observed.features
    tau = sample.truth.cate
    np.testing.assert_allclose(sample.truth.mean_treated - sample.truth.mean_control, tau, atol=1e-14)
    if effect == "constant":
        np.testing.assert_array_equal(tau, 0.2)
    elif effect == "linear":
        np.testing.assert_allclose(tau, 0.12 * x["x0"] + 0.08 * x["x1"], atol=1e-14)
    elif effect == "nonlinear":
        group_offset = (x["group"] == "c").astype(int) - (x["group"] == "a").astype(int)
        expected = 0.11 * np.sin(np.pi * x["x0"]) + 0.06 * x["x1"] * x["x2"] + 0.03 * group_offset
        np.testing.assert_allclose(tau, expected, atol=1e-14)
    elif effect == "sparse":
        active = (x["group"] == "c") & (x["x2"] > 0.5)
        np.testing.assert_array_equal(tau != 0.0, active)
        assert 0 < np.count_nonzero(tau) < 0.15 * len(tau)
    if effect != "constant":
        assert tau.min() < 0.0 < tau.max()
    if outcome == "binary":
        for probability in (sample.truth.mean_control, sample.truth.mean_treated):
            assert np.all((0.0 <= probability) & (probability <= 1.0))
        assert sample.observed.outcome.dtype == np.int8
        assert set(sample.observed.outcome) == {0, 1}


@pytest.mark.parametrize("effect_scale", [-1.0, 1.0])
def test_binary_extreme_risk_differences(effect_scale: float) -> None:
    sample = generate_synthetic(SyntheticConfig(outcome="binary", effect="constant", effect_scale=effect_scale))
    np.testing.assert_array_equal(sample.truth.mean_control, float(effect_scale < 0))
    np.testing.assert_array_equal(sample.truth.mean_treated, float(effect_scale > 0))
    expected = sample.observed.treatment if effect_scale > 0 else 1 - sample.observed.treatment
    np.testing.assert_array_equal(sample.observed.outcome, expected)


def test_noiseless_continuous_consistency() -> None:
    sample = generate_synthetic(SyntheticConfig(noise_std=0.0, effect="constant", effect_scale=-0.5))
    selected_mean = np.where(sample.observed.treatment, sample.truth.mean_treated, sample.truth.mean_control)
    np.testing.assert_array_equal(sample.observed.outcome, selected_mean)


def test_binary_oracle_marginalizes_latent_prognosis() -> None:
    sample = generate_synthetic(SyntheticConfig(
        n_samples=100, outcome="binary", assignment="observational",
        hidden_confounding=1.8, outcome_intercept=-1.5, effect="constant", effect_scale=-0.2,
    ))
    x = sample.observed.features
    group_offset = (x["group"] == "c").astype(int) - (x["group"] == "a").astype(int)
    baseline = -1.5 + 0.8 * x["x0"] - 0.6 * x["x1"] + 0.4 * group_offset
    baseline = baseline + 0.5 * x["x0"] * x["x2"] + 0.4 * x["x2"] ** 2
    shared_mean = 0.4 / (1 + np.exp(-(baseline - 1.8))) + 0.4 / (1 + np.exp(-(baseline + 1.8)))
    np.testing.assert_allclose(sample.truth.mean_treated, shared_mean, atol=1e-14)
    np.testing.assert_allclose(sample.truth.mean_control, shared_mean + 0.2, atol=1e-14)


def test_randomized_imbalanced_assignment_and_rare_binary_outcome() -> None:
    sample = generate_synthetic(SyntheticConfig(
        n_samples=50_000, seed=41, outcome="binary", effect="constant", effect_scale=0.008,
        outcome_intercept=-5.0, randomized_propensity=0.15, hidden_confounding=0.4,
    ))
    observed = sample.observed
    treated = observed.treatment == 1
    assert observed.randomized_propensity == 0.15
    np.testing.assert_array_equal(sample.truth.propensity, 0.15)
    assert abs(treated.mean() - 0.15) < 0.008
    assert abs(observed.features.loc[treated, "x0"].mean() - observed.features.loc[~treated, "x0"].mean()) < 0.03
    assert 0.004 < observed.outcome.mean() < 0.025
    assert abs(observed.outcome[treated].mean() - sample.truth.mean_treated[treated].mean()) < 0.005
    assert abs(observed.outcome[~treated].mean() - sample.truth.mean_control[~treated].mean()) < 0.003


def test_observational_assignment_tracks_propensity_and_can_lose_overlap() -> None:
    config = SyntheticConfig(
        n_samples=30_000, seed=72, assignment="observational", observed_confounding=7.0,
        treatment_logit_intercept=-1.0,
    )
    sample = generate_synthetic(config)
    propensity = sample.truth.propensity
    assert np.all((0.0 < propensity) & (propensity < 1.0))
    assert np.mean((propensity < 0.05) | (propensity > 0.95)) > 0.35
    treated = sample.observed.treatment == 1
    x0 = sample.observed.features["x0"]
    assert x0[treated].mean() - x0[~treated].mean() > 0.6
    for indices in np.array_split(np.argsort(propensity), 5):
        assert abs(sample.observed.treatment[indices].mean() - propensity[indices].mean()) < 0.025

    violation = generate_synthetic(replace(config, deterministic_overlap_cutoff=0.6))
    x0 = violation.observed.features["x0"].to_numpy()
    for mask, assigned in ((x0 <= -0.6, 0), (x0 >= 0.6, 1)):
        assert mask.any()
        np.testing.assert_array_equal(violation.observed.treatment[mask], assigned)
        np.testing.assert_array_equal(violation.truth.propensity[mask], assigned)
    middle = np.abs(x0) < 0.6
    np.testing.assert_array_equal(violation.truth.propensity[middle], propensity[middle])


def test_marginal_propensity_cannot_adjust_away_hidden_confounding() -> None:
    config = SyntheticConfig(
        n_samples=50_000, seed=308, assignment="observational", noise_std=0.0,
        observed_confounding=0.0, hidden_confounding=1.5, treatment_logit_intercept=0.7,
        effect="constant", effect_scale=0.0,
    )
    hidden = generate_synthetic(config)
    randomized = generate_synthetic(replace(config, assignment="randomized"))
    expected = (1 / (1 + np.exp(-2.2)) + 1 / (1 + np.exp(0.8))) / 2
    np.testing.assert_allclose(hidden.truth.propensity, expected)
    np.testing.assert_array_equal(hidden.truth.cate, 0.0)
    np.testing.assert_array_equal(randomized.truth.cate, hidden.truth.cate)

    def group_difference(y: NDArray[np.float64] | NDArray[np.int8], t: NDArray[np.int8]) -> float:
        return float(y[t == 1].mean() - y[t == 0].mean())

    assert group_difference(hidden.observed.outcome, hidden.observed.treatment) > 0.8
    assert abs(group_difference(randomized.observed.outcome, randomized.observed.treatment)) < 0.06


@pytest.mark.parametrize("overrides", [
    {"n_samples": 0}, {"n_samples": 2.5}, {"seed": -1}, {"n_irrelevant": -2},
    {"assignment": "other"}, {"outcome": "other"}, {"effect": "other"},
    {"noise_std": -1.0}, {"observed_confounding": float("inf")},
    {"hidden_confounding": -0.1}, {"randomized_propensity": 1.0},
    {"outcome": "binary", "effect_scale": 1.01}, {"deterministic_overlap_cutoff": 0.6},
    {"assignment": "observational", "deterministic_overlap_cutoff": 0.0},
])
def test_invalid_configuration(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SyntheticConfig(**overrides)
