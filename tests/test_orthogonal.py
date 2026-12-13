import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causal_ml_treatment_optimization.data.preprocessing import make_frame_preprocessor
from causal_ml_treatment_optimization.data.types import ObservedData
from causal_ml_treatment_optimization.estimators import orthogonal
from causal_ml_treatment_optimization.estimators.orthogonal import (
    ORTHOGONAL_KINDS,
    OrthogonalConfig,
    cross_fit_nuisance,
    dr_pseudo_outcome,
    fit_orthogonal_learner,
    r_loss_sample,
)
from causal_ml_treatment_optimization.experiments.orthogonal import main


def fixture() -> ObservedData:
    assignment = np.tile([0, 1], 30).astype(np.int8)
    x = np.linspace(-1, 1, len(assignment))
    features = pd.DataFrame({"x": x, "category": pd.Categorical(np.arange(len(x)) % 3)})
    return ObservedData(features, assignment, x + assignment * (1 + x))


def test_r_weighted_regression_equals_residual_loss() -> None:
    t, y = np.array([0, 1, 1]), np.array([2., 5., 1.])
    m, e = np.array([3., 2., 2.]), np.array([0.25, 0.5, 0.75])
    target, weight = r_loss_sample(t, y, m, e)
    np.testing.assert_array_equal(target, [4., 6., -4.])
    np.testing.assert_array_equal(weight, [0.0625, 0.25, 0.0625])
    pred = np.array([-1.5, 3., 8.])
    np.testing.assert_allclose(weight * (target - pred) ** 2, (y - m - (t - e) * pred) ** 2)


def test_dr_score_by_hand() -> None:
    score = dr_pseudo_outcome([0, 1], [2., 8.], [3., 4.], [6., 7.], [0.25, 0.25])
    np.testing.assert_allclose(score, [13 / 3, 7.])


@pytest.mark.parametrize(("mu0", "mu1", "propensity", "expected"), [
    (11., -2., 0.25, 3.),  # Correct propensity only.
    (2., 5., 0.7, 3.),     # Correct conditional means only.
    (11., -2., 0.5, 4.),   # Neither correct, so the conditional expectation is biased.
])
def test_dr_conditional_expectation_with_correct_or_incorrect_nuisances(
    mu0: float, mu1: float, propensity: float, expected: float,
) -> None:
    score = dr_pseudo_outcome([0, 1], [2., 5.], [mu0, mu0], [mu1, mu1], [propensity, propensity])
    assert np.dot(score, [0.75, 0.25]) == pytest.approx(expected)


@pytest.mark.parametrize("learner", ORTHOGONAL_KINDS)
def test_nuisance_models_and_preprocessing_exclude_each_scored_fold(
    learner: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = fixture()
    config = OrthogonalConfig(learner, folds=4, seed=73)
    fold_training_indices = []
    build = orthogonal.make_frame_preprocessor

    def track(features):
        preprocessor = build(features)
        fit_transform = preprocessor.fit_transform

        def record(frame):
            fold_training_indices.append(frame.index.to_numpy())
            return fit_transform(frame)

        monkeypatch.setattr(preprocessor, "fit_transform", record)
        return preprocessor

    monkeypatch.setattr(orthogonal, "make_frame_preprocessor", track)
    first = cross_fit_nuisance(data, binary=False, config=config)
    assert len(fold_training_indices) == 4
    for fold, positions in enumerate(fold_training_indices):
        np.testing.assert_array_equal(positions, np.flatnonzero(first.fold_ids != fold))
        assert set(data.treatment[first.fold_ids == fold]) == {0, 1}

    held = first.fold_ids == 0
    modified = replace(data, outcome=data.outcome + 100. * held)
    second = cross_fit_nuisance(modified, binary=False, config=config)
    np.testing.assert_array_equal(first.fold_ids, second.fold_ids)
    np.testing.assert_array_equal(first.propensity, second.propensity)
    if learner == "r":
        pairs = [(first.marginal_outcome, second.marginal_outcome)]
    else:
        pairs = list(zip(first.arm_outcomes, second.arm_outcomes, strict=True))
    for before, after in pairs:
        np.testing.assert_array_equal(before[held], after[held])
        assert np.max(np.abs(before[~held] - after[~held])) > 1.


@pytest.mark.parametrize("learner", ORTHOGONAL_KINDS)
def test_known_probability_bypasses_assignment_fitting_and_clipping(
    learner: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = replace(fixture(), randomized_propensity=0.03)
    config = OrthogonalConfig(learner, propensity_clip=0.15)
    original = orthogonal.fit_mean_model

    def check(*args, binary, **kwargs):
        # The response is continuous, so any binary fit here would be an assignment model.
        assert not binary
        return original(*args, binary=binary, **kwargs)

    monkeypatch.setattr(orthogonal, "fit_mean_model", check)
    nuisance = cross_fit_nuisance(data, binary=False, config=config)
    np.testing.assert_array_equal(nuisance.propensity, 0.03)
    fitted = fit_orthogonal_learner(data, binary=False, config=config)
    assert fitted.overlap.propensity_source == "known_randomization"
    assert fitted.overlap.clip_threshold is None
    assert fitted.overlap.clipped_rows == fitted.overlap.trimmed_rows == 0


def test_trim_membership_uses_raw_scores_then_clip_applies_only_to_retained_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = np.tile([0, 1], 4).astype(np.int8)
    raw = np.array([0.01, 0.08, 0.10, 0.20, 0.80, 0.90, 0.92, 0.999])
    config = OrthogonalConfig("dr", propensity_trim=0.1, propensity_clip=0.2)
    keep, used, report = orthogonal._apply_overlap(t, raw, "cross_fitted_logistic", config)
    np.testing.assert_array_equal(np.flatnonzero(keep), [2, 3, 4, 5])
    np.testing.assert_allclose(used, [0.2, 0.2, 0.8, 0.8])
    assert report.trimmed_rows == 4 and report.clipped_rows == 2
    assert report.control_rows_retained == report.treated_rows_retained == 2

    x = pd.DataFrame({"x": [100, 101, -2, -1, 1, 2, 102, 103]})
    data = ObservedData(x, t, t * 2.)
    nuisance = orthogonal.CrossFittedNuisance(np.zeros(8, dtype=np.int64), raw, "cross_fitted_logistic",
                                            None, (np.zeros(8), np.full(8, 2.)))
    monkeypatch.setattr(orthogonal, "cross_fit_nuisance", lambda *args, **kwargs: nuisance)
    fitted = fit_orthogonal_learner(data, binary=False, config=config)
    assert fitted.overlap == report
    assert fitted._transformer.named_transformers_["numeric"].statistics_[0] == 0.
    np.testing.assert_allclose(fitted.effect(pd.DataFrame({"x": [0, 1]})), 2.)


def test_endpoints_need_support_handling_and_trimming_requires_both_arms() -> None:
    with pytest.raises(ValueError, match="strictly between"):
        dr_pseudo_outcome([0, 1], [0, 1], [0, 0], [1, 1], [0, 1])
    with pytest.raises(ValueError, match="Numerical instability"):
        r_loss_sample([0], [1], [0], [1e-300])
    config = OrthogonalConfig("r", propensity_trim=0.1)
    with pytest.raises(ValueError, match="retain both"):
        orthogonal._apply_overlap(np.array([0, 1], dtype=np.int8), np.array([0.4, 0.95]),
                                  "cross_fitted_logistic", config)
    with pytest.raises(ValueError, match="number of folds"):
        cross_fit_nuisance(fixture(), binary=False, config=OrthogonalConfig("r", folds=31))


def test_numeric_categories_preserve_missing_and_unseen_levels() -> None:
    train = pd.DataFrame({"group": pd.Categorical([1, None, 2, 1])})
    test = pd.DataFrame({"group": pd.Categorical([2, None, 4])})
    transformer = make_frame_preprocessor(train).fit(train)
    expected = [[0, 1, 0], [0, 0, 1], [0, 0, 0]]
    np.testing.assert_array_equal(transformer.transform(test), expected)


@pytest.mark.parametrize("learner", ORTHOGONAL_KINDS)
@pytest.mark.parametrize("model", ["random_forest", "lightgbm"])
def test_binary_outcomes_and_nonlinear_models_have_finite_risk_differences(learner: str, model: str) -> None:
    data = replace(fixture(), randomized_propensity=0.5)
    data = replace(data, outcome=data.treatment.copy())
    fitted = fit_orthogonal_learner(
        data, binary=True, config=OrthogonalConfig(learner, nuisance_model=model, effect_model=model),
    )
    scores = fitted.effect(data.features)
    assert np.all(scores <= 1) and np.all(scores > 0)
    if learner == "dr":
        np.testing.assert_allclose(scores, 1.)


def test_cpu_cli_produces_reproducible_independent_holdout_report(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    args = ["--train-rows", "350", "--test-rows", "100", "--propensity-trim", "0.12",
            "--folds", "4", "--output", str(output)]
    main(args)
    first = output.read_bytes()
    main(args)
    assert output.read_bytes() == first
    report = json.loads(first)
    assert report["train"]["seed"] != report["test"]["seed"]
    assert report["evaluation_scope"] == "full_synthetic_test_cohort"
    assert {row["config"]["learner"] for row in report["results"]} == {"r", "dr"}
    for row in report["results"]:
        assert np.isfinite(row["cate_rmse"])
        assert row["training_overlap"]["propensity_source"] == "cross_fitted_logistic"
        assert row["training_overlap"]["trimmed_rows"] > 0
