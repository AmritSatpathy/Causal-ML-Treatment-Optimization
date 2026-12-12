import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.ensemble import RandomForestRegressor

from causal_ml_treatment_optimization.data.types import ObservedData
from causal_ml_treatment_optimization.estimators.metalearners import (
    LEARNER_KINDS,
    MetaLearnerConfig,
    fit_metalearner,
)
from causal_ml_treatment_optimization.experiments.metalearners import main


def test_s_learner_noiseless_constant_effect_with_ridge_shrinkage() -> None:
    x = np.linspace(-1, 1, 40)
    assignment = np.repeat([0, 1], len(x)).astype(np.int8)
    features = pd.DataFrame({"x": np.tile(x, 2)})
    outcome = 3 + 2 * features["x"].to_numpy() - 0.75 * assignment
    fit = fit_metalearner(ObservedData(features, assignment, outcome), binary=False, config=MetaLearnerConfig("s"))
    test = pd.DataFrame({"x": [-2.0, 0.0, 2.0]})
    expected = -0.75 * len(features) / (len(features) + 1)
    np.testing.assert_allclose(fit.effect(test), expected, atol=1e-12)


@pytest.mark.parametrize("learner", ["t", "x"])
def test_noiseless_heterogeneous_linear_effect(learner: str) -> None:
    x = np.linspace(-1, 1, 40)
    assignment = np.repeat([0, 1], len(x)).astype(np.int8)
    features = pd.DataFrame({"x": np.tile(x, 2)})
    values = features["x"].to_numpy()
    outcome = 3 + 2 * values + assignment * (0.25 + 1.5 * values)
    data = ObservedData(features, assignment, outcome, randomized_propensity=0.5)
    fit = fit_metalearner(data, binary=False, config=MetaLearnerConfig(learner))
    test = pd.DataFrame({"x": [-1.0, 0.0, 1.0]})
    shrinkage = len(x) / (len(x) + 1)
    scale = shrinkage if learner == "t" else shrinkage * (1 + shrinkage) / 2
    np.testing.assert_allclose(fit.effect(test), 0.25 + 1.5 * scale * test["x"], atol=1e-12)


@pytest.mark.parametrize("learner", LEARNER_KINDS)
@pytest.mark.parametrize("sign", [1, -1])
def test_binary_predictions_are_risk_differences(learner: str, sign: int) -> None:
    n = 200
    assignment = np.repeat([0, 1], n).astype(np.int8)
    y = np.concatenate((np.tile([1, 0, 0, 0, 0], n // 5), np.tile([0, 1, 1, 1, 1], n // 5))).astype(np.int8)
    if sign < 0:
        y = 1 - y
    data = ObservedData(pd.DataFrame({"x": np.zeros(2 * n)}), assignment, y, 0.5)
    fit = fit_metalearner(data, binary=True, config=MetaLearnerConfig(learner))
    test = pd.DataFrame({"x": [0.0, 1.0]})
    # Pooled logistic regression sees a balanced, standardized assignment of -1/+1.
    coefficient = brentq(lambda beta: 2 * n * (expit(beta) - 0.8) + beta, 0, 4)
    expected = 2 * expit(coefficient) - 1 if learner == "s" else 0.6
    np.testing.assert_allclose(fit.effect(test), sign * expected, atol=5e-4)


@pytest.mark.parametrize("learner", ["t", "x"])
def test_binary_single_class_arms_preserve_their_class_probability(learner: str) -> None:
    t = np.tile([0, 1], 8).astype(np.int8)
    data = ObservedData(pd.DataFrame({"x": np.arange(len(t))}), t, t.copy(), 0.5)
    fit = fit_metalearner(data, binary=True, config=MetaLearnerConfig(learner))
    np.testing.assert_allclose(fit.effect(pd.DataFrame({"x": [0, 7, 17]})), 1.0)


def test_binary_x_projects_extrapolated_risk_differences_to_feasible_bounds() -> None:
    t = np.repeat([0, 1], 16).astype(np.int8)
    x = np.tile(np.repeat([-2.0, -1.0, 1.0, 2.0], 4), 2)
    data = ObservedData(pd.DataFrame({"x": x}), t, (t * (x > 0)).astype(np.int8), 0.5)
    fit = fit_metalearner(data, binary=True, config=MetaLearnerConfig("x"))
    np.testing.assert_allclose(fit.effect(pd.DataFrame({"x": [-10000.0, 10000.0]})), [-1.0, 1.0])


def _ridge_on_one_feature(x: np.ndarray, y: np.ndarray, predict_at: np.ndarray) -> np.ndarray:
    centered = x - x.mean()
    slope = (centered @ y) / (centered @ centered) * len(x) / (len(x) + 1)
    return y.mean() + slope * (predict_at - x.mean())


def test_x_learner_uses_control_component_at_probability_of_treatment() -> None:
    x0, x1 = np.array([-2., -1., 0., 1.]), np.array([0., 2., 3.])
    t = np.repeat([0, 1], [len(x0), len(x1)]).astype(np.int8)
    y0, y1 = x0**2, 1 + x1**2
    data = ObservedData(pd.DataFrame({"x": np.r_[x0, x1]}), t, np.r_[y0, y1], 0.83)
    evaluate_at = np.array([-0.5, 1.5])
    test = pd.DataFrame({"x": evaluate_at})
    d0 = _ridge_on_one_feature(x1, y1, x0) - y0
    d1 = y1 - _ridge_on_one_feature(x0, y0, x1)
    tau_0 = _ridge_on_one_feature(x0, d0, evaluate_at)
    tau_1 = _ridge_on_one_feature(x1, d1, evaluate_at)
    assert np.max(np.abs(tau_0 - tau_1)) > 0.5

    config = MetaLearnerConfig("x")
    known = fit_metalearner(data, binary=False, config=config)
    np.testing.assert_array_equal(known.predict_propensity(test), [0.83, 0.83])
    np.testing.assert_allclose(known.effect(test), 0.83 * tau_0 + 0.17 * tau_1, atol=1e-12)
    assert known.propensity_source == "known_randomization"

    estimated = fit_metalearner(replace(data, randomized_propensity=None), binary=False, config=config)
    p = estimated.predict_propensity(test)
    assert estimated.propensity_source == "train_fitted_logistic"
    assert 0 < p[0] < p[1] < 1
    np.testing.assert_allclose(estimated.effect(test), p * tau_0 + (1 - p) * tau_1, atol=1e-12)


def test_preprocessing_stays_fixed_when_heldout_rows_change() -> None:
    t = np.tile([0, 1], 3).astype(np.int8)
    x = pd.DataFrame({"x": [0., 1., np.nan, 8., 2., 3.], "group": pd.Categorical(list("abbaab"))})
    data = ObservedData(x, t, np.arange(len(t), dtype=float), 0.5)
    fit = fit_metalearner(data, binary=False, config=MetaLearnerConfig("x"))
    target = pd.DataFrame({"x": [np.nan], "group": pd.Categorical(["holdout-only"])})
    unrelated = pd.DataFrame({"x": [100.0], "group": pd.Categorical(["different-holdout-only"])})
    np.testing.assert_allclose(fit.effect(target), fit.effect(pd.concat([target, unrelated]))[:1])
    numeric = fit._transformer.named_transformers_["numeric"]
    assert numeric.statistics_[0] == 2
    encoding = fit._transformer.named_transformers_["categorical"].named_steps["onehotencoder"]
    assert encoding.categories_[0].tolist() == ["a", "b"]
    with pytest.raises(ValueError, match="same columns"):
        fit.effect(target.assign(assignment=1))


def test_no_control_support_or_invalid_randomization_is_rejected() -> None:
    t = np.ones(4, dtype=np.int8)
    data = ObservedData(pd.DataFrame({"x": range(4)}), t, t.copy(), 0.5)
    with pytest.raises(ValueError, match="Both assignment arms"):
        fit_metalearner(data, binary=True, config=MetaLearnerConfig("x"))
    mixed = replace(data, treatment=np.array([0, 0, 1, 1], dtype=np.int8), randomized_propensity=1.0)
    with pytest.raises(ValueError, match="Known randomization"):
        fit_metalearner(mixed, binary=True, config=MetaLearnerConfig("x"))


def test_x_supports_a_separate_regression_family_for_pseudo_effects() -> None:
    x = np.tile(np.linspace(-2, 2, 40), 2)
    t = np.repeat([0, 1], 40).astype(np.int8)
    data = ObservedData(pd.DataFrame({"x": x}), t, x + t * (1 + x), 0.5)
    config = MetaLearnerConfig("x", model="linear", effect_model="random_forest")
    fit = fit_metalearner(data, binary=False, config=config)
    assert all(isinstance(model, RandomForestRegressor) for model in fit._models)
    assert np.isfinite(fit.effect(data.features)).all()


def test_cpu_cli_exercises_all_model_and_learner_combinations(tmp_path: Path) -> None:
    target = tmp_path / "comparison.json"
    args = ["--train-rows", "360", "--test-rows", "71", "--propensity", "0.8", "--output", str(target)]
    main(args)
    first = target.read_bytes()
    report = json.loads(first)
    assert report["train"]["seed"] != report["test"]["seed"]
    assert report["training_control_count"] < report["training_treated_count"]
    assert len(report["results"]) == 9
    assert {r["config"]["model"] for r in report["results"]} == {"linear", "random_forest", "lightgbm"}
    assert all(np.isfinite(result["cate_rmse"]) for result in report["results"])
    main(args)
    assert target.read_bytes() == first
