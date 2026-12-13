import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from causal_ml_treatment_optimization.data.synthetic import SyntheticConfig
from causal_ml_treatment_optimization.evaluation.value import (
    CONTRAST_METHODS, ContrastMethod, evaluate_policy_contrast, make_evaluation_scores,
)
from causal_ml_treatment_optimization.experiments import uncertainty_policy as study
from causal_ml_treatment_optimization.policies.uncertainty import BatchBudget, penalized_effect, select_penalty


@pytest.mark.parametrize(("method", "expected", "rows"), [
    ("ipw", -0.75, [8, 0, -12, 0]),
    ("snipw", -1.75, [0, 16 / 7, -40 / 7, 24 / 7]),
    ("dr", -1.875, [-2, 0, -6.5, 0]),
])
def test_paired_value_and_conditional_interval_by_hand(
    method: ContrastMethod, expected: float, rows: list[float],
) -> None:
    scores = make_evaluation_scores(
        [1, 0, 1, 0], [1, 2, 3, 4], [0.25, 0.25, 0.75, 0.5],
        [0.5, 1, 1, 1.5], [1.5, 2, 2.5, 3],
    )
    primary, reference = [1, 0, 0, 0], [0, 0, 1, 0]
    inputs = dict(method=method, conversion_values=[2, 1, 3, 0.5], costs=[0.5, 2, 1.5, 0.75], confidence=0.95)
    result = evaluate_policy_contrast(scores, primary, reference, **inputs)
    reverse = evaluate_policy_contrast(scores, reference, primary, **inputs)
    assert result.status == "estimated"
    assert result.estimate is not None and result.estimate.interval is not None
    assert reverse.estimate is not None and reverse.estimate.interval is not None
    assert result.estimate.value == pytest.approx(expected)
    assert reverse.estimate.value == pytest.approx(-expected)
    assert result.policy_ess == pytest.approx(121 / 49)
    assert result.reference_ess == pytest.approx(49 / 17)
    radius = norm.ppf(0.975) * np.std(rows, ddof=1) / 2
    assert result.estimate.interval.lower == pytest.approx(expected - radius)
    assert result.estimate.interval.upper == pytest.approx(expected + radius)
    assert reverse.estimate.interval.lower == pytest.approx(-result.estimate.interval.upper)


@pytest.mark.parametrize("method", CONTRAST_METHODS)
def test_identical_policy_has_zero_paired_difference(method: ContrastMethod) -> None:
    scores = make_evaluation_scores([0, 1], [0, 1], 0.5, [0.2, 0.3], [0.4, 0.5])
    result = evaluate_policy_contrast(scores, [0, 1], [0, 1], method=method, confidence=0.95)
    assert result.estimate is not None and result.estimate.interval is not None
    assert result.estimate.value == result.estimate.interval.lower == result.estimate.interval.upper == 0


def test_self_normalized_value_flags_no_matching_assignments() -> None:
    scores = make_evaluation_scores([0, 1, 1], [1, 0, 0], 0.5, [0.4] * 3, [0.6] * 3)
    result = evaluate_policy_contrast(scores, [1, 0, 0], [0, 0, 0], method="snipw", confidence=0.95)
    assert result.status == "zero_matching_weight" and result.estimate is None
    assert result.policy_ess == 0 and result.reference_ess == 1
    missing = replace(scores, control_weights=None, treated_weights=None)
    with pytest.raises(ValueError, match="matching weights"):
        evaluate_policy_contrast(missing, [1, 0, 0], [0, 0, 0], method="snipw")


def test_conditional_intervals_over_repeated_assignments_on_fixed_budgeted_cohort() -> None:
    n, repetitions = 400, 500
    x = np.linspace(0, 1, n)
    budget = BatchBudget(80, max_fraction=0.2)
    a = budget.select(1 + x, seed=1).selected
    b = budget.select(2 - x, seed=1).selected
    e = 0.3 + 0.4 * x
    mu0 = 0.2 + 0.15 * x
    mu1 = mu0 + 0.05 + 0.20 * x
    target = float((mu1 - mu0) @ (a.astype(float) - b) / n)
    covered = dict.fromkeys(CONTRAST_METHODS, 0)
    means = dict.fromkeys(CONTRAST_METHODS, 0.0)
    rng = np.random.default_rng(1729)
    for _ in range(repetitions):
        treatment = rng.random(n) < e
        observed = rng.random(n) < np.where(treatment, mu1, mu0)
        scores = make_evaluation_scores(treatment, observed, e, mu0, mu1)
        for method in CONTRAST_METHODS:
            result = evaluate_policy_contrast(scores, a, b, method=method, confidence=0.95)
            assert result.estimate is not None and result.estimate.interval is not None
            means[method] += result.estimate.value
            covered[method] += result.estimate.interval.lower <= target <= result.estimate.interval.upper
    for method in CONTRAST_METHODS:
        assert means[method] / repetitions == pytest.approx(target, abs=0.006)
        assert 0.91 <= covered[method] / repetitions <= 1


def test_penalty_uses_validation_dr_and_breaks_ties_toward_smaller_penalties() -> None:
    point, spread = [0.9, 0.8, 0.1], [0.6, 0.01, 0]
    result = select_penalty(
        point, spread, [-2, 3, 1], objective="outcome", budget=BatchBudget(1), seed=4, penalties=(2, 0.25, 0, 1),
    )
    assert result.penalty == 0.25
    assert [trial.validation_dr_value for trial in result.trials] == pytest.approx([-2 / 3, 1, 1, 1])
    np.testing.assert_array_equal(penalized_effect(point, spread, 0), point)
    np.testing.assert_allclose(penalized_effect(point, spread, 0.25), [0.75, 0.7975, 0.1])


def test_penalty_selection_respects_net_value_and_heterogeneous_costs() -> None:
    result = select_penalty(
        [0.9, 0.9], [0, 0.9], [0.95, 0.6], budget=BatchBudget(3, 0.5, [3, 1], [4, 3]),
        objective="net_value", seed=3, penalties=(0, 1),
    )
    assert result.penalty == 0
    assert [trial.spend for trial in result.trials] == [1, 3]
    assert [trial.validation_dr_value for trial in result.trials] == pytest.approx([0.4, 0.4])


@pytest.mark.parametrize(("spread", "penalty"), [([0], 1), ([0, -1], 1), ([0, np.nan], 1), ([0, 1], -1)])
def test_invalid_uncertainty_inputs_are_rejected(spread: list[float], penalty: float) -> None:
    with pytest.raises(ValueError):
        penalized_effect([0.3, 0.5], spread, penalty)


def test_invalid_selection_grid_and_validation_alignment_are_rejected() -> None:
    with pytest.raises(ValueError, match="contain zero"):
        select_penalty([0.1], [0.2], [1], budget=BatchBudget(1), objective="outcome", seed=4, penalties=(1,))
    with pytest.raises(ValueError, match="row-aligned"):
        select_penalty([0.1], [0.2], [1, 0], budget=BatchBudget(1), objective="outcome", seed=4)


def test_policy_cli_common_budget_all_comparators_and_reproducibility(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    args = ["--train-rows", "300", "--validation-rows", "160", "--test-rows", "120", "--refits", "6",
            "--output", str(report_path)]
    study.main(args)
    first = report_path.read_bytes()
    manifest = json.loads(first)
    assert len({cohort["seed"] for cohort in manifest["cohorts"].values()}) == 3
    assert manifest["refits"]["successful"] == 6
    assert manifest["penalty_selection"]["cohort"] == "validation"
    assert manifest["evaluation"]["interval_basis"] == "conditional_on_fixed_cohort_and_policies"
    assert manifest["evaluation"]["propensity_source"] == "known_randomization"
    assert manifest["evaluation"]["test_clipped_rows"] == 0
    policies = manifest["policies"]
    assert set(policies) == {
        "no_treatment", "random", "constant_ate", "treat_all", "point_uplift", "empirical_lower_quantile",
        "spread_penalized", "synthetic_oracle",
        *(f"{family}/{response}_response" for family in ("logistic", "random_forest", "lightgbm")
          for response in ("baseline", "treated")),
    }
    assert policies["treat_all"] == {"status": "infeasible"}
    assert policies["random"]["treated"] == 24
    assert policies["synthetic_oracle"]["synthetic_oracle_regret_per_row"] == 0
    for name, policy in policies.items():
        if name == "treat_all":
            continue
        assert policy["treated"] == policy["spend"] <= 24
        assert policy["synthetic_oracle_regret_per_row"] >= -1e-12
        assert set(policy["contrasts"]["point_uplift"]) == set(CONTRAST_METHODS)
    if manifest["penalty_selection"]["penalty"] == 0:
        assert policies["spread_penalized"]["selection_sha256"] == policies["point_uplift"]["selection_sha256"]
    study.main(args)
    assert report_path.read_bytes() == first


def test_test_assignments_outcomes_and_truth_cannot_change_learned_policies(monkeypatch: pytest.MonkeyPatch) -> None:
    training = SyntheticConfig(n_samples=280, seed=9, outcome="binary", outcome_intercept=-1, effect_scale=0.2)
    config = study.PolicyStudyConfig(validation_rows=150, test_rows=95, refits=5)
    report = study.run_comparison(training, config)
    original = study.generate_synthetic
    test_seed = report["cohorts"]["test"]["seed"]

    def perturbed(sample_config: SyntheticConfig):
        sample = original(sample_config)
        if sample_config.seed == test_seed:
            observed = replace(sample.observed, treatment=1 - sample.observed.treatment, outcome=1 - sample.observed.outcome)
            truth = replace(sample.truth, cate=-sample.truth.cate)
            return replace(sample, observed=observed, truth=truth)
        return sample

    monkeypatch.setattr(study, "generate_synthetic", perturbed)
    changed = study.run_comparison(training, config)
    assert report["penalty_selection"] == changed["penalty_selection"]
    for name, policy in report["policies"].items():
        if name != "synthetic_oracle" and policy["status"] == "evaluated":
            assert policy["selection_sha256"] == changed["policies"][name]["selection_sha256"]
    assert report["policies"]["random"]["contrasts"] != changed["policies"]["random"]["contrasts"]


def test_observational_net_value_uses_shared_costs_and_point_estimates() -> None:
    training = SyntheticConfig(n_samples=360, seed=21, outcome="binary", assignment="observational", effect_scale=0.2)
    config = study.PolicyStudyConfig(
        validation_rows=140, test_rows=100, refits=5, budget_per_row=0.14, max_fraction=0.2,
        cost_scenario="heterogeneous", objective="net_value", conversion_value=40,
    )
    report = study.run_comparison(training, config)
    assert report["evaluation"]["interval_basis"] is None
    assert report["evaluation"]["propensity_source"] == "train_fitted_logistic"
    assert report["budget"]["test"] == 14
    policies = report["policies"]
    for policy in policies.values():
        if policy["status"] == "evaluated":
            assert policy["treated"] <= 20 and policy["spend"] <= 14 and policy["synthetic_oracle_regret_per_row"] >= -1e-12
            dr = policy["contrasts"]["no_treatment"]["dr"]
            assert dr["estimate"]["interval"] is None
    assert policies["synthetic_oracle"]["method"] == "integer"


def test_feasible_treat_all_is_evaluated() -> None:
    training = SyntheticConfig(n_samples=180, seed=11)
    config = study.PolicyStudyConfig(validation_rows=70, test_rows=60, refits=3, budget_per_row=1, max_fraction=1)
    report = study.run_comparison(training, config)
    all_treated = report["policies"]["treat_all"]
    assert all_treated["status"] == "evaluated" and all_treated["treated"] == all_treated["spend"] == 60
