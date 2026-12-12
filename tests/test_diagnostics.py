import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, ttest_ind

from causal_ml_treatment_optimization.diagnostics.balance import (
    covariate_balance,
    effective_sample_size,
    inverse_probability_weights,
    overlap,
)
from causal_ml_treatment_optimization.diagnostics.effects import difference_in_means, hajek_ate, outcome_by_arm


def test_binary_summary_and_newcombe_interval_from_endpoint_wilson_intervals() -> None:
    treatment = [0] * 4 + [1] * 6
    outcome = [0] * 4 + [1] * 6
    control, treated = outcome_by_arm(treatment, outcome, binary=True)
    z2 = norm.ppf(0.975) ** 2
    control_width, treated_width = z2 / (4 + z2), z2 / (6 + z2)
    assert control.count == 4 and treated.count == 6
    assert control.fraction == 0.4 and treated.fraction == 0.6
    assert control.events == 0 and treated.events == 6
    assert control.quantiles == (0, 0, 0, 0, 0)
    assert treated.quantiles == (1, 1, 1, 1, 1)
    assert control.mean.interval is not None and treated.mean.interval is not None
    assert control.mean.interval.lower == 0
    assert control.mean.interval.upper == pytest.approx(control_width)
    assert treated.mean.interval.lower == pytest.approx(1 - treated_width)
    result = difference_in_means(treatment, outcome, binary=True)
    assert result.method == "newcombe_wilson"
    assert result.value == 1 and result.interval is not None
    assert result.interval.lower == pytest.approx(1 - np.hypot(control_width, treated_width))
    assert result.interval.upper == 1


def test_zero_binary_events_have_nonzero_interval_width() -> None:
    result = difference_in_means([0] * 8 + [1] * 12, np.zeros(20), binary=True)
    assert result.value == 0
    assert result.interval is not None and result.interval.lower < 0 < result.interval.upper


def test_continuous_group_summary_and_welch_agree_with_reference() -> None:
    controls, treated = np.array([1.0, 4.0, 5.0]), np.array([4.0, 9.0, 12.0, 24.0])
    assignment = [0] * len(controls) + [1] * len(treated)
    values = np.r_[controls, treated]
    arm_0, arm_1 = outcome_by_arm(assignment, values, binary=False, confidence=0.9)
    assert arm_0.mean.value == pytest.approx(10 / 3)
    assert arm_1.quantiles == pytest.approx([4, 7.75, 10.5, 15, 24])
    assert arm_0.standard_deviation == pytest.approx(controls.std(ddof=1))
    assert arm_1.events is None
    calc = difference_in_means(assignment, values, binary=False, confidence=0.9)
    reference = ttest_ind(treated, controls, equal_var=False).confidence_interval(confidence_level=0.9)
    assert calc.method == "welch_t" and calc.interval is not None
    assert calc.value == pytest.approx(treated.mean() - controls.mean())
    assert calc.interval.lower == pytest.approx(reference.low)
    assert calc.interval.upper == pytest.approx(reference.high)


def test_hajek_with_fixed_weights_and_manual_influence_interval() -> None:
    t = [0, 0, 1, 1]
    y, weights = np.array([1., 5., 3., 9.]), [1., 3., 2., 1.]
    estimate = hajek_ate(t, y, weights)
    assert estimate.value == pytest.approx(5 - 4)
    influence = np.array([3., -3., -16 / 3, 16 / 3])
    se = influence.std(ddof=1) / 2
    assert estimate.standard_error == pytest.approx(se)
    assert estimate.interval is not None
    assert estimate.interval.lower == pytest.approx(1 - norm.ppf(0.975) * se)
    assert estimate.interval.upper == pytest.approx(1 + norm.ppf(0.975) * se)
    assert hajek_ate(t, y + 100, weights).value == pytest.approx(estimate.value)
    assert hajek_ate(t, y, [1] * 4).value == pytest.approx(3)
    sparse = hajek_ate(t, [0, 0, 0, 1], weights, binary=True)
    assert sparse.value == pytest.approx(1 / 3) and sparse.interval is None


def test_weighted_balance_uses_unweighted_scale_and_separate_missing_indicator() -> None:
    features = pd.DataFrame({
        "numeric": [0.0, 2.0, 2.0, 4.0],
        "category": pd.Categorical(["a", "a", "b", None]),
        "partial": [1.0, np.nan, 2.0, 3.0],
        "same": [1.0, 1.0, 1.0, 1.0],
        "separated": [1.0, 1.0, 2.0, 2.0],
    })
    t = [0, 0, 1, 1]
    rows = {(row.feature, row.term): row for row in covariate_balance(features, t, [1, 3, 3, 1])}
    assert rows["numeric", "numeric"].smd == pytest.approx(np.sqrt(2))
    assert rows["numeric", "numeric"].weighted_smd == pytest.approx(1 / np.sqrt(2))
    assert rows["category", "level='a'"].treated_mean == 0
    assert rows["category", "level='b'"].smd == pytest.approx(1)
    assert rows["category", "missing"].smd == pytest.approx(1)
    assert rows["partial", "numeric"].smd is None
    assert rows["partial", "missing"].smd == pytest.approx(-1)
    assert rows["same", "numeric"].smd == 0
    assert rows["separated", "numeric"].smd is None


def test_overlap_summarizes_raw_tail_and_actual_weight_ess() -> None:
    t, p = [0, 1, 0, 1], [0.03, 0.25, 0.75, 0.99]
    masses = inverse_probability_weights(t, p, clip=0.1)
    np.testing.assert_allclose(masses, [1 / 0.9, 4, 4, 1 / 0.9])
    summary = overlap(t, p, clip=0.1)
    assert summary.control.low_tail_rows == summary.treated.high_tail_rows == 1
    assert summary.clipped_rows == summary.outside_common_range == 2
    assert summary.common_range == (0.25, 0.75)
    assert summary.treated.maximum == 0.99
    assert sum(summary.control.histogram) == 2
    expected_ess = (4 + 1 / 0.9) ** 2 / (4**2 + (1 / 0.9)**2)
    assert summary.treated.effective_sample_size == pytest.approx(expected_ess)
    assert effective_sample_size([2, 2, 2]) == pytest.approx(3)
    assert effective_sample_size([1e300, 2e300]) == pytest.approx(9 / 5)


def test_deterministic_overlap_and_invalid_inputs() -> None:
    summary = overlap([0, 0, 1, 1], [0, 0, 1, 1])
    assert summary.boundary_rows == 4 and summary.common_range is None
    assert summary.outside_common_range == 4 and summary.control.effective_sample_size is None
    with pytest.raises(ValueError, match="Positivity"):
        inverse_probability_weights([0, 1], [0, 1])
    with pytest.raises(ValueError, match="Both assignment arms"):
        overlap([0, 0], 0.5)
    with pytest.raises(ValueError, match="Binary outcomes"):
        difference_in_means([0, 1], [0, 2], binary=True)
    with pytest.raises(ValueError, match="confidence"):
        outcome_by_arm([0, 1], [0, 1], binary=True, confidence=1.0)
