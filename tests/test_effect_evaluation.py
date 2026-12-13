import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklift.metrics import qini_auc_score, qini_curve, uplift_auc_score, uplift_curve

from causal_ml_treatment_optimization.data.synthetic import SyntheticTruth
from causal_ml_treatment_optimization.data.types import ObservedData
from causal_ml_treatment_optimization.evaluation.metrics import (
    calibration_bins,
    cate_metrics,
    gain_curve,
    uniform_cost_oracle_regret,
)
from causal_ml_treatment_optimization.evaluation.value import evaluate_policy, fit_heldout_scores, make_evaluation_scores


def _synthetic_truth(cate):
    effects = np.array(cate, dtype=float)
    return SyntheticTruth(effects, np.full(len(effects), 0.5), np.zeros(len(effects)), effects)


def test_cate_errors_ranking_sign_and_feasible_oracle_are_analytical() -> None:
    truth = _synthetic_truth([-1, 0, 1, 2])
    metrics = cate_metrics(truth, [-2, 1e-13, 0, 3])
    assert metrics.mse == pytest.approx(0.75)
    assert metrics.pehe == pytest.approx(np.sqrt(0.75))
    assert metrics.mae == pytest.approx(0.75)
    assert metrics.signed_ate_error == pytest.approx(-0.25)
    assert metrics.absolute_ate_error == pytest.approx(0.25)
    assert metrics.spearman == pytest.approx(0.8)
    assert metrics.sign_accuracy == 0.75
    assert cate_metrics(truth, [0, 0, 0, 0]).spearman is None
    assert uniform_cost_oracle_regret(truth, [1, 0, 1, 0], capacity=2) == 0.75
    assert uniform_cost_oracle_regret(truth, [0, 0, 1, 1], capacity=2) == 0
    with pytest.raises(ValueError, match="exceed"):
        uniform_cost_oracle_regret(truth, [0, 0, 1, 1], capacity=1)


def test_observed_outcomes_cannot_be_used_as_oracle_truth() -> None:
    with pytest.raises(TypeError, match="SyntheticTruth"):
        cate_metrics(np.array([0., 1.]), [0, 1])
    with pytest.raises(TypeError, match="SyntheticTruth"):
        uniform_cost_oracle_regret(np.array([0., 1.]), [0, 1], capacity=1)


def test_ties_are_interpolated_as_blocks_and_metrics_are_permutation_invariant() -> None:
    s = [3., 3., 2., 0.]
    scores = [1., 3., -1., 1.]
    curve = gain_curve(s, scores)
    np.testing.assert_array_equal(curve.fraction, [0, 0.5, 0.75, 1])
    np.testing.assert_array_equal(curve.gain, [0, 1, 0.75, 1])
    np.testing.assert_array_equal(curve.qini, [0, 0.5, 0, 0])
    assert curve.auuc == pytest.approx(0.6875)
    assert curve.qini_coefficient == pytest.approx(0.1875)
    np.testing.assert_array_equal(gain_curve(s, [3., 1., -1., 1.]).gain, curve.gain)
    constant = gain_curve([1, 1, 1, 1], scores)
    assert constant.auuc == 0.5 and constant.qini_coefficient == 0


def test_calibration_bins_keep_ties_and_report_small_bin_interval_limits() -> None:
    records = calibration_bins([2., 2., 2., 1., 0., 0.], [1., 2., 3., 4., 1., -1.], bins=3)
    assert [r.count for r in records] == [3, 1, 2]
    assert [r.mean_prediction for r in records] == [2, 1, 0]
    assert [r.observed_effect.value for r in records] == [2, 4, 0]
    assert records[0].observed_effect.interval is not None
    assert records[1].observed_effect.interval is None
    assert len(calibration_bins([1., 1., 1.], [1., 2., 3.], bins=3)) == 1


def test_sklift_agrees_after_scaling_balanced_prefixes_and_normalizes_areas_differently() -> None:
    t = np.tile([1, 0], 4)
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    prediction = np.repeat([3., 2., 1., 0.], 2)
    scores = make_evaluation_scores(t, y, 0.5, np.zeros(8), np.zeros(8))
    ours = gain_curve(prediction, scores.incremental_ipw)
    x, gain = uplift_curve(y, prediction, t)
    qx, qy = qini_curve(y, prediction, t)
    np.testing.assert_array_equal(ours.fraction, x / len(y))
    np.testing.assert_allclose(ours.gain, gain / len(y))
    np.testing.assert_allclose(ours.qini, 2 * (qy - qx / len(y) * qy[-1]) / len(y))
    assert ours.auuc == pytest.approx(0.28125)
    assert ours.qini_coefficient == pytest.approx(0.15625)
    assert uplift_auc_score(y, prediction, t) == pytest.approx(40 / 63)
    assert qini_auc_score(y, prediction, t) == pytest.approx(10 / 19)

    # A prefix containing only treated rows does not have its design mix.
    unbalanced_order = np.array([3., 1., 3., 1., 2., 0., 2., 0.])
    _, unbalanced_gain = uplift_curve(y, unbalanced_order, t)
    assert not np.allclose(gain_curve(unbalanced_order, scores.incremental_ipw).gain, unbalanced_gain / len(y))


def test_ipw_and_dr_compute_absolute_and_paired_incremental_values_by_hand() -> None:
    scores = make_evaluation_scores([0, 1, 0, 1], [3., 4., 1., 6.], 0.25, [2.] * 4, [5.] * 4)
    np.testing.assert_allclose(scores.control_ipw, [4, 0, 4 / 3, 0])
    np.testing.assert_allclose(scores.incremental_ipw, [-4, 16, -4 / 3, 24])
    np.testing.assert_allclose(scores.control_dr, [10 / 3, 2, 2 / 3, 2])
    np.testing.assert_allclose(scores.incremental_dr, [5 / 3, -1, 13 / 3, 7])
    ipw = evaluate_policy(scores, [1, 0, 0, 1], method="ipw")
    dr = evaluate_policy(scores, [1, 0, 0, 1], method="dr")
    assert ipw.absolute.value == pytest.approx(19 / 3)
    assert ipw.incremental.value == 5
    assert dr.absolute.value == pytest.approx(25 / 6)
    assert dr.incremental.value == pytest.approx(13 / 6)
    assert dr.incremental.interval is not None
    radius = norm.ppf(0.975) * np.std([5 / 3, 0, 0, 7], ddof=1) / 2
    assert dr.incremental.interval.upper == pytest.approx(13 / 6 + radius)
    nobody = evaluate_policy(scores, [0, 0, 0, 0], method="dr")
    assert nobody.incremental.value == 0 and nobody.incremental.interval.lower == 0
    assert evaluate_policy(scores, [1, 0, 0, 1], method="dr", confidence=None).incremental.interval is None


def test_evaluation_nuisance_uses_training_rows_and_known_assignment_probability() -> None:
    t = np.tile([0, 1], 20).astype(np.int8)
    training = ObservedData(pd.DataFrame({"x": np.zeros(40)}), t, (1 + 2 * t).astype(float), 0.05)
    heldout = ObservedData(pd.DataFrame({"x": [0., 20., 2., 40.]}), np.array([0, 1, 0, 1], dtype=np.int8),
                           np.array([1., 3., 1., 9.]), 0.05)
    scores = fit_heldout_scores(training, heldout, binary=False, propensity_clip=0.2)
    assert scores.propensity_source == "known_randomization"
    assert scores.clipped_rows == 0
    np.testing.assert_allclose(scores.control_dr, 1.0)
    np.testing.assert_allclose(scores.incremental_dr, [2., 2., 2., 122.])
