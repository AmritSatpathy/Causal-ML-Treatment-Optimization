import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causal_ml_treatment_optimization.data.types import ObservedData
from causal_ml_treatment_optimization.estimators import baselines
from causal_ml_treatment_optimization.estimators.baselines import BaselineConfig, compare_baselines
from causal_ml_treatment_optimization.estimators.outcome import ArmPredictions
from causal_ml_treatment_optimization.experiments.baselines import main


def continuous_fixture(rows: int, effect: float = 2.0) -> ObservedData:
    x = np.repeat(np.linspace(0, 1, rows // 2), 2)
    t = np.tile([0, 1], rows // 2).astype(np.int8)
    return ObservedData(pd.DataFrame({"x": x}), t, x + effect * t, 0.5)


def test_benchmark_uses_common_budget_and_computes_incremental_value_per_eligible_row() -> None:
    train, test = continuous_fixture(120), continuous_fixture(100)
    result = compare_baselines(
        train, test, binary=False, config=BaselineConfig(budget_fractions=(0.0, 0.29, 1.0)),
        true_cate=np.full(100, 2.),
    )
    assert set(result.prediction_metrics) == {"ridge", "random_forest", "lightgbm"}
    assert all("rmse" in metrics for metrics in result.prediction_metrics.values())
    assert result.training_ate_for_allocation == pytest.approx(2)
    assert result.diagnostics.true_ate == pytest.approx(2)
    by_key = {(p.policy, p.budget_fraction): p for p in result.policy_metrics}
    assert len(by_key) == 30
    for policy in by_key.values():
        if policy.status == "evaluated":
            assert policy.treated is not None and policy.treated <= policy.capacity
            assert policy.true_incremental_per_row == pytest.approx(2 * policy.treated / 100)
    assert by_key["treat_all", .29].status == "infeasible"
    assert by_key["random", .29].treated == 29
    assert by_key["constant_ate", .29].selection_sha256 == by_key["random", .29].selection_sha256
    assert by_key["treat_all", 1].treated == 100
    assert by_key["treat_all", 1].incremental_ipw_per_row == pytest.approx(2)
    assert by_key["no_treatment", 1].incremental_ipw_per_row == 0
    assert by_key["ridge/treated_response", 0].true_incremental_per_row == 0


def test_constant_ate_abstains_on_harm_and_known_propensities_are_never_clipped() -> None:
    train = replace(continuous_fixture(100, effect=-2), randomized_propensity=0.01)
    test = replace(continuous_fixture(40, effect=-2), randomized_propensity=0.01)
    report = compare_baselines(train, test, binary=False, config=BaselineConfig(budget_fractions=(1,)))
    policies = {row.policy: row for row in report.policy_metrics}
    assert policies["constant_ate"].treated == 0
    assert policies["treat_all"].treated == 40
    assert report.diagnostics.overlap.clipping_threshold is None
    assert report.diagnostics.overlap.clipped_rows == 0
    assert report.diagnostics.overlap.treated.max_weight == pytest.approx(100)


@pytest.mark.parametrize("design_probability", [0.5, None])
def test_heldout_assignments_outcomes_and_oracle_values_cannot_change_policy_selection(
    design_probability: float | None,
) -> None:
    train = replace(continuous_fixture(120), randomized_propensity=design_probability)
    test = replace(continuous_fixture(50), randomized_propensity=design_probability)
    config = BaselineConfig(budget_fractions=(0.2,), seed=771)
    first = compare_baselines(train, test, binary=False, config=config, true_cate=np.full(50, 2.))
    changed = replace(test, treatment=np.repeat([0, 1], 25).astype(np.int8), outcome=-10 * test.outcome)
    repeat = compare_baselines(train, changed, binary=False, config=config, true_cate=np.full(50, -3.))
    assert [policy.selection_sha256 for policy in first.policy_metrics] == [
        policy.selection_sha256 for policy in repeat.policy_metrics
    ]
    assert first.prediction_metrics != repeat.prediction_metrics
    assert first.policy_metrics != repeat.policy_metrics
    first_overlap, repeat_overlap = first.diagnostics.overlap, repeat.diagnostics.overlap
    np.testing.assert_array_equal(
        np.add(first_overlap.control.histogram, first_overlap.treated.histogram),
        np.add(repeat_overlap.control.histogram, repeat_overlap.treated.histogram),
    )


def test_response_policies_rank_the_correct_assignment_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    scores = np.arange(8, dtype=np.float64)

    def predict(*args, **kwargs):
        return {"fixture": ArmPredictions(scores, scores[::-1], "fitted")}

    monkeypatch.setattr(baselines, "fit_response_models", predict)
    result = compare_baselines(
        continuous_fixture(20), continuous_fixture(8), binary=False,
        config=BaselineConfig(budget_fractions=(0.25,)), true_cate=scores,
    )
    policies = {row.policy: row for row in result.policy_metrics}
    assert policies["fixture/baseline_response"].true_incremental_per_row == pytest.approx((7 + 6) / 8)
    assert policies["fixture/treated_response"].true_incremental_per_row == pytest.approx(1 / 8)


def test_binary_single_class_train_and_test_report_undefined_rank_metrics() -> None:
    train = replace(continuous_fixture(80), outcome=np.zeros(80, dtype=np.int8))
    test = replace(continuous_fixture(40), outcome=np.zeros(40, dtype=np.int8))
    report = compare_baselines(train, test, binary=True, config=BaselineConfig())
    assert set(report.prediction_metrics) == {"logistic", "random_forest", "lightgbm"}
    for metrics in report.prediction_metrics.values():
        assert metrics["fit_status"] == "single_class_constant"
        assert metrics["roc_auc"] is None and metrics["average_precision"] is None
        assert metrics["brier"] == 0
    assert report.diagnostics.ate_estimate.interval is not None
    assert report.diagnostics.ate_estimate.interval.upper > 0


@pytest.mark.parametrize("budgets", [(), (0.2, 0.2), (-0.01,), (1.01,), (float("nan"),)])
def test_invalid_budgets_are_rejected(budgets: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="budget"):
        BaselineConfig(budget_fractions=budgets)


def test_synthetic_experiment_reproduces_report_and_emits_figures(tmp_path: Path) -> None:
    args = [
        "--assignment", "observational", "--outcome", "continuous",
        "--rows", "240", "--seed", "99", "--output-dir", str(tmp_path),
    ]
    main(args)
    report = tmp_path / "report.json"
    first = report.read_bytes()
    payload = json.loads(first)
    assert payload["propensity_source"] == "train_fitted_logistic"
    assert payload["diagnostics"]["ate_estimate"]["method"] == "hajek_normal_fixed_nuisance"
    assert payload["diagnostics"]["overlap"]["clipping_threshold"] == 0.02
    assert payload["manifest"]["validation_used"] is False
    assert payload["manifest"]["partitions"]["train"]["seed"] != payload["manifest"]["partitions"]["test"]["seed"]
    assert payload["training_rows"] == 144 and payload["test_rows"] == 48
    for image in ("balance.png", "overlap.png"):
        assert (tmp_path / image).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    main(args)
    assert report.read_bytes() == first


def test_local_released_benchmark_uses_existing_loader_and_split_manifest(tmp_path: Path) -> None:
    source = tmp_path / "criteo.csv"
    i = np.arange(120)
    frame = pd.DataFrame({
        **{f"f{j}": i / 7 - j for j in range(12)},
        "treatment": (i % 2).astype(int),
        "visit": (i % 3 == 0).astype(int),
        "conversion": (i % 7 == 0).astype(int),
        "exposure": (i % 4 == 1).astype(int),
    })
    frame.to_csv(source, index=False)
    main(["--dataset", "criteo", "--input", str(source), "--output-dir", str(tmp_path / "run")])
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    assert report["manifest"]["provenance"]["scanned_rows"] == 120
    assert sum(part["rows"] for part in report["manifest"]["partitions"].values()) == 120
    assert report["diagnostics"]["true_ate"] is None
    assert report["policy_metrics"][0]["true_incremental_per_row"] is None
    assert not any(row["feature"] in ("treatment", "exposure", "visit", "conversion")
                   for row in report["diagnostics"]["balance"])
