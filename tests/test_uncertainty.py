import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causal_ml_treatment_optimization.data.synthetic import SyntheticConfig, SyntheticTruth, generate_synthetic
from causal_ml_treatment_optimization.data.types import ObservedData
from causal_ml_treatment_optimization.estimators.forest import ForestConfig, fit_causal_forest
from causal_ml_treatment_optimization.estimators.metalearners import MetaLearnerConfig
from causal_ml_treatment_optimization.experiments.uncertainty import main
from causal_ml_treatment_optimization.uncertainty import refits
from causal_ml_treatment_optimization.uncertainty.intervals import (
    EffectInterval,
    forest_interval,
    summarize_effect_draws,
    synthetic_coverage,
)
from causal_ml_treatment_optimization.uncertainty.refits import RefitConfig, fit_effect_refits


def test_empirical_mean_spread_and_percentiles_by_hand() -> None:
    draws = [[0., 2.], [2., 4.], [4., 6.]]
    report = summarize_effect_draws(draws, level=0.5, method="bootstrap")
    np.testing.assert_array_equal(report.mean, [2., 4.])
    np.testing.assert_array_equal(report.spread, [2., 2.])
    np.testing.assert_array_equal(report.interval.lower, [1., 3.])
    np.testing.assert_array_equal(report.interval.upper, [3., 5.])
    assert report.interval.interpretation == "heuristic_refit_percentiles"
    wider = summarize_effect_draws(draws, level=0.9, method="bootstrap")
    assert np.all(wider.interval.upper - wider.interval.lower > report.interval.upper - report.interval.lower)


def test_interval_validation_and_insufficient_draws() -> None:
    with pytest.raises(ValueError, match="ordered"):
        EffectInterval(np.array([1.]), np.array([0.]), 0.95, "bootstrap")
    with pytest.raises(ValueError, match="at least two"):
        summarize_effect_draws([[0.]], level=0.9, method="subsample")
    with pytest.raises(ValueError, match="confidence"):
        RefitConfig(level=1.)


def test_oracle_coverage_by_effect_and_overlap_including_empty_stratum() -> None:
    truth = SyntheticTruth(
        np.array([-0.5, 0., 0.25, 0.75]), np.array([0.02, 0.9, 0.4, 0.95]), np.zeros(4), np.zeros(4),
    )
    interval = EffectInterval(
        np.array([-0.5, -0.25, -0.25, 0.25]), np.array([0., 0.25, 0., 0.5]), 0.9, "subsample",
    )
    stats = synthetic_coverage(truth, interval, effect_threshold=0.1)
    assert stats["overall"].rows == 4 and stats["overall"].covered == 2
    assert stats["overall"].coverage == 0.5
    assert stats["overall"].mean_width == pytest.approx(0.375)
    assert stats["negative_effect"].coverage == 1
    assert stats["near_zero_effect"].coverage == 1
    assert stats["positive_effect"].coverage == 0
    assert stats["weak_overlap"].rows == 2 and stats["weak_overlap"].coverage == 0.5
    assert stats["adequate_overlap"].rows == 2
    empty = synthetic_coverage(truth, interval, effect_threshold=2)
    assert empty["positive_effect"].rows == 0 and empty["positive_effect"].coverage is None
    assert empty["positive_effect"].mean_width is None
    with pytest.raises(TypeError, match="SyntheticTruth"):
        synthetic_coverage(truth.cate, interval, effect_threshold=0.1)


@pytest.mark.parametrize(("method", "rows"), [("bootstrap", 80), ("subsample", 60)])
def test_seeded_refits_sample_whole_training_rows_and_match_at_repeat(
    method: str, rows: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    training = generate_synthetic(SyntheticConfig(n_samples=80, seed=11)).observed
    test = generate_synthetic(SyntheticConfig(n_samples=13, seed=90)).observed
    features = test.features.set_axis(pd.RangeIndex(1000, 1013))
    cfg = RefitConfig(method=method, refits=5, seed=452, subsample_fraction=0.75)
    estimator = MetaLearnerConfig("t", seed=17)
    fit = refits.fit_metalearner
    samples = []
    model_seeds = []

    def watch(data, *, binary, config):
        sample = data.features.index.to_numpy()
        samples.append(sample)
        model_seeds.append(config.seed)
        np.testing.assert_array_equal(data.treatment, training.treatment[sample])
        np.testing.assert_array_equal(data.outcome, training.outcome[sample])
        assert data.randomized_propensity == training.randomized_propensity
        return fit(data, binary=binary, config=config)

    monkeypatch.setattr(refits, "fit_metalearner", watch)
    first = fit_effect_refits(training, features, binary=False, estimator=estimator, config=cfg)
    assert first.successful_refits == cfg.refits and first.rows_per_refit == rows
    assert len(set(model_seeds)) == cfg.refits
    for sample in samples:
        assert len(sample) == rows and np.all((sample >= 0) & (sample < 80))
        assert (len(set(sample)) == rows) == (method == "subsample")

    second = fit_effect_refits(training, features, binary=False, estimator=estimator, config=cfg)
    assert model_seeds[:5] == model_seeds[5:]
    np.testing.assert_array_equal(samples[:5], samples[5:])
    assert first.summary is not None and second.summary is not None
    np.testing.assert_array_equal(first.summary.mean, second.summary.mean)
    np.testing.assert_array_equal(first.summary.spread, second.summary.spread)
    np.testing.assert_array_equal(first.summary.interval.lower, second.summary.interval.lower)
    changed = fit_effect_refits(training, features, binary=False, estimator=estimator, config=replace(cfg, seed=453))
    assert changed.summary is not None and not np.array_equal(first.summary.spread, changed.summary.spread)


def test_refits_that_lose_an_arm_are_counted_as_failures() -> None:
    t = np.array([1] + [0] * 7, dtype=np.int8)
    data = ObservedData(pd.DataFrame({"x": range(8)}), t, t.copy(), 0.125)
    report = fit_effect_refits(data, data.features.iloc[:2], binary=True, estimator=MetaLearnerConfig("t"),
                               config=RefitConfig(refits=16, seed=2))
    assert 2 <= report.successful_refits < 16
    assert report.successful_refits + len(report.failures) == 16
    assert all("Both assignment arms" in failure.reason for failure in report.failures)
    assert report.summary is not None


def test_fewer_than_two_successes_has_no_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    data = generate_synthetic(SyntheticConfig(n_samples=60, seed=12)).observed

    def failure(*args, **kwargs):
        raise FloatingPointError("numerical failure in test fixture")

    monkeypatch.setattr(refits, "fit_metalearner", failure)
    result = fit_effect_refits(data, data.features.iloc[:2], binary=False, estimator=MetaLearnerConfig("t"),
                               config=RefitConfig(refits=3))
    assert result.successful_refits == 0 and result.summary is None
    assert [item.index for item in result.failures] == [0, 1, 2]


def test_forest_uses_requested_pointwise_level() -> None:
    train = generate_synthetic(SyntheticConfig(n_samples=360, seed=12)).observed
    test = generate_synthetic(SyntheticConfig(n_samples=15, seed=13)).observed
    forest = fit_causal_forest(train, binary=False, config=ForestConfig(trees=16))
    narrow = forest_interval(forest, test.features, level=0.8)
    wide = forest_interval(forest, test.features, level=0.95)
    assert narrow.interpretation == "pointwise_forest_inference"
    assert narrow.level == 0.8
    np.testing.assert_allclose(narrow.lower, forest.effect_interval(test.features, alpha=0.2)[0])
    assert np.all(wide.upper - wide.lower >= narrow.upper - narrow.lower)


def test_cli_replicates_coverage_study_and_writes_figure(tmp_path: Path) -> None:
    output = tmp_path / "coverage.json"
    args = [
        "--train-rows", "100", "--train-rows", "160", "--test-rows", "60", "--replicates", "2",
        "--refits", "4", "--trees", "12", "--level", "0.8", "--output", str(output),
    ]
    main(args)
    first = output.read_bytes()
    main(args)
    assert first == output.read_bytes()
    report = json.loads(first)
    cases = report["cases"]
    assert len(cases) == 6
    assert {case["scenario"] for case in cases} == {"linear_effect", "weak_overlap", "nonlinear_effect"}
    assert {case["train_rows"] for case in cases} == {100, 160}
    for case in cases:
        for method, aggregate in case["summary"].items():
            assert aggregate["replicates_with_intervals"] == 2
            assert aggregate["successful_refits"] == (0 if method == "forest" else 8)
            overall = aggregate["coverage"]["overall"]
            assert overall["rows"] == 120
            assert overall["covered"] == sum(
                run["methods"][method]["coverage"]["overall"]["covered"] for run in case["replicates"]
            )
        for run in case["replicates"]:
            assert run["train"]["seed"] != run["test"]["seed"]
            assert run["methods"]["bootstrap"]["point_pehe"] == run["methods"]["subsample"]["point_pehe"]
    weak = [case for case in cases if case["scenario"] == "weak_overlap"]
    assert all(case["summary"]["bootstrap"]["coverage"]["weak_overlap"]["rows"] > 0 for case in weak)
    assert output.with_name("coverage-width.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
