import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causal_ml_treatment_optimization.data.synthetic import SyntheticConfig, generate_synthetic
from causal_ml_treatment_optimization.estimators.forest import ForestConfig, fit_causal_forest
from causal_ml_treatment_optimization.experiments.effects import main


def test_honest_forest_is_seeded_and_returns_ordered_pointwise_intervals() -> None:
    training = generate_synthetic(SyntheticConfig(
        n_samples=1200, seed=13, effect="linear", effect_scale=2.0, noise_std=0.2,
    ))
    test = generate_synthetic(SyntheticConfig(
        n_samples=90, seed=7, effect="linear", effect_scale=2.0, noise_std=0.2,
    ))
    config = ForestConfig(trees=24, min_samples_leaf=6, seed=19)
    first = fit_causal_forest(training.observed, binary=False, config=config)
    second = fit_causal_forest(training.observed, binary=False, config=config)
    features = test.observed.features
    effects = first.effect(features)
    assert first.propensity_source == "known_randomization" and first._model.honest
    assert effects.shape == (90,)
    assert np.corrcoef(effects, test.truth.cate)[0, 1] > 0.65
    lower, upper = first.effect_interval(features)
    assert lower.shape == upper.shape == effects.shape
    assert np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))
    assert np.all((lower <= effects) & (effects <= upper))
    np.testing.assert_array_equal(effects, second.effect(features))
    np.testing.assert_array_equal([lower, upper], second.effect_interval(features))


def test_binary_effect_bounds_and_inference_can_be_disabled() -> None:
    train = generate_synthetic(SyntheticConfig(n_samples=360, seed=9, outcome="binary"))
    config = ForestConfig(trees=10, inference=False, max_samples=0.6)
    fitted = fit_causal_forest(train.observed, binary=True, config=config)
    effect = fitted.effect(train.observed.features.iloc[:4])
    assert effect.shape == (4,) and np.all((-1 <= effect) & (effect <= 1))
    with pytest.raises(ValueError, match="inference=True"):
        fitted.effect_interval(train.observed.features.iloc[:4])


@pytest.mark.parametrize("kwargs", [
    {"max_samples": 0.6}, {"trees": 10}, {"subforest_size": 1}, {"min_samples_leaf": 0},
])
def test_invalid_forest_sampling_config_is_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ForestConfig(**kwargs)


def test_common_cohort_synthetic_comparison_writes_reproducible_metrics_and_plot(tmp_path: Path) -> None:
    output = tmp_path / "comparison.json"
    args = ["--train-rows", "400", "--test-rows", "95", "--trees", "16", "--output", str(output)]
    main(args)
    first = output.read_bytes()
    report = json.loads(first)
    assert report["manifest"]["train"]["seed"] != report["manifest"]["test"]["seed"]
    assert report["treatment_capacity"] == 19
    assert set(report["results"]) == {"forest", "s", "t", "x", "r", "dr"}
    for entry in report["results"].values():
        assert entry["policy"]["dr"]["treated"] <= 19
        assert np.isfinite(entry["synthetic_cate"]["pehe"])
        assert entry["synthetic_oracle_regret"] >= 0
    assert report["results"]["forest"]["pointwise_interval"]["mean_width"] >= 0
    assert output.with_name("comparison-curves.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    main(args)
    assert output.read_bytes() == first


def test_public_data_cli_reports_no_oracle_metrics_or_undocumented_criteo_intervals(tmp_path: Path) -> None:
    source, output = tmp_path / "criteo.csv", tmp_path / "comparison.json"
    i = np.arange(280)
    pd.DataFrame({
        **{f"f{j}": i / 7 - j for j in range(12)},
        "treatment": (i % 2).astype(int), "visit": (i % 3 == 0).astype(int),
        "conversion": (i % 7 == 0).astype(int), "exposure": (i % 4 == 1).astype(int),
    }).to_csv(source, index=False)
    main(["--dataset", "criteo", "--input", str(source), "--trees", "12", "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["evaluation_propensity_source"] == "train_fitted_logistic"
    assert report["value_interval_confidence"] is None
    assert "pointwise_interval" not in report["results"]["forest"]
    for entry in report["results"].values():
        assert "synthetic_cate" not in entry and "synthetic_oracle_regret" not in entry
        assert entry["policy"]["dr"]["incremental"]["interval"] is None
