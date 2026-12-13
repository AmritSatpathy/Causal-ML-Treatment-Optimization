import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t

from causal_ml_treatment_optimization.data.sources import RELEASES, sha256_file
from causal_ml_treatment_optimization.data.synthetic import SyntheticConfig, generate_synthetic
from causal_ml_treatment_optimization.experiments import public_policies, sensitivity
from causal_ml_treatment_optimization.experiments.sensitivity_plots import save_ablation_table, save_diagnostics

from test_real_data import criteo_frame


def test_primary_protocol_is_frozen_and_development_seeds_are_disjoint() -> None:
    (case,), seeds = sensitivity.study_cases("primary")
    exploratory, exploratory_seeds = sensitivity.study_cases("exploratory")
    _, smoke_seeds = sensitivity.study_cases("smoke")
    assert len(seeds) == len(set(seeds)) == 100
    assert not set(seeds) & (set(exploratory_seeds) | set(smoke_seeds) | {42, 817000})
    children = {child for seed in seeds for child in sensitivity.child_seeds(seed, 7)}
    assert len(children) == 700
    assert (case.dgp.n_samples, case.validation_rows, case.test_rows, case.refits) == (500, 3000, 10000, 100)
    assert (case.learner, case.model, case.refit_method, case.dgp.assignment) == ("t", "lightgbm", "bootstrap", "randomized")
    assert (case.dgp.outcome, case.dgp.effect, case.dgp.randomized_propensity) == ("binary", "nonlinear", 0.5)
    assert (case.dgp.outcome_intercept, case.dgp.effect_scale) == (-2.2, 0.12)
    assert case.budget_per_row == case.max_fraction == 0.20
    assert len(exploratory) == 18 and len(exploratory_seeds) == 8
    assert {case.factor for case in exploratory} == {
        "reference", "assignment", "effect_shape", "sample_size", "rare_outcomes", "imbalance",
        "observed_confounding", "hidden_confounding", "overlap", "base_model", "learner", "uncertainty_method",
        "budget", "cost_heterogeneity", "underrepresented_segment",
    }
    assert sensitivity.DEFAULT_PENALTIES == (0.0, 0.25, 0.5, 1.0, 2.0)


def test_paired_interval_uses_replicate_differences() -> None:
    differences = [0, 0.001, 0.002]
    result = sensitivity.paired_summary(differences)
    radius = t.ppf(0.975, 2) * 0.001 / np.sqrt(3)
    assert result["replicates"] == 3
    assert result["mean"] == pytest.approx(0.001)
    assert result["lower"] == pytest.approx(0.001 - radius)
    assert result["upper"] == pytest.approx(0.001 + radius)
    assert sensitivity.paired_summary([0.01])["lower"] is None
    with pytest.raises(ValueError, match="nonempty and finite"):
        sensitivity.paired_summary([np.nan])


@pytest.mark.parametrize(("bounds", "expected"), [
    ((0.0011, 0.002), "above_positive_benchmark"),
    ((-0.002, -0.0011), "below_negative_benchmark"),
    ((-0.0009, 0.0008), "within_practical_benchmarks"),
    ((-0.00123, -0.00068), "unresolved"),
])
def test_practical_benchmark_uses_entire_interval(bounds: tuple[float, float], expected: str) -> None:
    assert sensitivity.practical_result(*bounds) == expected


def test_rare_segment_has_high_cate_and_other_effects_are_preserved() -> None:
    baseline = SyntheticConfig(n_samples=4000, seed=53, outcome="binary", effect_scale=0.12)
    ordinary = generate_synthetic(baseline)
    rare = generate_synthetic(replace(baseline, effect="rare_high", effect_scale=0.30))
    features = rare.observed.features
    segment = features["group"].eq("c") & (features["x1"] > 0.7)
    assert 0.03 < segment.mean() < 0.07
    np.testing.assert_array_equal(rare.observed.treatment, ordinary.observed.treatment)
    np.testing.assert_allclose(rare.truth.cate[~segment], ordinary.truth.cate[~segment])
    np.testing.assert_array_equal(rare.truth.cate[segment], 0.30)
    np.testing.assert_allclose(rare.truth.mean_treated - rare.truth.mean_control, rare.truth.cate)
    assert rare.truth.cate[~segment].max() < 0.30


def test_smoke_manifest_results_parallel_replay_and_diagnostics(tmp_path: Path) -> None:
    output = tmp_path / "serial"
    sensitivity.main(["--study", "smoke", "--output-dir", str(output)])
    manifest = output / "manifest.json"
    result = json.loads((output / "results.json").read_text())
    sensitivity.run_study("smoke", tmp_path / "parallel", workers=2)
    parallel = json.loads((tmp_path / "parallel" / "results.json").read_text())
    assert parallel["runs"] == result["runs"]
    assert parallel["cases"] == result["cases"]
    assert result["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert result["study"] == "smoke" and "practical_result" not in result
    assert len(result["runs"]) == 4
    for row in result["runs"]:
        assert row["refits"]["successful"] == 3 and not row["refits"]["failures"]
        assert row["policies"]["oracle"]["regret"] == 0
        assert row["paired_value_delta"] == pytest.approx(row["policies"]["penalized"]["value"] - row["policies"]["point"]["value"])
        for policy in row["policies"].values():
            assert policy["spend"] <= row["test_budget"] and policy["regret"] >= -1e-12
        assert row["fixed_penalties"][0]["value"] == row["policies"]["point"]["value"]
    evidence = next(row["diagnostics"] for row in result["runs"] if "diagnostics" in row)
    save_diagnostics(evidence, tmp_path / "diagnostics.pdf")
    assert (tmp_path / "diagnostics.pdf").read_bytes().startswith(b"%PDF")
    save_ablation_table(result, tmp_path / "ablation.csv")
    with (tmp_path / "ablation.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 2
    assert float(table[0]["paired_per_1000"]) == 1000 * result["cases"][0]["paired"]["mean"]


def test_public_preview_provenance_and_evaluation_scope(tmp_path: Path) -> None:
    path = tmp_path / "preview.csv"
    csv_rows = 250
    criteo_frame(csv_rows).to_csv(path, index=False)
    manifest = tmp_path / "source.json"
    release = RELEASES["criteo"]
    manifest.write_text(json.dumps({"provenance": {
        "dataset": "criteo", "release": release.release, "source_scope": "release_preview",
        "published_release_sha256": release.sha256, "file_sha256": sha256_file(path),
        "retrieval_url": None, "viewer_windows": [[10, csv_rows]],
    }}))
    source = public_policies.preview_source(path, manifest)
    report = public_policies.evaluate_public("criteo", source, outcome="visit", refit_count=3)
    assert report["provenance"]["source_scope"] == "release_preview"
    assert report["provenance"]["file_sha256"] == sha256_file(path)
    assert report["interval_basis"] is None
    assert report["successful_refits"] == 3
    assert len({part["source_rows_sha256"] for part in report["partitions"].values()}) == 3
    assert "oracle" not in report["policies"] and report["policies"]["treat_all"]["status"] == "infeasible"
    for policy in report["policies"].values():
        if policy["status"] == "evaluated":
            assert policy["spend_units"] <= report["test_budget"]
            assert policy["contrasts"]["point"]["dr"]["estimate"]["interval"] is None
    with pytest.raises(ValueError, match="SHA-256 differs"):
        public_policies.evaluate_public("criteo", replace(source, sha256="0" * 64), outcome="visit", refit_count=3)
