"""Evaluate matched-budget policies on bounded, provenance-recorded public samples."""

import argparse
import json
import platform
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from ..data.real import load_dataset
from ..data.sources import RELEASES, DatasetFile, DatasetName
from ..data.splits import split_indices
from ..estimators.baselines import BaselineConfig, fit_baseline_scores
from ..estimators.metalearners import MetaLearnerConfig
from ..evaluation.value import CONTRAST_METHODS, evaluate_policy_contrast, fit_heldout_scores
from ..policies.uncertainty import BatchBudget, penalized_effect, select_penalty
from ..uncertainty.refits import RefitConfig
from .sensitivity import child_seeds, fit_scores


def preview_source(path: Path, manifest: Path) -> DatasetFile:
    """Restore acquisition metadata from the corresponding verified preview report."""
    provenance = json.loads(manifest.read_text())["provenance"]
    release = RELEASES["criteo"]
    if (
        provenance["dataset"] != "criteo" or provenance["release"] != release.release
        or provenance["source_scope"] != "release_preview" or provenance["published_release_sha256"] != release.sha256
        or not provenance["viewer_windows"]
    ):
        raise ValueError("Manifest must describe a preview of the pinned Criteo release")
    return DatasetFile(path, "criteo", "release_preview", provenance["file_sha256"], provenance["retrieval_url"],
                       tuple(tuple(window) for window in provenance["viewer_windows"]))


def evaluate_public(
    dataset: DatasetName, source: Path | DatasetFile, *, outcome: str, seed: int = 870017,
    max_rows: int = 3000, refit_count: int = 16,
) -> dict:
    """Use train-only fits, validation-only tuning and point estimates on a row-disjoint test split."""
    sample = load_dataset(dataset, source, outcome=outcome, max_rows=max_rows, seed=seed)
    data = sample.observed
    split_seed, model_seed, refit_seed, val_tie, test_tie = child_seeds(seed, 5)
    splits = split_indices(data.treatment, seed=split_seed)
    partitions = {}
    cohorts = []
    for name in ("train", "validation", "test"):
        part = getattr(splits, name)
        cohort = replace(data, features=data.features.iloc[part], treatment=data.treatment[part], outcome=data.outcome[part])
        cohorts.append(cohort)
        partitions[name] = {
            "rows": len(part), "treated": int(cohort.treatment.sum()), "outcome_mean": float(cohort.outcome.mean()),
            "source_rows_sha256": sha256(sample.source_rows[part].astype("<i8", copy=False).tobytes()).hexdigest(),
        }
    train, validation, test = cohorts
    binary = outcome != "spend"
    estimator = MetaLearnerConfig("t", "lightgbm", seed=model_seed, threads=1)
    refits = RefitConfig(refits=refit_count, level=0.90, seed=refit_seed)
    fitted = fit_scores(train, validation.features, test.features, binary=binary, estimator=estimator, refit_config=refits)
    validation_budget = BatchBudget(len(validation.features) / 5, max_fraction=0.2)
    test_budget = BatchBudget(len(test.features) / 5, max_fraction=0.2)
    validation_scores = fit_heldout_scores(train, validation, binary=binary, seed=model_seed)
    tuning = select_penalty(fitted.validation_point, fitted.validation_spread, validation_scores.incremental_dr,
                            budget=validation_budget, objective="outcome", seed=val_tie)
    adjusted = penalized_effect(fitted.test_point, fitted.test_spread, tuning.penalty)
    priorities = {"point": fitted.test_point, "penalized": adjusted, "lower_quantile": fitted.test_lower}
    predictions, training_ate = fit_baseline_scores(train, test.features, binary=binary, config=BaselineConfig(seed=model_seed))
    none = np.zeros(len(test.features))
    random = 1 + np.random.default_rng(test_tie).random(len(none))
    priorities.update({"no_treatment": none, "random": random, "constant_ate": random if training_ate > 0 else none})
    for family, prediction in predictions.items():
        priorities[f"{family}/baseline_response"] = rankdata(prediction.control)
        priorities[f"{family}/treated_response"] = rankdata(prediction.treated)
    policies = {name: test_budget.select(scores, seed=test_tie) for name, scores in priorities.items()}
    test_scores = fit_heldout_scores(train, test, binary=binary, seed=model_seed)
    estimates = {}
    for name, allocation in policies.items():
        estimates[name] = {
            "status": "evaluated", "treated": allocation.count, "spend_units": allocation.spend,
            "contrasts": {ref: {method: asdict(evaluate_policy_contrast(
                test_scores, allocation.selected, policies[ref].selected, method=method,
            )) for method in CONTRAST_METHODS} for ref in ("no_treatment", "point")},
        }
    estimates["treat_all"] = {"status": "infeasible"}
    return {
        "analysis": "exploratory", "provenance": asdict(sample.provenance), "outcome": outcome, "partitions": partitions,
        "seed": seed, "split_seed": split_seed, "tie_seeds": {"validation": val_tie, "test": test_tie},
        "estimator": asdict(estimator), "successful_refits": fitted.refits.successful_refits,
        "refits": asdict(refits), "refit_failures": [asdict(failure) for failure in fitted.refits.failures],
        "penalty_selection": asdict(tuning), "test_budget": test_budget.budget, "max_fraction": test_budget.max_fraction,
        "cost_basis": "hypothetical uniform unit costs", "propensity_source": test_scores.propensity_source,
        "validation_clipped_rows": validation_scores.clipped_rows, "test_clipped_rows": test_scores.clipped_rows,
        "interval_basis": None, "training_ate": training_ate, "policies": estimates,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run bounded public-data policy comparisons from local files")
    parser.add_argument("--hillstrom", type=Path)
    parser.add_argument("--criteo", type=Path)
    parser.add_argument("--criteo-preview-manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/m10/public/report.json"))
    parser.add_argument("--max-rows", type=int, default=3000)
    parser.add_argument("--refits", type=int, default=16)
    args = parser.parse_args(argv)
    if args.hillstrom is None and args.criteo is None:
        parser.error("Supply at least one local release")
    if args.criteo is None and args.criteo_preview_manifest is not None:
        parser.error("A Criteo preview manifest requires a corresponding local CSV")
    start = time.perf_counter()
    reports = []
    try:
        if args.hillstrom is not None:
            reports.extend(evaluate_public("hillstrom", args.hillstrom, outcome=outcome,
                                           max_rows=args.max_rows, refit_count=args.refits)
                           for outcome in ("visit", "conversion", "spend"))
        if args.criteo is not None:
            source = preview_source(args.criteo, args.criteo_preview_manifest) if args.criteo_preview_manifest else args.criteo
            reports.extend(evaluate_public("criteo", source, outcome=outcome, max_rows=args.max_rows, refit_count=args.refits)
                           for outcome in ("visit", "conversion"))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"reports": reports, "compute": {"device": "cpu", "threads_per_fit": 1, "platform": platform.platform(),
              **{name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")}}}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    args.output.with_suffix(".runtime.json").write_text(json.dumps({"wall_seconds": time.perf_counter() - start}) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
