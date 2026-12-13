"""Run a common-split comparison of a causal forest and the five meta-learners."""

import argparse
import json
import platform
from collections.abc import Sequence
from dataclasses import asdict, replace
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..data.real import load_dataset
from ..data.splits import split_indices
from ..data.synthetic import SyntheticConfig, SyntheticTruth, generate_synthetic
from ..data.types import ObservedData
from ..estimators.forest import ForestConfig, fit_causal_forest
from ..estimators.metalearners import LEARNER_KINDS, MetaLearnerConfig, fit_metalearner
from ..estimators.orthogonal import ORTHOGONAL_KINDS, OrthogonalConfig, fit_orthogonal_learner
from ..estimators.outcome import MODEL_FAMILIES
from ..evaluation.metrics import calibration_bins, cate_metrics, gain_curve, uniform_cost_oracle_regret
from ..evaluation.value import evaluate_policy, fit_heldout_scores


def _synthetic_cohorts(args: argparse.Namespace) -> tuple[ObservedData, ObservedData, bool, SyntheticTruth, dict]:
    binary = (args.outcome or "binary") == "binary"
    if args.outcome not in (None, "binary", "continuous"):
        raise ValueError("Synthetic outcomes must be binary or continuous")
    seeds = np.random.SeedSequence(args.seed).spawn(2)
    train_config = SyntheticConfig(
        n_samples=args.train_rows, seed=int(seeds[0].generate_state(1)[0]),
        outcome="binary" if binary else "continuous", assignment=args.assignment, effect="nonlinear",
        outcome_intercept=-2.0 if binary else 0.0, effect_scale=0.12 if binary else 0.8,
    )
    test_config = replace(train_config, n_samples=args.test_rows, seed=int(seeds[1].generate_state(1)[0]))
    train, test = generate_synthetic(train_config), generate_synthetic(test_config)
    return train.observed, test.observed, binary, test.truth, {
        "dataset": "synthetic", "train": asdict(train_config), "test": asdict(test_config),
    }


def _released_cohorts(args: argparse.Namespace) -> tuple[ObservedData, ObservedData, bool, None, dict]:
    if args.input is None:
        raise ValueError("Public-data evaluation requires a local --input")
    outcome = args.outcome or "visit"
    sample = load_dataset(args.dataset, args.input, outcome=outcome, max_rows=args.sample_rows, seed=args.seed)
    data = sample.observed
    splits = split_indices(data.treatment, seed=args.seed)

    def subset(indices):
        return replace(data, features=data.features.iloc[indices], treatment=data.treatment[indices],
                       outcome=data.outcome[indices])

    partitions = {}
    for name in ("train", "validation", "test"):
        rows = sample.source_rows[getattr(splits, name)].astype("<i8", copy=False)
        partitions[name] = {"rows": len(rows), "source_row_sha256": sha256(rows.tobytes()).hexdigest()}
    return subset(splits.train), subset(splits.test), outcome != "spend", None, {
        "dataset": args.dataset, "outcome": outcome, "provenance": asdict(sample.provenance),
        "partitions": partitions,
    }


def compare_learners(
    training: ObservedData,
    evaluation: ObservedData,
    *,
    binary: bool,
    config: ForestConfig,
    capacity_fraction: float = 0.2,
    confidence: float | None = 0.95,
    truth: SyntheticTruth | None = None,
) -> dict[str, object]:
    """Evaluate fixed CATE predictions, using the same test and nuisance scores for all methods."""
    if not 0 <= capacity_fraction <= 1:
        raise ValueError("capacity must be in [0, 1]")
    seed, threads, family = config.seed, config.threads, config.nuisance_model
    scores = fit_heldout_scores(training, evaluation, binary=binary, seed=seed, threads=threads)
    n = len(evaluation.features)
    capacity = int(Decimal(str(capacity_fraction)) * n)
    tie_order = np.random.default_rng(seed).permutation(n)
    forest = fit_causal_forest(training, binary=binary, config=config)
    models = {"forest": forest}
    for learner in LEARNER_KINDS:
        models[learner] = fit_metalearner(training, binary=binary, config=MetaLearnerConfig(
            learner, model=family, seed=seed, threads=threads,
        ))
    for learner in ORTHOGONAL_KINDS:
        models[learner] = fit_orthogonal_learner(training, binary=binary, config=OrthogonalConfig(
            learner, nuisance_model=family, effect_model=family, folds=config.folds, seed=seed, threads=threads,
        ))

    results = {}
    for learner, model in models.items():
        prediction = model.effect(evaluation.features)
        rank = np.lexsort((tie_order, -prediction))
        chosen = rank[prediction[rank] > 0][:capacity]
        decisions = np.zeros(n, dtype=bool)
        decisions[chosen] = True
        curve = gain_curve(prediction, scores.incremental_dr)
        entry = {
            "gain_curve": {"fraction": curve.fraction.tolist(), "gain": curve.gain.tolist(),
                           "qini": curve.qini.tolist(), "auuc": curve.auuc,
                           "qini_coefficient": curve.qini_coefficient},
            "calibration": [asdict(group) for group in calibration_bins(
                prediction, scores.incremental_dr, confidence=confidence,
            )],
            "policy": {method: asdict(evaluate_policy(scores, decisions, method=method, confidence=confidence))
                       for method in ("dr", "ipw")},
        }
        if truth is not None:
            entry["synthetic_cate"] = asdict(cate_metrics(truth, prediction))
            entry["synthetic_oracle_regret"] = uniform_cost_oracle_regret(truth, decisions, capacity=capacity)
        results[learner] = entry

    if config.inference:
        lower, upper = forest.effect_interval(evaluation.features)
        results["forest"]["pointwise_interval"] = {
            "nominal_level": 0.95, "mean_width": float(np.mean(upper - lower)),
        }

    return {
        "forest_config": asdict(config),
        "forest_propensity_source": forest.propensity_source,
        "train_rows": len(training.features), "test_rows": n,
        "capacity_fraction": capacity_fraction, "treatment_capacity": capacity,
        "evaluation_propensity_source": scores.propensity_source,
        "evaluation_propensity_clipped_rows": scores.clipped_rows,
        "value_interval_confidence": confidence,
        "results": results,
        "software": {
            "python": platform.python_version(), "machine": platform.machine(),
            **{name: version(name) for name in ("econml", "numpy", "pandas", "scikit-learn", "lightgbm")},
        },
    }


def _save_curves(results: dict, path: Path) -> None:
    figure = Figure(figsize=(10, 4.2), layout="constrained")
    FigureCanvasAgg(figure)
    gain, qini = figure.subplots(1, 2, sharex=True)
    for name, entry in results.items():
        curve = entry["gain_curve"]
        for ax, field in ((gain, "gain"), (qini, "qini")):
            ax.plot(curve["fraction"], curve[field], label=name, linewidth=1.2)
    for ax in (gain, qini):
        ax.set(xlabel="Treatment fraction", xlim=(0, 1))
        ax.grid(alpha=0.25)
    gain.set(title="Cumulative gain", ylabel="Incremental outcome per eligible row")
    qini.set(title="Gain above random", ylabel="Incremental outcome per eligible row")
    qini.axhline(0, linestyle=":", color="0.45", linewidth=1)
    qini.legend(fontsize=8)
    figure.savefig(path, dpi=160)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare causal forest and meta-learners on held-out treatment effects")
    parser.add_argument("--dataset", choices=("synthetic", "hillstrom", "criteo"), default="synthetic")
    parser.add_argument("--input", type=Path, help="Local public release CSV or gzip CSV")
    parser.add_argument("--outcome", help="binary or continuous for synthetic, or a released outcome")
    parser.add_argument("--assignment", choices=("randomized", "observational"), default="randomized")
    parser.add_argument("--train-rows", type=int, default=1600)
    parser.add_argument("--test-rows", type=int, default=800)
    parser.add_argument("--sample-rows", type=int, default=3000, help="Maximum public dataset sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--trees", type=int, default=80)
    parser.add_argument("--min-samples-leaf", type=int, default=10)
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--max-samples", type=float, default=0.45)
    parser.add_argument("--model", choices=MODEL_FAMILIES, default="linear")
    parser.add_argument("--capacity", type=float, default=0.2)
    parser.add_argument("--no-inference", action="store_true", help="Disable forest intervals")
    parser.add_argument("--output", type=Path, default=Path("artifacts/m6/report.json"), help="JSON report path")
    args = parser.parse_args(argv)
    try:
        if args.dataset == "synthetic":
            if args.input is not None:
                raise ValueError("--input applies to public datasets")
            train, test, binary, truth, manifest = _synthetic_cohorts(args)
        else:
            train, test, binary, truth, manifest = _released_cohorts(args)
        independent_rows = args.dataset != "criteo"
        config = ForestConfig(
            trees=args.trees, min_samples_leaf=args.min_samples_leaf, max_depth=args.max_depth,
            max_samples=args.max_samples, inference=independent_rows and not args.no_inference,
            folds=args.folds, nuisance_model=args.model, seed=args.seed, threads=args.threads,
        )
        result = compare_learners(
            train, test, binary=binary, config=config, capacity_fraction=args.capacity,
            confidence=0.95 if independent_rows else None, truth=truth,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    report = json.dumps({"manifest": manifest, **result}, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _save_curves(result["results"], args.output.with_name(f"{args.output.stem}-curves.png"))
    args.output.write_text(report)
    print(args.output)


if __name__ == "__main__":
    main()
