"""Run a common-cohort CPU comparison of cross-fitted R and DR learners."""

import argparse
import json
import platform
from collections.abc import Sequence
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..data.synthetic import SyntheticConfig, generate_synthetic
from ..estimators.orthogonal import ORTHOGONAL_KINDS, OrthogonalConfig, fit_orthogonal_learner
from ..estimators.outcome import MODEL_FAMILIES


def run_comparison(
    training_config: SyntheticConfig,
    *,
    test_rows: int,
    models: Sequence[OrthogonalConfig],
) -> dict[str, object]:
    """Fit on one observed cohort and evaluate CATE in an independently seeded cohort."""
    train_seed, test_seed = np.random.SeedSequence(training_config.seed).spawn(2)
    train_config = replace(training_config, seed=int(train_seed.generate_state(1)[0]))
    test_config = replace(training_config, seed=int(test_seed.generate_state(1)[0]), n_samples=test_rows)
    train = generate_synthetic(train_config).observed
    test = generate_synthetic(test_config)
    truth = test.truth.cate
    results = []
    for config in models:
        fitted = fit_orthogonal_learner(train, binary=train_config.outcome == "binary", config=config)
        error = fitted.effect(test.observed.features) - truth
        results.append({
            "config": asdict(config),
            "training_overlap": asdict(fitted.overlap),
            "cate_rmse": float(np.sqrt(np.mean(error**2))),
            "signed_ate_error": float(error.mean()),
        })
    return {
        "run_seed": training_config.seed,
        "train": asdict(train_config),
        "test": asdict(test_config),
        "evaluation_scope": "full_synthetic_test_cohort",
        "mean_true_effect": float(truth.mean()),
        "results": results,
        "software": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "lightgbm")},
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare cross-fitted R and DR learners on synthetic data")
    parser.add_argument("--train-rows", type=int, default=1600)
    parser.add_argument("--test-rows", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--assignment", choices=("randomized", "observational"), default="observational")
    parser.add_argument("--outcome", choices=("binary", "continuous"), default="continuous")
    parser.add_argument("--observed-confounding", type=float, default=2.5)
    parser.add_argument("--randomized-propensity", type=float, default=0.5)
    parser.add_argument("--nuisance-model", choices=MODEL_FAMILIES, default="linear")
    parser.add_argument("--effect-model", choices=MODEL_FAMILIES, default="linear")
    parser.add_argument("--propensity-clip", type=float, default=0.01, help="Estimated-score clipping, 0 disables it")
    parser.add_argument("--propensity-trim", type=float, default=0.0, help="Raw-score trimming, 0 disables it")
    parser.add_argument("--output", type=Path, default=Path("artifacts/m5/report.json"))
    args = parser.parse_args(argv)

    try:
        config = SyntheticConfig(
            n_samples=args.train_rows, seed=args.seed, assignment=args.assignment,
            outcome=args.outcome, effect="linear", observed_confounding=args.observed_confounding,
            randomized_propensity=args.randomized_propensity,
            outcome_intercept=-2.0 if args.outcome == "binary" else 0.0,
            effect_scale=0.12 if args.outcome == "binary" else 0.2,
        )
        models = [
            OrthogonalConfig(
                learner=learner, nuisance_model=args.nuisance_model, effect_model=args.effect_model,
                folds=args.folds, seed=args.seed, threads=args.threads,
                propensity_clip=args.propensity_clip or None, propensity_trim=args.propensity_trim or None,
            )
            for learner in ORTHOGONAL_KINDS
        ]
        report = run_comparison(config, test_rows=args.test_rows, models=models)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
