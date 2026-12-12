"""Small, fixed synthetic comparisons of the three foundational meta-learners."""

import argparse
import json
import platform
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..data.synthetic import SyntheticConfig, generate_synthetic
from ..estimators.metalearners import LEARNER_KINDS, MetaLearnerConfig, fit_metalearner
from ..estimators.outcome import MODEL_FAMILIES


@dataclass(frozen=True, slots=True)
class LearnerResult:
    config: MetaLearnerConfig
    propensity_source: str | None
    cate_rmse: float
    mean_predicted_effect: float
    signed_ate_error: float


def run_comparison(
    training_config: SyntheticConfig,
    *,
    test_rows: int,
    models: Sequence[MetaLearnerConfig],
) -> dict[str, object]:
    """Use independent simulated cohorts and evaluate every estimator on the same oracle target."""
    train_seed, test_seed = np.random.SeedSequence(training_config.seed).spawn(2)
    train_config = replace(training_config, seed=int(train_seed.generate_state(1)[0]))
    test_config = replace(training_config, seed=int(test_seed.generate_state(1)[0]), n_samples=test_rows)
    train = generate_synthetic(train_config).observed
    test = generate_synthetic(test_config)
    truth = test.truth.cate
    results = []
    for config in models:
        fitted = fit_metalearner(train, binary=train_config.outcome == "binary", config=config)
        predictions = fitted.effect(test.observed.features)
        error = predictions - truth
        results.append(LearnerResult(
            config, fitted.propensity_source, float(np.sqrt(np.mean(error**2))),
            float(predictions.mean()), float(error.mean()),
        ))
    return {
        "run_seed": training_config.seed,
        "train": asdict(train_config),
        "test": asdict(test_config),
        "training_control_count": int(np.count_nonzero(train.treatment == 0)),
        "training_treated_count": int(np.count_nonzero(train.treatment == 1)),
        "mean_true_effect": float(truth.mean()),
        "results": [asdict(result) for result in results],
        "software": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "lightgbm")},
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare S-, T- and X-learners on a shared synthetic cohort")
    parser.add_argument("--train-rows", type=int, default=1200)
    parser.add_argument("--test-rows", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--outcome", choices=("binary", "continuous"), default="binary")
    parser.add_argument("--effect", choices=("constant", "linear", "nonlinear", "sparse"), default="nonlinear")
    parser.add_argument("--assignment", choices=("randomized", "observational"), default="randomized")
    parser.add_argument("--propensity", type=float, default=0.5, help="Known randomized treatment probability")
    parser.add_argument("--model", choices=MODEL_FAMILIES, action="append", help="Repeatable base model selection")
    parser.add_argument("--output", type=Path, default=Path("artifacts/m4/report.json"))
    args = parser.parse_args(argv)

    try:
        config = SyntheticConfig(
            n_samples=args.train_rows, seed=args.seed, assignment=args.assignment,
            randomized_propensity=args.propensity, outcome=args.outcome, effect=args.effect,
            outcome_intercept=-2.0 if args.outcome == "binary" else 0.0,
            effect_scale=0.12 if args.outcome == "binary" else 0.2,
        )
        models = [MetaLearnerConfig(learner, model, seed=args.seed, threads=args.threads)
                  for learner in LEARNER_KINDS for model in (args.model or MODEL_FAMILIES)]
        report = run_comparison(config, test_rows=args.test_rows, models=models)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
