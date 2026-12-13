"""Sequential, seeded bootstrap and subsample refits of the S/T/X estimators."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..data.types import FloatArray, ObservedData
from ..diagnostics.effects import validate_assignment, validate_confidence, validate_outcomes
from ..estimators.metalearners import MetaLearnerConfig, fit_metalearner
from .intervals import RefitMethod, RefitSummary, summarize_effect_draws


@dataclass(frozen=True, slots=True)
class RefitConfig:
    method: RefitMethod = "bootstrap"
    refits: int = 24
    level: float = 0.95
    seed: int = 0
    subsample_fraction: float = 0.8

    def __post_init__(self) -> None:
        if self.method not in ("bootstrap", "subsample"):
            raise ValueError("method must be bootstrap or subsample")
        if type(self.refits) is not int or self.refits < 2:
            raise ValueError("refits must be an integer >= 2")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        validate_confidence(self.level)
        if not 0 < self.subsample_fraction < 1:
            raise ValueError("subsample_fraction must be in (0, 1)")


@dataclass(frozen=True, slots=True)
class RefitFailure:
    index: int
    reason: str


@dataclass(frozen=True, slots=True)
class RefitResult:
    config: RefitConfig
    rows_per_refit: int
    successful_refits: int
    failures: tuple[RefitFailure, ...]
    summary: RefitSummary | None


def fit_effect_refits(
    training: ObservedData, features: pd.DataFrame, *, binary: bool,
    estimator: MetaLearnerConfig, config: RefitConfig,
) -> RefitResult:
    """Refit S/T/X on training rows only and summarize effects over fixed covariates.

    Bootstrap draws sample n rows with replacement. Subsample draws take a
    fixed fraction without replacement. Failed attempts are recorded once.
    The full-training CATE fit is separate from this resampling procedure.
    """
    assignment = validate_assignment(training.treatment)
    outcome = validate_outcomes(training.outcome, len(assignment), binary=binary)
    train_features = training.features
    if (
        len(train_features) != len(assignment) or features.empty or not train_features.columns.is_unique
        or not train_features.columns.equals(features.columns)
    ):
        raise ValueError("Training rows must be aligned and evaluation covariates must match the training columns")

    n = len(assignment)
    bootstrap = config.method == "bootstrap"
    rows = n if bootstrap else int(config.subsample_fraction * n)
    if rows < 2:
        raise ValueError("The subsample must have room for both assignment arms")
    root = np.random.SeedSequence([config.seed, estimator.seed])
    predictions: list[FloatArray] = []
    failures = []
    for index, stream in enumerate(root.spawn(config.refits)):
        sample_seed, model_seed = stream.spawn(2)
        rng = np.random.default_rng(sample_seed)
        indices = rng.choice(n, size=rows, replace=bootstrap)
        sample = replace(
            training, features=train_features.iloc[indices], treatment=assignment[indices], outcome=outcome[indices],
        )
        try:
            fitted = fit_metalearner(
                sample, binary=binary, config=replace(estimator, seed=int(model_seed.generate_state(1)[0])),
            )
            effect = fitted.effect(features)
            if effect.shape != (len(features),) or not np.isfinite(effect).all():
                raise ValueError("Refit returned nonfinite or misaligned effect predictions")
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            failures.append(RefitFailure(index, str(exc)))
        else:
            predictions.append(effect)
    summary = summarize_effect_draws(predictions, level=config.level, method=config.method) if len(predictions) >= 2 else None
    return RefitResult(config, rows, len(predictions), tuple(failures), summary)
