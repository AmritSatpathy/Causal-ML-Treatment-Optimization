"""Cross-fitted R- and DR-learners for binary treatment assignment."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from ..data.preprocessing import make_frame_preprocessor
from ..data.types import BinaryArray, FloatArray, ObservedData
from ..diagnostics.effects import validate_assignment, validate_outcomes
from .outcome import MODEL_FAMILIES, ModelFamily, fit_mean_model, make_response_model, model_frame, predict_mean

OrthogonalKind = Literal["r", "dr"]
ORTHOGONAL_KINDS = ("r", "dr")
PropensitySource = Literal["known_randomization", "cross_fitted_logistic"]


@dataclass(frozen=True, slots=True)
class OrthogonalConfig:
    learner: OrthogonalKind
    nuisance_model: ModelFamily = "linear"
    effect_model: ModelFamily = "linear"
    folds: int = 3
    seed: int = 0
    threads: int = 1
    propensity_clip: float | None = 0.01
    propensity_trim: float | None = None

    def __post_init__(self) -> None:
        if self.learner not in ORTHOGONAL_KINDS:
            raise ValueError(f"learner must be one of {ORTHOGONAL_KINDS}")
        if self.nuisance_model not in MODEL_FAMILIES or self.effect_model not in MODEL_FAMILIES:
            raise ValueError(f"model families must be one of {MODEL_FAMILIES}")
        if type(self.folds) is not int or self.folds < 2:
            raise ValueError("folds must be an integer >= 2")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("threads must be a positive integer")
        for name, threshold in (("propensity_clip", self.propensity_clip), ("propensity_trim", self.propensity_trim)):
            if threshold is not None and not 0 < threshold < 0.5:
                raise ValueError(f"{name} must be in (0, 0.5) or None")


@dataclass(frozen=True, slots=True)
class CrossFittedNuisance:
    """Row-aligned nuisance predictions and the held-out fold for every training row."""

    fold_ids: NDArray[np.int64]
    propensity: FloatArray
    propensity_source: PropensitySource
    marginal_outcome: FloatArray | None
    arm_outcomes: tuple[FloatArray, FloatArray] | None


@dataclass(frozen=True, slots=True)
class TrainingOverlap:
    propensity_source: PropensitySource
    raw_propensity_min: float
    raw_propensity_max: float
    clip_threshold: float | None
    trim_threshold: float | None
    clipped_rows: int
    trimmed_rows: int
    control_rows_retained: int
    treated_rows_retained: int


@dataclass(frozen=True, slots=True)
class FittedOrthogonalLearner:
    config: OrthogonalConfig
    binary: bool
    overlap: TrainingOverlap
    _transformer: ColumnTransformer
    _effect_model: BaseEstimator

    def effect(self, features: pd.DataFrame) -> FloatArray:
        """Predict treatment-minus-control effect using only pretreatment features."""
        if not features.columns.equals(pd.Index(self._transformer.feature_names_in_)):
            raise ValueError("Prediction features must have the same columns in the same order as training")
        with threadpool_limits(limits=self.config.threads):
            design = model_frame(self._transformer.transform(features))
            predicted = predict_mean(self._effect_model, design, binary=False)
        return np.clip(predicted, -1, 1) if self.binary else predicted


def _score_inputs(
    treatment: ArrayLike, outcome: ArrayLike, propensity: ArrayLike,
) -> tuple[BinaryArray, FloatArray, FloatArray]:
    assigned = np.asarray(treatment)
    if assigned.ndim != 1 or not len(assigned) or not np.isin(assigned, (0, 1)).all():
        raise ValueError("Assignment must be a nonempty one-dimensional binary vector")
    observed = validate_outcomes(outcome, len(assigned), binary=False)
    probability = np.asarray(propensity, dtype=np.float64)
    if probability.shape != assigned.shape or np.any(~((probability > 0) & (probability < 1))):
        raise ValueError("Score propensities must be row-aligned and strictly between 0 and 1")
    return assigned.astype(np.int8, copy=False), observed, probability


def r_loss_sample(
    treatment: ArrayLike, outcome: ArrayLike, marginal_outcome: ArrayLike, propensity: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Return a weighted-regression target and weight for the squared R-loss."""
    assigned, observed, probability = _score_inputs(treatment, outcome, propensity)
    mean = validate_outcomes(marginal_outcome, len(assigned), binary=False)
    treatment_residual = assigned - probability
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        target = (observed - mean) / treatment_residual
        weight = treatment_residual ** 2
    if not np.isfinite(target).all() or np.any(weight == 0):
        raise ValueError("Numerical instability in the R-loss. Check propensity support.")
    return target, weight


def dr_pseudo_outcome(
    treatment: ArrayLike, outcome: ArrayLike, control_outcome: ArrayLike, treated_outcome: ArrayLike,
    propensity: ArrayLike,
) -> FloatArray:
    """Return the augmented inverse-propensity-weighted contrast by row."""
    assigned, observed, probability = _score_inputs(treatment, outcome, propensity)
    control = validate_outcomes(control_outcome, len(assigned), binary=False)
    treated = validate_outcomes(treated_outcome, len(assigned), binary=False)
    factual = np.where(assigned == 1, treated, control)
    actual_probability = np.where(assigned == 1, probability, 1 - probability)
    with np.errstate(over="ignore", invalid="ignore"):
        score = treated - control + (2 * assigned - 1) * (observed - factual) / actual_probability
    if not np.isfinite(score).all():
        raise ValueError("Numerical instability in the DR score. Check propensity support.")
    return score


def _training_arrays(training: ObservedData, *, binary: bool) -> tuple[BinaryArray, FloatArray]:
    assignment = validate_assignment(training.treatment)
    outcome = validate_outcomes(training.outcome, len(assignment), binary=binary)
    x = training.features
    if (
        len(x) != len(assignment) or not len(x.columns) or not x.columns.is_unique
        or any(not isinstance(name, str) for name in x.columns)
    ):
        raise ValueError("Training features must be row-aligned with unique string column names")
    return assignment, outcome


def cross_fit_nuisance(
    training: ObservedData, *, binary: bool, config: OrthogonalConfig,
) -> CrossFittedNuisance:
    """Fit preprocessing and nuisance models independently within stratified training folds."""
    assignment, outcome = _training_arrays(training, binary=binary)
    if np.bincount(assignment).min() < config.folds:
        raise ValueError("Each assignment arm must have at least as many rows as the number of folds")
    known = training.randomized_propensity
    if known is not None and not 0 < known < 1:
        raise ValueError("Known randomization probability must be in (0, 1)")

    n = len(assignment)
    propensity = np.full(n, known, dtype=np.float64) if known is not None else np.empty(n)
    fold_ids = np.empty(n, dtype=np.int64)
    marginal = np.empty(n) if config.learner == "r" else None
    arms = (np.empty(n), np.empty(n)) if config.learner == "dr" else None
    seeds = np.random.SeedSequence(config.seed).generate_state(config.folds + 1)
    splitter = StratifiedKFold(n_splits=config.folds, shuffle=True, random_state=int(seeds[0]))
    with threadpool_limits(limits=config.threads):
        for fold, (train_rows, validation_rows) in enumerate(splitter.split(training.features, assignment)):
            train_features = training.features.iloc[train_rows]
            preprocessor = make_frame_preprocessor(train_features)
            design = model_frame(preprocessor.fit_transform(train_features))
            evaluation = model_frame(preprocessor.transform(training.features.iloc[validation_rows]))
            seed = int(seeds[fold + 1]) % (2**31 - 1)
            fold_assignment, fold_outcome = assignment[train_rows], outcome[train_rows]
            if known is None:
                assignment_model = fit_mean_model(
                    design, fold_assignment, "linear", binary=True, seed=seed, threads=config.threads,
                )
                propensity[validation_rows] = predict_mean(assignment_model, evaluation, binary=True)
            if marginal is not None:
                outcome_model = fit_mean_model(
                    design, fold_outcome, config.nuisance_model, binary=binary, seed=seed, threads=config.threads,
                )
                marginal[validation_rows] = predict_mean(outcome_model, evaluation, binary=binary)
            else:
                assert arms is not None
                for arm, prediction in enumerate(arms):
                    mask = fold_assignment == arm
                    arm_model = fit_mean_model(
                        design.loc[mask], fold_outcome[mask], config.nuisance_model,
                        binary=binary, seed=seed, threads=config.threads,
                    )
                    prediction[validation_rows] = predict_mean(arm_model, evaluation, binary=binary)
            fold_ids[validation_rows] = fold

    source = "known_randomization" if known is not None else "cross_fitted_logistic"
    return CrossFittedNuisance(fold_ids, propensity, source, marginal, arms)


def _apply_overlap(
    assignment: BinaryArray, raw: FloatArray, source: PropensitySource, config: OrthogonalConfig,
) -> tuple[NDArray[np.bool_], FloatArray, TrainingOverlap]:
    if raw.shape != assignment.shape or not np.all((raw >= 0) & (raw <= 1)):
        raise ValueError("Out-of-fold propensity predictions must be aligned and in [0, 1]")
    trim = config.propensity_trim
    keep = (raw >= trim) & (raw <= 1 - trim) if trim is not None else np.ones(len(raw), dtype=bool)
    counts = np.bincount(assignment[keep], minlength=2)
    if counts.min() == 0:
        raise ValueError("Propensity trimming must retain both assignment arms")
    clip = config.propensity_clip if source == "cross_fitted_logistic" else None
    retained = raw[keep]
    probability = np.clip(retained, clip, 1 - clip) if clip is not None else retained
    report = TrainingOverlap(
        source, float(raw.min()), float(raw.max()), clip, trim,
        int(np.count_nonzero(probability != retained)), int(len(raw) - keep.sum()),
        int(counts[0]), int(counts[1]),
    )
    return keep, probability, report


def fit_orthogonal_learner(
    training: ObservedData, *, binary: bool, config: OrthogonalConfig,
) -> FittedOrthogonalLearner:
    """Fit the final CATE regression using only out-of-fold nuisance predictions."""
    nuisance = cross_fit_nuisance(training, binary=binary, config=config)
    assignment = np.asarray(training.treatment, dtype=np.int8)
    keep, propensity, report = _apply_overlap(assignment, nuisance.propensity, nuisance.propensity_source, config)
    assigned, outcome = assignment[keep], np.asarray(training.outcome, dtype=np.float64)[keep]
    if nuisance.marginal_outcome is not None:
        target, weight = r_loss_sample(assigned, outcome, nuisance.marginal_outcome[keep], propensity)
    else:
        assert nuisance.arm_outcomes is not None
        control, treated = nuisance.arm_outcomes
        target = dr_pseudo_outcome(assigned, outcome, control[keep], treated[keep], propensity)
        weight = None

    features = training.features.iloc[keep]
    transformer = make_frame_preprocessor(features)
    seed = int(np.random.SeedSequence(config.seed).spawn(1)[0].generate_state(1)[0]) % (2**31 - 1)
    model = (
        LinearRegression() if config.effect_model == "linear" else
        make_response_model(config.effect_model, binary=False, seed=seed, threads=config.threads)
    )
    with threadpool_limits(limits=config.threads):
        design = model_frame(transformer.fit_transform(features))
        model.fit(design, target, sample_weight=weight)
    return FittedOrthogonalLearner(config, binary, report, transformer, model)
