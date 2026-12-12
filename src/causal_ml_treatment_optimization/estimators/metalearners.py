"""S-, T- and X-learners for binary assignment and observed outcomes."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from threadpoolctl import threadpool_limits

from ..data.preprocessing import make_feature_preprocessor
from ..data.types import BinaryArray, FloatArray, ObservedData
from ..diagnostics.effects import validate_assignment, validate_outcomes
from .outcome import MODEL_FAMILIES, ModelFamily, make_response_model, model_frame

LearnerKind = Literal["s", "t", "x"]
LEARNER_KINDS = ("s", "t", "x")


@dataclass(frozen=True, slots=True)
class MetaLearnerConfig:
    learner: LearnerKind
    model: ModelFamily = "linear"
    effect_model: ModelFamily | None = None
    seed: int = 0
    threads: int = 1

    def __post_init__(self) -> None:
        if self.learner not in LEARNER_KINDS:
            raise ValueError(f"learner must be one of {LEARNER_KINDS}")
        if self.model not in MODEL_FAMILIES:
            raise ValueError(f"model must be one of {MODEL_FAMILIES}")
        if self.effect_model is not None and (self.learner != "x" or self.effect_model not in MODEL_FAMILIES):
            raise ValueError(f"effect_model applies to the X-learner and must be one of {MODEL_FAMILIES}")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("threads must be a positive integer")


@dataclass(frozen=True, slots=True)
class FittedMetaLearner:
    """A fitted estimator that takes only pretreatment covariates at prediction time."""

    config: MetaLearnerConfig
    binary: bool
    _transformer: ColumnTransformer
    _models: tuple[BaseEstimator, ...]
    _propensity: float | BaseEstimator | None = None

    @property
    def propensity_source(self) -> str | None:
        if self._propensity is None:
            return None
        return "known_randomization" if isinstance(self._propensity, float) else "train_fitted_logistic"

    def _transform(self, features: pd.DataFrame) -> FloatArray:
        if not features.columns.equals(pd.Index(self._transformer.feature_names_in_)):
            raise ValueError("Prediction features must have the same columns in the same order as training")
        return self._transformer.transform(features)

    def _weight(self, design: pd.DataFrame) -> FloatArray:
        if self._propensity is None:
            raise ValueError("Only the X-learner fits propensity weights")
        if isinstance(self._propensity, float):
            return np.full(len(design), self._propensity)
        return _response(self._propensity, design, binary=True)

    def predict_propensity(self, features: pd.DataFrame) -> FloatArray:
        """Return the X-learner's probability of treatment e(x)."""
        with threadpool_limits(limits=self.config.threads):
            return self._weight(model_frame(self._transform(features)))

    def effect(self, features: pd.DataFrame) -> FloatArray:
        """Estimate the treatment-minus-control contrast, a risk difference for binary outcomes."""
        with threadpool_limits(limits=self.config.threads):
            x = self._transform(features)
            if self.config.learner == "s":
                pooled, = self._models
                mu_0 = _response(pooled, model_frame(x, np.zeros(len(x), dtype=np.int8)), binary=self.binary)
                mu_1 = _response(pooled, model_frame(x, np.ones(len(x), dtype=np.int8)), binary=self.binary)
                return mu_1 - mu_0

            design = model_frame(x)
            control, treated = self._models
            if self.config.learner == "t":
                return _response(treated, design, binary=self.binary) - _response(control, design, binary=self.binary)
            probability = self._weight(design)
            estimate = probability * control.predict(design) + (1 - probability) * treated.predict(design)
            return np.clip(estimate, -1, 1) if self.binary else estimate


def _response(model: BaseEstimator, design: pd.DataFrame, *, binary: bool) -> FloatArray:
    if not binary:
        return model.predict(design)
    probabilities = model.predict_proba(design)
    # A single-class classifier returns one probability column. Its value is
    # the probability of class 1 only when that class was observed in training.
    positive = np.flatnonzero(model.classes_ == 1)
    return probabilities[:, positive[0]] if len(positive) else np.zeros(len(design))


def _fit_response(
    design: pd.DataFrame, outcome: FloatArray, config: MetaLearnerConfig, *, binary: bool, seed: int,
) -> BaseEstimator:
    model = (
        DummyClassifier(strategy="most_frequent")
        if binary and np.unique(outcome).size == 1
        else make_response_model(config.model, binary=binary, seed=seed, threads=config.threads)
    )
    return model.fit(design, outcome)


def _fit_x(
    design: pd.DataFrame,
    assignment: BinaryArray,
    outcome: FloatArray,
    arm_models: tuple[BaseEstimator, BaseEstimator],
    config: MetaLearnerConfig,
    *,
    binary: bool,
    seed: int,
    probability: float | None,
) -> tuple[tuple[BaseEstimator, BaseEstimator], float | BaseEstimator]:
    control = assignment == 0
    treated = ~control
    imputed_control = _response(arm_models[1], design.loc[control], binary=binary) - outcome[control]
    imputed_treated = outcome[treated] - _response(arm_models[0], design.loc[treated], binary=binary)
    family = config.effect_model or config.model
    control_effect = make_response_model(family, binary=False, seed=seed, threads=config.threads)
    treated_effect = make_response_model(family, binary=False, seed=seed, threads=config.threads)
    control_effect.fit(design.loc[control], imputed_control)
    treated_effect.fit(design.loc[treated], imputed_treated)

    if probability is not None:
        propensity = float(probability)
    else:
        propensity = make_response_model("linear", binary=True, seed=seed, threads=config.threads)
        propensity.fit(design, assignment)
    return (control_effect, treated_effect), propensity


def fit_metalearner(
    training: ObservedData, *, binary: bool, config: MetaLearnerConfig,
) -> FittedMetaLearner:
    """Fit one learner on observed training data, with a shared train-only feature transform."""
    assignment = validate_assignment(training.treatment)
    y = validate_outcomes(training.outcome, len(assignment), binary=binary)
    x = training.features
    if (
        len(x) != len(assignment) or not len(x.columns) or not x.columns.is_unique
        or any(not isinstance(name, str) for name in x.columns)
    ):
        raise ValueError("Training features must be row-aligned with unique string column names")
    probability = training.randomized_propensity
    if config.learner == "x" and probability is not None and not 0 < probability < 1:
        raise ValueError("Known randomization probability must be in (0, 1)")

    numeric = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [name for name in x.columns if name not in numeric]
    transformer = make_feature_preprocessor(numeric, categorical)
    seed = int(np.random.SeedSequence(config.seed).generate_state(1)[0]) % (2**31 - 1)
    with threadpool_limits(limits=config.threads):
        transformed = transformer.fit_transform(x)
        if config.learner == "s":
            model = _fit_response(model_frame(transformed, assignment), y, config, binary=binary, seed=seed)
            return FittedMetaLearner(config, binary, transformer, (model,))

        design = model_frame(transformed)
        control = assignment == 0
        control_model = _fit_response(design.loc[control], y[control], config, binary=binary, seed=seed)
        treated_model = _fit_response(design.loc[~control], y[~control], config, binary=binary, seed=seed)
        arms = (control_model, treated_model)
        if config.learner == "t":
            return FittedMetaLearner(config, binary, transformer, arms)
        effects, propensity = _fit_x(
            design, assignment, y, arms, config, binary=binary, seed=seed, probability=probability,
        )
        return FittedMetaLearner(config, binary, transformer, effects, propensity)
