"""Honest EconML causal forest with fold-local nuisance residualization."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from econml.grf import CausalForest
from sklearn.compose import ColumnTransformer
from threadpoolctl import threadpool_limits

from ..data.preprocessing import make_frame_preprocessor
from ..data.types import FloatArray, ObservedData
from .orthogonal import OrthogonalConfig, PropensitySource, cross_fit_nuisance
from .outcome import ModelFamily


@dataclass(frozen=True, slots=True)
class ForestConfig:
    trees: int = 80
    min_samples_leaf: int = 10
    max_depth: int | None = None
    max_samples: float = 0.45
    subforest_size: int = 4
    inference: bool = True
    folds: int = 3
    nuisance_model: ModelFamily = "linear"
    seed: int = 0
    threads: int = 1

    def __post_init__(self) -> None:
        for name in ("trees", "min_samples_leaf", "subforest_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_depth is not None and (type(self.max_depth) is not int or self.max_depth < 1):
            raise ValueError("max_depth must be a positive integer or None")
        if not 0 < self.max_samples <= (0.5 if self.inference else 1):
            raise ValueError("max_samples must be positive and <= 0.5 with inference (<= 1 otherwise)")
        if self.inference and (self.subforest_size < 2 or self.trees % self.subforest_size):
            raise ValueError("Inference requires subforest_size >= 2 and trees divisible by subforest_size")


@dataclass(frozen=True, slots=True)
class FittedCausalForest:
    config: ForestConfig
    binary: bool
    propensity_source: PropensitySource
    _transformer: ColumnTransformer
    _model: CausalForest

    def _transform(self, features: pd.DataFrame) -> FloatArray:
        if not features.columns.equals(pd.Index(self._transformer.feature_names_in_)):
            raise ValueError("Prediction features must have the same columns in the same order as training")
        return self._transformer.transform(features)

    def _effect_vector(self, effect: FloatArray) -> FloatArray:
        values = effect[:, 0]
        return np.clip(values, -1, 1) if self.binary else values

    def effect(self, features: pd.DataFrame) -> FloatArray:
        with threadpool_limits(limits=self.config.threads):
            return self._effect_vector(self._model.predict(self._transform(features)))

    def effect_interval(
        self, features: pd.DataFrame, *, alpha: float = 0.05,
    ) -> tuple[FloatArray, FloatArray]:
        """Return pointwise forest intervals at nominal level 1 - alpha."""
        if not self.config.inference:
            raise ValueError("Effect intervals require inference=True at fit time")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        with threadpool_limits(limits=self.config.threads):
            lower, upper = self._model.predict_interval(self._transform(features), alpha=alpha)
        return self._effect_vector(lower), self._effect_vector(upper)


def fit_causal_forest(training: ObservedData, *, binary: bool, config: ForestConfig) -> FittedCausalForest:
    """Cross-fit E[Y|X] and E[T|X], then fit the GRF backend on their residuals."""
    nuisance = cross_fit_nuisance(
        training, binary=binary,
        config=OrthogonalConfig(
            "r", nuisance_model=config.nuisance_model, folds=config.folds,
            seed=config.seed, threads=config.threads,
        ),
    )
    assert nuisance.marginal_outcome is not None
    t_residual = np.asarray(training.treatment, dtype=np.float64) - nuisance.propensity
    y_residual = np.asarray(training.outcome, dtype=np.float64) - nuisance.marginal_outcome

    transformer = make_frame_preprocessor(training.features)
    seed = int(np.random.SeedSequence(config.seed).generate_state(1)[0])
    model = CausalForest(
        n_estimators=config.trees, min_samples_leaf=config.min_samples_leaf, max_depth=config.max_depth,
        max_samples=config.max_samples, subforest_size=config.subforest_size, criterion="mse",
        honest=True, inference=config.inference, fit_intercept=True, n_jobs=config.threads, random_state=seed,
    )
    with threadpool_limits(limits=config.threads):
        model.fit(transformer.fit_transform(training.features), t_residual, y_residual)
    return FittedCausalForest(config, binary, nuisance.propensity_source, transformer, model)
