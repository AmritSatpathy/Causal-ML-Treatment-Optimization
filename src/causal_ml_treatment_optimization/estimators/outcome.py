"""Pooled response prediction with assignment as an explicit model input."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data.types import BinaryArray, FloatArray

FOREST_SETTINGS = {"n_estimators": 60, "min_samples_leaf": 8}
BOOSTING_SETTINGS = {"n_estimators": 60, "num_leaves": 15, "min_child_samples": 15}
LOGISTIC_SETTINGS = {"C": 1.0, "max_iter": 500}
RIDGE_SETTINGS = {"alpha": 1.0}
ModelFamily = Literal["linear", "random_forest", "lightgbm"]
MODEL_FAMILIES = ("linear", "random_forest", "lightgbm")


@dataclass(frozen=True, slots=True)
class ArmPredictions:
    control: FloatArray
    treated: FloatArray
    fit_status: str


def make_response_model(family: ModelFamily, *, binary: bool, seed: int, threads: int) -> BaseEstimator:
    """Build an unfitted conditional mean model with the shared CPU defaults."""
    if family == "linear":
        model = LogisticRegression(**LOGISTIC_SETTINGS) if binary else Ridge(**RIDGE_SETTINGS)
        return make_pipeline(StandardScaler(), model)
    if family == "random_forest":
        forest = RandomForestClassifier if binary else RandomForestRegressor
        return forest(**FOREST_SETTINGS, random_state=seed, n_jobs=threads)
    if family == "lightgbm":
        boosted = LGBMClassifier if binary else LGBMRegressor
        return boosted(
            **BOOSTING_SETTINGS, random_state=seed, n_jobs=threads, device_type="cpu",
            deterministic=True, force_col_wise=True, verbosity=-1,
        )
    raise ValueError(f"Unknown model family: {family}")


def fit_mean_model(
    design: pd.DataFrame, outcome: FloatArray | BinaryArray, family: ModelFamily, *,
    binary: bool, seed: int, threads: int,
) -> BaseEstimator:
    """Fit a conditional mean, using the observed class for one-class binary samples."""
    model = (
        DummyClassifier(strategy="most_frequent")
        if binary and np.unique(outcome).size == 1
        else make_response_model(family, binary=binary, seed=seed, threads=threads)
    )
    return model.fit(design, outcome)


def predict_mean(model: BaseEstimator, design: pd.DataFrame, *, binary: bool) -> FloatArray:
    """Return the model mean or its class-1 probability."""
    if not binary:
        return model.predict(design)
    positive = np.flatnonzero(model.classes_ == 1)
    return model.predict_proba(design)[:, positive[0]] if len(positive) else np.zeros(len(design))


def fit_response_models(
    train_x: FloatArray, treatment: BinaryArray, outcome: FloatArray, test_x: FloatArray,
    *, binary: bool, seed: int, threads: int,
) -> dict[str, ArmPredictions]:
    """Fit three fixed response models and predict under both assignments."""
    names = ("logistic" if binary else "ridge", "random_forest", "lightgbm")
    if binary and np.unique(outcome).size == 1:
        constant = np.full(len(test_x), outcome[0])
        return {name: ArmPredictions(constant, constant, "single_class_constant") for name in names}

    train = model_frame(train_x, treatment)
    control = model_frame(test_x, np.zeros(len(test_x), dtype=np.int8))
    treated = model_frame(test_x, np.ones(len(test_x), dtype=np.int8))
    predictions = {}
    for name, family in zip(names, MODEL_FAMILIES, strict=True):
        model = make_response_model(family, binary=binary, seed=seed, threads=threads)
        model.fit(train, outcome)
        if binary:
            mu_0 = model.predict_proba(control)[:, 1]
            mu_1 = model.predict_proba(treated)[:, 1]
        else:
            mu_0 = model.predict(control)
            mu_1 = model.predict(treated)
        predictions[name] = ArmPredictions(mu_0, mu_1, "fitted")
    return predictions


def model_frame(features: FloatArray, assignment: BinaryArray | None = None) -> pd.DataFrame:
    """Give transformed columns stable names for fitting and prediction."""
    columns = [f"x{i}" for i in range(features.shape[1])]
    if assignment is not None:
        features = np.column_stack((features, assignment))
        columns.append("assignment")
    return pd.DataFrame(features, columns=columns)
