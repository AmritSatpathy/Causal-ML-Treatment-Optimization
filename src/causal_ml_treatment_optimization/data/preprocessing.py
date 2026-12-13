"""Fold-local, feature-allowlisted transforms."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from .sources import RELEASES, DatasetName


def make_preprocessor(name: DatasetName) -> ColumnTransformer:
    """Return an unfitted transformer so callers can fit inside each training fold."""
    release = RELEASES[name]
    return make_feature_preprocessor(release.numeric, release.categorical)


def make_frame_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Infer column roles from a pretreatment frame, leaving the transform unfitted."""
    numeric = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [name for name in features.columns if name not in numeric]
    return make_feature_preprocessor(numeric, categorical)


def _categorical_labels(features: pd.DataFrame) -> NDArray[np.object_]:
    """Normalize category labels while preserving missing values for the imputer."""
    return features.astype("string").to_numpy(dtype=object, na_value=np.nan)


def make_feature_preprocessor(numeric: Sequence[str], categorical: Sequence[str]) -> ColumnTransformer:
    """Build the shared transform from a pretreatment feature schema."""
    transformations = [
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), list(numeric)),
    ]
    if categorical:
        category = make_pipeline(
            FunctionTransformer(_categorical_labels, feature_names_out="one-to-one"),
            SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        )
        transformations.append(("categorical", category, list(categorical)))
    return ColumnTransformer(transformations, remainder="drop")
