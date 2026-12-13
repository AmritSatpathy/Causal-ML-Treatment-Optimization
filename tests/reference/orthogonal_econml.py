# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "econml==0.16.0",
#     "scikit-learn==1.6.1",
#     "numpy==2.2.6",
#     "scipy==1.15.3",
#     "pandas==2.2.3",
#     "lightgbm==4.6.0",
# ]
# ///
"""Compare continuous-outcome estimates with aligned EconML learners."""

import json
import warnings
from importlib.metadata import version

import numpy as np
import pandas as pd
from econml.dml import LinearDML
from econml.dr import DRLearner
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from causal_ml_treatment_optimization.data.types import ObservedData
from causal_ml_treatment_optimization.estimators.orthogonal import (
    OrthogonalConfig,
    cross_fit_nuisance,
    fit_orthogonal_learner,
)


class ArmRidge(RegressorMixin, BaseEstimator):
    """Match separate outcome models in EconML's assignment-augmented outcome API."""

    def fit(self, X, y):
        features, assignment = X[:, :-1], X[:, -1]
        self.models_ = []
        for t in (0, 1):
            arm = assignment == t
            model = make_pipeline(StandardScaler(), Ridge(alpha=1))
            self.models_.append(model.fit(features[arm], y[arm]))
        return self

    def predict(self, X):
        features, assignment = X[:, :-1], X[:, -1]
        return np.where(assignment == 1, self.models_[1].predict(features), self.models_[0].predict(features))


def compare() -> dict[str, object]:
    rng = np.random.default_rng(452)
    x = rng.normal(size=(500, 2))
    assignment = rng.binomial(1, expit(x[:, 0] - 0.3 * x[:, 1])).astype(np.int8)
    outcome = x[:, 0] + x[:, 1] ** 2 + assignment * (0.4 - 0.8 * x[:, 1]) + rng.normal(size=len(x))
    columns = ["x0", "x1"]
    data = ObservedData(pd.DataFrame(x, columns=columns), assignment, outcome)
    x_test = rng.normal(size=(60, 2))
    test = pd.DataFrame(x_test, columns=columns)
    max_errors = {}
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*force_all_finite.*", category=FutureWarning)
        for learner in ("r", "dr"):
            config = OrthogonalConfig(learner, folds=4, propensity_clip=None, seed=11)
            nuisance = cross_fit_nuisance(data, binary=False, config=config)
            cv = [(np.flatnonzero(nuisance.fold_ids != k), np.flatnonzero(nuisance.fold_ids == k))
                  for k in range(config.folds)]
            propensity = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
            if learner == "r":
                outcome_model = make_pipeline(StandardScaler(), Ridge(alpha=1))
                reference = LinearDML(model_y=outcome_model, model_t=propensity, discrete_treatment=True, cv=cv)
            else:
                reference = DRLearner(
                    model_regression=ArmRidge(), model_propensity=propensity,
                    model_final=LinearRegression(), min_propensity=1e-6, cv=cv,
                )
            # The reference's numerical propensity guard leaves every fixture row unchanged.
            assert np.all((nuisance.propensity > 1e-6) & (nuisance.propensity < 1 - 1e-6))
            reference.fit(outcome, assignment, X=x, inference=None)
            fitted = fit_orthogonal_learner(data, binary=False, config=config)
            actual, expected = fitted.effect(test), reference.effect(x_test)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
            max_errors[learner] = float(np.max(np.abs(actual - expected)))
    return {
        "econml": version("econml"),
        "scikit-learn": version("scikit-learn"),
        "evaluation_rows": len(test),
        "tolerance": 1e-10,
        "max_absolute_effect_difference": max_errors,
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
