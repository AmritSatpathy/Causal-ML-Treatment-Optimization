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
"""Compare aligned continuous-outcome implementations in an isolated reference environment."""

import json
import warnings
from importlib.metadata import version

import numpy as np
import pandas as pd
from econml.metalearners import SLearner, TLearner, XLearner
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from causal_ml_treatment_optimization.data.types import ObservedData
from causal_ml_treatment_optimization.estimators.metalearners import MetaLearnerConfig, fit_metalearner


def compare() -> dict[str, object]:
    rng = np.random.default_rng(813)
    assignment = np.r_[np.zeros(40, dtype=np.int8), np.ones(160, dtype=np.int8)]
    x = rng.normal(size=(len(assignment), 2))
    x[:, 0] += 1.2 * assignment
    y = x[:, 0] + x[:, 1] ** 2 + assignment * (0.3 + 0.5 * x[:, 0])
    x_test = rng.normal(size=(50, 2))
    train_frame, test_frame = pd.DataFrame(x, columns=["x0", "x1"]), pd.DataFrame(x_test, columns=["x0", "x1"])
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1))
    # EconML's pooled fit includes indicators for both arms. Remove the control
    # indicator so Ridge penalizes exactly the same design as our S-learner.
    pooled = make_pipeline(FunctionTransformer(lambda a: np.delete(a, -2, axis=1)), ridge)
    estimated_propensity = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
    references = (
        ("s", "s", None, SLearner(overall_model=pooled)),
        ("t", "t", None, TLearner(models=ridge)),
        ("x_estimated_propensity", "x", None, XLearner(models=ridge, propensity_model=estimated_propensity)),
        # Fixture counts are exactly 80% treated, so the reference prior equals the given design probability.
        ("x_known_propensity", "x", 0.8, XLearner(models=ridge, propensity_model=DummyClassifier(strategy="prior"))),
    )
    differences = {}
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*force_all_finite.*", category=FutureWarning)
        for name, learner, probability, reference in references:
            reference.fit(y, assignment, X=x)
            data = ObservedData(train_frame, assignment, y, probability)
            local = fit_metalearner(data, binary=False, config=MetaLearnerConfig(learner))
            expected, observed = reference.effect(x_test), local.effect(test_frame)
            np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-10)
            differences[name] = float(np.max(np.abs(observed - expected)))
    return {
        "econml": version("econml"),
        "scikit-learn": version("scikit-learn"),
        "test_rows": len(x_test),
        "tolerance": 1e-10,
        "max_absolute_effect_difference": differences,
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
