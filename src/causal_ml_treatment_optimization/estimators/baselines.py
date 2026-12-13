"""Common-cohort comparison of conventional response-targeting rules."""

from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, mean_absolute_error, roc_auc_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ..data.preprocessing import make_frame_preprocessor
from ..data.types import BinaryArray, FloatArray, ObservedData
from ..diagnostics.balance import BalanceRow, Overlap, covariate_balance, inverse_probability_weights, overlap
from ..diagnostics.effects import (
    ArmOutcome,
    Estimate,
    difference_in_means,
    hajek_ate,
    outcome_by_arm,
    validate_assignment,
    validate_confidence,
    validate_outcomes,
)
from .outcome import (
    BOOSTING_SETTINGS, FOREST_SETTINGS, LOGISTIC_SETTINGS, RIDGE_SETTINGS, ArmPredictions, fit_response_models,
)


@dataclass(frozen=True, slots=True)
class BaselineConfig:
    budget_fractions: tuple[float, ...] = (0.2, 1.0)
    seed: int = 0
    threads: int = 1
    confidence: float = 0.95
    propensity_clip: float | None = 0.02

    def __post_init__(self) -> None:
        if not self.budget_fractions or any(not 0 <= b <= 1 for b in self.budget_fractions):
            raise ValueError("budget_fractions must be nonempty with values in [0, 1]")
        if len(set(self.budget_fractions)) != len(self.budget_fractions):
            raise ValueError("budget_fractions must be distinct")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("threads must be a positive integer")
        validate_confidence(self.confidence)
        if self.propensity_clip is not None and not 0 < self.propensity_clip < 0.5:
            raise ValueError("propensity_clip must be in (0, 0.5) or None")


@dataclass(frozen=True, slots=True)
class PolicyResult:
    policy: str
    budget_fraction: float
    capacity: int
    status: str
    treated: int | None = None
    treated_fraction: float | None = None
    incremental_ipw_per_row: float | None = None
    true_incremental_per_row: float | None = None
    selection_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class BaselineDiagnostics:
    outcome_by_assignment: dict[str, ArmOutcome]
    unadjusted_difference: Estimate
    ate_estimate: Estimate
    overlap: Overlap
    balance: list[BalanceRow]
    true_ate: float | None


@dataclass(frozen=True, slots=True)
class BaselineReport:
    config: BaselineConfig
    model_seed: int
    model_settings: dict[str, dict[str, int | float]]
    training_rows: int
    test_rows: int
    binary_outcome: bool
    propensity_source: str
    causal_evaluation_basis: str
    diagnostics: BaselineDiagnostics
    training_ate_for_allocation: float
    prediction_metrics: dict[str, dict[str, str | float | None]]
    policy_metrics: list[PolicyResult]


def _propensities(
    train_x: FloatArray, train_t: BinaryArray, test_x: FloatArray,
    *, train_probability: float | None, test_probability: float | None,
) -> tuple[FloatArray, FloatArray, str]:
    if train_probability is not None and test_probability is not None:
        return (np.full(len(train_x), train_probability), np.full(len(test_x), test_probability),
                "known_randomization")
    if train_probability is not None or test_probability is not None:
        raise ValueError("Training and test data must agree on whether the assignment design is known")
    model = make_pipeline(StandardScaler(), LogisticRegression(**LOGISTIC_SETTINGS))
    model.fit(train_x, train_t)
    return model.predict_proba(train_x)[:, 1], model.predict_proba(test_x)[:, 1], "train_fitted_logistic"


def prediction_metrics(outcome: FloatArray, predicted: FloatArray, *, binary: bool) -> dict[str, float | None]:
    """Evaluate factual response predictions on the outcome scale."""
    if not binary:
        return {"mae": float(mean_absolute_error(outcome, predicted)),
                "rmse": float(root_mean_squared_error(outcome, predicted))}
    has_two_labels = np.unique(outcome).size == 2
    return {
        "brier": float(np.mean((outcome - predicted) ** 2)),
        "log_loss": float(log_loss(outcome, predicted, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(outcome, predicted)) if has_two_labels else None,
        "average_precision": float(average_precision_score(outcome, predicted)) if has_two_labels else None,
    }


def _fit_baseline_models(
    training: ObservedData, features: pd.DataFrame, assignment: BinaryArray, outcome: FloatArray,
    *, binary: bool, model_seed: int, threads: int, evaluation_probability: float | None,
) -> tuple[dict[str, ArmPredictions], FloatArray, FloatArray, str]:
    if (
        len(training.features) != len(assignment) or not training.features.columns.equals(features.columns)
        or not training.features.columns.is_unique or not len(training.features.columns)
    ):
        raise ValueError("Training and scoring features must have the same unique columns and match assignment")
    transformer = make_frame_preprocessor(training.features)
    with threadpool_limits(limits=threads):
        train_x = transformer.fit_transform(training.features)
        test_x = transformer.transform(features)
        train_e, test_e, source = _propensities(
            train_x, assignment, test_x,
            train_probability=training.randomized_propensity, test_probability=evaluation_probability,
        )
        predicted = fit_response_models(
            train_x, assignment, outcome, test_x, binary=binary, seed=model_seed, threads=threads,
        )
    return predicted, train_e, test_e, source


def _training_ate(
    assignment: BinaryArray, outcome: FloatArray, weights: FloatArray, *,
    known: bool, binary: bool, confidence: float,
) -> float:
    if known:
        return float(outcome[assignment == 1].mean() - outcome[assignment == 0].mean())
    return hajek_ate(assignment, outcome, weights, binary=binary, confidence=confidence).value


def fit_baseline_scores(
    training: ObservedData, features: pd.DataFrame, *, binary: bool, config: BaselineConfig,
) -> tuple[dict[str, ArmPredictions], float]:
    """Reuse conventional response fits and training ATE for scoring covariates only."""
    assignment = validate_assignment(training.treatment)
    outcome = validate_outcomes(training.outcome, len(assignment), binary=binary)
    model_stream = np.random.SeedSequence([config.seed, 1]).spawn(2)[0]
    model_seed = int(model_stream.generate_state(1)[0] % (2**31 - 1))
    predicted, train_e, _, source = _fit_baseline_models(
        training, features, assignment, outcome, binary=binary, model_seed=model_seed,
        threads=config.threads, evaluation_probability=training.randomized_propensity,
    )
    known = source == "known_randomization"
    weights = inverse_probability_weights(assignment, train_e, clip=None if known else config.propensity_clip)
    return predicted, _training_ate(
        assignment, outcome, weights, known=known, binary=binary, confidence=config.confidence,
    )


def _rank(scores: FloatArray, tie_order: NDArray[np.int64]) -> NDArray[np.int64]:
    return np.lexsort((tie_order, -scores))


def _policy_results(
    score_orders: dict[str, NDArray[np.int64]],
    config: BaselineConfig,
    ipw_scores: FloatArray,
    true_cate: FloatArray | None,
) -> list[PolicyResult]:
    n = len(ipw_scores)
    results = []
    for fraction in config.budget_fractions:
        capacity = int(Decimal(str(fraction)) * n)
        for name, order in score_orders.items():
            if name == "treat_all" and capacity < n:
                results.append(PolicyResult(name, fraction, capacity, "infeasible"))
                continue
            selected = np.sort(order[:capacity]).astype("<i8", copy=False)
            results.append(PolicyResult(
                name, fraction, capacity, "evaluated", len(selected), len(selected) / n,
                float(ipw_scores[selected].sum() / n),
                float(true_cate[selected].sum() / n) if true_cate is not None else None,
                sha256(selected.tobytes()).hexdigest(),
            ))
    return results


def compare_baselines(
    training: ObservedData,
    test: ObservedData,
    *,
    binary: bool,
    config: BaselineConfig,
    true_cate: FloatArray | None = None,
) -> BaselineReport:
    """Fit only on training data and compare policies on one independent test cohort."""
    t_train = validate_assignment(training.treatment)
    t_test = validate_assignment(test.treatment)
    y_train = validate_outcomes(training.outcome, len(t_train), binary=binary)
    y_test = validate_outcomes(test.outcome, len(t_test), binary=binary)
    if len(test.features) != len(t_test):
        raise ValueError("Training and test features must have the same unique columns and match assignment")
    model_stream, policy_stream = np.random.SeedSequence([config.seed, 1]).spawn(2)
    model_seed = int(model_stream.generate_state(1)[0] % (2**31 - 1))
    predicted, train_e, test_e, propensity_source = _fit_baseline_models(
        training, test.features, t_train, y_train, binary=binary, model_seed=model_seed,
        threads=config.threads, evaluation_probability=test.randomized_propensity,
    )

    known_design = propensity_source == "known_randomization"
    clip = None if known_design else config.propensity_clip
    train_weights = inverse_probability_weights(t_train, train_e, clip=clip)
    test_weights = inverse_probability_weights(t_test, test_e, clip=clip)
    training_ate = _training_ate(
        t_train, y_train, train_weights, known=known_design, binary=binary, confidence=config.confidence,
    )

    n = len(t_test)
    if true_cate is not None:
        true_cate = validate_outcomes(true_cate, n, binary=False)
    permutation = np.random.default_rng(policy_stream).permutation(n)
    tie_order = np.argsort(permutation)
    orders = {
        "no_treatment": np.empty(0, dtype=np.int64),
        "random": permutation,
        "treat_all": np.arange(n),
        "constant_ate": permutation if training_ate > 0 else np.empty(0, dtype=np.int64),
    }
    accuracy = {}
    for name, prediction in predicted.items():
        factual = np.where(t_test == 1, prediction.treated, prediction.control)
        accuracy[name] = {"fit_status": prediction.fit_status, **prediction_metrics(y_test, factual, binary=binary)}
        orders[f"{name}/baseline_response"] = _rank(prediction.control, tie_order)
        orders[f"{name}/treated_response"] = _rank(prediction.treated, tie_order)

    ipw_scores = (2 * t_test - 1) * test_weights * y_test
    control, treated = outcome_by_arm(t_test, y_test, binary=binary, confidence=config.confidence)
    crude = difference_in_means(t_test, y_test, binary=binary, confidence=config.confidence)
    effect = crude if known_design else hajek_ate(
        t_test, y_test, test_weights, binary=binary, confidence=config.confidence,
    )
    return BaselineReport(
        config=config,
        model_seed=model_seed,
        model_settings={
            "logistic": LOGISTIC_SETTINGS, "ridge": RIDGE_SETTINGS,
            "random_forest": FOREST_SETTINGS, "lightgbm": BOOSTING_SETTINGS,
        },
        training_rows=len(t_train),
        test_rows=n,
        binary_outcome=binary,
        propensity_source=propensity_source,
        causal_evaluation_basis="randomized_independent_assignment" if known_design
        else "assumes_exchangeability_overlap_and_adequate_propensity_model",
        diagnostics=BaselineDiagnostics(
            outcome_by_assignment={"control": control, "treated": treated},
            unadjusted_difference=crude,
            ate_estimate=effect,
            overlap=overlap(t_test, test_e, clip=clip),
            balance=covariate_balance(test.features, t_test, test_weights),
            true_ate=float(true_cate.mean()) if true_cate is not None else None,
        ),
        training_ate_for_allocation=float(training_ate),
        prediction_metrics=accuracy,
        policy_metrics=_policy_results(orders, config, ipw_scores, true_cate),
    )
