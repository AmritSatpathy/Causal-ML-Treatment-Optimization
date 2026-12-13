"""IPW and DR evaluation scores for independently held-out treatment decisions."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from ..data.preprocessing import make_frame_preprocessor
from ..data.types import FloatArray, ObservedData
from ..diagnostics.balance import effective_sample_size, inverse_probability_weights
from ..diagnostics.effects import Interval, validate_assignment, validate_confidence, validate_outcomes
from ..estimators.orthogonal import dr_pseudo_outcome
from ..estimators.outcome import fit_mean_model, model_frame, predict_mean

ScoreMethod = Literal["ipw", "dr"]
ContrastMethod = Literal["ipw", "snipw", "dr"]
CONTRAST_METHODS: tuple[ContrastMethod, ...] = ("ipw", "snipw", "dr")


@dataclass(frozen=True, slots=True)
class HeldoutScores:
    control_ipw: FloatArray
    incremental_ipw: FloatArray
    control_dr: FloatArray
    incremental_dr: FloatArray
    propensity_source: str
    clipped_rows: int
    control_weights: FloatArray | None = None
    treated_weights: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class ValueEstimate:
    value: float
    interval: Interval | None


@dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    treated: int
    absolute: ValueEstimate
    incremental: ValueEstimate


@dataclass(frozen=True, slots=True)
class PairedPolicyValue:
    """Difference in value per eligible row and matching diagnostics for both policies."""

    estimate: ValueEstimate | None
    policy_ess: float | None
    reference_ess: float | None
    status: Literal["estimated", "zero_matching_weight"] = "estimated"


def make_evaluation_scores(
    treatment: ArrayLike, outcome: ArrayLike, propensity: ArrayLike,
    control_outcome: ArrayLike, treated_outcome: ArrayLike,
    *, clip: float | None = None, propensity_source: str = "supplied",
) -> HeldoutScores:
    """Construct the control potential-outcome and treatment-minus-control scores."""
    assigned = validate_assignment(treatment)
    n = len(assigned)
    observed = validate_outcomes(outcome, n, binary=False)
    control = validate_outcomes(control_outcome, n, binary=False)
    treated = validate_outcomes(treated_outcome, n, binary=False)
    raw = np.asarray(propensity, dtype=np.float64)
    if raw.ndim == 0:
        raw = np.full(n, raw.item())
    weights = inverse_probability_weights(assigned, raw, clip=clip)
    used = np.clip(raw, clip, 1 - clip) if clip is not None else raw
    factual_ipw = observed * weights
    return HeldoutScores(
        control_ipw=np.where(assigned == 0, factual_ipw, 0),
        incremental_ipw=(2 * assigned - 1) * factual_ipw,
        control_dr=control + np.where(assigned == 0, weights * (observed - control), 0),
        incremental_dr=dr_pseudo_outcome(assigned, observed, control, treated, used),
        propensity_source=propensity_source,
        clipped_rows=int(np.count_nonzero(used != raw)),
        control_weights=np.where(assigned == 0, weights, 0),
        treated_weights=np.where(assigned == 1, weights, 0),
    )


def fit_heldout_scores(
    training: ObservedData, evaluation: ObservedData, *, binary: bool, seed: int = 0, threads: int = 1,
    propensity_clip: float | None = 0.01,
) -> HeldoutScores:
    """Fit a single evaluation nuisance set on training rows for all evaluated policies."""
    assignment = validate_assignment(training.treatment)
    observed = validate_outcomes(training.outcome, len(assignment), binary=binary)
    if (
        len(training.features) != len(assignment) or len(evaluation.features) != len(evaluation.treatment)
        or not training.features.columns.is_unique or not training.features.columns.equals(evaluation.features.columns)
    ):
        raise ValueError("Training and evaluation covariates must be row-aligned with identical columns")
    validate_outcomes(evaluation.outcome, len(evaluation.treatment), binary=binary)
    if (training.randomized_propensity is None) != (evaluation.randomized_propensity is None):
        raise ValueError("Training and evaluation must agree on whether assignment probabilities are known")

    transformer = make_frame_preprocessor(training.features)
    with threadpool_limits(limits=threads):
        design = model_frame(transformer.fit_transform(training.features))
        holdout = model_frame(transformer.transform(evaluation.features))
        means = []
        for arm in (0, 1):
            mask = assignment == arm
            model = fit_mean_model(
                design.loc[mask], observed[mask], "linear", binary=binary, seed=seed, threads=threads,
            )
            means.append(predict_mean(model, holdout, binary=binary))
        known = evaluation.randomized_propensity
        if known is None:
            model = fit_mean_model(design, assignment, "linear", binary=True, seed=seed, threads=threads)
            probability = predict_mean(model, holdout, binary=True)
            source, clip = "train_fitted_logistic", propensity_clip
        else:
            probability = known
            source, clip = "known_randomization", None
    return make_evaluation_scores(
        evaluation.treatment, evaluation.outcome, probability, *means, clip=clip, propensity_source=source,
    )


def validate_decisions(decisions: ArrayLike, n: int) -> NDArray[np.bool_]:
    selected = np.asarray(decisions)
    if selected.shape != (n,) or not np.isin(selected, (0, 1)).all():
        raise ValueError("Decisions must be row-aligned and binary")
    return selected.astype(bool, copy=False)


def value_estimate(scores: FloatArray, *, confidence: float | None) -> ValueEstimate:
    """Normal interval for fixed decisions and nuisances under independent evaluation units."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Scores must be a nonempty finite vector")
    value = float(scores.mean())
    if confidence is None:
        return ValueEstimate(value, None)
    validate_confidence(confidence)
    if len(scores) < 2 or np.ptp(scores) == 0:
        return ValueEstimate(value, None)
    radius = float(norm.isf((1 - confidence) / 2) * scores.std(ddof=1) / np.sqrt(len(scores)))
    return ValueEstimate(value, Interval(value - radius, value + radius))


def evaluate_policy(
    scores: HeldoutScores, decisions: ArrayLike, *, method: ScoreMethod, confidence: float | None = 0.95,
) -> PolicyEvaluation:
    """Estimate absolute value and paired incremental value relative to treat-none."""
    if method == "ipw":
        control, effect = scores.control_ipw, scores.incremental_ipw
    elif method == "dr":
        control, effect = scores.control_dr, scores.incremental_dr
    else:
        raise ValueError("method must be ipw or dr")
    selected = validate_decisions(decisions, len(effect))
    increment = selected * effect
    estimate = value_estimate(increment, confidence=confidence)
    if not np.any(selected) and confidence is not None:
        estimate = ValueEstimate(0.0, Interval(0.0, 0.0))
    return PolicyEvaluation(
        int(selected.sum()), value_estimate(control + increment, confidence=confidence), estimate,
    )


def _row_amount(values: ArrayLike, n: int, name: str) -> FloatArray:
    amount = np.asarray(values, dtype=np.float64)
    if amount.shape not in ((), (n,)) or not np.isfinite(amount).all() or np.any(amount < 0):
        raise ValueError(f"{name} must be finite, nonnegative and scalar or row-aligned")
    return np.broadcast_to(amount, (n,))


def _matched_ess(weights: FloatArray) -> float:
    positive = weights[weights > 0]
    return effective_sample_size(positive) if len(positive) else 0.0


def _normalized_value(numerator: FloatArray, weights: FloatArray) -> tuple[float, FloatArray]:
    mean_weight = float(weights.mean())
    value = float(numerator.mean() / mean_weight)
    return value, (numerator - weights * value) / mean_weight


def evaluate_policy_contrast(
    scores: HeldoutScores, decisions: ArrayLike, reference: ArrayLike, *, method: ContrastMethod,
    conversion_values: ArrayLike = 1.0, costs: ArrayLike = 0.0, confidence: float | None = None,
) -> PairedPolicyValue:
    """Compare two fixed policies on the same cohort, optionally in net-value units.

    Request the asymptotic conditional interval only with independent outcomes
    and assignment across rows and known propensities. It conditions on the
    full covariate cohort, its decisions and externally fitted nuisances.
    """
    n = len(scores.incremental_ipw)
    selected = validate_decisions(decisions, n)
    comparator = validate_decisions(reference, n)
    values = _row_amount(conversion_values, n, "conversion_values")
    cost = _row_amount(costs, n, "costs")
    difference = selected.astype(np.int8) - comparator
    spend_difference = float(np.mean(difference * cost))
    if confidence is not None:
        validate_confidence(confidence)

    policy_weights, reference_weights = None, None
    policy_ess, reference_ess = None, None
    if scores.control_weights is not None and scores.treated_weights is not None:
        policy_weights = np.where(selected, scores.treated_weights, scores.control_weights)
        reference_weights = np.where(comparator, scores.treated_weights, scores.control_weights)
        policy_ess, reference_ess = _matched_ess(policy_weights), _matched_ess(reference_weights)

    if method == "snipw":
        if policy_weights is None or reference_weights is None:
            raise ValueError("Self-normalized IPW requires matching weights from make_evaluation_scores")
        if policy_ess == 0 or reference_ess == 0:
            return PairedPolicyValue(None, policy_ess, reference_ess, "zero_matching_weight")
        control = scores.control_ipw * values
        increment = scores.incremental_ipw * values
        value, influence = _normalized_value(control + selected * increment, policy_weights)
        ref_value, ref_influence = _normalized_value(control + comparator * increment, reference_weights)
        point = value - ref_value - spend_difference
        rows = influence - ref_influence
    elif method in ("ipw", "dr"):
        effect = scores.incremental_ipw if method == "ipw" else scores.incremental_dr
        rows = difference * values * effect
        point = float(rows.mean()) - spend_difference
    else:
        raise ValueError("method must be ipw, snipw or dr")

    centered = value_estimate(rows, confidence=confidence)
    interval = None
    if centered.interval is not None:
        shift = point - centered.value
        interval = Interval(centered.interval.lower + shift, centered.interval.upper + shift)
    if confidence is not None and not difference.any():
        interval = Interval(0.0, 0.0)
    return PairedPolicyValue(ValueEstimate(point, interval), policy_ess, reference_ess)
