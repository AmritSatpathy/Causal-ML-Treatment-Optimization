"""Independent-arm summaries and average treatment effect estimators."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm, t

from ..data.types import BinaryArray, FloatArray


@dataclass(frozen=True, slots=True)
class Interval:
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class Estimate:
    value: float
    interval: Interval | None
    standard_error: float | None
    method: str


@dataclass(frozen=True, slots=True)
class ArmOutcome:
    count: int
    fraction: float
    mean: Estimate
    standard_deviation: float | None
    quantiles: tuple[float, ...]
    events: int | None


def validate_assignment(treatment: ArrayLike) -> BinaryArray:
    values = np.asarray(treatment)
    if values.ndim != 1 or not np.isin(values, (0, 1)).all():
        raise ValueError("Assignment must be a one-dimensional binary vector")
    if np.unique(values).size != 2:
        raise ValueError("Both assignment arms are required")
    return values.astype(np.int8, copy=False)


def validate_outcomes(outcome: ArrayLike, size: int, *, binary: bool) -> FloatArray:
    values = np.asarray(outcome, dtype=np.float64)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError("Outcomes must be finite and aligned with assignment")
    if binary and not np.isin(values, (0, 1)).all():
        raise ValueError("Binary outcomes must be 0 or 1")
    return values


def validate_confidence(confidence: float) -> None:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")


def _centered_interval(center: float, radius: float) -> Interval:
    return Interval(center - radius, center + radius)


def _wilson(events: int, count: int, z: float) -> Interval:
    rate = events / count
    denominator = 1 + z**2 / count
    center = (rate + z**2 / (2 * count)) / denominator
    radius = z * np.sqrt(rate * (1 - rate) / count + z**2 / (4 * count**2)) / denominator
    return Interval(max(0.0, min(rate, center - float(radius))),
                    min(1.0, max(rate, center + float(radius))))


def outcome_by_arm(
    treatment: ArrayLike, outcome: ArrayLike, *, binary: bool, confidence: float = 0.95,
) -> tuple[ArmOutcome, ArmOutcome]:
    """Return control and treatment summaries with independent-unit intervals."""
    assignment = validate_assignment(treatment)
    values = validate_outcomes(outcome, len(assignment), binary=binary)
    validate_confidence(confidence)
    z = float(norm.isf((1 - confidence) / 2))
    arms = []
    for arm in (0, 1):
        observed = values[assignment == arm]
        n = len(observed)
        mean = float(observed.mean())
        std = float(observed.std(ddof=1)) if n > 1 else None
        se = std / np.sqrt(n) if std is not None else None
        interval = None
        if binary:
            interval = _wilson(int(observed.sum()), n, z)
        elif se is not None:
            interval = _centered_interval(mean, float(t.isf((1 - confidence) / 2, n - 1) * se))
        arms.append(ArmOutcome(
            n, n / len(values), Estimate(mean, interval, float(se) if se is not None else None,
                                         "wilson" if binary else "student_t"),
            std, tuple(map(float, np.quantile(observed, [0, 0.25, 0.5, 0.75, 1]))),
            int(observed.sum()) if binary else None,
        ))
    return arms[0], arms[1]


def difference_in_means(
    treatment: ArrayLike, outcome: ArrayLike, *, binary: bool, confidence: float = 0.95,
) -> Estimate:
    """Unadjusted treatment-minus-control contrast with Newcombe or Welch intervals."""
    control, treated = outcome_by_arm(treatment, outcome, binary=binary, confidence=confidence)
    mean_0, mean_1 = control.mean.value, treated.mean.value
    difference = mean_1 - mean_0
    interval_0, interval_1 = control.mean.interval, treated.mean.interval

    if binary:
        assert interval_0 is not None and interval_1 is not None
        lower = difference - np.hypot(mean_1 - interval_1.lower, interval_0.upper - mean_0)
        upper = difference + np.hypot(interval_1.upper - mean_1, mean_0 - interval_0.lower)
        return Estimate(difference, Interval(float(lower), float(upper)), None, "newcombe_wilson")

    se_0, se_1 = control.mean.standard_error, treated.mean.standard_error
    if se_0 is None or se_1 is None:
        return Estimate(difference, None, None, "welch_t")
    variance_0, variance_1 = se_0**2, se_1**2
    variance = variance_0 + variance_1
    if variance == 0:
        return Estimate(difference, Interval(difference, difference), 0.0, "welch_t")
    dof = 1 / ((variance_0 / variance)**2 / (control.count - 1)
               + (variance_1 / variance)**2 / (treated.count - 1))
    se = float(np.sqrt(variance))
    radius = float(t.isf((1 - confidence) / 2, dof)) * se
    return Estimate(difference, _centered_interval(difference, radius), se, "welch_t")


def validate_weights(weights: ArrayLike, size: int) -> FloatArray:
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (size,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Weights must be positive, finite, and aligned with assignment")
    return values


def hajek_ate(
    treatment: ArrayLike, outcome: ArrayLike, weights: ArrayLike,
    *, binary: bool = False, confidence: float = 0.95,
) -> Estimate:
    """Difference of normalized IPW means with a fixed-weight normal interval."""
    assignment = validate_assignment(treatment)
    values = validate_outcomes(outcome, len(assignment), binary=binary)
    weights = validate_weights(weights, len(assignment))
    validate_confidence(confidence)
    score = np.zeros_like(values)
    means = []
    usable_variance = True
    for arm in (0, 1):
        mask = assignment == arm
        sample = values[mask]
        scaled = weights[mask] / weights[mask].max()
        relative = scaled / scaled.sum()
        mean = float(relative @ sample)
        score[mask] = (2 * arm - 1) * len(values) * relative * (sample - mean)
        if len(sample) < 2 or (binary and np.unique(sample).size < 2):
            usable_variance = False
        means.append(mean)
    difference = means[1] - means[0]
    if not usable_variance:
        return Estimate(difference, None, None, "hajek_normal_fixed_nuisance")
    se = float(score.std(ddof=1) / np.sqrt(len(values)))
    radius = float(norm.isf((1 - confidence) / 2)) * se
    return Estimate(difference, _centered_interval(difference, radius), se, "hajek_normal_fixed_nuisance")
