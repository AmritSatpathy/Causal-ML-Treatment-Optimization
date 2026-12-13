"""Synthetic CATE errors and held-out ranking/calibration conventions."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import spearmanr

from ..data.synthetic import SyntheticTruth
from ..data.types import FloatArray
from ..diagnostics.effects import validate_outcomes
from .value import ValueEstimate, validate_decisions, value_estimate


@dataclass(frozen=True, slots=True)
class CATEMetrics:
    mse: float
    pehe: float
    mae: float
    signed_ate_error: float
    absolute_ate_error: float
    spearman: float | None
    sign_accuracy: float


@dataclass(frozen=True, slots=True)
class GainCurve:
    fraction: FloatArray
    gain: FloatArray
    qini: FloatArray
    auuc: float
    qini_coefficient: float


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    count: int
    lowest_prediction: float
    highest_prediction: float
    mean_prediction: float
    observed_effect: ValueEstimate


def _synthetic_cate(truth: SyntheticTruth) -> FloatArray:
    if not isinstance(truth, SyntheticTruth):
        raise TypeError("Oracle metrics require SyntheticTruth")
    if truth.cate.ndim != 1 or len(truth.cate) == 0 or not np.isfinite(truth.cate).all():
        raise ValueError("Synthetic CATE must be a nonempty finite vector")
    return truth.cate


def cate_metrics(truth: SyntheticTruth, prediction: ArrayLike, *, zero_tolerance: float = 1e-12) -> CATEMetrics:
    """Compare fixed predictions to synthetic CATE. PEHE uses the root convention."""
    if not np.isfinite(zero_tolerance) or zero_tolerance < 0:
        raise ValueError("zero_tolerance must be finite and nonnegative")
    cate = _synthetic_cate(truth)
    predicted = validate_outcomes(prediction, len(cate), binary=False)
    error = predicted - cate
    mse, ate_error = float(np.mean(error**2)), float(error.mean())
    rank = None
    if np.ptp(predicted) > 0 and np.ptp(cate) > 0:
        rank = float(spearmanr(predicted, cate).statistic)
    observed_sign = np.where(np.abs(cate) <= zero_tolerance, 0, np.sign(cate))
    predicted_sign = np.where(np.abs(predicted) <= zero_tolerance, 0, np.sign(predicted))
    return CATEMetrics(
        mse, float(np.sqrt(mse)), float(np.mean(np.abs(error))), ate_error, abs(ate_error),
        rank, float(np.mean(observed_sign == predicted_sign)),
    )


def uniform_cost_oracle_regret(truth: SyntheticTruth, decisions: ArrayLike, *, capacity: int) -> float:
    """Compare against the exact positive-effect top-k solution for unit treatment costs."""
    cate = _synthetic_cate(truth)
    selected = validate_decisions(decisions, len(cate))
    if type(capacity) is not int or not 0 <= capacity <= len(cate):
        raise ValueError("capacity must be an integer in [0, number of rows]")
    if np.count_nonzero(selected) > capacity:
        raise ValueError("Decisions exceed the oracle's treatment capacity")
    oracle = np.sort(cate[cate > 0])[::-1][:capacity].sum()
    actual = cate[selected].sum()
    return max(0.0, float((oracle - actual) / len(cate)))


def _rank_blocks(prediction: ArrayLike) -> tuple[FloatArray, NDArray[np.int64], NDArray[np.int64]]:
    predicted = np.asarray(prediction, dtype=np.float64)
    if predicted.ndim != 1 or not len(predicted) or not np.isfinite(predicted).all():
        raise ValueError("Prediction must be a nonempty finite vector")
    order = np.argsort(-predicted, kind="stable")
    sorted_prediction = predicted[order]
    starts = np.r_[0, np.flatnonzero(sorted_prediction[1:] != sorted_prediction[:-1]) + 1]
    return sorted_prediction, order, starts


def gain_curve(prediction: ArrayLike, effect_score: ArrayLike) -> GainCurve:
    """Return population-scaled gain and gain centered on the random-policy diagonal."""
    predicted, order, starts = _rank_blocks(prediction)
    n = len(predicted)
    effect = validate_outcomes(effect_score, n, binary=False)
    fraction = np.r_[0, starts[1:], n] / n
    gain = np.r_[0, np.cumsum(np.add.reduceat(effect[order], starts))] / n
    qini = gain - fraction * gain[-1]
    return GainCurve(fraction, gain, qini, float(np.trapezoid(gain, fraction)),
                     float(np.trapezoid(qini, fraction)))


def calibration_bins(
    prediction: ArrayLike, effect_score: ArrayLike, *, bins: int = 5, confidence: float | None = 0.95,
) -> list[CalibrationBin]:
    """Group predictions by descending ranks, assigning each tied block to its midpoint bin."""
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    predicted, order, starts = _rank_blocks(prediction)
    n = len(predicted)
    score = validate_outcomes(effect_score, n, binary=False)[order]
    ends = np.r_[starts[1:], n]
    bin_ids = ((starts + ends) * min(bins, n)) // (2 * n)
    boundaries = np.r_[0, ends[:-1][bin_ids[:-1] != bin_ids[1:]], n]
    return [
        CalibrationBin(
            int(end - begin), float(predicted[end - 1]), float(predicted[begin]), float(predicted[begin:end].mean()),
            value_estimate(score[begin:end], confidence=confidence),
        )
        for begin, end in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
