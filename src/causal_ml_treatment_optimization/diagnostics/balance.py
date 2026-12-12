"""Propensity overlap, inverse weighting, and pretreatment covariate balance."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ..data.types import FloatArray
from .effects import validate_assignment, validate_weights


@dataclass(frozen=True, slots=True)
class PropensityArm:
    rows: int
    minimum: float
    maximum: float
    quantiles: tuple[float, ...]
    histogram: tuple[int, ...]
    low_tail_rows: int
    high_tail_rows: int
    effective_sample_size: float | None
    max_weight: float | None


@dataclass(frozen=True, slots=True)
class Overlap:
    control: PropensityArm
    treated: PropensityArm
    histogram_edges: tuple[float, ...]
    tail_threshold: float
    clipping_threshold: float | None
    clipped_rows: int
    boundary_rows: int
    common_range: tuple[float, float] | None
    outside_common_range: int


@dataclass(frozen=True, slots=True)
class BalanceRow:
    feature: str
    term: str
    control_mean: float | None
    treated_mean: float | None
    smd: float | None
    weighted_smd: float | None


def _propensity_vector(propensity: ArrayLike, size: int) -> FloatArray:
    values = np.asarray(propensity, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(size, values.item())
    if values.shape != (size,) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Propensities must be in [0, 1] and aligned with assignment")
    return values


def _validate_clip(clip: float | None) -> None:
    if clip is not None and not 0 < clip < 0.5:
        raise ValueError("clip must be in (0, 0.5) or None")


def inverse_probability_weights(
    treatment: ArrayLike, propensity: ArrayLike, *, clip: float | None = None,
) -> FloatArray:
    """Use the probability of the actual assignment after optional clipping."""
    assignment = validate_assignment(treatment)
    probabilities = _propensity_vector(propensity, len(assignment))
    _validate_clip(clip)
    if clip is not None:
        probabilities = np.clip(probabilities, clip, 1 - clip)
    if np.any((probabilities == 0) | (probabilities == 1)):
        raise ValueError("Positivity fails for endpoint propensities without clipping")
    return validate_weights(1 / np.where(assignment == 1, probabilities, 1 - probabilities), len(assignment))


def effective_sample_size(weights: ArrayLike) -> float:
    """Return Kish's effective size for a nonempty vector of positive weights."""
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("Expected a nonempty weight vector")
    scaled = validate_weights(values, len(values)) / values.max()
    return float(scaled.sum() ** 2 / (scaled @ scaled))


def overlap(
    treatment: ArrayLike,
    propensity: ArrayLike,
    *,
    tail: float = 0.05,
    clip: float | None = None,
) -> Overlap:
    """Summarize raw scores by arm and ESS for weights actually used."""
    assignment = validate_assignment(treatment)
    probabilities = _propensity_vector(propensity, len(assignment))
    _validate_clip(clip)
    if not 0 < tail < 0.5:
        raise ValueError("tail must be in (0, 0.5)")
    boundary_rows = int(np.count_nonzero((probabilities == 0) | (probabilities == 1)))
    weights = (
        inverse_probability_weights(assignment, probabilities, clip=clip)
        if clip is not None or boundary_rows == 0 else None
    )
    edges = np.linspace(0, 1, 21)
    arms = []
    for arm in (0, 1):
        mask = assignment == arm
        values = probabilities[mask]
        masses = weights[mask] if weights is not None else None
        arms.append(PropensityArm(
            len(values), float(values.min()), float(values.max()),
            tuple(map(float, np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95]))),
            tuple(map(int, np.histogram(values, edges)[0])),
            int(np.count_nonzero(values < tail)), int(np.count_nonzero(values > 1 - tail)),
            effective_sample_size(masses) if masses is not None else None,
            float(masses.max()) if masses is not None else None,
        ))
    low = max(arm.minimum for arm in arms)
    high = min(arm.maximum for arm in arms)
    clipped_rows = int(np.count_nonzero((probabilities < clip) | (probabilities > 1 - clip))) if clip else 0
    return Overlap(
        arms[0], arms[1], tuple(map(float, edges)), tail, clip, clipped_rows, boundary_rows,
        (low, high) if low <= high else None, int(np.count_nonzero((probabilities < low) | (probabilities > high))),
    )


def covariate_balance(
    features: pd.DataFrame, treatment: ArrayLike, weights: ArrayLike | None = None,
) -> list[BalanceRow]:
    """Use one pooled unweighted scale for both raw and weighted mean differences."""
    assignment = validate_assignment(treatment)
    if len(features) != len(assignment) or not features.columns.is_unique:
        raise ValueError("Features must be row-aligned and uniquely named")
    mass = validate_weights(weights, len(assignment)) if weights is not None else None
    rows = []
    for name, column in features.items():
        if pd.api.types.is_numeric_dtype(column.dtype):
            values = column.to_numpy(dtype=np.float64, na_value=np.nan)
            if np.isinf(values).any():
                raise ValueError(f"Feature {name} must be finite where present")
            rows.append(_balance_row(str(name), "numeric", values, assignment, mass))
        else:
            for level in column.dropna().unique():
                values = column.eq(level).fillna(False).to_numpy(dtype=np.float64)
                rows.append(_balance_row(str(name), f"level={level!r}", values, assignment, mass))
        if column.isna().any():
            rows.append(_balance_row(
                str(name), "missing", column.isna().to_numpy(dtype=np.float64), assignment, mass,
            ))
    return rows


def _balance_row(
    feature: str, term: str, values: FloatArray, assignment: ArrayLike, mass: FloatArray | None,
) -> BalanceRow:
    present = ~np.isnan(values)
    ctl = (assignment == 0) & present
    trt = (assignment == 1) & present
    controls, treated = values[ctl], values[trt]
    mean_0 = float(controls.mean()) if len(controls) else None
    mean_1 = float(treated.mean()) if len(treated) else None
    if min(len(controls), len(treated)) < 2:
        return BalanceRow(feature, term, mean_0, mean_1, None, None)
    scale = float(np.sqrt((controls.var(ddof=1) + treated.var(ddof=1)) / 2))
    assert mean_0 is not None and mean_1 is not None
    raw = _standardize(mean_1 - mean_0, scale)
    weighted = None
    if mass is not None:
        mean_difference = np.average(treated, weights=mass[trt]) - np.average(controls, weights=mass[ctl])
        weighted = _standardize(float(mean_difference), scale)
    return BalanceRow(feature, term, mean_0, mean_1, raw, weighted)


def _standardize(difference: float, scale: float) -> float | None:
    if scale == 0:
        return 0.0 if difference == 0 else None
    return difference / scale
