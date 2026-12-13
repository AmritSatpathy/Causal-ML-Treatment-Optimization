"""Effect interval summaries and oracle coverage on synthetic cohorts."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ..data.synthetic import SyntheticTruth
from ..data.types import FloatArray
from ..diagnostics.effects import validate_confidence
from ..estimators.forest import FittedCausalForest

RefitMethod = Literal["bootstrap", "subsample"]
IntervalMethod = Literal["bootstrap", "subsample", "forest"]


@dataclass(frozen=True, slots=True)
class EffectInterval:
    lower: FloatArray
    upper: FloatArray
    level: float
    method: IntervalMethod

    def __post_init__(self) -> None:
        validate_confidence(self.level)
        if self.method not in ("bootstrap", "subsample", "forest"):
            raise ValueError("Unknown effect interval method")
        lower = np.asarray(self.lower, dtype=np.float64)
        upper = np.asarray(self.upper, dtype=np.float64)
        if (
            lower.ndim != 1 or not len(lower) or lower.shape != upper.shape
            or not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower > upper)
        ):
            raise ValueError("Effect intervals must have finite, ordered, row-aligned bounds")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    def interpretation(self) -> str:
        if self.method == "forest":
            return "pointwise_forest_inference"
        return "heuristic_refit_percentiles"


@dataclass(frozen=True, slots=True)
class RefitSummary:
    mean: FloatArray
    spread: FloatArray
    interval: EffectInterval


@dataclass(frozen=True, slots=True)
class CoverageSlice:
    rows: int
    covered: int
    coverage: float | None
    mean_width: float | None


def summarize_effect_draws(draws: ArrayLike, *, level: float, method: RefitMethod) -> RefitSummary:
    """Summarize effect predictions across successful refits at the same evaluation covariates."""
    validate_confidence(level)
    values = np.asarray(draws, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Expected at least two finite draws over a nonempty common evaluation cohort")
    tail = (1 - level) / 2
    lower, upper = np.quantile(values, [tail, 1 - tail], axis=0)
    return RefitSummary(values.mean(axis=0), values.std(axis=0, ddof=1), EffectInterval(lower, upper, level, method))


def forest_interval(
    forest: FittedCausalForest, features: pd.DataFrame, *, level: float = 0.95,
) -> EffectInterval:
    """Wrap the fitted forest's nominal pointwise inference in the common interval format."""
    validate_confidence(level)
    lower, upper = forest.effect_interval(features, alpha=1 - level)
    return EffectInterval(lower, upper, level, "forest")


def synthetic_coverage(
    truth: SyntheticTruth, interval: EffectInterval, *, effect_threshold: float, overlap_threshold: float = 0.1,
) -> dict[str, CoverageSlice]:
    """Measure oracle coverage overall and by true effect and propensity strata."""
    if not isinstance(truth, SyntheticTruth):
        raise TypeError("Coverage evaluation requires SyntheticTruth")
    if not np.isfinite(effect_threshold) or effect_threshold < 0:
        raise ValueError("effect_threshold must be finite and nonnegative")
    if not 0 < overlap_threshold < 0.5:
        raise ValueError("overlap_threshold must be in (0, 0.5)")
    cate, propensity = truth.cate, truth.propensity
    if (
        cate.shape != interval.lower.shape or propensity.shape != cate.shape or not np.isfinite(cate).all()
        or not np.all((propensity >= 0) & (propensity <= 1))
    ):
        raise ValueError("Oracle effects and propensities must be finite and aligned to the interval")
    covered = (interval.lower <= cate) & (cate <= interval.upper)
    widths = interval.upper - interval.lower
    weak = (propensity < overlap_threshold) | (propensity > 1 - overlap_threshold)
    selections = {
        "overall": np.ones(len(cate), dtype=bool),
        "negative_effect": cate < -effect_threshold,
        "near_zero_effect": np.abs(cate) <= effect_threshold,
        "positive_effect": cate > effect_threshold,
        "weak_overlap": weak,
        "adequate_overlap": ~weak,
    }
    result = {}
    for name, mask in selections.items():
        n = int(np.count_nonzero(mask))
        hits = int(np.count_nonzero(covered & mask))
        result[name] = CoverageSlice(n, hits, hits / n if n else None, float(widths[mask].mean()) if n else None)
    return result
