"""Budgeted uncertainty scores and validation-only spread-penalty selection."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike

from ..data.types import FloatArray
from .allocation import AllocationResult, Objective, allocate, treatment_scores

DEFAULT_PENALTIES = (0.0, 0.25, 0.5, 1.0, 2.0)


@dataclass(frozen=True, slots=True)
class BatchBudget:
    budget: float
    max_fraction: float = 1.0
    costs: ArrayLike = 1.0
    conversion_values: ArrayLike = 1.0

    def select(self, scores: ArrayLike, *, seed: int) -> AllocationResult:
        return allocate(scores, budget=self.budget, max_fraction=self.max_fraction, costs=self.costs, seed=seed)

    def score(self, effects: ArrayLike, *, objective: Objective) -> FloatArray:
        return treatment_scores(effects, objective=objective, costs=self.costs, conversion_values=self.conversion_values)


@dataclass(frozen=True, slots=True)
class PenaltyTrial:
    penalty: float
    validation_dr_value: float
    treated: int
    spend: float


@dataclass(frozen=True, slots=True)
class PenaltySelection:
    penalty: float
    trials: tuple[PenaltyTrial, ...]


def penalized_effect(point: ArrayLike, spread: ArrayLike, penalty: float) -> FloatArray:
    """Subtract training-refit spread from the full-fit treatment effect."""
    point = np.asarray(point, dtype=np.float64)
    spread = np.asarray(spread, dtype=np.float64)
    if not isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")
    if (
        point.ndim != 1 or not len(point) or spread.shape != point.shape or not np.isfinite(point).all()
        or not np.isfinite(spread).all() or np.any(spread < 0)
    ):
        raise ValueError("Point effects and nonnegative spreads must be finite and row-aligned")
    with np.errstate(over="ignore", invalid="ignore"):
        adjusted = point - penalty * spread
    if not np.isfinite(adjusted).all():
        raise ValueError("Penalized effects must be finite")
    return adjusted


def select_penalty(
    validation_point: ArrayLike, validation_spread: ArrayLike, validation_dr_effect: ArrayLike, *,
    budget: BatchBudget, objective: Objective, seed: int, penalties: Sequence[float] = DEFAULT_PENALTIES,
) -> PenaltySelection:
    """Maximize validation DR value, with smaller penalties winning exact ties."""
    if not penalties or 0 not in penalties or len(set(penalties)) != len(penalties):
        raise ValueError("penalties must contain zero and have distinct values")
    reward = budget.score(validation_dr_effect, objective=objective)
    if reward.shape != np.shape(validation_point):
        raise ValueError("Validation DR effects and predictions must be row-aligned")
    trials = []
    for penalty in sorted(penalties):
        effect = penalized_effect(validation_point, validation_spread, penalty)
        allocation = budget.select(budget.score(effect, objective=objective), seed=seed)
        value = float(np.mean(np.where(allocation.selected, reward, 0)))
        trials.append(PenaltyTrial(penalty, value, allocation.count, allocation.spend))
    best = max(trials, key=lambda trial: trial.validation_dr_value)
    return PenaltySelection(best.penalty, tuple(trials))
