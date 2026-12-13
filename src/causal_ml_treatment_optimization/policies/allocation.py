"""Optimize a batch allocation from treatment scores and known resource constraints."""

from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite, lcm
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from ..data.types import FloatArray

Objective = Literal["outcome", "net_value"]
Method = Literal["auto", "greedy", "integer"]


@dataclass(frozen=True, slots=True)
class AllocationResult:
    """Row-aligned decisions and totals in the supplied cost and objective units."""

    selected: NDArray[np.bool_]
    spend: float
    objective_value: float
    method: Literal["top_k", "greedy", "integer"]
    fractional_upper_bound: float | None = None

    @property
    def count(self) -> int:
        return int(np.count_nonzero(self.selected))


def _vector(values: ArrayLike, name: str) -> FloatArray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite one-dimensional vector")
    return vector


def _nonnegative(values: ArrayLike, n: int, name: str) -> FloatArray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape not in ((), (n,)) or not np.isfinite(vector).all() or np.any(vector < 0):
        raise ValueError(f"{name} must be a nonnegative finite scalar or a vector aligned with the rows")
    return np.broadcast_to(vector, (n,))


def treatment_scores(
    effects: ArrayLike, *, objective: Objective = "outcome", costs: ArrayLike = 1.0,
    conversion_values: ArrayLike = 1.0,
) -> FloatArray:
    """Form incremental outcome or net-value scores from point or adjusted effects."""
    effects = _vector(effects, "effects")
    costs = _nonnegative(costs, len(effects), "costs")
    values = _nonnegative(conversion_values, len(effects), "conversion_values")
    if objective == "outcome":
        return effects
    if objective == "net_value":
        with np.errstate(over="ignore", invalid="ignore"):
            return _vector(values * effects - costs, "net-value scores")
    raise ValueError("objective must be outcome or net_value")


def _quantity(value: float) -> Fraction:
    # Count and budget arithmetic use each input's decimal representation.
    return Fraction(str(float(value)))


def _greedy(
    scores: FloatArray, costs: FloatArray, budget: Fraction, capacity: int,
) -> NDArray[np.int64]:
    # Log ratios preserve density order without overflowing for very small costs.
    log_density = np.full(len(costs), np.inf)
    paid = costs > 0
    log_density[paid] = np.log(scores[paid]) - np.log(costs[paid])
    order = np.lexsort((-scores, -log_density))
    chosen = []
    spend = Fraction(0)
    for row in order:
        new_spend = spend + _quantity(costs[row])
        if new_spend <= budget:
            chosen.append(row)
            spend = new_spend
            if len(chosen) == capacity:
                break
    return np.asarray(chosen, dtype=np.int64)


def _constraints(
    costs: FloatArray, budget: Fraction, capacity: int, *, integer: bool,
) -> tuple[FloatArray, FloatArray]:
    coverage = np.ones((1, len(costs)))
    if not budget:
        return coverage, np.array([capacity], dtype=np.float64)
    if integer:
        # Integer cost units separate feasible and infeasible totals by at least
        # one unit. A budget between units can be floored for binary decisions.
        quantities = [_quantity(cost) for cost in costs]
        units = lcm(*(cost.denominator for cost in quantities))
        limit = budget * units
        if limit <= 10**12:
            spend = np.array([int(cost * units) for cost in quantities], dtype=np.float64)
            return np.vstack((spend, coverage)), np.array([int(limit), capacity], dtype=np.float64)
    return np.vstack((costs / float(budget) * 1_000, coverage)), np.array([1_000.0, capacity])


def _integer(scores: FloatArray, resources: FloatArray, limits: FloatArray) -> NDArray[np.int64]:
    # Scale the largest score to 1,000 to keep HiGHS tolerances in sensible units.
    scaled_scores = scores / scores.max() * 1_000
    result = milp(
        -scaled_scores, integrality=np.ones(len(scores), dtype=np.int8), bounds=Bounds(0, 1),
        constraints=LinearConstraint(resources, ub=limits), options={"mip_rel_gap": 0.0},
    )
    if result.status != 0 or result.x is None:
        raise RuntimeError(f"Integer allocation did not reach optimal status: {result.message}")
    rounded = np.rint(result.x)
    if (
        result.x.shape != scores.shape or not np.isfinite(result.x).all()
        or np.any(np.abs(result.x - rounded) > 1e-6) or np.any((rounded < 0) | (rounded > 1))
    ):
        raise RuntimeError("Integer allocation returned an invalid binary solution")
    return np.flatnonzero(rounded)


def _fractional_bound(scores: FloatArray, resources: FloatArray, limits: FloatArray) -> float:
    scaled_scores = scores / scores.max()
    result = linprog(-scaled_scores, A_ub=resources, b_ub=limits, bounds=(0, 1), method="highs")
    if result.status != 0:
        raise RuntimeError(f"Allocation relaxation did not reach optimal status: {result.message}")
    # Any nonnegative resource prices give an upper bound after adding the
    # residual positive utility each row could contribute under its [0, 1] bound.
    prices = np.maximum(-result.ineqlin.marginals, 0) * scores.max()
    residual = np.maximum(scores - prices @ resources, 0)
    return fsum(prices * limits) + fsum(residual)


def allocate(
    scores: ArrayLike, *, budget: float, costs: ArrayLike = 1.0, max_fraction: float = 1.0,
    eligible: ArrayLike | None = None, method: Method = "auto", seed: int = 0,
    bound: bool = False,
) -> AllocationResult:
    """Maximize supplied scores with at-most spend and coverage constraints.

    ``eligible`` can enforce a precomputed hard decision-risk screen. The coverage
    denominator is the entire input cohort. Only positive scores can be selected.
    ``auto`` uses exact top-k for uniform candidate costs and MILP otherwise.
    Request ``bound`` for a fractional upper bound on the same objective.
    """
    scores = _vector(scores, "scores")
    n = len(scores)
    costs = _nonnegative(costs, n, "costs")
    if not isfinite(budget) or budget < 0:
        raise ValueError("budget must be finite and nonnegative")
    if not isfinite(max_fraction) or not 0 <= max_fraction <= 1:
        raise ValueError("max_fraction must be in [0, 1]")
    if method not in ("auto", "greedy", "integer"):
        raise ValueError("method must be auto, greedy or integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    allowed = np.ones(n, dtype=bool) if eligible is None else np.asarray(eligible)
    if allowed.shape != (n,) or allowed.dtype.kind != "b":
        raise ValueError("eligible must be a boolean vector aligned with the rows")

    candidates = np.flatnonzero(allowed & (scores > 0) & (costs <= budget))
    candidates = candidates[np.random.default_rng(seed).permutation(len(candidates))]
    utility = scores[candidates]
    cost = costs[candidates]
    capacity = min(int(_quantity(max_fraction) * n), len(candidates))
    money = _quantity(budget)
    uniform = len(cost) == 0 or bool(np.all(cost == cost[0]))
    if method == "auto":
        actual_method = "top_k" if uniform else "integer"
    else:
        actual_method = method

    chosen = np.empty(0, dtype=np.int64)
    upper = 0.0 if bound else None
    if capacity:
        if actual_method == "top_k":
            unit_cost = _quantity(cost[0])
            count = min(capacity, money // unit_cost) if unit_cost else capacity
            chosen = np.argsort(-utility, kind="stable")[:count]
        elif actual_method == "greedy":
            chosen = _greedy(utility, cost, money, capacity)
        else:
            resources, limits = _constraints(cost, money, capacity, integer=True)
            chosen = _integer(utility, resources, limits)
        if bound:
            resources, limits = _constraints(cost, money, capacity, integer=False)
            upper = _fractional_bound(utility, resources, limits)

    selected = np.zeros(n, dtype=bool)
    selected[candidates[chosen]] = True
    spend = sum((_quantity(value) for value in cost[chosen]), Fraction(0))
    if spend > money or len(chosen) > capacity:
        raise RuntimeError("Allocation failed the budget or coverage feasibility check")
    value = fsum(utility[chosen])
    if upper is not None:
        # Guard the reported bound against roundoff at an integral LP optimum.
        upper = max(upper, value)
    return AllocationResult(selected, float(spend), value, actual_method, upper)
