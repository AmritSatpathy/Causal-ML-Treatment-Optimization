import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from causal_ml_treatment_optimization.experiments.allocation import main
from causal_ml_treatment_optimization.policies import allocation
from causal_ml_treatment_optimization.policies.allocation import allocate, treatment_scores


def test_uniform_top_k_uses_decimal_budget_and_coverage_floor() -> None:
    scores = np.array([3, -10, 4, 5, 2, 0, 1])
    result = allocate(scores, costs=0.1, budget=0.3, max_fraction=0.57)
    assert result.method == "top_k"
    np.testing.assert_array_equal(result.selected, [True, False, True, True, False, False, False])
    assert result.spend == 0.3
    assert result.count == 3
    assert result.objective_value == 12
    assert allocate(scores, costs=0.1, budget=0.299, max_fraction=1).count == 2
    assert allocate(np.ones(100), budget=100, max_fraction=0.29).count == 29


@pytest.mark.parametrize("method", ["auto", "greedy", "integer"])
def test_zero_budget_and_free_treatments_obey_coverage_and_sign(method: allocation.Method) -> None:
    scores = [0.5, 20, -1, 3, 0, 100]
    costs = [0, 1, 0, 0, 0, 1e-300]
    result = allocate(scores, costs=costs, budget=0, max_fraction=0.3, method=method, bound=True)
    np.testing.assert_array_equal(result.selected, [False, False, False, True, False, False])
    assert result.spend == 0
    assert result.objective_value == 3
    assert result.fractional_upper_bound == pytest.approx(3)
    assert allocate(scores, costs=costs, budget=100, max_fraction=0, method=method).count == 0
    assert allocate([-1, 0], costs=0, budget=1, method=method).count == 0


def test_outcome_and_net_scores_can_select_different_rows() -> None:
    effects = [0.5, 0.3, -0.1, 0.25, 0.4]
    costs = [0.5, 2, 0, 1, 0.5]
    values = [1, 10, 10, 8, 1]
    net = treatment_scores(effects, objective="net_value", costs=costs, conversion_values=values)
    np.testing.assert_allclose(net, [0, 1, -1, 1, -0.1])
    outcome = treatment_scores(effects, objective="outcome", costs=costs, conversion_values=values)
    np.testing.assert_array_equal(outcome, effects)
    net_result = allocate(net, costs=costs, budget=3)
    np.testing.assert_array_equal(net_result.selected, [False, True, False, True, False])
    outcome_result = allocate(outcome, costs=costs, budget=3)
    np.testing.assert_array_equal(outcome_result.selected, [True, True, False, False, True])


def test_eligibility_excludes_risky_rows_and_preserves_the_cohort_denominator() -> None:
    result = allocate([40, 30, 4, 3, 2], budget=10, costs=[1, 1, 1, 2, 2], max_fraction=0.4,
                      eligible=[False, False, True, True, True], bound=True)
    np.testing.assert_array_equal(result.selected, [False, False, True, True, False])
    assert result.objective_value == result.fractional_upper_bound == 7


@pytest.mark.parametrize("method", ["auto", "greedy", "integer"])
def test_tied_scores_replay_with_same_seed(method: allocation.Method) -> None:
    inputs = dict(costs=[1, 1, 1, 1, 2], budget=2, max_fraction=0.5, method=method, seed=9)
    first = allocate([1] * 5, **inputs)
    replay = allocate([1] * 5, **inputs)
    np.testing.assert_array_equal(first.selected, replay.selected)
    assert first.count == first.objective_value == first.spend == 2


def test_greedy_gap_and_fractional_bound_by_hand() -> None:
    scores = [6, 10, 12]
    greedy = allocate(scores, budget=5, costs=[1, 2, 3], method="greedy")
    optimum = allocate(scores, budget=5, costs=[1, 2, 3], bound=True)
    assert (greedy.spend, greedy.objective_value) == (3, 16)
    assert (optimum.spend, optimum.objective_value) == (5, 22)
    assert optimum.method == "integer"
    assert optimum.fractional_upper_bound == pytest.approx(24)


def test_free_first_greedy_can_lose_when_coverage_binds() -> None:
    args = dict(budget=1, costs=[0, 1], max_fraction=0.5)
    greedy = allocate([1, 8], **args, method="greedy")
    optimum = allocate([1, 8], **args, method="integer")
    assert greedy.objective_value == 1
    assert optimum.objective_value == 8


@pytest.mark.parametrize("seed", range(24))
def test_integer_matches_exhaustive_search_under_same_constraints(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 9
    costs = rng.integers(0, 9, n) / 4
    effects = rng.integers(-3, 8, n) / 4
    values = rng.integers(0, 9, n) / 2
    eligible = rng.random(n) > 0.25
    budget = float(rng.integers(0, 21)) / 4
    coverage = 0.6
    cap = int(n * coverage)
    objective = "outcome" if seed % 2 else "net_value"
    scores = treatment_scores(effects, objective=objective, costs=costs, conversion_values=values)
    exact = allocate(scores, budget=budget, costs=costs, max_fraction=coverage,
                     eligible=eligible, method="integer", seed=seed, bound=True)
    greedy = allocate(scores, budget=budget, costs=costs, max_fraction=coverage,
                      eligible=eligible, method="greedy", seed=seed)
    combinations = np.array(list(product((False, True), repeat=n)))
    feasible = combinations[(combinations.sum(axis=1) <= cap) & (combinations @ costs <= budget)
                            & ~combinations[:, ~eligible].any(axis=1)]
    expected = (feasible @ scores).max()
    assert exact.objective_value == expected
    assert exact.fractional_upper_bound is not None
    assert exact.fractional_upper_bound >= expected - 1e-10
    assert greedy.objective_value <= expected
    for result in (greedy, exact):
        assert costs[result.selected].sum() == result.spend <= budget
        assert result.count <= cap
        assert eligible[result.selected].all()
        assert (scores[result.selected] > 0).all()


def test_integer_accepts_feasible_decimal_boundary() -> None:
    result = allocate([3, 2, 1], budget=0.3, costs=[0.1, 0.2, 0.15], method="integer")
    assert result.objective_value == 5
    assert result.spend == 0.3


def test_integer_budget_excludes_a_small_decimal_overspend() -> None:
    result = allocate([2, 1], budget=1, costs=[0.5000001, 0.5], method="integer")
    assert result.count == 1
    assert result.spend == 0.5000001
    assert result.objective_value == 2


def test_fractional_bound_uses_the_original_budget_between_integer_cost_units() -> None:
    result = allocate([2, 3], budget=2.5, costs=[1, 2], method="integer", bound=True)
    assert result.objective_value == 3
    assert result.fractional_upper_bound == pytest.approx(4.25)


@pytest.mark.parametrize("kwargs", [
    {"budget": -1}, {"budget": np.inf}, {"max_fraction": 1.1}, {"max_fraction": np.nan},
    {"costs": -1}, {"costs": [0, np.nan]}, {"costs": [0]}, {"eligible": [True]},
    {"eligible": [1, 0]}, {"method": "unknown"}, {"seed": -1},
])
def test_validate_problem_inputs(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        allocate([1, 2], **({"budget": 1} | kwargs))


def test_reject_invalid_scores_and_values() -> None:
    with pytest.raises(ValueError, match="scores"):
        allocate([[1, 2]], budget=1)
    with pytest.raises(ValueError, match="conversion_values"):
        treatment_scores([0.5], objective="net_value", conversion_values=-1)
    with pytest.raises(ValueError, match="effects"):
        treatment_scores([np.nan])


def test_integer_rejects_uncertified_or_infeasible_solver_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(allocation, "milp", lambda *args, **kwargs: OptimizeResult(
        status=1, x=np.array([1, 0]), message="time limit",
    ))
    with pytest.raises(RuntimeError, match="did not reach optimal status"):
        allocate([1, 2], budget=2, costs=[1, 2])
    monkeypatch.setattr(allocation, "milp", lambda *args, **kwargs: OptimizeResult(status=0, x=np.ones(2)))
    with pytest.raises(RuntimeError, match="feasibility check"):
        allocate([1, 2], budget=2, costs=[1, 2])


def test_allocation_cli_runs_matched_comparisons_and_replays(tmp_path: Path) -> None:
    report_path = tmp_path / "allocation.json"
    args = ["--train-rows", "420", "--test-rows", "84", "--budget", "12", "--max-fraction", "0.20",
            "--seed", "42", "--output", str(report_path)]
    main(args)
    first = report_path.read_bytes()
    report = json.loads(first)
    assert report["train"]["seed"] != report["test"]["seed"]
    assert report["costs_and_values"]["source"] == "hypothetical synthetic scenario"
    assert len(report["comparisons"]) == 4
    for comparison in report["comparisons"]:
        policies = comparison["policies"]
        optimum = policies[0]
        if comparison["cost_scenario"] == "uniform":
            assert [policy["method"] for policy in policies] == ["top_k"]
        else:
            assert [policy["method"] for policy in policies] == ["integer", "greedy"]
        assert 0 < optimum["selected"] <= 16
        assert comparison["fractional_upper_bound"] >= optimum["estimated_objective_value"] - 1e-10
        for policy in policies:
            assert 0 <= policy["spend"] <= 12
            assert policy["selected"] <= 16
            assert policy["estimated_gap_from_optimum"] >= -1e-10
            assert policy["synthetic_oracle_regret"] >= -1e-10
        oracle = comparison["synthetic_oracle"]
        assert oracle["method"] == optimum["method"]
        assert oracle["spend"] <= 12
        assert oracle["selected"] <= 16
    main(args)
    assert report_path.read_bytes() == first
