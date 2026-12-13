"""Compare batch optimizers at the same budget on a synthetic holdout."""

import argparse
import json
import platform
from collections.abc import Sequence
from dataclasses import asdict, replace
from importlib.metadata import version
from math import fsum
from pathlib import Path

import numpy as np

from ..data.synthetic import SyntheticConfig, generate_synthetic
from ..estimators.metalearners import MetaLearnerConfig, fit_metalearner
from ..policies.allocation import Objective, allocate, treatment_scores

OBJECTIVES: tuple[Objective, ...] = ("outcome", "net_value")


def run_comparison(
    training_config: SyntheticConfig, *, test_rows: int, budget: float,
    max_fraction: float, conversion_value: float,
) -> dict[str, object]:
    """Fit one T-learner and measure optimizer gaps and synthetic policy regret."""
    train_seed, test_seed, policy_seed = (
        int(stream.generate_state(1)[0]) for stream in np.random.SeedSequence(training_config.seed).spawn(3)
    )
    train_config = replace(training_config, seed=train_seed)
    test_config = replace(training_config, n_samples=test_rows, seed=test_seed)
    train = generate_synthetic(train_config).observed
    test = generate_synthetic(test_config)
    estimator = MetaLearnerConfig("t", seed=train_seed)
    fitted = fit_metalearner(train, binary=train_config.outcome == "binary", config=estimator)
    features = test.observed.features
    estimates = fitted.effect(features)
    truth = test.truth.cate

    # Hypothetical costs use only pretreatment information from the scoring cohort.
    group_cost = {"a": 0.5, "b": 1.0, "c": 1.5}
    cost_cases = {"uniform": np.ones(len(features)), "heterogeneous": features["group"].map(group_cost).to_numpy(float)}
    comparisons = []
    for scenario, costs in cost_cases.items():
        for objective in OBJECTIVES:
            scores = treatment_scores(estimates, objective=objective, costs=costs, conversion_values=conversion_value)
            oracle_scores = treatment_scores(truth, objective=objective, costs=costs, conversion_values=conversion_value)
            exact = allocate(scores, costs=costs, budget=budget, max_fraction=max_fraction, seed=policy_seed, bound=True)
            oracle = allocate(oracle_scores, costs=costs, budget=budget, max_fraction=max_fraction, seed=policy_seed)
            policies = [exact]
            if scenario == "heterogeneous":
                policies.append(allocate(
                    scores, costs=costs, budget=budget, max_fraction=max_fraction, seed=policy_seed, method="greedy",
                ))
            comparisons.append({
                "cost_scenario": scenario,
                "objective": objective,
                "fractional_upper_bound": exact.fractional_upper_bound,
                "synthetic_oracle": {
                    "method": oracle.method, "objective_value": oracle.objective_value,
                    "selected": oracle.count, "spend": oracle.spend,
                },
                "policies": [{
                    "method": policy.method,
                    "selected": policy.count,
                    "spend": policy.spend,
                    "estimated_objective_value": policy.objective_value,
                    "estimated_gap_from_optimum": exact.objective_value - policy.objective_value,
                    "true_incremental_outcome": fsum(truth[policy.selected]),
                    "true_incremental_net_value": fsum(conversion_value * truth[policy.selected] - costs[policy.selected]),
                    "synthetic_oracle_regret": oracle.objective_value - fsum(oracle_scores[policy.selected]),
                } for policy in policies],
            })
    return {
        "run_seed": training_config.seed,
        "train": asdict(train_config),
        "test": asdict(test_config),
        "estimator": asdict(estimator),
        "policy_seed": policy_seed,
        "training_treated": int(train.treatment.sum()),
        "budget": budget,
        "max_fraction": max_fraction,
        "costs_and_values": {
            "source": "hypothetical synthetic scenario",
            "uniform_cost": 1.0, "cost_by_group": group_cost, "conversion_value": conversion_value,
        },
        "comparisons": comparisons,
        "software": {
            "python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
            **{package: version(package) for package in ("numpy", "pandas", "scikit-learn", "scipy")},
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare budget-constrained optimizers on a shared synthetic cohort")
    parser.add_argument("--train-rows", type=int, default=1200)
    parser.add_argument("--test-rows", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=float, default=36)
    parser.add_argument("--max-fraction", type=float, default=0.25)
    parser.add_argument("--conversion-value", type=float, default=16)
    parser.add_argument("--output", type=Path, default=Path("artifacts/m8/report.json"))
    args = parser.parse_args(argv)

    try:
        config = SyntheticConfig(
            n_samples=args.train_rows, seed=args.seed, outcome="binary", effect="nonlinear",
            outcome_intercept=-1.0, effect_scale=0.22,
        )
        report = run_comparison(
            config, test_rows=args.test_rows, budget=args.budget,
            max_fraction=args.max_fraction, conversion_value=args.conversion_value,
        )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
