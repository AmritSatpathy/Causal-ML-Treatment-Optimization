"""Run a validation-tuned uncertainty policy comparison on independent synthetic cohorts."""

import argparse
import json
import platform
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
from math import fsum, isfinite
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..data.synthetic import SyntheticConfig, generate_synthetic
from ..data.types import FloatArray
from ..diagnostics.effects import validate_confidence
from ..estimators.baselines import BaselineConfig, fit_baseline_scores
from ..estimators.metalearners import MetaLearnerConfig, fit_metalearner
from ..estimators.outcome import MODEL_FAMILIES, ModelFamily
from ..evaluation.value import CONTRAST_METHODS, HeldoutScores, evaluate_policy_contrast, fit_heldout_scores
from ..policies.allocation import AllocationResult, Objective
from ..policies.uncertainty import DEFAULT_PENALTIES, BatchBudget, penalized_effect, select_penalty
from ..uncertainty.refits import RefitConfig, fit_effect_refits

CostScenario = Literal["uniform", "heterogeneous"]
GROUP_COST = {"a": 0.5, "b": 1.0, "c": 1.5}


@dataclass(frozen=True, slots=True)
class PolicyStudyConfig:
    validation_rows: int = 700
    test_rows: int = 360
    budget_per_row: float = 0.20
    max_fraction: float = 0.20
    conversion_value: float = 24.0
    objective: Objective = "outcome"
    cost_scenario: CostScenario = "uniform"
    model: ModelFamily = "linear"
    refits: int = 24
    refit_level: float = 0.90
    penalties: tuple[float, ...] = DEFAULT_PENALTIES
    confidence: float = 0.95
    threads: int = 1

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 2 for n in (self.validation_rows, self.test_rows)):
            raise ValueError("Validation and test cohorts must each have at least two rows")
        if not isfinite(self.budget_per_row) or self.budget_per_row < 0:
            raise ValueError("budget_per_row must be finite and nonnegative")
        if self.cost_scenario not in ("uniform", "heterogeneous"):
            raise ValueError("cost_scenario must be uniform or heterogeneous")
        validate_confidence(self.confidence)

    def batch_budget(self, features: pd.DataFrame) -> BatchBudget:
        costs = 1.0 if self.cost_scenario == "uniform" else features["group"].map(GROUP_COST).to_numpy(float)
        budget = float(Decimal(str(self.budget_per_row)) * len(features))
        return BatchBudget(budget, self.max_fraction, costs, self.conversion_value)


def _evaluate_allocations(
    allocations: dict[str, AllocationResult | None], *, scores: HeldoutScores, truth: FloatArray,
    budget: BatchBudget, objective: Objective, confidence: float | None,
) -> dict[str, dict[str, object]]:
    n = len(truth)
    outcome = budget.score(truth, objective="outcome")
    net_value = budget.score(truth, objective="net_value")
    objective_scores = outcome if objective == "outcome" else net_value
    oracle = allocations["synthetic_oracle"]
    point = allocations["point_uplift"]
    no_treatment = allocations["no_treatment"]
    assert oracle is not None and point is not None and no_treatment is not None
    if objective == "net_value":
        costs, values = budget.costs, budget.conversion_values
    else:
        costs, values = 0.0, 1.0
    result = {}
    for name, allocation in allocations.items():
        if allocation is None:
            result[name] = {"status": "infeasible"}
            continue
        selected = allocation.selected
        count = allocation.count
        harmful = int(np.count_nonzero(truth[selected] < 0))
        result[name] = {
            "status": "evaluated",
            "method": allocation.method,
            "treated": count,
            "treated_fraction": count / n,
            "spend": allocation.spend,
            "selection_sha256": sha256(np.flatnonzero(selected).astype("<i8").tobytes()).hexdigest(),
            "true_incremental_outcome_per_row": fsum(outcome[selected]) / n,
            "true_incremental_net_value_per_row": fsum(net_value[selected]) / n,
            "true_negative_cate_treated": harmful,
            "true_negative_cate_share_of_treated": harmful / count if count else None,
            "synthetic_oracle_regret_per_row": (oracle.objective_value - fsum(objective_scores[selected])) / n,
            "contrasts": {
                reference: {method: asdict(evaluate_policy_contrast(
                    scores, selected, comparison.selected, method=method, costs=costs,
                    conversion_values=values, confidence=confidence,
                )) for method in CONTRAST_METHODS}
                for reference, comparison in (("no_treatment", no_treatment), ("point_uplift", point))
            },
        }
    return result


def run_comparison(training_config: SyntheticConfig, config: PolicyStudyConfig) -> dict[str, object]:
    """Use one full-fit learner, train-only refits and a validation-tuned penalty."""
    train_seed, validation_seed, test_seed, model_seed, refit_seed, validation_policy_seed, test_policy_seed = (
        int(stream.generate_state(1)[0]) for stream in np.random.SeedSequence(training_config.seed).spawn(7)
    )
    train_config = replace(training_config, seed=train_seed)
    validation_config = replace(training_config, seed=validation_seed, n_samples=config.validation_rows)
    test_config = replace(training_config, seed=test_seed, n_samples=config.test_rows)
    train = generate_synthetic(train_config).observed
    validation = generate_synthetic(validation_config).observed
    test = generate_synthetic(test_config)
    test_features = test.observed.features
    validation_budget = config.batch_budget(validation.features)
    test_budget = config.batch_budget(test_features)
    estimator = MetaLearnerConfig("t", config.model, seed=model_seed, threads=config.threads)
    refit_config = RefitConfig(refits=config.refits, level=config.refit_level, seed=refit_seed)
    features = pd.concat([validation.features, test_features], ignore_index=True)
    binary = training_config.outcome == "binary"

    fitted = fit_metalearner(train, binary=binary, config=estimator)
    point = fitted.effect(features)
    refits = fit_effect_refits(train, features, binary=binary, estimator=estimator, config=refit_config)
    if refits.summary is None:
        raise RuntimeError(f"Only {refits.successful_refits} successful CATE refits. At least two are required.")
    summary = refits.summary
    split = len(validation.features)
    validation_scores = fit_heldout_scores(train, validation, binary=binary, seed=model_seed, threads=config.threads)
    selection = select_penalty(
        point[:split], summary.spread[:split], validation_scores.incremental_dr,
        budget=validation_budget, objective=config.objective, seed=validation_policy_seed, penalties=config.penalties,
    )

    # The penalty is fixed before using any test assignments, outcomes or CATE truth.
    test_point = point[split:]
    effects = {
        "point_uplift": test_point,
        "empirical_lower_quantile": summary.interval.lower[split:],
        "spread_penalized": penalized_effect(test_point, summary.spread[split:], selection.penalty),
    }
    allocations: dict[str, AllocationResult | None] = {
        name: test_budget.select(test_budget.score(effect, objective=config.objective), seed=test_policy_seed)
        for name, effect in effects.items()
    }
    predictions, training_ate = fit_baseline_scores(
        train, test_features, binary=binary, config=BaselineConfig(seed=model_seed, threads=config.threads),
    )
    none = test_budget.select(np.zeros(config.test_rows), seed=test_policy_seed)
    random_scores = np.random.default_rng(test_policy_seed).random(config.test_rows) + 1
    random = test_budget.select(random_scores, seed=test_policy_seed)
    all_candidates = test_budget.select(np.ones(config.test_rows), seed=test_policy_seed)
    allocations.update({
        "no_treatment": none,
        "random": random,
        "constant_ate": random if training_ate > 0 else none,
        "treat_all": all_candidates if all_candidates.count == config.test_rows else None,
    })
    for name, prediction in predictions.items():
        allocations[f"{name}/baseline_response"] = test_budget.select(rankdata(prediction.control), seed=test_policy_seed)
        allocations[f"{name}/treated_response"] = test_budget.select(rankdata(prediction.treated), seed=test_policy_seed)

    truth = test.truth.cate
    allocations["synthetic_oracle"] = test_budget.select(test_budget.score(truth, objective=config.objective), seed=test_policy_seed)
    test_scores = fit_heldout_scores(train, test.observed, binary=binary, seed=model_seed, threads=config.threads)
    confidence = config.confidence if training_config.assignment == "randomized" else None
    return {
        "run_seed": training_config.seed,
        "config": asdict(config),
        "cohorts": {"train": asdict(train_config), "validation": asdict(validation_config), "test": asdict(test_config)},
        "estimator": asdict(estimator),
        "refits": {
            "config": asdict(refit_config), "successful": refits.successful_refits,
            "failures": [asdict(failure) for failure in refits.failures],
            "lower_quantile": (1 - refit_config.level) / 2,
            "interval_interpretation": summary.interval.interpretation,
        },
        "budget": {
            "validation": validation_budget.budget, "test": test_budget.budget, "max_fraction": config.max_fraction,
            "cost_and_value_source": "hypothetical synthetic scenario",
            "costs": 1.0 if config.cost_scenario == "uniform" else GROUP_COST,
            "conversion_value": config.conversion_value,
        },
        "penalty_selection": {"cohort": "validation", "method": "dr", **asdict(selection)},
        "policy_seeds": {"validation": validation_policy_seed, "test": test_policy_seed},
        "training_ate_for_baseline": training_ate,
        "evaluation": {
            "propensity_source": test_scores.propensity_source,
            "validation_clipped_rows": validation_scores.clipped_rows, "test_clipped_rows": test_scores.clipped_rows,
            "interval_basis": "conditional_on_fixed_cohort_and_policies" if confidence is not None else None,
            "confidence": confidence,
        },
        "policies": _evaluate_allocations(
            allocations, scores=test_scores, truth=truth, budget=test_budget, objective=config.objective, confidence=confidence,
        ),
        "software": {
            "python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
            **{package: version(package) for package in ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm")},
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare validation-tuned uncertainty policies on a synthetic holdout")
    defaults = PolicyStudyConfig()
    parser.add_argument("--train-rows", type=int, default=500)
    parser.add_argument("--validation-rows", type=int, default=defaults.validation_rows)
    parser.add_argument("--test-rows", type=int, default=defaults.test_rows)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--assignment", choices=("randomized", "observational"), default="randomized")
    parser.add_argument("--model", choices=MODEL_FAMILIES, default=defaults.model)
    parser.add_argument("--refits", type=int, default=defaults.refits)
    parser.add_argument("--budget-per-row", type=float, default=defaults.budget_per_row)
    parser.add_argument("--max-fraction", type=float, default=defaults.max_fraction)
    parser.add_argument("--conversion-value", type=float, default=defaults.conversion_value)
    parser.add_argument("--objective", choices=("outcome", "net_value"), default=defaults.objective)
    parser.add_argument("--cost-scenario", choices=("uniform", "heterogeneous"), default=defaults.cost_scenario)
    parser.add_argument("--output", type=Path, default=Path("artifacts/m9/report.json"))
    args = parser.parse_args(argv)
    try:
        training = SyntheticConfig(
            n_samples=args.train_rows, seed=args.seed, assignment=args.assignment, outcome="binary",
            effect="nonlinear", outcome_intercept=-2.2, effect_scale=0.12,
        )
        config = PolicyStudyConfig(
            validation_rows=args.validation_rows, test_rows=args.test_rows, budget_per_row=args.budget_per_row,
            max_fraction=args.max_fraction, conversion_value=args.conversion_value, objective=args.objective,
            cost_scenario=args.cost_scenario, model=args.model, refits=args.refits,
        )
        report = run_comparison(training, config)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
