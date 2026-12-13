"""Prespecified paired synthetic policy study and bounded sensitivity cases."""

import argparse
import json
import multiprocessing as mp
import os
import platform
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import t

from ..data.synthetic import HIGH_BENEFIT_THRESHOLD, SyntheticConfig, generate_synthetic
from ..data.types import FloatArray, ObservedData
from ..diagnostics.balance import covariate_balance
from ..estimators.metalearners import LearnerKind, MetaLearnerConfig, fit_metalearner
from ..estimators.outcome import BOOSTING_SETTINGS, ModelFamily
from ..evaluation.metrics import calibration_bins, gain_curve
from ..evaluation.value import fit_heldout_scores
from ..policies.allocation import AllocationResult
from ..policies.uncertainty import DEFAULT_PENALTIES, BatchBudget, penalized_effect, select_penalty
from ..uncertainty.intervals import RefitMethod
from ..uncertainty.refits import RefitConfig, RefitResult, fit_effect_refits
from .uncertainty_policy import GROUP_COST

Study = Literal["primary", "exploratory", "smoke"]
PRIMARY_SEEDS = tuple(range(2026121300, 2026121400))
EXPLORATORY_SEEDS = tuple(range(812001, 812009))
PRIMARY_LIGHTGBM = {"n_estimators": 60, "num_leaves": 15, "min_child_samples": 15}


@dataclass(frozen=True, slots=True)
class SensitivityCase:
    name: str
    factor: str
    dgp: SyntheticConfig
    validation_rows: int = 600
    test_rows: int = 500
    refits: int = 12
    model: ModelFamily = "lightgbm"
    learner: LearnerKind = "t"
    refit_method: RefitMethod = "bootstrap"
    budget_per_row: float = 0.20
    max_fraction: float = 0.20
    heterogeneous: bool = False

    def budget(self, features: pd.DataFrame) -> BatchBudget:
        costs = features["group"].map(GROUP_COST).to_numpy(float) if self.heterogeneous else 1.0
        total = float(Decimal(str(self.budget_per_row)) * len(features))
        return BatchBudget(total, self.max_fraction, costs)


BASE_DGP = SyntheticConfig(n_samples=500, outcome="binary", effect="nonlinear",
                           outcome_intercept=-2.2, effect_scale=0.12)
PRIMARY_CASE = SensitivityCase("primary", "prespecified", BASE_DGP, validation_rows=3000, test_rows=10000, refits=100)


def study_cases(study: Study) -> tuple[tuple[SensitivityCase, ...], tuple[int, ...]]:
    if study == "primary":
        if BOOSTING_SETTINGS != PRIMARY_LIGHTGBM:
            raise ValueError("The primary study requires the prespecified LightGBM hyperparameters")
        return (PRIMARY_CASE,), PRIMARY_SEEDS
    base = SensitivityCase("reference", "reference", BASE_DGP)
    obs = replace(base, name="observational", factor="assignment", dgp=replace(BASE_DGP, assignment="observational"))
    weak = replace(obs, name="weak_overlap", factor="overlap", dgp=replace(obs.dgp, observed_confounding=4.0))
    if study == "smoke":
        return tuple(replace(case, validation_rows=140, test_rows=100, refits=3, model="linear")
                     for case in (base, weak)), (817001, 817002)
    if study != "exploratory":
        raise ValueError("Unknown study")
    return (
        base, obs, weak,
        replace(obs, name="strong_observed_confounding", factor="observed_confounding",
                dgp=replace(obs.dgp, observed_confounding=2.5)),
        replace(obs, name="hidden_confounding", factor="hidden_confounding", dgp=replace(obs.dgp, hidden_confounding=1.0)),
        replace(base, name="linear_effect", factor="effect_shape", dgp=replace(BASE_DGP, effect="linear")),
        replace(base, name="train_200", factor="sample_size", dgp=replace(BASE_DGP, n_samples=200)),
        replace(base, name="train_1000", factor="sample_size", dgp=replace(BASE_DGP, n_samples=1000)),
        replace(base, name="rare_events", factor="rare_outcomes", dgp=replace(BASE_DGP, outcome_intercept=-4.0, effect_scale=0.03)),
        replace(base, name="low_treated_share", factor="imbalance", dgp=replace(BASE_DGP, randomized_propensity=0.15)),
        replace(base, name="linear_model", factor="base_model", model="linear"),
        replace(base, name="forest_model", factor="base_model", model="random_forest"),
        replace(base, name="x_learner", factor="learner", learner="x"),
        replace(base, name="subsample", factor="uncertainty_method", refit_method="subsample"),
        replace(base, name="budget_10", factor="budget", budget_per_row=0.10, max_fraction=0.10),
        replace(base, name="budget_35", factor="budget", budget_per_row=0.35, max_fraction=0.35),
        replace(base, name="heterogeneous_costs", factor="cost_heterogeneity", heterogeneous=True),
        replace(base, name="rare_high_benefit", factor="underrepresented_segment",
                dgp=replace(BASE_DGP, effect="rare_high", effect_scale=0.30)),
    ), EXPLORATORY_SEEDS


@dataclass(frozen=True, slots=True)
class FittedScores:
    validation_point: FloatArray
    test_point: FloatArray
    validation_spread: FloatArray
    test_spread: FloatArray
    test_lower: FloatArray
    test_upper: FloatArray
    refits: RefitResult


def fit_scores(
    train: ObservedData, validation: pd.DataFrame, test: pd.DataFrame, *, binary: bool,
    estimator: MetaLearnerConfig, refit_config: RefitConfig,
) -> FittedScores:
    features = pd.concat((validation, test), ignore_index=True)
    point = fit_metalearner(train, binary=binary, config=estimator).effect(features)
    refits = fit_effect_refits(train, features, binary=binary, estimator=estimator, config=refit_config)
    if refits.summary is None:
        raise RuntimeError(f"Only {refits.successful_refits} successful refits")
    split = len(validation)
    summary = refits.summary
    return FittedScores(point[:split], point[split:], summary.spread[:split], summary.spread[split:],
                        summary.interval.lower[split:], summary.interval.upper[split:], refits)


def child_seeds(root: int, count: int) -> tuple[int, ...]:
    return tuple(int(stream.generate_state(1)[0]) for stream in np.random.SeedSequence(root).spawn(count))


def _policy_stats(allocation: AllocationResult, *, truth: FloatArray, dr: FloatArray, oracle_total: float,
                  segment: np.ndarray) -> dict[str, int | float]:
    selected = allocation.selected
    count = allocation.count
    total = float(truth[selected].sum())
    return {
        "value": total / len(truth), "dr_value": float(dr[selected].sum() / len(truth)),
        "regret": (oracle_total - total) / len(truth), "treated": count, "spend": allocation.spend,
        "harmful": int(np.count_nonzero(selected & (truth < 0))),
        "segment_treated": int(np.count_nonzero(selected & segment)),
    }


def _segment(features: pd.DataFrame) -> np.ndarray:
    return (features["group"].eq("c") & (features["x1"] > HIGH_BENEFIT_THRESHOLD)).to_numpy()


def _replicate(task: tuple[SensitivityCase, int, bool, bool]) -> dict:
    case, seed, exploratory, diagnostics = task
    train_seed, validation_seed, test_seed, model_seed, refit_seed, val_tie, test_tie = child_seeds(seed, 7)
    train = generate_synthetic(replace(case.dgp, seed=train_seed))
    validation = generate_synthetic(replace(case.dgp, seed=validation_seed, n_samples=case.validation_rows)).observed
    test = generate_synthetic(replace(case.dgp, seed=test_seed, n_samples=case.test_rows))
    test_features = test.observed.features
    estimator = MetaLearnerConfig(case.learner, case.model, seed=model_seed, threads=1)
    refit_config = RefitConfig(case.refit_method, case.refits, 0.90, refit_seed)
    fitted = fit_scores(train.observed, validation.features, test_features, binary=True,
                        estimator=estimator, refit_config=refit_config)
    if not exploratory and fitted.refits.successful_refits != case.refits:
        raise RuntimeError(f"Primary replicate {seed} completed {fitted.refits.successful_refits} refits of {case.refits}")
    val_scores = fit_heldout_scores(train.observed, validation, binary=True, seed=model_seed)
    tuning = select_penalty(
        fitted.validation_point, fitted.validation_spread, val_scores.incremental_dr,
        budget=case.budget(validation.features), objective="outcome", seed=val_tie,
    )
    budget = case.budget(test_features)
    adjusted = penalized_effect(fitted.test_point, fitted.test_spread, tuning.penalty)
    allocations = {
        "point": budget.select(fitted.test_point, seed=test_tie),
        "penalized": budget.select(adjusted, seed=test_tie),
        "lower_quantile": budget.select(fitted.test_lower, seed=test_tie),
    }
    evaluation = fit_heldout_scores(train.observed, test.observed, binary=True, seed=model_seed)
    truth = test.truth.cate
    allocations["oracle"] = budget.select(truth, seed=test_tie)
    oracle_total = float(truth[allocations["oracle"].selected].sum())
    segment = _segment(test_features)
    policies = {name: _policy_stats(allocation, truth=truth, dr=evaluation.incremental_dr,
                                   oracle_total=oracle_total, segment=segment)
                for name, allocation in allocations.items()}
    train_segment = _segment(train.observed.features)
    covered = (fitted.test_lower <= truth) & (truth <= fitted.test_upper)
    width = fitted.test_upper - fitted.test_lower
    matched_value_delta = None
    if not case.heterogeneous:
        common_count = min(allocations["point"].count, allocations["penalized"].count)
        matched = replace(budget, budget=float(common_count))
        decisions = [matched.select(score, seed=test_tie).selected for score in (fitted.test_point, adjusted)]
        matched_value_delta = float((truth[decisions[1]].sum() - truth[decisions[0]].sum()) / len(truth))
    row = {
        "case": case.name, "seed": seed,
        "child_seeds": dict(zip(("train", "validation", "test", "model", "refit", "validation_tie", "test_tie"),
                                (train_seed, validation_seed, test_seed, model_seed, refit_seed, val_tie, test_tie), strict=True)),
        "tuning": asdict(tuning), "policies": policies,
        "paired_value_delta": policies["penalized"]["value"] - policies["point"]["value"],
        "paired_equal_count_delta": matched_value_delta,
        "trained_rows": len(train_segment), "training_treated_fraction": float(train.observed.treatment.mean()),
        "training_outcome_rate": float(train.observed.outcome.mean()),
        "validation_budget": case.budget(validation.features).budget, "test_budget": budget.budget,
        "refits": {"successful": fitted.refits.successful_refits,
                   "failures": [asdict(failure) for failure in fitted.refits.failures]},
        "coverage": float(covered.mean()), "width": float(width.mean()),
        "rmse": float(np.sqrt(np.mean((fitted.test_point - truth) ** 2))),
        "raw_weak_overlap_fraction": float(np.mean((test.truth.propensity < 0.1) | (test.truth.propensity > 0.9))),
        "propensity_source": evaluation.propensity_source, "test_clipped_rows": evaluation.clipped_rows,
        "segment": {"train_rows": int(train_segment.sum()), "test_rows": int(segment.sum()),
                    "train_treated": int(train.observed.treatment[train_segment].sum()),
                    "coverage": float(covered[segment].mean()) if segment.any() else None,
                    "width": float(width[segment].mean()) if segment.any() else None,
                    "other_width": float(width[~segment].mean()) if (~segment).any() else None},
    }
    if exploratory:
        row["fixed_penalties"] = [
            {"penalty": penalty, **_policy_stats(
                budget.select(penalized_effect(fitted.test_point, fitted.test_spread, penalty), seed=test_tie),
                truth=truth, dr=evaluation.incremental_dr, oracle_total=oracle_total, segment=segment,
            )} for penalty in DEFAULT_PENALTIES
        ]
    if diagnostics:
        curve = gain_curve(fitted.test_point, evaluation.incremental_dr)
        row["diagnostics"] = {
            "prediction": fitted.test_point.tolist(), "truth": truth.tolist(),
            "propensity": test.truth.propensity.tolist(), "assignment": test.observed.treatment.tolist(),
            "balance": [asdict(item) for item in covariate_balance(
                test_features, test.observed.treatment, np.ones(len(test_features)),
            )],
            "curves": {"fraction": curve.fraction.tolist(), "gain": curve.gain.tolist(), "qini": curve.qini.tolist()},
            "calibration": [asdict(item) for item in calibration_bins(fitted.test_point, evaluation.incremental_dr)],
        }
    return row


def paired_summary(differences: Sequence[float]) -> dict[str, int | float | None]:
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Paired differences must be nonempty and finite")
    mean = float(values.mean())
    radius = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
    return {"replicates": len(values), "mean": mean,
            "lower": mean - radius if radius is not None else None, "upper": mean + radius if radius is not None else None}


def practical_result(lower: float, upper: float) -> str:
    """Interpret the entire confidence interval against one outcome per thousand."""
    if lower > 0.001:
        return "above_positive_benchmark"
    if upper < -0.001:
        return "below_negative_benchmark"
    if lower >= -0.001 and upper <= 0.001:
        return "within_practical_benchmarks"
    return "unresolved"


def _summarize(case: SensitivityCase, rows: list[dict]) -> dict:
    return {
        "case": case.name, "factor": case.factor, "train_rows": case.dgp.n_samples,
        "budget_per_row": case.budget_per_row,
        "paired": paired_summary([row["paired_value_delta"] for row in rows]),
        "mean_equal_count_delta": float(np.mean([row["paired_equal_count_delta"] for row in rows]))
        if not case.heterogeneous else None,
        "coverage": float(np.mean([row["coverage"] for row in rows])),
        "width": float(np.mean([row["width"] for row in rows])),
        "weak_overlap_fraction": float(np.mean([row["raw_weak_overlap_fraction"] for row in rows])),
        "policies": {name: {
            "mean_value": float(np.mean([row["policies"][name]["value"] for row in rows])),
            "lower_tail_p10": float(np.quantile([row["policies"][name]["value"] for row in rows], 0.10)),
            "mean_regret": float(np.mean([row["policies"][name]["regret"] for row in rows])),
            "mean_spend": float(np.mean([row["policies"][name]["spend"] for row in rows])),
            "mean_treated": float(np.mean([row["policies"][name]["treated"] for row in rows])),
            "mean_harmful": float(np.mean([row["policies"][name]["harmful"] for row in rows])),
        } for name in ("point", "penalized", "lower_quantile", "oracle")},
    }


def _write_json(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def run_study(study: Study, output: Path, *, workers: int = 1) -> dict:
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("workers must be an integer in [1, 8]")
    cases, seeds = study_cases(study)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    _write_json(manifest, {
        "study": study, "analysis": "confirmatory" if study == "primary" else study,
        "seeds": list(seeds), "cases": [asdict(case) for case in cases],
        "penalties": DEFAULT_PENALTIES, "refit_level": 0.90, "subsample_fraction": 0.80, "confidence": 0.95,
        "primary_endpoint": "paired true incremental outcomes per eligible row",
        "practical_benchmark_per_1000": 1.0, "lightgbm_settings": BOOSTING_SETTINGS,
        "hypothetical_group_costs": GROUP_COST,
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "compute": {"device": "cpu", "workers": workers, "threads_per_fit": 1,
                    "platform": platform.platform(), "processor": platform.processor() or platform.machine(),
                    "logical_cpus": os.cpu_count(),
                    "python": platform.python_version(),
                    **{name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")}},
    })
    tasks = [(case, seed, study != "primary", study != "primary" and seed == seeds[0] and case.name == "weak_overlap")
             for case in cases for seed in seeds]
    start = time.perf_counter()
    if workers == 1:
        rows = list(map(_replicate, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            rows = list(pool.map(_replicate, tasks))
    results = {"study": study, "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(), "runs": rows, "cases": [
        _summarize(case, rows[index * len(seeds):(index + 1) * len(seeds)]) for index, case in enumerate(cases)
    ]}
    if study == "primary":
        paired = results["cases"][0]["paired"]
        results["practical_result"] = practical_result(paired["lower"], paired["upper"])
    _write_json(output / "results.json", results)
    _write_json(output / "runtime.json", {"wall_seconds": time.perf_counter() - start, "replicates": len(rows), "workers": workers})
    return results


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the prespecified or exploratory paired CPU study")
    parser.add_argument("--study", choices=("primary", "exploratory", "smoke"), required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    output = args.output_dir or Path("artifacts/m10") / args.study
    try:
        run_study(args.study, output, workers=args.workers)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(output / "results.json")


if __name__ == "__main__":
    main()
