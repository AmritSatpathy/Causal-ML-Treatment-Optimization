"""Small synthetic checks of effect uncertainty across independent training cohorts."""

import argparse
import json
import platform
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..data.synthetic import EffectShape, OutcomeKind, SyntheticConfig, generate_synthetic
from ..data.types import ObservedData
from ..estimators.forest import ForestConfig, fit_causal_forest
from ..estimators.metalearners import MetaLearnerConfig, fit_metalearner
from ..estimators.outcome import MODEL_FAMILIES, ModelFamily
from ..evaluation.metrics import cate_metrics
from ..uncertainty.intervals import CoverageSlice, forest_interval, synthetic_coverage
from ..uncertainty.refits import RefitConfig, RefitFailure, fit_effect_refits

SCENARIOS: tuple[tuple[str, float, EffectShape], ...] = (
    ("linear_effect", 0.8, "linear"),
    ("weak_overlap", 5.0, "linear"),
    ("nonlinear_effect", 0.8, "nonlinear"),
)
METHODS = ("bootstrap", "subsample", "forest")
FIT_ERRORS = (ValueError, FloatingPointError, np.linalg.LinAlgError)


@dataclass(frozen=True, slots=True)
class StudyConfig:
    train_sizes: tuple[int, ...] = (240, 720)
    test_rows: int = 320
    replicates: int = 4
    refits: int = 24
    level: float = 0.95
    subsample_fraction: float = 0.8
    trees: int = 48
    seed: int = 42
    threads: int = 1
    model: ModelFamily = "linear"
    outcome: OutcomeKind = "continuous"
    overlap_threshold: float = 0.1
    effect_threshold: float | None = None

    def __post_init__(self) -> None:
        if not self.train_sizes or any(type(n) is not int or n < 4 for n in self.train_sizes):
            raise ValueError("train sizes must be integers >= 4")
        if sorted(set(self.train_sizes)) != list(self.train_sizes):
            raise ValueError("train sizes must be unique and increasing")
        for name in ("test_rows", "replicates", "threads"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.model not in MODEL_FAMILIES or self.outcome not in ("continuous", "binary"):
            raise ValueError("Unknown model family or outcome kind")
        if not 0 < self.overlap_threshold < 0.5:
            raise ValueError("overlap_threshold must be in (0, 0.5)")
        if self.effect_threshold is not None and (
            not np.isfinite(self.effect_threshold) or self.effect_threshold < 0
        ):
            raise ValueError("effect_threshold must be finite and nonnegative")
        RefitConfig(refits=self.refits, level=self.level, subsample_fraction=self.subsample_fraction, seed=self.seed)
        ForestConfig(trees=self.trees)

    @property
    def effect_cutoff(self) -> float:
        if self.effect_threshold is not None:
            return self.effect_threshold
        return 0.03 if self.outcome == "binary" else 0.15


@dataclass(frozen=True, slots=True)
class MethodRun:
    interpretation: str
    coverage: dict[str, CoverageSlice] | None = None
    point_pehe: float | None = None
    mean_refit_spread: float | None = None
    attempted_refits: int = 0
    successful_refits: int = 0
    failures: tuple[RefitFailure, ...] = ()
    error: str | None = None


@dataclass(frozen=True, slots=True)
class StudyReplicate:
    index: int
    train: SyntheticConfig
    test: SyntheticConfig
    training_treated: int
    t_learner: MetaLearnerConfig
    forest: ForestConfig
    refit_seed: int
    full_t_fit_error: str | None
    methods: dict[str, MethodRun]


def _with_baseline_features(data: ObservedData) -> ObservedData:
    x = data.features
    return replace(data, features=x.assign(x0_x2=x["x0"] * x["x2"], x2_squared=x["x2"] ** 2))


def _replicate(
    config: StudyConfig, n: int, index: int, confounding: float, effect: EffectShape,
) -> StudyReplicate:
    train_seed, test_seed, model_seed, refit_seed = (
        int(stream.generate_state(1)[0])
        for stream in np.random.SeedSequence([config.seed, n, index]).spawn(4)
    )
    binary = config.outcome == "binary"
    train_config = SyntheticConfig(
        n_samples=n, seed=train_seed, assignment="observational", observed_confounding=confounding,
        outcome=config.outcome, effect=effect, effect_scale=0.12 if binary else 0.8,
        outcome_intercept=-2.0 if binary else 0.0, noise_std=0.5,
    )
    test_config = replace(train_config, n_samples=config.test_rows, seed=test_seed)
    train = _with_baseline_features(generate_synthetic(train_config).observed)
    test = generate_synthetic(test_config)
    features = _with_baseline_features(test.observed).features
    estimator = MetaLearnerConfig("t", model=config.model, seed=model_seed, threads=config.threads)
    thresholds = {"effect_threshold": config.effect_cutoff, "overlap_threshold": config.overlap_threshold}

    point_error = None
    point_pehe = None
    try:
        fitted = fit_metalearner(train, binary=binary, config=estimator)
        point_pehe = cate_metrics(test.truth, fitted.effect(features)).pehe
    except FIT_ERRORS as exc:
        point_error = str(exc)

    methods: dict[str, MethodRun] = {}
    for method in ("bootstrap", "subsample"):
        refit = RefitConfig(
            method=method, refits=config.refits, level=config.level, seed=refit_seed,
            subsample_fraction=config.subsample_fraction,
        )
        try:
            result = fit_effect_refits(train, features, binary=binary, estimator=estimator, config=refit)
        except FIT_ERRORS as exc:
            methods[method] = MethodRun("heuristic_refit_percentiles", point_pehe=point_pehe, error=str(exc))
            continue
        summary = result.summary
        methods[method] = MethodRun(
            "heuristic_refit_percentiles",
            coverage=synthetic_coverage(test.truth, summary.interval, **thresholds) if summary is not None else None,
            point_pehe=point_pehe,
            mean_refit_spread=float(summary.spread.mean()) if summary is not None else None,
            attempted_refits=config.refits, successful_refits=result.successful_refits, failures=result.failures,
            error="Fewer than two successful refits" if summary is None else None,
        )

    forest_config = ForestConfig(trees=config.trees, seed=model_seed, threads=config.threads)
    try:
        forest = fit_causal_forest(train, binary=binary, config=forest_config)
        interval = forest_interval(forest, features, level=config.level)
        methods["forest"] = MethodRun(
            interval.interpretation, coverage=synthetic_coverage(test.truth, interval, **thresholds),
            point_pehe=cate_metrics(test.truth, forest.effect(features)).pehe,
        )
    except FIT_ERRORS as exc:
        methods["forest"] = MethodRun("pointwise_forest_inference", error=str(exc))

    return StudyReplicate(
        index, train_config, test_config, int(train.treatment.sum()), estimator, forest_config,
        refit_seed, point_error, methods,
    )


def _aggregate(runs: list[StudyReplicate], method: str) -> dict[str, object]:
    outcomes = [run.methods[method] for run in runs]
    slices = [row.coverage for row in outcomes if row.coverage is not None]
    coverage = {}
    if slices:
        for name in slices[0]:
            values = [record[name] for record in slices]
            n = sum(row.rows for row in values)
            covered = sum(row.covered for row in values)
            widths = sum(row.rows * row.mean_width for row in values if row.mean_width is not None)
            coverage[name] = asdict(CoverageSlice(n, covered, covered / n if n else None, widths / n if n else None))
    return {
        "replicates_with_intervals": len(slices),
        "failed_replicates": len(runs) - len(slices),
        "attempted_refits": sum(row.attempted_refits for row in outcomes),
        "successful_refits": sum(row.successful_refits for row in outcomes),
        "coverage": coverage,
    }


def run_uncertainty_study(config: StudyConfig) -> dict[str, object]:
    cases = []
    for name, confounding, effect in SCENARIOS:
        for n in config.train_sizes:
            runs = [_replicate(config, n, replicate, confounding, effect) for replicate in range(config.replicates)]
            cases.append({
                "scenario": name, "train_rows": n, "replicates": [asdict(run) for run in runs],
                "summary": {method: _aggregate(runs, method) for method in METHODS},
            })
    return {
        "config": asdict(config), "effect_threshold": config.effect_cutoff, "cases": cases,
        "software": {
            "python": platform.python_version(), "machine": platform.machine(),
            **{name: version(name) for name in ("econml", "numpy", "pandas", "scikit-learn", "lightgbm")},
        },
    }


def _plot(report: dict, path: Path) -> None:
    figure = Figure(figsize=(11, 3.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(SCENARIOS), sharex=True, sharey=True)
    labels = {"linear_effect": "Linear effect", "weak_overlap": "Weak overlap", "nonlinear_effect": "Nonlinear effect"}
    for axis, (scenario, _, _) in zip(axes, SCENARIOS, strict=True):
        cases = [case for case in report["cases"] if case["scenario"] == scenario]
        for method, marker, offset in zip(METHODS, ("o", "s", "^"), ((5, 4), (5, 4), (5, -12)), strict=True):
            values = [(case["train_rows"], case["summary"][method]["coverage"].get("overall")) for case in cases]
            points = [(n, row["mean_width"], row["coverage"]) for n, row in values if row and row["rows"]]
            if points:
                axis.plot([p[1] for p in points], [p[2] for p in points], marker=marker, label=method.capitalize())
                for n, width, coverage in points:
                    axis.annotate(str(n), (width, coverage), xytext=offset, textcoords="offset points", fontsize=7)
        axis.set(title=labels[scenario], xlabel="Mean interval width", ylim=(-0.03, 1.06))
        axis.margins(x=0.12)
        axis.axhline(report["config"]["level"], linestyle=":", color="0.45", linewidth=1)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Empirical CATE coverage")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=8)
    figure.savefig(path, dpi=160)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate CATE uncertainty on synthetic cohorts")
    parser.add_argument("--train-rows", type=int, action="append", help="Repeatable training cohort size")
    parser.add_argument("--test-rows", type=int, default=320)
    parser.add_argument("--replicates", type=int, default=4)
    parser.add_argument("--refits", type=int, default=24)
    parser.add_argument("--level", type=float, default=0.95)
    parser.add_argument("--subsample-fraction", type=float, default=0.8)
    parser.add_argument("--trees", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--model", choices=MODEL_FAMILIES, default="linear")
    parser.add_argument("--outcome", choices=("binary", "continuous"), default="continuous")
    parser.add_argument("--effect-threshold", type=float)
    parser.add_argument("--overlap-threshold", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("artifacts/m7/coverage.json"))
    args = parser.parse_args(argv)
    try:
        config = StudyConfig(
            train_sizes=tuple(sorted(args.train_rows)) if args.train_rows else (240, 720),
            test_rows=args.test_rows, replicates=args.replicates, refits=args.refits, level=args.level,
            subsample_fraction=args.subsample_fraction, trees=args.trees, seed=args.seed, threads=args.threads,
            model=args.model, outcome=args.outcome, overlap_threshold=args.overlap_threshold,
            effect_threshold=args.effect_threshold,
        )
        report = run_uncertainty_study(config)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _plot(report, args.output.with_name(f"{args.output.stem}-width.png"))
    args.output.write_text(output)
    print(args.output)


if __name__ == "__main__":
    main()
