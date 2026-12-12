"""Run a bounded CPU comparison and persist diagnostic and policy evidence."""

import argparse
import json
import platform
from collections.abc import Sequence
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..data.real import load_dataset
from ..data.splits import Indices, split_indices
from ..data.synthetic import SyntheticConfig, generate_synthetic
from ..data.types import FloatArray, ObservedData
from ..diagnostics.balance import overlap
from ..diagnostics.plots import save_balance_plot, save_overlap_plot
from ..estimators.baselines import BaselineConfig, compare_baselines


def _synthetic_data(
    args: argparse.Namespace,
) -> tuple[ObservedData, ObservedData, FloatArray, bool, dict[str, object]]:
    outcome = args.outcome or "binary"
    if outcome not in ("binary", "continuous"):
        raise ValueError("Synthetic outcome must be binary or continuous")
    if args.rows < 15:
        raise ValueError("Use at least 15 synthetic rows")
    streams = np.random.SeedSequence(args.seed).spawn(3)
    train_rows, validation_rows = args.rows * 3 // 5, args.rows // 5
    rows = (train_rows, validation_rows, args.rows - train_rows - validation_rows)
    configs = [
        SyntheticConfig(
            n_samples=count, seed=int(stream.generate_state(1)[0]), outcome=outcome, assignment=args.assignment,
            observed_confounding=args.observed_confounding, randomized_propensity=args.randomized_propensity,
            outcome_intercept=-2.0 if outcome == "binary" else 0.0,
            effect_scale=0.12 if outcome == "binary" else 0.2,
        )
        for count, stream in zip(rows, streams, strict=True)
    ]
    training = generate_synthetic(configs[0])
    test = generate_synthetic(configs[2])
    manifest = {
        "dataset": "synthetic",
        "validation_used": False,
        "partitions": {name: asdict(config) for name, config in zip(
            ("train", "validation", "test"), configs, strict=True,
        )},
        "simulation_truth_overlap": asdict(overlap(test.observed.treatment, test.truth.propensity)),
    }
    return training.observed, test.observed, test.truth.cate, outcome == "binary", manifest


def _select_rows(data: ObservedData, indices: Indices) -> ObservedData:
    return replace(data, features=data.features.iloc[indices], treatment=data.treatment[indices],
                   outcome=data.outcome[indices])


def _released_data(
    args: argparse.Namespace,
) -> tuple[ObservedData, ObservedData, None, bool, dict[str, object]]:
    if args.input is None:
        raise ValueError("Public-data comparisons require a local --input")
    outcome = args.outcome or "visit"
    sample = load_dataset(args.dataset, args.input, outcome=outcome, max_rows=args.rows, seed=args.seed)
    indices = split_indices(sample.observed.treatment, seed=args.seed)
    partitions = {}
    for name in ("train", "validation", "test"):
        part = getattr(indices, name)
        rows = sample.source_rows[part].astype("<i8", copy=False)
        partitions[name] = {"rows": len(rows), "source_row_sha256": sha256(rows.tobytes()).hexdigest()}
    manifest = {
        "dataset": args.dataset,
        "outcome": outcome,
        "provenance": asdict(sample.provenance),
        "split_seed": args.seed,
        "validation_used": False,
        "partitions": partitions,
    }
    return (
        _select_rows(sample.observed, indices.train), _select_rows(sample.observed, indices.test),
        None, outcome != "spend", manifest,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare conventional response-targeting baselines on CPU")
    parser.add_argument("--dataset", choices=("synthetic", "hillstrom", "criteo"), default="synthetic")
    parser.add_argument("--input", type=Path, help="Local CSV or gzip CSV for a public dataset")
    parser.add_argument("--outcome", help="binary or continuous for synthetic, or a released outcome name")
    parser.add_argument("--assignment", choices=("randomized", "observational"), default="randomized")
    parser.add_argument("--randomized-propensity", type=float, default=0.5)
    parser.add_argument("--observed-confounding", type=float, default=3.0)
    parser.add_argument("--rows", type=int, default=4000, help="Synthetic rows or public-data subset cap")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--budget", type=float, action="append", help="Unit-cost treatment fraction, repeatable")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--propensity-clip", type=float, default=0.02, help="Estimated propensity clip, 0 disables it")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/m3"))
    args = parser.parse_args(argv)

    try:
        config = BaselineConfig(
            budget_fractions=tuple(args.budget) if args.budget else (0.2, 1.0),
            seed=args.seed, threads=args.threads, confidence=args.confidence,
            propensity_clip=args.propensity_clip or None,
        )
        if args.dataset == "synthetic":
            if args.input is not None:
                raise ValueError("--input applies to public datasets")
            train, test, truth, binary, manifest = _synthetic_data(args)
        else:
            train, test, truth, binary, manifest = _released_data(args)
        result = compare_baselines(train, test, binary=binary, config=config, true_cate=truth)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    manifest["software"] = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        **{name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "matplotlib")},
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    save_balance_plot(result.diagnostics.balance, output / "balance.png")
    save_overlap_plot(result.diagnostics.overlap, output / "overlap.png")
    report = output / "report.json"
    report.write_text(json.dumps({"manifest": manifest, **asdict(result)}, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()
