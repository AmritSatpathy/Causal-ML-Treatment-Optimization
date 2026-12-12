"""Command line entry point for public-data exploration."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .explore import summarize_sample
from .real import load_dataset
from .sources import fetch_dataset
from .splits import split_indices


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate and summarize a public treatment dataset")
    parser.add_argument("dataset", choices=("hillstrom", "criteo"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Local release CSV or CSV.gz")
    source.add_argument("--download", action="store_true", help="Acquire Hillstrom or a byte-capped Criteo preview")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--preview-rows", type=int, default=1_000, help="Number of rows in a Criteo viewer preview")
    parser.add_argument("--outcome", default="visit", help="visit, conversion, or Hillstrom spend")
    parser.add_argument("--max-rows", type=int, default=10_000, help="Maximum eligible rows retained during sampling")
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0, help="Subset seed")
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    args = parser.parse_args(argv)
    try:
        path = (
            fetch_dataset(args.dataset, args.data_dir, preview_rows=args.preview_rows)
            if args.download else args.input
        )
        sample = load_dataset(
            args.dataset, path, outcome=args.outcome,
            max_rows=args.max_rows, seed=args.seed, chunk_size=args.chunk_size,
        )
        split_options = {
            "validation_fraction": args.validation_fraction,
            "test_fraction": args.test_fraction,
        }
        splits = split_indices(sample.observed.treatment, seed=args.split_seed, **split_options)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = summarize_sample(sample, splits, split_seed=args.split_seed, **split_options)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
