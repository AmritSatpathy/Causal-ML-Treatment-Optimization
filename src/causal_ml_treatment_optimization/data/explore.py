"""Descriptive summaries for released samples and split manifests."""

from dataclasses import asdict
from hashlib import sha256

import numpy as np

from .real import RealSample
from .splits import Indices, SplitIndices


def _summarize_rows(sample: RealSample, rows: Indices) -> dict[str, object]:
    observed = sample.observed
    assignment = observed.treatment[rows]
    outcomes = observed.outcome[rows]
    groups: dict[str, object] = {}
    for arm, key in ((0, "control"), (1, "treated")):
        mask = assignment == arm
        selected = outcomes[mask]
        groups[key] = {
            "rows": int(mask.sum()),
            "mean_outcome": float(selected.mean()) if selected.size else None,
            "positive_outcomes": int((selected > 0).sum()),
            "exposed": int(sample.exposure[rows][mask].sum()) if sample.exposure is not None else None,
        }
    return {"rows": len(rows), "by_assignment": groups}


def summarize_sample(
    sample: RealSample, splits: SplitIndices, *, split_seed: int,
    validation_fraction: float, test_fraction: float,
) -> dict[str, object]:
    """Report observed counts, missingness and row-based split fingerprints."""
    partitions = {}
    for name in ("train", "validation", "test"):
        indices = getattr(splits, name)
        source_rows = sample.source_rows[indices].astype("<i8", copy=False)
        partitions[name] = {
            **_summarize_rows(sample, indices),
            "source_row_sha256": sha256(source_rows.tobytes()).hexdigest(),
        }
    return {
        "provenance": asdict(sample.provenance),
        "outcome": sample.outcome_name,
        "overall": _summarize_rows(sample, np.arange(len(sample.source_rows), dtype=np.int64)),
        "missing_features": {
            column: int(count) for column, count in sample.observed.features.isna().sum().items()
        },
        "split_seed": split_seed,
        "validation_fraction": validation_fraction,
        "test_fraction": test_fraction,
        "splits": partitions,
    }
