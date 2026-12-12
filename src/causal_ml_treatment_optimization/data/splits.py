"""Reproducible split indices that keep known groups intact."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.model_selection import GroupShuffleSplit, train_test_split

Indices = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class SplitIndices:
    train: Indices
    validation: Indices
    test: Indices


def split_indices(
    treatment: ArrayLike,
    *,
    seed: int = 0,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    groups: ArrayLike | None = None,
) -> SplitIndices:
    """Stratify by assignment or keep supplied group IDs within a single split."""
    if (
        not isfinite(validation_fraction) or not isfinite(test_fraction)
        or min(validation_fraction, test_fraction) <= 0 or validation_fraction + test_fraction >= 1
    ):
        raise ValueError("Validation and test fractions must be positive and sum to less than one")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    assignment = np.asarray(treatment)
    if assignment.ndim != 1 or not np.isin(assignment, [0, 1]).all():
        raise ValueError("treatment must be a one-dimensional binary array")
    if min(np.count_nonzero(assignment == arm) for arm in (0, 1)) < 3:
        raise ValueError("At least three observations per assignment arm are needed")
    indices = np.arange(len(assignment), dtype=np.int64)
    held_out = validation_fraction + test_fraction
    test_ratio = test_fraction / held_out
    first_seed, second_seed = map(int, np.random.SeedSequence(seed).generate_state(2))
    try:
        if groups is None:
            train, hold = train_test_split(
                indices, test_size=held_out, stratify=assignment, random_state=first_seed,
            )
            validation, test = train_test_split(
                hold, test_size=test_ratio, stratify=assignment[hold], random_state=second_seed,
            )
        else:
            group_ids = np.asarray(groups, dtype=object)
            if group_ids.shape != assignment.shape or pd.isna(group_ids).any():
                raise ValueError("groups must contain one nonmissing ID per row")
            group_codes, _ = pd.factorize(group_ids)
            first = GroupShuffleSplit(n_splits=1, test_size=held_out, random_state=first_seed)
            train, hold = next(first.split(indices, groups=group_codes))
            second = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=second_seed)
            val_positions, test_positions = next(second.split(hold, groups=group_codes[hold]))
            validation, test = hold[val_positions], hold[test_positions]
    except ValueError as exc:
        raise ValueError(f"Could not form split with these fractions and groups: {exc}") from exc

    parts = [np.sort(part) for part in (train, validation, test)]
    for part in parts:
        if len(np.unique(assignment[part])) != 2:
            raise ValueError("Every split must contain both assignment arms. Use more data or adjust fractions.")
        part.setflags(write=False)
    return SplitIndices(*parts)
