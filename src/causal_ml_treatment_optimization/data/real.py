"""Schema-validated Hillstrom and Criteo samples with release provenance."""

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .sources import RELEASES, DatasetFile, DatasetName, DatasetRelease, SourceScope, sha256_file, validate_header
from .types import BinaryArray, ObservedData

_HILLSTROM_ARMS = {"No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2}


@dataclass(frozen=True, slots=True)
class DatasetProvenance:
    dataset: DatasetName
    release: str
    documentation_url: str
    published_file_url: str
    retrieval_url: str | None
    terms: str
    published_release_sha256: str
    file_sha256: str
    source_scope: SourceScope
    viewer_windows: tuple[tuple[int, int], ...]
    scanned_rows: int
    eligible_rows: int
    sample_seed: int
    requested_rows: int | None
    nominal_assignment_probability: float | None


@dataclass(frozen=True, slots=True)
class RealSample:
    observed: ObservedData
    provenance: DatasetProvenance
    outcome_name: str
    source_rows: NDArray[np.int64]
    exposure: BinaryArray | None


def _validate_records(rows: pd.DataFrame, release: DatasetRelease) -> pd.DataFrame:
    if not isinstance(rows.index, pd.RangeIndex):
        raise ValueError("CSV row width does not match the header")
    for feature in release.numeric:
        if np.isinf(rows[feature].to_numpy(dtype=np.float64)).any():
            raise ValueError(f"{feature} must be finite where present")

    binary_columns = [name for name in release.outcomes if name != "spend"]
    if release.name == "hillstrom":
        arms = rows[release.assignment].str.strip()
        if not arms.isin(_HILLSTROM_ARMS).all():
            raise ValueError("Hillstrom segment contains missing or unknown assignment labels")
        spend = rows["spend"].to_numpy(dtype=np.float64)
        if not np.isfinite(spend).all() or (spend < 0).any():
            raise ValueError("Hillstrom spend must be finite and nonnegative")
        for name in ("mens", "womens", "newbie"):
            if not rows[name].dropna().isin([0, 1]).all():
                raise ValueError(f"Hillstrom {name} must be 0 or 1 where present")
        rows[release.assignment] = arms.map(_HILLSTROM_ARMS).astype(np.int8)
    else:
        binary_columns.extend((release.assignment, "exposure"))
    for name in binary_columns:
        if not rows[name].isin([0, 1]).all():
            raise ValueError(f"{release.name} {name} must be 0 or 1 and nonmissing")

    return rows.loc[rows[release.assignment] != 2] if release.name == "hillstrom" else rows


def load_dataset(
    name: DatasetName,
    source: Path | DatasetFile,
    *,
    outcome: str = "visit",
    max_rows: int | None = 10_000,
    seed: int = 0,
    chunk_size: int = 50_000,
) -> RealSample:
    """Validate and sample a local CSV or gzip CSV using bounded memory for finite max_rows."""
    release = RELEASES[name]
    if outcome not in release.outcomes:
        raise ValueError(f"{name} outcome must be one of {release.outcomes}")
    if max_rows is not None and (type(max_rows) is not int or max_rows < 1):
        raise ValueError("max_rows must be a positive integer or None")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(source, DatasetFile) and source.dataset != name:
        raise ValueError("Acquired file belongs to a different dataset")
    path = source.path if isinstance(source, DatasetFile) else source
    digest = sha256_file(path)
    if isinstance(source, DatasetFile) and digest != source.sha256:
        raise ValueError("File SHA-256 differs from the acquired artifact")
    scope: SourceScope = "unverified_local_file"
    if digest == release.sha256:
        scope = "verified_full_release"
    elif isinstance(source, DatasetFile) and source.scope == "release_preview":
        scope = "release_preview"

    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
    validate_header(header, release)
    unexpected = sorted(set(header).difference(release.columns))
    if unexpected:
        raise ValueError(f"{name} CSV contains unexpected columns: {', '.join(unexpected)}")

    different_type = set(release.categorical)
    if name == "hillstrom":
        different_type.add(release.assignment)
    dtypes = {column: "string" if column in different_type else "float64" for column in header}
    sampler = np.random.Generator(np.random.PCG64(seed))
    retained: list[pd.DataFrame] = []
    selected: pd.DataFrame | None = None
    scanned_rows = eligible_rows = 0
    with pd.read_csv(path, encoding="utf-8-sig", dtype=dtypes, chunksize=chunk_size) as chunks:
        for chunk in chunks:
            scanned_rows += len(chunk)
            eligible = _validate_records(chunk, release)
            eligible_rows += len(eligible)
            if eligible.empty:
                continue
            eligible = eligible.assign(_source_row=eligible.index.to_numpy(dtype=np.int64))
            if max_rows is None:
                retained.append(eligible)
            else:
                eligible["_priority"] = sampler.random(len(eligible))
                candidates = eligible if selected is None else pd.concat([selected, eligible])
                selected = candidates.nsmallest(max_rows, ["_priority", "_source_row"])
    if eligible_rows == 0:
        raise ValueError(f"{name} contains no eligible rows")
    if selected is None:
        selected = pd.concat(retained)
    sample = selected.sort_values("_source_row").reset_index(drop=True)

    features = sample.loc[:, list(release.features)].copy()
    for column in release.categorical:
        values = features[column].str.strip().replace("", pd.NA)
        features[column] = values.astype(object).where(values.notna(), np.nan)
    observed = ObservedData(
        features=features,
        treatment=sample[release.assignment].to_numpy(dtype=np.int8),
        outcome=sample[outcome].to_numpy(dtype=np.float64 if outcome == "spend" else np.int8),
    )
    provenance = DatasetProvenance(
        dataset=name,
        release=release.release,
        documentation_url=release.description_url,
        published_file_url=release.urls[0],
        retrieval_url=source.retrieval_url if isinstance(source, DatasetFile) else None,
        terms=release.terms,
        published_release_sha256=release.sha256,
        file_sha256=digest,
        source_scope=scope,
        viewer_windows=source.viewer_windows if isinstance(source, DatasetFile) else (),
        scanned_rows=scanned_rows,
        eligible_rows=eligible_rows,
        sample_seed=seed,
        requested_rows=max_rows,
        nominal_assignment_probability=release.nominal_assignment_probability,
    )
    return RealSample(
        observed=observed,
        provenance=provenance,
        outcome_name=outcome,
        source_rows=sample["_source_row"].to_numpy(dtype=np.int64),
        exposure=sample[release.exposure].to_numpy(dtype=np.int8) if release.exposure else None,
    )
