import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causal_ml_treatment_optimization.data.cli import main
from causal_ml_treatment_optimization.data.preprocessing import make_preprocessor
from causal_ml_treatment_optimization.data.real import load_dataset
from causal_ml_treatment_optimization.data.sources import RELEASES
from causal_ml_treatment_optimization.data.splits import split_indices


def hillstrom_frame(n: int = 180) -> pd.DataFrame:
    i = np.arange(n)
    return pd.DataFrame({
        "recency": i % 12 + 1,
        "history_segment": np.where(i % 2 == 0, "1) $0 - $100", "2) $100 - $200"),
        "history": 20.5 + i,
        "mens": i % 2,
        "womens": (i + 1) % 2,
        "zip_code": np.where(i % 2 == 0, "Urban", "Rural"),
        "newbie": i % 2,
        "channel": "Web",
        "segment": np.array(["No E-Mail", "Mens E-Mail", "Womens E-Mail"])[i % 3],
        "visit": (i % 7 == 0).astype(int),
        "conversion": (i % 13 == 0).astype(int),
        "spend": (i % 13 == 0) * 26.5,
    })


def criteo_frame(n: int = 120) -> pd.DataFrame:
    i = np.arange(n)
    return pd.DataFrame({
        **{f"f{j}": i / 7 - j for j in range(12)},
        "treatment": (i % 4 != 0).astype(int),
        "conversion": (i % 11 == 0).astype(int),
        "visit": (i % 5 == 0).astype(int),
        "exposure": (i % 4 == 1).astype(int),
    })


@pytest.mark.parametrize("outcome", ["visit", "conversion", "spend"])
def test_hillstrom_mapping_and_all_outcomes(tmp_path: Path, outcome: str) -> None:
    frame = hillstrom_frame()
    frame.loc[0, "history"] = np.nan
    frame.loc[1, "channel"] = "  "
    path = tmp_path / "hillstrom.csv"
    frame.to_csv(path, index=False)
    sample = load_dataset("hillstrom", path, outcome=outcome, max_rows=None, chunk_size=19)
    keep = frame.loc[frame["segment"] != "Womens E-Mail"]
    obs = sample.observed
    np.testing.assert_array_equal(sample.source_rows, keep.index)
    np.testing.assert_array_equal(obs.treatment, (keep["segment"] == "Mens E-Mail").astype(int))
    np.testing.assert_array_equal(obs.outcome, keep[outcome])
    assert obs.outcome.dtype == (np.float64 if outcome == "spend" else np.int8)
    assert tuple(obs.features.columns) == RELEASES["hillstrom"].features
    assert obs.features["history"].isna().sum() == 1
    assert obs.features["channel"].isna().sum() == 1
    assert sample.exposure is None
    assert obs.randomized_propensity is None
    assert sample.provenance.nominal_assignment_probability == 0.5
    assert sample.provenance.scanned_rows == 180
    assert sample.provenance.eligible_rows == 120
    assert sample.provenance.source_scope == "unverified_local_file"


def test_criteo_gzip_assignment_distinct_from_exposure(tmp_path: Path) -> None:
    path = tmp_path / "criteo.csv.gz"
    frame = criteo_frame()
    frame.loc[0, "f11"] = np.nan
    with gzip.open(path, "wt") as stream:
        frame.to_csv(stream, index=False)
    sample = load_dataset("criteo", path, outcome="conversion", max_rows=None, chunk_size=17)
    obs = sample.observed
    np.testing.assert_array_equal(obs.treatment, frame["treatment"])
    np.testing.assert_array_equal(sample.exposure, frame["exposure"])
    np.testing.assert_array_equal(obs.outcome, frame["conversion"])
    assert not np.array_equal(obs.treatment, sample.exposure)
    assert set(obs.features) == {f"f{i}" for i in range(12)}
    assert obs.features["f11"].isna().sum() == 1
    assert obs.randomized_propensity is None
    assert sample.provenance.nominal_assignment_probability is None


def test_subset_is_reproducible_across_chunks_and_filters_before_sampling(tmp_path: Path) -> None:
    path = tmp_path / "hillstrom.csv"
    frame = hillstrom_frame()
    frame.to_csv(path, index=False)
    first = load_dataset("hillstrom", path, max_rows=25, seed=96, chunk_size=13)
    repeat = load_dataset("hillstrom", path, max_rows=25, seed=96, chunk_size=130)
    other = load_dataset("hillstrom", path, max_rows=25, seed=97, chunk_size=13)
    eligible_indices = frame.index[frame["segment"] != "Womens E-Mail"].to_numpy()
    priorities = np.random.Generator(np.random.PCG64(96)).random(len(eligible_indices))
    expected = np.sort(eligible_indices[np.argsort(priorities)[:25]])
    np.testing.assert_array_equal(first.source_rows, expected)
    np.testing.assert_array_equal(first.source_rows, repeat.source_rows)
    pd.testing.assert_frame_equal(first.observed.features, repeat.observed.features)
    assert first.provenance == repeat.provenance
    assert not np.array_equal(first.source_rows, other.source_rows)
    assert first.source_rows[-1] > 25


@pytest.mark.parametrize(("dataset", "column", "value", "message"), [
    ("hillstrom", "segment", "Unknown E-Mail", "segment"),
    ("hillstrom", "mens", 2, "mens"),
    ("hillstrom", "spend", -0.25, "spend"),
    ("hillstrom", "visit", np.nan, "visit"),
    ("criteo", "treatment", 0.5, "treatment"),
    ("criteo", "exposure", np.nan, "exposure"),
    ("criteo", "conversion", 2, "conversion"),
    ("criteo", "f0", np.inf, "f0"),
])
def test_validation_checks_every_scanned_row(
    tmp_path: Path, dataset: str, column: str, value: str | float, message: str,
) -> None:
    path = tmp_path / "invalid.csv"
    frame = hillstrom_frame() if dataset == "hillstrom" else criteo_frame()
    if not isinstance(value, str):
        frame[column] = frame[column].astype(float)
    frame.loc[len(frame) - 1, column] = value
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        load_dataset(dataset, path, max_rows=2, chunk_size=9)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "extra"])
def test_invalid_schema_is_rejected(tmp_path: Path, defect: str) -> None:
    path = tmp_path / "invalid.csv"
    frame = criteo_frame()
    if defect == "missing":
        frame = frame.drop(columns="f0")
    elif defect == "duplicate":
        frame = frame.rename(columns={"f1": "f0"})
    else:
        frame["leaky_feature"] = frame["exposure"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match={"missing": "missing", "duplicate": "duplicate", "extra": "unexpected"}[defect]):
        load_dataset("criteo", path)


def test_invalid_outcome_for_release(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outcome must be one"):
        load_dataset("criteo", tmp_path / "unused.csv", outcome="exposure")


def test_malformed_csv_row_width_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "malformed.csv"
    csv = criteo_frame(6).to_csv(index=False)
    path.write_text(csv.rstrip("\n") + ",extra\n")
    with pytest.raises(ValueError, match="Expected 16 fields"):
        load_dataset("criteo", path, chunk_size=2)


def test_preprocessor_imputes_and_encodes_from_training_only(tmp_path: Path) -> None:
    path = tmp_path / "hillstrom.csv"
    frame = hillstrom_frame(9)
    frame["history"] = [10., 30., 1000., np.nan, 1e6, 1000., 1e9, 1e9, 1000.]
    frame["newbie"] = frame["newbie"].astype(float)
    frame.loc[:4, "newbie"] = np.nan
    frame.loc[3, "channel"] = None
    frame.loc[4, "channel"] = "Holdout channel"
    frame.to_csv(path, index=False)

    sample = load_dataset("hillstrom", path, max_rows=None)
    observed = sample.observed.features
    train, test = observed.iloc[:3], observed.iloc[3:]
    transform = make_preprocessor("hillstrom").fit(train)
    results = transform.transform(test.assign(exposure=1, outcome=1))
    names = transform.get_feature_names_out().tolist()
    assert all("exposure" not in name and "outcome" not in name for name in names)
    assert "categorical__channel_Holdout channel" not in names
    assert "categorical__channel___missing__" in names
    assert transform.transform(train)[2, names.index("numeric__history")] == 20.0
    assert results[0, names.index("numeric__newbie")] == 0.0
    assert np.isfinite(results).all()


def test_command_produces_reproducible_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "criteo.csv"
    frame = criteo_frame()
    frame.to_csv(path, index=False)
    args = ["criteo", "--input", str(path), "--outcome", "conversion", "--max-rows", "100", "--split-seed", "31"]
    main([*args, "--chunk-size", "11"])
    report = json.loads(capsys.readouterr().out)
    main([*args, "--chunk-size", "41"])
    assert report == json.loads(capsys.readouterr().out)
    assert report["overall"]["rows"] == 100
    assert report["overall"]["by_assignment"]["control"]["exposed"] == 0
    assert report["overall"]["by_assignment"]["treated"]["exposed"] > 0
    assert report["outcome"] == "conversion"
    assert sum(part["rows"] for part in report["splits"].values()) == 100
    assert len({part["source_row_sha256"] for part in report["splits"].values()}) == 3


def test_assignment_stratification_and_disjoint_exhaustive_partition() -> None:
    treatment = np.repeat([0, 1], [90, 510])
    first = split_indices(treatment, seed=123)
    repeat = split_indices(treatment, seed=123)
    other = split_indices(treatment, seed=124)
    parts = (first.train, first.validation, first.test)
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(treatment)))
    for actual, expected in zip(parts, (repeat.train, repeat.validation, repeat.test), strict=True):
        np.testing.assert_array_equal(actual, expected)
        assert abs(treatment[actual].mean() - treatment.mean()) < 0.02
        assert not actual.flags.writeable
    assert not np.array_equal(first.train, other.train)


def test_grouped_split_keeps_all_rows_of_each_group_together() -> None:
    groups = np.repeat(np.arange(35), 4)
    treatment = np.tile([0, 0, 1, 1], 35)
    split = split_indices(treatment, groups=groups, seed=8)
    parts = (split.train, split.validation, split.test)
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(groups)))
    train, validation, test = (set(groups[rows]) for rows in parts)
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


def test_split_rejects_unsupported_assignments_and_groups() -> None:
    with pytest.raises(ValueError, match="three observations"):
        split_indices([0, 1, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="binary"):
        split_indices([0, 1, 2])
    with pytest.raises(ValueError, match="nonmissing ID"):
        split_indices([0, 1] * 10, groups=[None] * 20)
    with pytest.raises(ValueError, match="fractions"):
        split_indices([0, 1] * 10, validation_fraction=0.8, test_fraction=0.3)
