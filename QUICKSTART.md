# Quickstart

Use Python 3.12 and uv from the repository root. The starter environment contains NumPy, pandas and pytest.

```bash
uv sync --locked
uv run --locked pytest -q
```

Generate a rare binary outcome with imbalanced randomized assignment.

```bash
uv run --locked python - <<'PY'
from causal_ml_treatment_optimization.data.synthetic import SyntheticConfig, generate_synthetic

sample = generate_synthetic(SyntheticConfig(
    n_samples=2_000,
    seed=11,
    outcome="binary",
    effect="constant",
    effect_scale=0.008,
    outcome_intercept=-5.0,
    randomized_propensity=0.15,
    n_irrelevant=2,
))

observed = sample.observed
print(observed.features.head())
print("Treated fraction", observed.treatment.mean())
print("Observed event rate", observed.outcome.mean())
print("Oracle ATE on generated rows", sample.truth.cate.mean())
PY
```

Use the observed fields for fitting and reserve the row-aligned truth object for simulation metrics. For weak overlap, set `assignment="observational", observed_confounding=7.0`. Add `deterministic_overlap_cutoff=0.6` for zero support on one arm in each tail. Set `hidden_confounding=1.5` in observational mode to induce a shared unobserved cause of outcome and assignment. Use independent sample seeds for disjoint training, validation and evaluation samples. See the [DGP derivation](docs/learning/synthetic-dgp.md) for parameter units and examples.

## Public data

The following commands explicitly request acquisition and write JSON summaries under the ignored `artifacts/` directory. Hillstrom uses the verified original CSV. Criteo retrieves 1,000 rows from the Hugging Face viewer at the pinned release revision, split across bounded windows.

```bash
mkdir -p artifacts/m2
uv run --locked causal-data hillstrom --download --max-rows 2000 --seed 42 --split-seed 13 > artifacts/m2/hillstrom-visit.json
uv run --locked causal-data criteo --download --preview-rows 1000 --max-rows 1000 --seed 42 --split-seed 13 > artifacts/m2/criteo-visit.json
```

Select `--outcome conversion` on either dataset or `--outcome spend` on Hillstrom. Use `--input path/to/file.csv` or `--input path/to/file.csv.gz` for a local snapshot. With a separately acquired corrected Criteo archive, this command scans the full local file in chunks and retains a reproducible sample.

```bash
uv run --locked causal-data criteo --input data/raw/criteo-research-uplift-v2.1.csv.gz \
  --max-rows 10000 --chunk-size 50000 --seed 42 --split-seed 13
```

The manifest records dataset terms, release and artifact SHA-256 hashes, sample and split seeds, observed counts and split fingerprints. The Criteo viewer path records the exact windows. When using a saved viewer CSV as standalone local input, its hash still identifies the artifact but its release scope is unverified without the acquisition metadata.

Use the observed feature frame to fit preprocessing. This example assumes the Hillstrom CSV has already been acquired.

```python
from pathlib import Path

from causal_ml_treatment_optimization.data.preprocessing import make_preprocessor
from causal_ml_treatment_optimization.data.real import load_dataset
from causal_ml_treatment_optimization.data.splits import split_indices

sample = load_dataset("hillstrom", Path("data/raw/hillstrom-2008.csv"), max_rows=2_000, seed=42)
data = sample.observed
splits = split_indices(data.treatment, seed=13)
encoder = make_preprocessor("hillstrom").fit(data.features.iloc[splits.train])
x_train = encoder.transform(data.features.iloc[splits.train])
x_test = encoder.transform(data.features.iloc[splits.test])
```

The Criteo viewer sample is for development checks. Use the [data provenance decision](docs/decisions/0002-public-release-provenance.md) and [research protocol](RESEARCH.md#dataset-evidence-and-open-provenance-questions) when interpreting real-data results.

## Conventional baselines and diagnostics

Run the fixed CPU development comparisons. Each command writes `report.json`, `balance.png` and `overlap.png`.

```bash
uv run --locked causal-baselines --rows 4000 --seed 42 --output-dir artifacts/m3/synthetic-randomized
uv run --locked causal-baselines --rows 4000 --seed 42 --assignment observational --observed-confounding 4 \
  --outcome continuous --output-dir artifacts/m3/synthetic-observational
uv run --locked causal-baselines --dataset hillstrom --input data/raw/hillstrom-2008.csv --rows 2000 --seed 42 \
  --output-dir artifacts/m3/hillstrom-visit
```

The default unit-cost budget fractions are 0.2 and 1.0. Pass repeated `--budget` flags to replace that grid. Model training and inference use one CPU thread by default. Train and test synthetic cohorts come from separate seed streams. The fixed benchmark reserves a validation configuration for synthetic runs and a validation partition for real data. Neither contributes to M3 fitting or selection.

The report keeps `prediction_metrics` on observed outcomes, `policy_metrics` on fixed held-out decisions, and `diagnostics` on treatment groups and support. Estimated propensities use a default 0.02 clip, with raw overlap still reported. See the [benchmark design](docs/decisions/0003-conventional-baseline-evaluation.md) for estimands and interval assumptions.
