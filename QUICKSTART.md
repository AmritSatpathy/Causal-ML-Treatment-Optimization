# Quickstart

Use Python 3.12 and uv from the repository root. The lock pins the experiment and test dependencies.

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

## S-, T- and X-learners

Run the two fixed CPU comparisons with common training and evaluation cohorts within each run.

```bash
uv run --locked causal-metalearners --propensity 0.8 --output artifacts/m4/randomized-binary.json
uv run --locked causal-metalearners --assignment observational --outcome continuous --effect linear \
  --output artifacts/m4/observational-continuous.json
```

Use repeated `--model` flags to select a subset of the three families. The Python API additionally accepts `effect_model` for the X-learner's pseudo-effect regressions.

```python
from causal_ml_treatment_optimization.data.synthetic import SyntheticConfig, generate_synthetic
from causal_ml_treatment_optimization.estimators.metalearners import MetaLearnerConfig, fit_metalearner

train = generate_synthetic(SyntheticConfig(seed=23, outcome="binary", randomized_propensity=0.8))
test = generate_synthetic(SyntheticConfig(n_samples=100, seed=24, outcome="binary", randomized_propensity=0.8))
config = MetaLearnerConfig("x", model="linear", effect_model="random_forest", seed=23)
learner = fit_metalearner(train.observed, binary=True, config=config)
effect = learner.effect(test.observed.features)
```

Run the optional reference check with its own pinned dependencies. The main dependency lock stays usable for all repository commands.

```bash
PYTHONPATH=src uv run --no-project --script tests/reference/metalearners_econml.py
```

See the [meta-learner decision record](docs/decisions/0004-s-t-x-metalearners.md) for the mixture, probability scale, and alignment with EconML.

## R- and DR-learners

Run both cross-fitted learners on a common synthetic cohort. The runner reports CATE error, the propensity source, and how many training rows were clipped, trimmed, or retained.

```bash
uv run --locked causal-orthogonal --output artifacts/m5/observational.json
uv run --locked causal-orthogonal --propensity-trim 0.12 --output artifacts/m5/observational-trimmed.json
uv run --locked causal-orthogonal --assignment randomized --outcome binary --randomized-propensity 0.3 \
  --output artifacts/m5/randomized-binary.json
```

Use `--folds`, `--nuisance-model`, and `--effect-model` to configure the fits. For direct use, call `fit_orthogonal_learner(train.observed, binary=False, config=OrthogonalConfig("r"))` from the `estimators.orthogonal` module and pass holdout covariates to `effect`. You can inspect raw out-of-fold nuisance predictions with `cross_fit_nuisance`.

Run the optional isolated reference check.

```bash
PYTHONPATH=src uv run --no-project --script tests/reference/orthogonal_econml.py
```

Review the [M5 design decision](docs/decisions/0005-cross-fitted-r-dr-learners.md) for fold, propensity, and support conventions.

## Honest forest and held-out evaluation

Run a seeded comparison of the causal forest and the five implemented meta-learners on shared splits. The default cap is 20% and each model uses one CPU thread.

```bash
uv run --locked causal-evaluate --output artifacts/m6/synthetic-randomized.json
uv run --locked causal-evaluate --assignment observational --outcome continuous \
  --output artifacts/m6/synthetic-observational.json
uv run --locked causal-evaluate --dataset hillstrom --input data/raw/hillstrom-2008.csv \
  --output artifacts/m6/hillstrom-visit.json
```

Acquire Hillstrom first using the public-data command above. The runner also accepts local Criteo files. It writes a JSON report and a companion `-curves.png` figure. Use `--trees`, `--max-depth`, `--min-samples-leaf`, `--max-samples` and `--threads` to set the forest fit. Use `--no-inference` to skip forest intervals. Criteo reports use point estimates for both forest effects and policy value. [Metric definitions and assumptions](docs/decisions/0006-honest-forest-and-effects-evaluation.md)

## CATE uncertainty and coverage

Run the small CPU study with linear and nonlinear effects, two training sizes, and a weak-overlap setting.

```bash
uv run --locked causal-uncertainty --output artifacts/m7/coverage.json
uv run --locked causal-uncertainty --outcome binary --train-rows 250 --test-rows 180 \
  --replicates 2 --refits 10 --trees 24 --level 0.9 --output artifacts/m7/binary-coverage.json
```

Use repeated `--train-rows` flags to compare sample sizes. The report counts completed and failed refits and shows coverage and width by effect and overlap strata. The companion `-width.png` compares overall coverage and width, with each point labeled by training sample size.

For a fixed set of scoring covariates, call `fit_effect_refits` in `uncertainty.refits` with a fitted learner's training configuration and a `RefitConfig`. Use `result.summary.spread` alongside the separately fitted full-training CATE estimate when two or more refits succeed. See the [interval protocol](docs/decisions/0007-refit-uncertainty-and-coverage.md) for the interpretation of the heuristic ranges and forest intervals.

## Budget-constrained allocation

Run the CPU comparison with one T-learner, independent randomized binary cohorts, and shared hypothetical treatment costs and conversion values. The second command tightens the coverage cap from 25% to 10% while keeping the same spend limit of 36.

```bash
uv run --locked causal-allocate --output artifacts/m8/report.json
uv run --locked causal-allocate --max-fraction 0.10 --output artifacts/m8/tighter-coverage.json
```

The reports pair outcome and net-value objectives with uniform and heterogeneous costs. Each comparison records spend, treatment count, estimated objective, fractional bound and regret against the exact synthetic oracle. Use `--budget`, `--max-fraction`, `--conversion-value`, and `--seed` to vary the comparison.

```python
from causal_ml_treatment_optimization.policies.allocation import allocate, treatment_scores

effect = [0.20, 0.12, 0.30, -0.05]
cost = [0.50, 1.0, 1.25, 0.0]
scores = treatment_scores(effect, objective="net_value", costs=cost, conversion_values=10)
policy = allocate(scores, costs=cost, budget=1.75, max_fraction=0.5, bound=True)
print(policy.selected, policy.spend, policy.objective_value)
```

Pass `method="greedy"` for the faster heuristic or pass a boolean `eligible` vector to enforce a prespecified row-level screen. The default `method="auto"` selects exact top-k when all candidate costs are equal and uses integer optimization otherwise. [Solver and oracle details](docs/decisions/0008-budget-constrained-allocation.md)

## Uncertainty-aware policy comparison

Run the bounded CPU comparisons on independently seeded training, validation, and test cohorts.

```bash
uv run --locked causal-policy --output artifacts/m9/report.json
uv run --locked causal-policy --model lightgbm --objective net_value \
  --cost-scenario heterogeneous --assignment observational --refits 16 --budget-per-row 0.12 \
  --output artifacts/m9/observational-net-value.json
```

The default run uses a linear T-learner, 24 bootstrap refits, a budget of 0.20 per eligible row, and a 20% coverage cap. The report records validation DR values for each candidate penalty, the chosen penalty, test selection fingerprints, spend, true synthetic regret, and paired offline values against no treatment and point uplift. The randomized run includes conditional intervals. Both runs use hypothetical costs and conversion values. [Interpretation and assumptions](docs/decisions/0009-uncertainty-aware-policy-evaluation.md)

## Frozen study and sensitivity analysis

The primary mode uses the prespecified 100 replicates and 100 bootstrap refits per replicate. The exploratory mode runs 18 scenarios on eight shared seeds. Use `--study smoke` for a four-replicate integration check. The recorded primary run took about five minutes with six CPU workers and one thread per fit.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked causal-study --study primary --workers 6
uv run --locked causal-study --study exploratory --workers 2
uv run --locked python -m causal_ml_treatment_optimization.experiments.sensitivity_plots
```

The study writes `manifest.json`, `results.json` and `runtime.json` under `artifacts/m10/<study>/`. The plot command writes two PDFs and `ablation.csv` to `artifacts/m10/figures/` from the saved exploratory results.

Run the bounded public comparisons from existing local files and pass the M2 acquisition report to preserve Criteo preview provenance. Follow the [public-data commands](#public-data) to acquire the inputs.

```bash
uv run --locked python -m causal_ml_treatment_optimization.experiments.public_policies \
  --hillstrom data/raw/hillstrom-2008.csv \
  --criteo data/raw/criteo-v2.1-preview-1000.csv \
  --criteo-preview-manifest artifacts/m2/criteo-visit.json
```

The public command writes `artifacts/m10/public/report.json` with paired test point estimates for visits, conversion, and Hillstrom spend. The Criteo example uses a bounded viewer preview with limited outcome support. [Study assumptions and scope](docs/decisions/0010-frozen-study-and-sensitivity.md)

To rebuild the research report's evidence from those results, follow the [reproduction guide](report/REPRODUCE.md#rebuild-and-inspect-the-evidence-package).
