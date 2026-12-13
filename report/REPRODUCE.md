# Reproduce the study

The [report](README.md) and its [aggregate evidence](evidence/summary.json), [ablation table](evidence/ablation.csv), [diagnostic figures](evidence/diagnostics.pdf), and [sensitivity figures](evidence/policy-sensitivity.pdf) are included with the source. Run the commands below from the repository root with Python 3.12 and uv. The synthetic study and its figures use CPU and require no dataset download.

## Install and smoke-test

```bash
uv sync --locked
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked pytest -q
uv run --locked causal-study --study smoke
```

The smoke run exercises the pipeline on a small randomized and weak-overlap design. Use the frozen primary run for the reported endpoint. [Study definitions](../src/causal_ml_treatment_optimization/experiments/sensitivity.py)

## Reproduce the synthetic results

```bash
uv run --locked causal-study --study primary --workers 6
uv run --locked causal-study --study exploratory --workers 2
uv run --locked python -m causal_ml_treatment_optimization.experiments.sensitivity_plots
```

The primary and exploratory commands each write `manifest.json`, `results.json`, and `runtime.json` under `artifacts/m10/<study>/`. The manifest specifies the seeds, budgets, model settings, platform and software. `results.json` records each replicate and its summary. Timing is recorded separately. The primary run took about five minutes in the verified CPU environment. Worker counts can be lowered for a smaller machine. The plotting step writes the ablation CSV and both PDFs from the saved exploratory results. [Run details](../PROGRESS.md)

## Reproduce the public-data results

The bounded acquisition commands place data under the ignored `data/raw/` directory. Hillstrom uses the checksum-pinned challenge file. Criteo uses revision-checked viewer windows. The Criteo acquisition manifest links the resulting CSV to its source revision and viewer offsets.

```bash
mkdir -p artifacts/m2
uv run --locked causal-data hillstrom --download --max-rows 2000 --seed 42 --split-seed 13 \
  > artifacts/m2/hillstrom-visit.json
uv run --locked causal-data criteo --download --preview-rows 1000 --max-rows 1000 --seed 42 --split-seed 13 \
  > artifacts/m2/criteo-visit.json
uv run --locked python -m causal_ml_treatment_optimization.experiments.public_policies \
  --hillstrom data/raw/hillstrom-2008.csv \
  --criteo data/raw/criteo-v2.1-preview-1000.csv \
  --criteo-preview-manifest artifacts/m2/criteo-visit.json
```

The public runner also accepts previously acquired files with the corresponding metadata. The loader validates Hillstrom against the pinned SHA-256 for both delivery sources. It validates the Criteo preview against the SHA-256 in the acquisition manifest. Compare both input digests with the `public.outcomes` records in the [aggregate evidence](evidence/summary.json). The run writes `artifacts/m10/public/report.json` with test counts, split fingerprints, and paired offline estimates. [Provenance rules](../docs/decisions/0002-public-release-provenance.md)

## Rebuild and inspect the evidence package

```bash
uv run --locked python -m causal_ml_treatment_optimization.experiments.report_evidence \
  --public-report artifacts/m10/public/report.json \
  --output-dir artifacts/m11/evidence

diff -qr report/evidence artifacts/m11/evidence
```

For a synthetic-only export, omit `--public-report` and compare the `primary` and `exploratory` sections. The exporter checks manifests, replicate identities, refit accounting, feasibility, and paired arithmetic before aggregating. It regenerates the synthetic figures from the saved exploratory results. On the same platform, worker counts, and locked package versions, the clean-environment check reproduced the full evidence package byte-for-byte. Platform and worker metadata enter the manifest digests. On a different environment, compare the cases, seeds and reported measurements as well as the digests. [Verification record](../PROGRESS.md) · [Exporter](../src/causal_ml_treatment_optimization/experiments/report_evidence.py)

| Report content | Evidence key or file | Run output |
| --- | --- | --- |
| Protocol, primary contrast, policy values, penalties and matched-count comparison | `primary` in [summary.json](evidence/summary.json) | `artifacts/m10/primary/manifest.json` and `results.json` |
| Exploratory counts, interval coverage and rare-segment reach | `exploratory` in [summary.json](evidence/summary.json) | `artifacts/m10/exploratory/results.json` |
| Scenario contrasts | [ablation.csv](evidence/ablation.csv) | `cases` in the exploratory results |
| Weak-overlap diagnostics and sensitivity figures | [Diagnostics](evidence/diagnostics.pdf) and [sensitivity](evidence/policy-sensitivity.pdf) | `runs` and `cases` in the exploratory results |
| Public endpoint estimates and source hashes | `public` in [summary.json](evidence/summary.json) | `artifacts/m10/public/report.json` and the acquisition reports |

## Data use and redistribution

- The included evidence consists of synthetic figures and aggregate statistics. Keep downloaded rows in `data/` and run outputs in `artifacts/`. The repository ignores both directories.
- The Hillstrom challenge supplies a CSV for analysis. Explicit redistribution permission remains unverified. Obtain the data from the original challenge for reproduction. [MineThatData challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
- Criteo lists the corrected data under CC BY-NC-SA 4.0. Retain attribution and review the noncommercial and share-alike terms for any sharing of covered data or adaptations. Cite the benchmark and retain the release identifier when reporting results. [Publisher and erratum](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Synthetic truth supports the primary paired comparison. Public results are bounded offline point estimates, and the Criteo conversion test split had zero events. Live deployment value, richer assignment metadata, and full-archive equivalence remain open. [Report limitations](README.md#limitations)
