# Progress

## 2026-12-12

Reviewed the repository and milestone documentation. Verified M2 by rerunning all 63 existing tests and replaying the verified Hillstrom and Criteo development artifacts at chunk sizes 701 and 3,000. Both runs reproduced their checksums, selected cohort summaries and split fingerprints.

**M3 complete.** Added assignment and outcome summaries, independent-arm intervals, crude and Hájek ATE contrasts, raw and weighted balance, propensity overlap, arm-specific ESS, and reproducible balance and overlap figures. Implemented fixed logistic or ridge, random forest and LightGBM response models, and no-treatment, random, feasible treat-all, constant-ATE and response-targeting policies. The benchmark records separate factual prediction scores and held-out policy estimates. [Design decision](docs/decisions/0003-conventional-baseline-evaluation.md)

- `UV_CACHE_DIR=/tmp/causal-ml-uv-cache uv lock --check --offline` resolved 25 packages, including LightGBM 4.7.0 and Matplotlib 3.11.2.
- `MPLCONFIGDIR=/tmp/causal-ml-matplotlib-cache UV_CACHE_DIR=/tmp/causal-ml-uv-cache uv run --locked --offline pytest -q` passed all **83 tests** on CPython 3.12.3 and Linux x86-64 CPU. New tests cover analytical and reference intervals, ESS, SMD, non-overlap, treatment capacity, ranking direction, holdout isolation, rare outcomes, and report reproducibility. The new CLI help check passed.
- Ran the three [CPU benchmark commands](QUICKSTART.md#conventional-baselines-and-diagnostics) with one thread. The Hillstrom run used the existing verified CSV in the temporary raw-data directory. Wrote three JSON reports and six plots to `artifacts/m3/`. [Observed smoke results](EXPERIMENTS.md#m3-conventional-baseline-smoke-runs)

The weighted intervals condition on a fixed nuisance fit and require adequate overlap and independent evaluation units. Pointwise policy comparisons use IPW, with true effects available for synthetic checks. Case-specific design limitations for the public releases still apply. M4–M11 remain planned.

## 2026-12-11

Reviewed `AGENTS.md`, the research and design documents, and the existing implementation. Verified M1 against its acceptance criteria by rerunning its 30 existing tests before changes. M0 and M1 remain complete.

**M2 complete.** Added opt-in Hillstrom acquisition with archive SHA-256 verification, and bounded Criteo v2.1 viewer acquisition checked against the pinned revision. Implemented schema validation, gzip/CSV loading, chunk-invariant subset sampling, disjoint assignment-stratified and group-aware splits, and train-only preprocessing. The `causal-data` command emits descriptive counts, missingness and provenance with split fingerprints. [Design decision](docs/decisions/0002-public-release-provenance.md)

- Ran `UV_CACHE_DIR=/tmp/causal-ml-uv-cache uv lock --check --offline`. The lock resolved 17 packages, including scikit-learn 1.9.1.
- Ran `UV_CACHE_DIR=/tmp/causal-ml-uv-cache uv run --locked --offline pytest -q`. All **63 tests passed** on CPython 3.12.3 and Linux x86-64, including all 30 M1 tests. New coverage includes verified and rejected acquisition artifacts, schema and label checks, chunk independence, group isolation, train-only transforms, manifest reproducibility and the Criteo response byte cap. The CLI help check passed with the same temporary uv cache, which is needed because the sandbox's default cache is read-only.
- Ran both [public acquisition commands](QUICKSTART.md#public-data) using a temporary raw-data directory. The official Hillstrom CSV matched the published SHA-256 and contained 64,000 rows, of which 42,613 were eligible. The first Criteo prefix lacked control support. The replacement acquired 1,000 rows across ten revision-checked windows and split both arms successfully. The preview CSV SHA-256 was `f067af5efd4483a84604053eb3851c36942845ddd1a2312120b6b2421ebe58f8`.
- Replayed both raw artifacts with chunk sizes 701 and 3,000. Selected rows, features and outcomes matched for Hillstrom visit, conversion and spend and for Criteo visit and conversion. Train-fitted transforms returned finite values on all partitions. Descriptive JSON summaries were written to `artifacts/m2/`. [Observed summaries](EXPERIMENTS.md#m2-public-data-smoke-runs)

The full corrected Criteo archive remains unverified locally, and its assignment probabilities are undocumented. The viewer summary is development evidence. M3–M11 remain planned.

## 2026-12-10

Verified that the working directory and Git root are both `/home/amritsat/WorkSpace/Causal-ML-Treatment-Optimization`. Read `AGENTS.md`. The starting tree was an uncommitted uv starter package with an empty README and a hello-world entry point.

| Milestone | Status | Evidence |
| --- | --- | --- |
| M0 · Literature and methodology | Complete | [Research protocol](RESEARCH.md), [design](DESIGN.md) and [M0–M11 acceptance criteria](PLANS.md). Reviewed the named works and prior art on pessimistic learning, lower-bound targeting and constrained allocation. Defined the primary same-model contrast at a 20% treatment capacity and identified dataset provenance questions. |
| M1 · Synthetic data | Complete | Typed NumPy/pandas simulator with continuous and binary outcomes, randomized and observational assignment, independent random streams, explicit truth boundary and analytic CATE, propensities and arm means. [DGP derivation](docs/learning/synthetic-dgp.md) · [Design decision](docs/decisions/0001-separate-simulator-truth.md) |
| M2–M11 | Planned | Public ingestion and release validation, estimators, evaluation, policy optimization, experiments and report follow the [acceptance criteria](PLANS.md). The current evidence consists of simulator verification. |

### Verification

- Resolved and installed the locked dependencies using uv 0.13.13 with CPython 3.12.3 on Linux x86-64 CPU. PyPI DNS was unavailable in the sandbox, so the run used a writable temporary cache populated from the existing uv cache.
- `UV_CACHE_DIR=/tmp/causal-ml-uv-cache uv sync --locked --offline --link-mode copy` installed the project and dependencies. `UV_CACHE_DIR=/tmp/causal-ml-uv-cache uv lock --check --offline` verified the lock.
- `UV_CACHE_DIR=/tmp/causal-ml-uv-cache uv run --locked --offline pytest -q` passed all 30 tests. The suite covers the observed schema, reproducibility, analytic effects and propensity calculations, binary bounds, outcome consistency, treatment imbalance, rare events, observational imbalance, overlap, hidden confounding and invalid configurations.
- Ran the [quickstart example](QUICKSTART.md) with seed 11. Its 2,000 rows had a treated fraction of 0.141, an observed event rate of 0.014 and the configured oracle ATE of 0.008. This was a generator smoke run.

### Open evidence

M2 needs to verify the pinned public release schemas, file revisions and assignment support. Hillstrom and Criteo were reviewed using documentation and the public dataset viewer. Raw ingestion, fitted policy comparisons and confirmatory sweeps start in later milestones.
