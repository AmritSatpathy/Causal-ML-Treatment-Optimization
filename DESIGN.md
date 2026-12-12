# Design

## Repository structure

The implementation is a Python package under `src/causal_ml_treatment_optimization/`. The experiment entry point will orchestrate library modules with explicit inputs and record artifacts for analysis.

| Path | Responsibility | Milestone |
| --- | --- | --- |
| `data/types.py`, `data/synthetic.py` | Observed-only interface, seeded simulator and evaluation truth | M1 complete |
| `data/sources.py`, `data/real.py`, `data/splits.py` | Release-specific acquisition, schema and provenance, reproducible subsets and split indices | M2 complete |
| `data/preprocessing.py`, `data/explore.py`, `data/cli.py` | Fold-local feature transformations, descriptive summaries and public-data entry point | M2 complete |
| `diagnostics/` | Group summaries, balance, overlap diagnostics, ATE estimates and figures | M3 complete |
| `estimators/` | Conventional response and targeting baselines, then meta-learners and causal forest adapter | Baselines complete, M4–M6 planned |
| `evaluation/` | Train-independent CATE, calibration, ranking and policy value metrics | M6–M9 |
| `uncertainty/` | Refit ensembles, empirical uncertainty summaries and coverage checks | M7 |
| `policies/` | Constraint solver, objective and scoring rules | M8–M9 |
| `experiments/`, `configs/` | Run orchestration, manifests and CPU-sized configurations | M3 baseline runner complete, M10 expansion planned |
| `tests/`, `docs/`, `report/` | Analytical checks, decision records, derivations and final research report | Tests and initial docs present, report in M11 |

## Data and experiment boundaries

- The simulator returns a `SyntheticSample` with separate `ObservedData` and `SyntheticTruth` fields. Observed fields contain a pretreatment frame, a binary assignment array, an outcome array and the known constant probability in the simulator's randomized design. Truth contains the row-aligned marginal assignment probabilities given observed features, CATE, and both conditional potential outcome means.
- Use observed data and feature allowlists in model-facing APIs. Future evaluation code can receive truth explicitly on synthetic holdouts. No latent-variable realization, realized counterfactual outcome or oracle column is stored in the observed data. [Decision record](docs/decisions/0001-separate-simulator-truth.md)
- The public-data transformer is unfitted when created. Fit its median imputer and categorical encoder inside each training fold. Unseen categories map to all-zero indicators. Split creation uses assignment stratification for ungrouped data or an intact partition with supplied group IDs. Every split must contain both assignment arms. Carry one immutable set of split indices per replicate and maintain row alignment between scores and truth.
- Generate independent synthetic train, validation and test samples using child seeds from a run seed. For real releases, record the file digest, version, inspected row count and sampling rule. Keep assignment, outcomes and Criteo exposure out of predictors. The public files lack customer or cluster identifiers. Supply validated external identifiers to the group splitter where available. [Public-data decision record](docs/decisions/0002-public-release-provenance.md)
- Persist the manifest, split identities or seeds, aggregate metrics and figure inputs. Use the resolved dependency lock, record Python and platform plus CPU and thread limits, and write generated outputs under `artifacts/`. Keep raw datasets and local caches out of version control.
- Share training and evaluation samples, candidate budgets, objectives and resource ceilings across policies. Tune models and penalty strength on development data, use cross-fitted nuisances for training scores, and freeze model and policy choices before opening final test results. Keep test nuisance fitting outside the holdout.
- The conventional benchmark fits preprocessing, response models and any assignment model on training rows. It scores factual prediction separately from fixed unit-cost decisions at shared capacities. Synthetic oracle effects enter held-out value calculation only. The report includes the propensity basis, exact sample and split metadata, comparator settings, and separate prediction and policy sections. [Baseline decision record](docs/decisions/0003-conventional-baseline-evaluation.md)

The [simulation derivation](docs/learning/synthetic-dgp.md) gives the exact structural equations for continuous and binary outcomes. Randomized and observational scenarios can share the same covariate and outcome streams for paired simulation checks. Fixed Criteo viewer windows are a development sample. Use the local chunked CSV sampler for a seeded uniform subset of the full file.

## Compute and statistical risks

| Risk | Design response |
| --- | --- |
| Rare outcomes, extreme weights or small arms produce unstable estimates | Monitor count and weight diagnostics. Record clip/trim thresholds, estimands and failures. Check sensitivity and use design-appropriate inference. |
| Hidden confounding, poor support or interference invalidate causal interpretation | Use these as sensitivity questions. Restrict causal claims to supported settings and explicitly document any target-population change. Verify assignment metadata. |
| Release selection and incomplete trial metadata obscure external validity | Record published schema, source revision, checksums and dataset terms. Distinguish ITT in the release from original campaign effects. |
| Allocation couples units and depends on scores near a cutoff | Use paired comparisons, a seeded assignment-independent tie order, and budget reoptimization for cohort resampling. Check interval behavior in simulation. |
| A low spread can coexist with model bias and select the wrong customers | Report interval coverage, covariate support and policy loss by subgroup, including high-effect low-support segments. Treat raw refit intervals as heuristic. |
| Full Criteo ingestion, forest ensembles and bootstrap experiments are CPU or memory intensive | Start with bounded chunked reads and small development configs. Cap workers and model threads to avoid nested oversubscription. Batch scoring and retain only requested uncertainty outputs. Use exact integer optimization on manageable cohorts. Get approval before full downloads or expensive sweeps. |

The current package uses NumPy and pandas for simulation and data, scikit-learn and LightGBM for modeling, SciPy for intervals, and Matplotlib for figures. Future estimator milestones will add reference packages as needed. Check their supported Python and NumPy combinations when pinning each milestone. The CPU path requires no accelerator.
