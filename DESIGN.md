# Design

## Repository structure

The implementation is a Python package under `src/causal_ml_treatment_optimization/`. The experiment entry point will orchestrate library modules with explicit inputs and record artifacts for analysis.

| Path | Responsibility | Milestone |
| --- | --- | --- |
| `data/types.py`, `data/synthetic.py` | Observed-only interface, seeded simulator and evaluation truth | M1 complete |
| `data/sources.py`, `data/real.py`, `data/splits.py` | Release-specific acquisition, schema and provenance, reproducible subsets and split indices | M2 complete |
| `data/preprocessing.py`, `data/explore.py`, `data/cli.py` | Fold-local feature transformations, descriptive summaries and public-data entry point | M2 complete |
| `diagnostics/` | Group summaries, balance, overlap diagnostics, ATE estimates and figures | M3 complete |
| `estimators/` | Response and targeting baselines and fitted CATE learners | M3–M6 complete |
| `evaluation/` | CATE metrics and held-out ranking, calibration and paired policy value | M6 and M9 complete |
| `uncertainty/` | Seeded refits, pointwise forest intervals and synthetic coverage checks | M7 complete |
| `policies/` | Budgeted allocation, uncertainty scores and validation-only penalty selection | M8 and M9 complete |
| `experiments/` | Run orchestration, frozen manifests, sensitivity cases and artifact rendering | M3–M10 complete |
| `tests/`, `docs/`, `report/` | Analytical checks, decision records, derivations, research report and reproduction package | M11 complete |

## Data and experiment boundaries

- The simulator returns a `SyntheticSample` with separate `ObservedData` and `SyntheticTruth` fields. Observed fields contain a pretreatment frame, a binary assignment array, an outcome array and the known constant probability in the simulator's randomized design. Truth contains the row-aligned marginal assignment probabilities given observed features, CATE, and both conditional potential outcome means.
- Use observed data and feature allowlists in model-facing APIs. Future evaluation code can receive truth explicitly on synthetic holdouts. No latent-variable realization, realized counterfactual outcome or oracle column is stored in the observed data. [Decision record](docs/decisions/0001-separate-simulator-truth.md)
- The public-data transformer is unfitted when created. Fit its median imputer and categorical encoder inside each training fold. Unseen categories map to all-zero indicators. Split creation uses assignment stratification for ungrouped data or an intact partition with supplied group IDs. Every split must contain both assignment arms. Carry one immutable set of split indices per replicate and maintain row alignment between scores and truth.
- Generate independent synthetic train, validation and test samples using child seeds from a run seed. For real releases, record the file digest, version, inspected row count and sampling rule. Keep assignment, outcomes and Criteo exposure out of predictors. The public files lack customer or cluster identifiers. Supply validated external identifiers to the group splitter where available. [Public-data decision record](docs/decisions/0002-public-release-provenance.md)
- Persist the manifest, split identities or seeds, aggregate metrics and figure inputs. Use the resolved dependency lock, record Python and platform plus CPU and thread limits, and write generated outputs under `artifacts/`. Keep raw datasets and local caches out of version control.
- Share training and evaluation samples, candidate budgets, objectives and resource ceilings across policies. Tune models and penalty strength on development data, use cross-fitted nuisances for training scores, and freeze model and policy choices before opening final test results. Keep test nuisance fitting outside the holdout.
- The conventional benchmark fits preprocessing, response models and any assignment model on training rows. It scores factual prediction separately from fixed unit-cost decisions at shared capacities. Synthetic oracle effects enter held-out value calculation only. The report includes the propensity basis, exact sample and split metadata, comparator settings, and separate prediction and policy sections. [Baseline decision record](docs/decisions/0003-conventional-baseline-evaluation.md)

The [simulation derivation](docs/learning/synthetic-dgp.md) gives the exact structural equations for continuous and binary outcomes. Randomized and observational scenarios can share the same covariate and outcome streams for paired simulation checks. Fixed Criteo viewer windows are a development sample. Use the local chunked CSV sampler for a seeded uniform subset of the full file.

The S-, T- and X-learners reuse the conventional response model settings and the train-only feature transform. X fits imputed effects with a regression family that can be selected independently. Synthetic comparisons receive separate train and test seeds, and only the experiment runner reads the test oracle effects. The EconML reference check uses an isolated dependency environment. [M4 design decision](docs/decisions/0004-s-t-x-metalearners.md)

The R- and DR-learners independently fit feature transforms and nuisance models inside assignment-stratified training folds. A training row's outcome and assignment reach its final-stage target through the score, while its nuisance predictions come from other folds. The fit records overlap restrictions and fits the final transform on retained training rows. [M5 design decision](docs/decisions/0005-cross-fitted-r-dr-learners.md)

The honest causal forest uses the EconML GRF backend on out-of-fold treatment and outcome residuals. The common-split runner fits a separate evaluation nuisance set on training rows and uses it across learners on the untouched cohort. It writes score curves, calibration summaries, and fixed-cohort policy estimates. [M6 design decision](docs/decisions/0006-honest-forest-and-effects-evaluation.md)

The uncertainty package keeps the full-training CATE estimate separate from the spread across training-only resamples. The study aggregates synthetic coverage across independent training cohorts and records failed attempts, effect segments and overlap strata. Refits run sequentially and keep only their prediction arrays in memory. [M7 design decision](docs/decisions/0007-refit-uncertainty-and-coverage.md)

The allocation package separates outcome and net-value scoring from the constrained solver. Uniform costs reduce to top-k. Heterogeneous costs support density-ordered greedy selection, binary optimization, and an optional fractional upper bound. A row-level eligibility screen can impose a hard decision-risk rule. The synthetic runner gives all solvers the same scores and constraints and uses CATE truth only for evaluation and the exact oracle. [M8 design decision](docs/decisions/0008-budget-constrained-allocation.md)

The uncertainty-aware runner shares one full-training T-learner, training-only refits, and a common allocator across uplift policies. Validation DR scores select the spread penalty before held-out evaluation. Test policy comparisons use paired IPW, self-normalized IPW and DR. The randomized runner conditions intervals on the fixed cohort and decisions, and the observational runner reports point estimates. [M9 design decision](docs/decisions/0009-uncertainty-aware-policy-evaluation.md)

The M10 study writes its protocol and seeds before fitting, runs independent CPU replicates with one thread per fit, and stores scientific results separately from wall time. Its confirmatory interval uses replicate-level paired differences. The exploratory suite renders figures and a table from saved outputs. The public runner uses the existing local data loaders and preserves sample and split provenance. [M10 design decision](docs/decisions/0010-frozen-study-and-sensitivity.md)

The report exporter checks the saved manifest and replicate records, recomputes paired summaries, and regenerates the included figures. The public evidence package contains aggregates and synthetic figures. Detailed experiment outputs and downloaded datasets live in the ignored `artifacts/` and `data/` directories. [Evidence map and reproduction](report/REPRODUCE.md)

## Compute and statistical risks

| Risk | Design response |
| --- | --- |
| Rare outcomes, extreme weights or small arms produce unstable estimates | Monitor count and weight diagnostics. Record clip/trim thresholds, estimands and failures. Check sensitivity and use design-appropriate inference. |
| Hidden confounding, poor support or interference invalidate causal interpretation | Use these as sensitivity questions. Restrict causal claims to supported settings and explicitly document any target-population change. Verify assignment metadata. |
| Release selection and incomplete trial metadata obscure external validity | Record published schema, source revision, checksums and dataset terms. Distinguish ITT in the release from original campaign effects. |
| Allocation couples units and depends on scores near a cutoff | Use paired comparisons, a seeded assignment-independent tie order, and budget reoptimization for cohort resampling. Check interval behavior in simulation. |
| A low spread can coexist with model bias and select the wrong customers | Report interval coverage, covariate support and policy loss by subgroup, including high-effect low-support segments. Treat raw refit intervals as heuristic. |
| Full Criteo ingestion, forest ensembles and bootstrap experiments are CPU or memory intensive | Start with bounded chunked reads and small development configs. Cap workers and model threads to avoid nested oversubscription. Batch scoring and retain only requested uncertainty outputs. Use exact integer optimization on manageable cohorts. Get approval before full downloads or expensive sweeps. |

The current package uses NumPy and pandas for simulation and data, scikit-learn and LightGBM for modeling, SciPy for intervals, and Matplotlib for figures. EconML provides the forest and scikit-uplift supplies a test reference. The lock uses scikit-learn 1.6.1 for EconML compatibility and SciPy 1.17.1 to retain the L-BFGS-B options used by that scikit-learn release. Check their supported Python and NumPy combinations when pinning each milestone. The CPU path requires no accelerator.
