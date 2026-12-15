# Causal ML Treatment Optimization

This CPU-based research project learns conditional treatment effects and allocates interventions under a spending budget and treatment-count cap. It compares point uplift with uncertainty-adjusted scores on the same models, cohorts, and constraints, then measures the resulting decisions against known synthetic effects and held-out public trial logs.

**[Interactive Project Showcase](https://satpathy-amrit.vercel.app/projects/causal-ml)**

The showcase includes a confounding playground, interactive causal graph, effect and calibration plots, a budget allocator, and the frozen study results. The browser experiments use synthetic examples and precomputed evidence. Its three-cost-tier allocator is specific to the demonstration. Python implements the fitted causal learners and general heterogeneous-cost optimization. [Local showcase maintenance](#local-showcase)

## Problem statement

When outreach capacity is limited, a customer's predicted conversion probability can be a poor targeting score. A likely buyer may buy regardless of treatment, while a customer with a lower baseline probability may respond to the intervention. Targeting therefore uses the **incremental effect of assignment**, as in retention offers, marketing experiments, and advertising lift studies. The research question is whether penalizing uncertain effects improves decisions at the same budget.

## Architecture

```mermaid
flowchart LR
    D["Simulator or public release"] --> O["ObservedData: pretreatment X, assignment T, outcome Y"]
    D --> Q["Synthetic truth or release provenance"]
    O --> F["Training: preprocessing, CATE learners, refits"]
    O --> N["Training-fitted evaluation nuisances"]
    F --> U["Point, lower-quantile, and spread-adjusted scores"]
    U --> V["Validation DR selects penalty"]
    N --> V
    V --> A["Freeze score rule and allocate held-out cohort"]
    N --> E["Held-out value and paired contrasts"]
    A --> E
    Q --> E
    E --> R["JSON results and manifests"]
    R --> P["Report evidence and plots"]
    P -.-> S["Standalone browser bundle"]
```

The simulator keeps `SyntheticTruth` separate from model-facing `ObservedData`. The learner interfaces score pretreatment features, and the allocator receives scores, costs, eligibility, and limits. Test outcomes enter evaluation after the scoring rule is fixed. The experiment runners write config, seeds, and cohort provenance to files and record elapsed time separately. [Research report](report/README.md) · [Evidence bundle](report/evidence/summary.json)

## Technical approach

For covariates $X$, assignment $T$, and potential outcomes $Y(0)$ and $Y(1)$, the conditional average treatment effect is $\tau(x)=E[Y(1)-Y(0)\mid X=x]$. With a binary outcome this is a risk difference. Causal interpretation requires consistency, exchangeability at the chosen adjustment set or under the experiment, positivity, and a suitable interference assumption. Public analyses target intention to treat. Realized ad exposure is a post-assignment variable and stays outside the feature allowlist.

### Treatment-effect estimation

- **S/T/X learners** use pooled, separate-arm, or imputed-effect regressions. The X-learner combines its arm effect models with propensity weights. Base families are scaled ridge or logistic regression, random forests, and CPU LightGBM.
- **R/DR learners** use fold-local preprocessing and out-of-fold nuisance predictions. The R-learner minimizes the residual loss $\sum [(Y-\widehat m)-(T-\widehat e)g(X)]^2$. The DR-learner regresses the augmented inverse-propensity score on covariates. Estimated propensities can be clipped after optional trimming. Known design probabilities are preserved.
- **Honest causal forest** fits an EconML generalized random forest on out-of-fold treatment and outcome residuals. Honesty separates split selection from leaf estimation and supports nominal pointwise intervals. The forest uses raw nuisance residuals.
- **Refit uncertainty** comes from training-only bootstrap or subsample predictions. Point uplift uses the full training fit. The spread policy uses $\widehat\tau(x)-\lambda s(x)$, where $s(x)$ is the sample standard deviation across refits. The lower-quantile policy uses the empirical refit distribution. These scores are heuristics for estimation sensitivity.

### Allocation and evaluation

Choose $a_i\in\{0,1\}$ to maximize $\sum_i a_i s_i$ subject to $\sum_i a_i c_i\le B$ and $\sum_i a_i\le\lfloor nf\rfloor$. The score $s_i$ can represent incremental outcomes or net value $v_i\widehat\tau_i-c_i$. The allocator filters nonpositive and ineligible actions. It uses exact top-k for uniform costs and SciPy HiGHS MILP for general heterogeneous costs. A feasible density-ordered heuristic offers a cheaper alternative and an LP relaxation provides an upper bound.

The benchmark separates factual response metrics from causal value. With synthetic truth, it reports CATE error, rank and regret against the exact feasible oracle. On held-out logs it reports paired IPW, self-normalized IPW, and doubly robust (DR) contrasts using shared training-only nuisance models. The DR score augments estimated arm means with propensity-weighted residuals. Each paired incremental estimate averages $(a_i-b_i)\widehat\Gamma_i$ over eligible rows, with known costs subtracted for the net-value objective. Uplift and Qini curves use held-out scores and tie-aware ranking. [Metrics and paired evaluation](src/causal_ml_treatment_optimization/evaluation/value.py) · [Allocation implementation](src/causal_ml_treatment_optimization/policies/allocation.py)

## Datasets and workload

| Input | Preparation and scope |
| --- | --- |
| Structural simulator | Independent covariate, assignment, outcome, and irrelevant-feature RNG streams. Binary and continuous outcomes with known potential means. Supports nonlinear and rare high-benefit effects, randomized or observational assignment, weak overlap, and hidden confounding. |
| Hillstrom | Checksum-verified MineThatData file. The binary comparison uses men's-email assignment versus no email. The study includes visits, conversions, and recorded spend. Nominal assignment probability and release provenance are recorded separately. |
| Criteo v2.1 | The public results use 1,000 rows from revision-checked viewer windows with separate file SHA-256 and source offsets. The local reader also supports a corrected CSV or gzip archive and bounded sampling. Full-archive equivalence remains open. |

The loaders validate records and use pretreatment allowlists, reproducible sampling, and assignment-stratified splits. Median imputation, category encoding, and model preprocessing are fit on training or nuisance-fold rows. Synthetic train, validation, and test cohorts use distinct seeds. For binary simulator outcomes, a shared probability term lets the fitted task retain exact signed effects: with $q=\sigma(b+\gamma U)$ and $m=1-|\tau|$, use $p_1=mq+\max(\tau,0)$ and $p_0=mq+\max(-\tau,0)$. [Simulator](src/causal_ml_treatment_optimization/data/synthetic.py) · [Source pins](src/causal_ml_treatment_optimization/data/sources.py)

Hillstrom's challenge file is available for analysis, with redistribution permission unverified. Criteo lists its corrected data under CC BY-NC-SA 4.0. Follow source attribution and reuse terms. The repository carries aggregate results and synthetic figures. Downloaded rows belong in ignored `data/`. [Hillstrom challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) · [Criteo benchmark and erratum](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

## Experimental methodology and results

The frozen primary question is whether tuning a spread penalty increases expected incremental outcomes compared with point uplift. Each of **100 independent replicate pairs** uses a randomized nonlinear binary simulator, 500 training rows, 3,000 validation rows and 10,000 test rows. The LightGBM T-learner and the 20% unit-cost capacity are shared. Validation DR value chooses $\lambda\in\{0,0.25,0.5,1,2\}$ using 100 training bootstrap refits per replicate, with the smaller penalty chosen on a tie. The primary endpoint is true synthetic outcomes per eligible row. Its 95% Student t interval uses the independent replicate differences. The archived primary run used an AMD Ryzen 7 6800HS with six CPU workers and one thread per fit. [Frozen protocol and results](report/evidence/summary.json)

| Policy | Mean true outcomes per 1,000 eligible | 10th percentile per 1,000 | Mean treated per 10,000 | Mean oracle regret per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Point uplift | 5.213 | 2.500 | 2,000.00 | 8.568 |
| Validation-tuned spread | 4.257 | 1.173 | 1,674.52 | 9.524 |
| Empirical lower quantile | 1.819 | 0.183 | 518.50 | 11.962 |
| Feasible synthetic oracle | 13.781 | 13.660 | 2,000.00 | 0.000 |

The tuned-minus-point difference was **−0.956 outcomes per 1,000**, 95% interval **[−1.234, −0.679]**. This supports a loss in the specified simulation. The interval crosses the prespecified loss benchmark of one outcome per 1,000. At a common treated count the descriptive difference was −0.310 per 1,000. The tuned policy treated fewer negative-CATE rows in absolute terms alongside lower total coverage. [Primary and matched-count evidence](report/evidence/summary.json)

The **18 exploratory cases** vary support, confounding, event rarity, training size, learner, refit method, capacity and costs. In the rare high-benefit case, point uplift treated 93 of 229 test segment rows, tuned spread 60, and the oracle 229. These comparisons have unadjusted intervals. Public comparisons provide bounded offline point estimates for five endpoints using hypothetical unit treatment costs. The Criteo conversion test split contained zero conversions. [Ablation table](report/evidence/ablation.csv) · [Sensitivity plots](report/evidence/policy-sensitivity.pdf) · [Diagnostics, calibration, uplift and Qini](report/evidence/diagnostics.pdf) · [Public endpoint evidence](report/evidence/summary.json)

## Install and quick start

Use Python 3.12 and uv from the repository root. The Python stack includes NumPy, pandas, scikit-learn, LightGBM, EconML, SciPy and Matplotlib. The lock pins the experiment and test dependencies. The CPU commands below require no downloaded datasets or models.

```bash
uv sync --locked
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked causal-study --study smoke
uv run --locked causal-allocate --output artifacts/allocation-demo.json
```

The smoke study generates synthetic cohorts, trains models, selects a policy and writes paired results. The allocation demo compares outcome and net-value targeting against a synthetic oracle. To benchmark all six learners on a shared synthetic test cohort:

```bash
uv run --locked causal-evaluate --train-rows 400 --test-rows 200 --trees 16 \
  --output artifacts/learner-demo.json
```

Other console entry points include `causal-baselines` for response baselines, `causal-metalearners` for S/T/X, `causal-orthogonal` for R/DR with overlap diagnostics, `causal-uncertainty` for empirical interval coverage and `causal-policy` for matched-budget uncertainty policies. Each provides `--help`. [CLI declarations](pyproject.toml)

## Reproduce the frozen study

Run the primary and exploratory studies when you want the full evidence. The primary runs 10,000 training refits, about five minutes on the recorded CPU. Set a lower worker count for a smaller machine. Worker and platform metadata affect full manifest digests.

```bash
uv run --locked causal-study --study primary --workers 6
uv run --locked causal-study --study exploratory --workers 2
uv run --locked python -m causal_ml_treatment_optimization.experiments.sensitivity_plots
```

For the bounded public outcomes, acquire the checksum-pinned Hillstrom CSV and revision-checked Criteo preview. Keep the Criteo acquisition report alongside the preview, as it records the windows and source revision. `causal-data --input` accepts an already acquired CSV or gzip archive.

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

Rebuild the checked evidence from the saved M10 results:

```bash
uv run --locked python -m causal_ml_treatment_optimization.experiments.report_evidence \
  --public-report artifacts/m10/public/report.json \
  --output-dir artifacts/m11/evidence
diff -qr report/evidence artifacts/m11/evidence
```

The exporter validates manifests, replicate counts, feasibility and paired arithmetic. With synthetic-only results, omit `--public-report` and compare the synthetic sections and figures. Compare cases, seeds and numeric outputs when platform or worker metadata differs. Full run inputs and outputs are generated under ignored `artifacts/m10/`; the checked-in evidence includes source hashes. [Exporter](src/causal_ml_treatment_optimization/experiments/report_evidence.py)

## Testing

```bash
uv run --locked pytest -q
uv run --locked causal-study --study smoke
```

The Python suite covers simulator identities, public schemas, fold boundaries, uncertainty, exact allocation, paired evaluation, and report evidence. Optional continuous-outcome reference checks use their own compatible package pins and may fetch dependencies:

```bash
PYTHONPATH=src uv run --no-project --script tests/reference/metalearners_econml.py
PYTHONPATH=src uv run --no-project --script tests/reference/orthogonal_econml.py
```

### Local showcase

The local `showcase/` copy is a standalone ES-module and JSON bundle for the separate Vercel portfolio site. When that local bundle is present, run:

```bash
node showcase/tests/node-validation.mjs
node showcase/tests/bundle-audit.mjs
uv run --locked python -m http.server 8000 --bind 127.0.0.1 --directory showcase
```

Open `http://127.0.0.1:8000/tests/browser-smoke.html` for interaction checks. The static bundle uses a local HTTP origin and requires no build step. `showcase_fixtures.py` regenerates the synthetic browser fixtures. Keep the frozen diagnostic and aggregate JSON with the bundle. Maintenance notes in the local copy are in `showcase/README.md`.

## Repository structure

```text
README.md
pyproject.toml, uv.lock, .python-version
src/causal_ml_treatment_optimization/
  data/         simulator, release acquisition, preprocessing, splits
  diagnostics/  balance, overlap, outcome and effect summaries
  estimators/   response models, meta-learners, honest forest
  uncertainty/  refits and coverage
  policies/     scoring, tuning and constrained allocation
  evaluation/   effect metrics and held-out policy value
  experiments/ CPU runners, manifests, figures, evidence export
tests/          unit, integration and pinned reference comparisons
report/         scientific manuscript and verified evidence
```

Local `artifacts/`, `data/`, `showcase/` and `showcase_fixtures.py` remain outside the tracked research package. The showcase source and export fixtures are retained locally for maintenance.

## Limitations

The primary result is specific to the prespecified simulator, learner and policy. Empirical refit percentiles can under-cover, especially under misspecification. Forest intervals are pointwise. The public data do not establish release-wide representativeness, known assignment dependence, or observed counterfactual outcomes. These offline estimates leave live intervention effects and costs open. The CPU research runners fit batches, and exact heterogeneous optimization can become expensive as input size or precision increases. The Python package and static demo provide research workflows with no production assignment ledger, online experiment service, or deployment pipeline. [Report threats to validity and limitations](report/README.md#threats-to-validity)

## References and attribution

Project and report by Amrit Satpathy. Key methods and data sources:

- [Künzel et al., meta-learners](https://doi.org/10.1073/pnas.1804597116) · [Nie and Wager, R-learner](https://arxiv.org/abs/1712.04912) · [Kennedy, DR-learner](https://arxiv.org/abs/2004.14497)
- [Athey, Tibshirani and Wager, generalized random forests](https://arxiv.org/abs/1610.01271) · [EconML CausalForest](https://www.pywhy.org/EconML/_autosummary/econml.grf.CausalForest.html)
- [Dudík et al., doubly robust policy evaluation](https://arxiv.org/abs/1503.02834) · [Jin et al., pessimistic policy learning](https://arxiv.org/abs/2212.09900) · [Kalashnov et al., cost-constrained allocation](https://arxiv.org/abs/2103.11066v6)
- [MineThatData E-Mail Analytics Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) · [Diemert et al., Criteo uplift benchmark](https://ailab.criteo.com/criteo-uplift-prediction-dataset/)
