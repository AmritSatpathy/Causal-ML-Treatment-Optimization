# Research protocol and literature review

## Questions and estimands

Does penalizing uncertainty in estimated uplift improve the incremental value of a budget-constrained marketing policy? Does it help most with scarce training data or weak overlap? How much does it cost when the customers with the largest true benefit are also the least precisely estimated?

Let $X$ denote pretreatment information, $T$ binary assignment, and $Y(t)$ the outcome under assignment $t$. Define $\mu_t(x)=E[Y(t)\mid X=x]$ and $e(x)=P(T=1\mid X=x)$. The primary causal estimand is

$$
\tau(x)=E[Y(1)-Y(0)\mid X=x]=\mu_1(x)-\mu_0(x).
$$

For binary outcomes this is a risk difference. Its population average is the average treatment effect (ATE). An individual effect $Y_i(1)-Y_i(0)$ depends on two potential outcomes for the same unit. A real dataset records only the outcome under its realized assignment. Calibration by score group estimates a group average effect. In marketing trials, $T$ means assignment to the email or advertising intervention. This defines an intention-to-treat (ITT) effect in the study population and follow-up window.

### Identification

| Assumption | Implication and checks |
| --- | --- |
| Consistency | $Y=Y(T)$. Verify that treatment versions, eligibility rules and outcome windows match the question. |
| Conditional exchangeability | $(Y(0),Y(1))\perp T\mid X$. A documented randomization design can support this. In observational data, observed balance is a diagnostic and cannot establish absence of hidden confounding. |
| Positivity | $0<e(x)<1$ for the target covariate support. Inspect arm counts, estimated propensity tails, weighted effective sample size and balance. These can reveal instability or empirical support gaps. |
| No interference | Each unit's outcome depends on its own assignment. Shared households, markets or auction dynamics can invalidate the assumption. Use a documented cluster design when it applies. Interference generally cannot be ruled out from the observed table. |

Exchangeability, consistency and positivity identify $\mu_t(x)=E[Y\mid X=x,T=t]$. The experimental design and substantive knowledge support these assumptions. The simulation can turn some of them off with the underlying CATE still known for evaluation. Covariate balance and calibrated propensity predictions cannot repair hidden confounding. Hard support restrictions define a restricted target population. Denominator clipping changes the estimating score and can introduce bias when the outcome model is wrong. Report the threshold, effective sample size, fraction affected and sensitivity to the choice. [Rubin (1974)](https://dash.harvard.edu/entities/publication/73120378-82c0-6bd4-e053-0100007fdf3b) · [Rosenbaum and Rubin (1983)](https://doi.org/10.1093/biomet/70.1.41) · [Imbens and Rubin (2015)](https://doi.org/10.1017/CBO9781139025751)

## Related work and planned estimator adaptations

| Source | Result relevant to this project |
| --- | --- |
| [Künzel et al. (2019)](https://doi.org/10.1073/pnas.1804597116) | S-, T-, and X-learner constructions. The X-learner can exploit unequal arm sizes under suitable effect structure. Relative performance depends on the response and effect surfaces. |
| [Nie and Wager (2021)](https://doi.org/10.1093/biomet/asaa076) | The R-learner isolates effect variation through a residualized loss. Quasi-oracle results require regularity and nuisance estimation conditions. |
| [Kennedy (2023)](https://arxiv.org/abs/2004.14497) | The DR-learner regresses a doubly robust pseudo-outcome. Rate guarantees depend on nuisance errors and second-stage conditions. |
| [Chernozhukov et al. (2018)](https://doi.org/10.1111/ectj.12097) | Orthogonal scores and cross-fitting reduce first-order nuisance estimation effects for supported targets. This theory does not automatically give valid pointwise CATE intervals. |
| [Wager and Athey (2018)](https://doi.org/10.1080/01621459.2017.1319839) and [Athey, Tibshirani and Wager (2019)](https://arxiv.org/abs/1610.01271) | Honest causal trees separate splitting and within-leaf estimation. Generalized random forests estimate local moments using adaptive forest weights, with inference results under specific conditions. |
| [Athey and Wager (2021)](https://doi.org/10.3982/ECTA15732) | Policy learning can optimize doubly robust welfare scores over a constrained policy class. |
| [Diemert et al. (2018)](https://www.adkdd.org/papers/2018) | The workshop benchmark describes an industrial advertising uplift task. The publisher's erratum documents an advertiser-related leakage issue in the original release and provides a corrected release. [Criteo erratum](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) |
| [Jin et al., *Policy Learning “Without” Overlap*](https://arxiv.org/abs/2212.09900) | Pessimistic policy learning optimizes lower bounds on policy value with offline assignment information. Its policy-level construction and coverage conditions do not transfer automatically to per-customer penalties. |
| [Kallus and Zhou, *Confounding-Robust Policy Improvement*](https://arxiv.org/abs/1805.08593) | Worst-case improvement against a baseline depends on a sensitivity model for unobserved confounding. Model refit spread does not represent that sensitivity. |
| [Kalashnov et al., *Treatment Allocation under Uncertain Costs*](https://arxiv.org/abs/2103.11066v6) and [Sverdrup et al., *Qini Curves for Multi-Armed Treatment Rules*](https://doi.org/10.1080/10618600.2024.2418820) | Existing work develops cost-aware priority scores and value-versus-budget evaluation. Ratio ordering can solve a fractional allocation under the corresponding constraints. Deterministic binary batch allocation is an integer problem. |
| [Pellatt, *PAC-Bayesian Treatment Allocation Under Budget Constraints*](https://arxiv.org/abs/2212.09007) | Studies allocation rules under budget or resource constraints, including uncertainty about policy costs. This overlaps the motivation for risk-aware constrained allocation. |
| [Ji and Shafieezadeh (2026)](https://doi.org/10.1016/j.eswa.2025.130578) | Proposes lower-confidence-bound ranking under capacity and budget constraints, alongside a forest trained with an uncertainty objective. This is a direct precedent for the proposed lower-endpoint targeting baseline. |
| [Zhang, Ma and Shan, *Risk-aware uplift modeling for intelligent marketing decision support*](https://www.sciencedirect.com/science/article/pii/S0020025526013708) | Combines calibration of a DR pseudo-outcome with a downside-risk constraint for marketing allocation. Its marginal surrogate coverage is for the pseudo-outcome. The paper treats causal effect coverage and allocation risk as separate questions. |

The contribution proposed here is an empirical comparison of point uplift and practical uncertainty-aware variants under shared budgets, estimators, cohorts and evaluation rules. The comparison focuses on when uncertainty penalties help, when they exclude beneficial segments, and how the allocation mechanism affects downstream value. The score and general research question have precedents, and no novelty claim is made. The implementation will adapt selected equations and reference APIs. Full paper reproductions would require matching each paper's designs, implementations and evaluation data.

The initial review verified the requested works via publishers, author copies or the workshop program. Cite Jin et al. and Pellatt by the verified arXiv versions above. The DOI shown as a placeholder in a circulated Diemert PDF is unverified, so cite the workshop listing. No unverified bibliographic identifiers are used.

### CATE estimators

- **Outcome baselines.** Fit models of $E[Y\mid X,T]$ with logistic regression for binary outcomes, random forest and LightGBM. Rank on $\widehat\mu_0$ or $\widehat\mu_1$ for conversion baselines. Classification AUROC, average precision and log loss are prediction metrics. They do not measure incremental effects.
- **S-learner.** Use one model $\widehat f(X,T)$ and subtract predictions with $T=0$ from predictions with $T=1$. A linear S-learner without interactions estimates a constant treatment coefficient on its model scale.
- **T-learner.** Fit one model per arm and report $\widehat\mu_1-\widehat\mu_0$. Errors in both surfaces enter the difference. Small treatment arms can limit estimation.
- **X-learner.** For treated rows impute $D_1=Y-\widehat\mu_0(X)$. For control rows impute $D_0=\widehat\mu_1(X)-Y$. Regress $D_t$ on $X$ in arm $t$, then combine $e(x)\widehat\tau_0(x)+(1-e(x))\widehat\tau_1(x)$.
- **R-learner.** With $m(x)=E[Y\mid X=x]$, cross-fit $\widehat m,\widehat e$ and minimize $\sum_i[(Y_i-\widehat m_i)-(T_i-\widehat e_i)g(X_i)]^2$ plus regularization. A weighted regression implementation uses response $(Y_i-\widehat m_i)/(T_i-\widehat e_i)$ and weight $(T_i-\widehat e_i)^2$, with explicit handling of near-zero residuals and unsupported regions.
- **DR-learner.** Cross-fit the nuisances on training rows and regress the score below on $X$. Under identification its conditional expectation equals $\tau(X)$ if either the propensity is correct or both outcome means are correct. This statement concerns the score in population. It does not guarantee that a finite-sample second stage estimates CATE well.

$$
\Gamma_i = \widehat\mu_1(X_i)-\widehat\mu_0(X_i)
 + \frac{T_i(Y_i-\widehat\mu_1(X_i))}{\widehat e_i}
 - \frac{(1-T_i)(Y_i-\widehat\mu_0(X_i))}{1-\widehat e_i}.
$$

The M4 implementation fits S, T and X on observed training data and predicts risk differences for binary outcomes. The X mixture uses known constant assignment probabilities or training-fitted logistic propensities. Binary X predictions are bounded to the feasible risk-difference scale. Its continuous-outcome implementations were checked against aligned EconML specifications. [Estimator design and reference alignment](docs/decisions/0004-s-t-x-metalearners.md)

M5 implements the R and DR scores with assignment-stratified nuisance folds and fold-local preprocessing. Known randomization probabilities are preserved, while estimated propensities can be clipped after optional raw-score trimming. The latter changes the support of the final training objective. [Score, overlap and reference conventions](docs/decisions/0005-cross-fitted-r-dr-learners.md)

M6 uses the honest EconML GRF causal forest that underlies the final stage of `CausalForestDML`. The M5 nuisance pipeline supplies fold-local residuals so imputation and category encoding respect nuisance-fold boundaries. The score runner shares train-fitted evaluation nuisances across learners, reports population-scaled uplift and Qini, and estimates fixed-cohort policy values. Synthetic-only metrics require oracle CATE. [Forest and evaluation implementation](docs/decisions/0006-honest-forest-and-effects-evaluation.md)

## Allocation, uncertainty and held-out value

A batch rule sees the pretreatment covariates and known treatment costs for $n$ eligible customers and produces $a_i\in\{0,1\}$. With outcome value $v_i\ge0$, treatment cost $c_i\ge0$, budget $B$, and maximum fraction $f\in[0,1]$, impose $\sum_i a_i c_i\le B$ and $\sum_i a_i\le\lfloor nf\rfloor$. The two prespecified objectives are

$$
\text{Incremental outcomes}=\sum_i a_i\tau(X_i),\qquad
\text{Incremental net value}=\sum_i a_i[v_i\tau(X_i)-c_i].
$$

Use top-$k$ of positive objective scores under positive uniform costs and treat only up to the maximum budget permits. Under heterogeneous costs, compare a feasible value-to-cost heuristic with an integer solution on manageable instances. Use relaxations as bounds when justified. Real-data cost or conversion value assumptions without source documentation are hypothetical and must be labeled as such.

M8 implements these solvers and the fractional upper bound. Use common cost and conversion-value assumptions, candidate eligibility, budget and count cap when comparing policies. Compute the optimizer gap with the shared estimated scores. Compute synthetic oracle regret by solving the same binary problem with true CATE and subtracting the evaluated policy's true objective. These two comparisons answer different questions and can rank policies differently. [Allocation conventions and assumptions](docs/decisions/0008-budget-constrained-allocation.md)

Hold the full-training point model fixed across uplift variants. Calculate candidate scores $\widehat\tau-\lambda s$, where $s$ is the standard deviation across training-only refits. The net-value score is $v_i(\widehat\tau_i-\lambda s_i)-c_i$. Also compare empirical lower quantiles across refits and a causal-forest lower endpoint where available. Refit spread describes sensitivity to an estimation procedure. It is a heuristic proxy for epistemic uncertainty. Outcome variation $Y(t)\mid X$, variation of $\tau(X)$ across customers, and sampling uncertainty of policy value are distinct quantities. A pointwise lower endpoint neither provides simultaneous coverage for a selected batch nor guarantees a policy-level lower bound. Measure empirical CATE coverage and width on fresh synthetic data, including by overlap, effect magnitude, training size, allocation status and model specification. Report tail behavior when high CATE is concentrated in weakly supported regions.

M7 implements heuristic percentile ranges from bootstrap and subsample refits and compares them with the forest's nominal pointwise intervals. The synthetic study varies training size, assignment overlap and whether the response model can represent the effect surface. It records coverage and width by true effect and propensity strata across independent fitting replicates. [Uncertainty protocol and assumptions](docs/decisions/0007-refit-uncertainty-and-coverage.md)

For fixed test decisions $a_i$, report incremental doubly robust value relative to treat-none, $n^{-1}\sum_i a_i\Gamma_i$. With known business values and costs use $n^{-1}\sum_i a_i(v_i\Gamma_i-c_i)$. IPW substitutes $T_iY_i/\widehat e_i-(1-T_i)Y_i/(1-\widehat e_i)$ for $\Gamma_i$. For self-normalized checks of absolute policy value, normalize weighted matched outcomes by the sum of weights, then difference the policy and treat-none values. Report effective sample size $(\sum_i w_i)^2/\sum_i w_i^2$ and flag zero denominators. Use known assignment probabilities when supported by the design and release. Otherwise train nuisance models on development data and state the identification assumptions.

Evaluate paired contrasts using $a_i^{(A)}-a_i^{(B)}$ in place of $a_i$. For conditional inference given the test cohort's covariates, freeze both allocations and nuisance fits, account for the randomization or cluster design, and check the proposed variance estimator by Monte Carlo. For new-cohort uncertainty, the budget couples assignments across customers. Use independent batches in simulations, or resample valid units or clusters as a whole cohort and solve every policy again under the same per-capita budget. Full pipeline variability also requires refitting and retuning inside development replicates. Validate the unconditional bootstrap near ties, rare events and unstable allocation cutoffs before claiming coverage. Report when only a conditional or descriptive interval is supported. Offline estimates do not establish the return a live campaign would achieve.

M9 implements the same-model point, empirical lower-quantile and validation-tuned spread policies. Its development study compares them with all conventional baselines and the feasible synthetic oracle. Known independent Bernoulli assignment supports approximate intervals conditional on the complete holdout covariate cohort, fitted nuisances, and fixed decisions. For self-normalized IPW, the variance uses paired ratio linearization. The observational scenario reports paired point estimates with train-fitted nuisances. [Implementation and variance derivation](docs/decisions/0009-uncertainty-aware-policy-evaluation.md)

## Primary comparison and evaluation conventions

| Item | Prespecified protocol |
| --- | --- |
| Primary question | At a 20% capacity and unit treatment cost, does validation-tuned $\widehat\tau-\lambda s$ increase mean held-out incremental outcomes over the same full-fit CATE model with $\lambda=0$? |
| Primary synthetic design | Randomized binary outcome, nonlinear signed effects, $e=0.5$, binary baseline intercept −2.2, effect scale 0.12. Use 500 training, 3,000 validation and 10,000 test units per replicate. Use the T-learner with LightGBM. Freeze preprocessing and model hyperparameters on development seeds before the confirmatory run. |
| Tuning | Compare $\lambda\in\{0,0.25,0.5,1,2\}$ on validation DR incremental value at the primary budget. Prefer the smaller penalty on ties. Both policies use the same fitted CATE, cohort, budget, tie rule and positive-score eligibility. Planned primary spread uses 100 training bootstrap refits. |
| Primary endpoint | Paired difference in exact synthetic incremental outcomes per eligible person, computed from oracle CATE at the selected test rows. Report the mean and a two-sided 95% Student t interval over 100 independent replicate-level differences. Keep confirmatory seed sets independent of development and fix the manifest before opening test results. Report the effect per 1,000 eligible people and whether its interval resolves the prespecified practical benchmark of one incremental outcome per 1,000. |
| Secondary hypotheses | Penalties may reduce oracle regret, harmful treatment and lower-tail losses under scarce data and weak overlap. They may lower value if rare, beneficial segments are penalized. Compare the incremental effects of the score adjustment and abstention by reporting spend, coverage and a common feasible treatment-count comparison under uniform costs. |
| Public data | Evaluate matched holdout policies with DR as the main offline estimator and IPW sensitivity checks. Report visits first and conversions second for the primary two-arm Hillstrom and corrected Criteo setups, with spending an additional Hillstrom outcome. Treat these benchmarks and broad ablations as secondary evidence. |
| Multiplicity | One primary contrast. Label broad grids exploratory and report estimates and intervals. Define any confirmatory secondary family before testing and use Holm adjustment if that family is tested. |

M10 executed the primary protocol over all 100 independent roots. Its exploratory suite used separate seeds and reports unadjusted intervals for scenario comparisons. The matched-count diagnostic repeats allocation at the smaller treatment count under unit costs. The public-data runs report offline point estimates for Hillstrom visits, conversion and spend, and for the revision-checked Criteo preview's visits and conversion. [Protocol implementation and limits](docs/decisions/0010-frozen-study-and-sensitivity.md)

The research report presents the primary estimate, the sensitivity analyses, and threats to validity alongside the aggregate evidence. [Research report](report/README.md) · [Evidence mapping](report/REPRODUCE.md#rebuild-and-inspect-the-evidence-package)

### Metrics

- **Synthetic CATE.** CATE MSE is the mean squared error across test units. Here PEHE is its square root, using the root convention. Also report mean absolute error, signed and absolute ATE error, Spearman rank correlation and sign accuracy with a documented zero tolerance. Constant vectors make Spearman undefined. Compute oracle regret as optimal feasible true value minus achieved true value, per eligible person. Require a certified optimum to call it oracle regret.
- **Uplift and Qini.** At a treated fraction $q$, cumulative gain $G(q)$ is the sum of evaluation scores for the top $q$ fraction divided by all eligible rows. Use the same held-out DR scores across policies. Give equal-score blocks their expected average gain under random ordering and interpolate linearly. Plot $G(q)$ and the centered Qini curve $G(q)-qG(1)$. Integrate both over $[0,1]$ by trapezoids. Report these as unnormalized areas in outcomes per eligible person. Use separately labeled scikit-uplift reference outputs when comparing its normalization and count-based estimators. [scikit-uplift metric API](https://www.uplift-modeling.com/en/latest/api/metrics/index.html)
- **Calibration and decision metrics.** Compare mean predictions with mean held-out DR scores in prespecified score bins and report counts and intervals. Report per-eligible-person value, spend, treatment fraction, true negative-CATE allocation rate on synthetic data, and the lower-tail quantile of policy value across independent replicates. No CATE error, true harm rate or oracle regret can be measured in these public trials.
- **Diagnostics.** Report group counts and outcome rates or distributions, difference-in-means with a design-appropriate interval in randomized data, SMDs using a pooled scale, propensity distributions and arm-specific weighting ESS. Use one indicator per categorical level for balance. In observational data use adjusted ATE under the stated assumptions and document overlap restrictions.

The M3 benchmark implements those diagnostics and evaluates conventional policies with held-out IPW point estimates. Its adjusted ATE interval conditions on the trained propensity model and uses the independent-unit variance approximation. Known design probabilities are preserved, and clipping of estimated scores is reported alongside raw overlap. The benchmark leaves DR policy inference and uncertainty-aware comparisons to later milestones. [Implemented estimators and conventions](docs/decisions/0003-conventional-baseline-evaluation.md)

## Dataset evidence and open provenance questions

- **Hillstrom.** The verified challenge CSV contains 64,000 recent customers across three randomized arms. The loader uses `Mens E-Mail` versus `No E-Mail` and retains 42,613 eligible rows before sampling. The covariates are `recency`, `history_segment`, `history`, `mens`, `womens`, `zip_code`, `newbie`, and `channel`. Use `segment` for assignment and `visit`, `conversion` or `spend` as the selected two-week outcome. Equal nominal arm allocation implies 0.5 conditional on the two arms. Exact assignment probabilities and dependence structure are undocumented, so the loader records the nominal value as provenance. The challenge does not state an explicit redistribution license. [Original challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) · [TensorFlow Datasets checksum](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/recommendation/hillstrom/checksums.tsv)
- **Criteo.** The corrected v2.1 publisher listing states 13,979,592 rows and a released treatment fraction of 0.85. The detailed publisher fields and revision-checked viewer rows agree on 12 numeric features, `f0`–`f11`, plus `treatment`, `conversion`, `visit` and `exposure`. Use `treatment` for ITT. The ad delivery indicator `exposure` is measured after assignment. Pooled randomization and nonuniform release sampling leave the per-user probabilities and original campaign incrementality unverified. The viewer's systematic windows are suitable for schema and pipeline checks. Full-archive bytes and publisher-to-Hub equivalence remain unverified locally. The publisher and Hub list CC BY-NC-SA 4.0. [Publisher and erratum](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) · [Hugging Face archive](https://huggingface.co/datasets/criteo/criteo-uplift/blob/main/criteo-research-uplift-v2.1.csv.gz)

See [M2 descriptive checks](EXPERIMENTS.md#m2-public-data-smoke-runs) for observed sample composition and the [data provenance decision](docs/decisions/0002-public-release-provenance.md) for acquisition, splitting and missing-data handling.
