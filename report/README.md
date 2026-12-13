# Does uncertainty penalization improve budgeted treatment allocation?

Amrit Satpathy · Research engineering portfolio report · December 2026

## Abstract

A targeting policy must decide whom to treat when capacity is limited and individual treatment-effect estimates are noisy. We compare point uplift with a policy that subtracts a validation-tuned multiple of bootstrap refit spread from the same treatment-effect estimate. In the prespecified randomized binary simulation, 100 independent replicate pairs shared a 20% treatment cap. The tuned policy yielded **0.956 fewer true incremental outcomes per 1,000 eligible rows**, with a paired 95% interval of **[−1.234, −0.679]** for tuned minus point. The interval crosses the prespecified loss benchmark of one outcome per 1,000. At matched treatment counts, the descriptive difference was −0.310 per 1,000. Exploratory experiments show how penalties can change both whom a policy treats and how much of its budget it uses. [Aggregate evidence](evidence/summary.json)

## Introduction

A marketing intervention may be worthwhile for one customer and ineffective or harmful for another. Observed response models rank customers by predicted outcomes. A treatment policy needs the incremental effect of assignment. Even if a CATE model ranks much of the population well, errors near the treatment cutoff can affect the value of a budgeted decision. Down-weighting uncertain candidates might avoid costly mistakes, and it might also disadvantage groups whose positive effects are poorly measured.

This project implements causal estimation, offline policy evaluation, and constrained allocation in one reproducible pipeline. The primary experiment isolates a scoring change by holding the full-fit model, eligible cohort, capacity, and allocator fixed. The simulator retains expected potential outcomes separately from model-facing data, so policy value can be measured directly on an untouched cohort.

## Research questions and hypotheses

1. Does validation-tuned refit-spread penalization improve mean true incremental outcomes over point uplift at the prespecified unit-cost capacity? The primary endpoint is the paired difference per eligible test row.
2. Does penalization reduce regret, negative-CATE treatments, or lower-tail losses when training data are scarce or overlap is weak? These are exploratory hypotheses.
3. How does the penalty affect customers with high true benefit and limited training representation? Does the primary result persist when both policies treat the same number of customers? These analyses are descriptive. [Prespecified protocol](../RESEARCH.md#primary-comparison-and-evaluation-conventions)

## Related work

Künzel et al. describe meta-learners that combine outcome and effect regressions. Generalized random forests estimate heterogeneous effects through local moment equations. Athey and Wager formulate policy learning from observational data under causal identification assumptions. These approaches motivate the repository's distinction between estimating an effect and optimizing the actions taken with that estimate. [Künzel et al.](https://www.pnas.org/doi/full/10.1073/pnas.1804597116) · [Athey, Tibshirani and Wager](https://arxiv.org/abs/1610.01271) · [Athey and Wager](https://onlinelibrary.wiley.com/doi/full/10.3982/ECTA15732)

Kalashnov et al. study allocation with treatment costs. Jin et al. develop pessimistic policy learning under weak overlap. Ji and Shafieezadeh use lower-confidence-bound ranking in uncertainty-aware targeting. The present study tests a practical refit-spread heuristic and measures its empirical decision value. A policy-level pessimistic guarantee requires additional assumptions and a separate construction. [Kalashnov et al.](https://arxiv.org/abs/2103.11066v6) · [Jin et al.](https://arxiv.org/abs/2212.09900) · [Ji and Shafieezadeh](https://www.sciencedirect.com/science/article/abs/pii/S0957417425041934)

## Mathematical formulation

Let $X_i$ denote pretreatment features, $T_i$ the logged binary assignment, and $Y_i(t)$ the potential outcome under assignment $t$. The conditional average treatment effect is

$$
\tau(x)=E[Y(1)-Y(0)\mid X=x].
$$

For binary outcomes, this is a risk difference. With treatment cost $c_i\geq0$, budget $B$ and maximum treatment fraction $f$, a cohort policy selects $a_i\in\{0,1\}$ subject to

$$
\sum_{i=1}^n c_i a_i\leq B,\qquad \sum_{i=1}^n a_i\leq\lfloor nf\rfloor.
$$

The incremental outcome value is $V(a)=n^{-1}\sum_i a_i\tau(X_i)$. If an outcome is worth $v_i$ in business units, incremental net value is $n^{-1}\sum_i a_i[v_i\tau(X_i)-c_i]$. The prespecified primary endpoint uses outcome value. The synthetic oracle maximizes the same objective under the same constraints using true CATE. Regret is the oracle's value minus the evaluated policy's value. For observational evaluation, consistency, conditional exchangeability, positivity and no interference support causal interpretation. [Estimands and identification](../RESEARCH.md#questions-and-estimands)

## Methodology

The T-learner estimates a conditional outcome mean separately in each assignment arm and subtracts the control prediction from the treated prediction. Fit preprocessing using training rows. The full-fit prediction $\widehat\tau_i$ supplies point uplift. Bootstrap refits resample training rows and score the fixed validation and test covariates. Their sample standard deviation $s_i$ supplies the penalty in $\widehat\tau_i-\lambda s_i$. The empirical lower-quantile policy uses the lower endpoint across refit predictions. Refit spread is a measure of estimation sensitivity, and its percentile range is a heuristic interval. [Refit method](../docs/decisions/0007-refit-uncertainty-and-coverage.md)

For uniform costs, the allocator sorts positive scores and selects the highest ones up to capacity. A policy can leave capacity unused when its remaining scores are nonpositive. For heterogeneous costs, the implemented allocator can solve the binary program or use a feasible density-ordered heuristic. The synthetic experiments use the exact optimization route under both cost structures. The conventional benchmarks use no treatment, random selection, feasible treat-all, constant training ATE, and response targeting on predicted control or treated outcomes. [Allocation design](../docs/decisions/0008-budget-constrained-allocation.md) · [Conventional comparators](../docs/decisions/0003-conventional-baseline-evaluation.md)

Validation tuning uses incremental doubly robust (DR) value. For propensity $e_i$ and outcome means $\mu_{ti}$, the estimated DR contrast uses

$$
\widehat\Gamma_i=\widehat\mu_{1i}-\widehat\mu_{0i}
+\frac{T_i(Y_i-\widehat\mu_{1i})}{\widehat e_i}
-\frac{(1-T_i)(Y_i-\widehat\mu_{0i})}{1-\widehat e_i}.
$$

The paired offline value contrast between actions $a$ and $b$ is the mean of $(a_i-b_i)\widehat\Gamma_i$. The implementation also provides inverse propensity weighting (IPW) and self-normalized IPW. Self-normalization computes an absolute weighted outcome per policy and then differences the two ratios. All policies share nuisance predictions from training-only fits. The confirmatory experiment evaluates true CATE on the selected test rows and estimates uncertainty over whole replicate pairs. [Dudík et al.](https://arxiv.org/abs/1503.02834) · [Swaminathan and Joachims](https://papers.neurips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html) · [Evaluation derivation](../docs/decisions/0009-uncertainty-aware-policy-evaluation.md)

## Experimental setup

The primary study froze 100 independent roots. Each generated 500 training, 3,000 validation, and 10,000 test rows. The outcome was binary, with signed nonlinear effects, baseline logit intercept −2.2, effect scale 0.12 and Bernoulli assignment probability 0.5. The shared LightGBM T-learner was configured for 60 boosting iterations per arm, up to 15 leaves per tree, and a minimum child size of 15. Each replicate used 100 training refits, unit costs and at most 20% treatment. Validation DR selected $\lambda$ from $\{0,0.25,0.5,1,2\}$, favoring smaller penalties on ties. All 10,000 refits completed. [Protocol and run counts](evidence/summary.json)

For replicate $r$, compute $D_r=V(a_r^{\mathrm{tuned}})-V(a_r^{\mathrm{point}})$. The two-sided interval is $\bar D\pm t_{0.975,R-1}s_D/\sqrt R$. The independently drawn replicate is the analysis unit because a budget can couple decisions within a cohort. The practical benchmark is one incremental outcome per 1,000 eligible rows. Separate exploratory seeds were used for sensitivity analyses. [Study decision record](../docs/decisions/0010-frozen-study-and-sensitivity.md) · [Protocol details](evidence/summary.json)

## Results

| Policy | Mean outcomes per 1,000 | 10th percentile per 1,000 | Mean treated per 10,000 | Mean regret per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Point uplift | 5.213 | 2.500 | 2,000.00 | 8.568 |
| Validation-tuned spread | 4.257 | 1.173 | 1,674.52 | 9.524 |
| Empirical lower quantile | 1.819 | 0.183 | 518.50 | 11.962 |
| Feasible synthetic oracle | 13.781 | 13.660 | 2,000.00 | 0.000 |

Table 1 reports the primary run. Values are expected incremental outcomes under the simulator, scaled by the number of eligible rows. Percentiles and means are over independent replicates. [Primary policy values](evidence/summary.json)

The paired estimate was **−0.956** outcomes per 1,000 with a 95% interval of **[−1.234, −0.679]**. The data support a mean loss in this design. Its magnitude remains uncertain relative to the practical threshold of −1. Validation chose a positive penalty in 70 of 100 replicates. The tuned policy treated 457.55 negative-CATE rows per replicate on average, compared with 534.68 for point uplift. The pooled negative-CATE shares among treated rows were approximately 27.3% and 26.7%, respectively. At a common count equal to the smaller of each pair's original counts, the mean difference narrowed to −0.310 outcomes per 1,000. This descriptive comparison changes both policies' feasible treatment sets. [Paired results, penalty counts and treatment totals](evidence/summary.json)

## Ablations

The exploratory suite completed 18 scenarios on eight shared roots, with 1,728 successful refits. The configured cases vary assignment, effect shape, sample size, outcome rarity, measured and hidden confounding, overlap, treatment imbalance, base model, meta-learner, refit method, capacity and cost structure. The fixed-penalty curve is an exploratory evaluation across the prespecified grid. Each tuned-policy result continues to use validation-only selection. [Exploratory counts and summaries](evidence/summary.json) · [Full ablation table](evidence/ablation.csv)

| Scenario | Tuned minus point per 1,000 | Paired 95% interval |
| --- | ---: | ---: |
| Reference | −1.345 | [−3.130, 0.439] |
| 200 training rows | −1.869 | [−3.963, 0.224] |
| 1,000 training rows | −2.558 | [−4.558, −0.558] |
| Weak overlap | −1.378 | [−3.290, 0.534] |
| Heterogeneous costs | −1.322 | [−3.064, 0.419] |
| Rare high-benefit segment | −4.080 | [−8.532, 0.372] |

Table 2 shows selected unadjusted exploratory intervals. The comparisons use the same effect unit as the primary study with fewer replicates and different cohorts. [Source table](evidence/ablation.csv)

## Sensitivity analysis

In the reference case, the nominal 90% bootstrap percentile range covered 71.45% of true CATEs on average. Subsampling at the same nominal level covered 59.53% and produced narrower ranges. The weak-overlap case placed 44.43% of test rows below propensity 0.10 or above 0.90. Its interval for the policy gap includes both a loss and a gain. Assignment dependence, overlap, and scarcity can affect the quality of the entire pipeline. [Coverage, width and overlap](evidence/ablation.csv)

The high-benefit segment was defined by pretreatment group `c` and `x1 > 0.7`. It had a true risk difference of 0.30 and 101 treated examples across the eight training cohorts. Among 229 eligible segment rows on test, point uplift treated 93, the tuned policy treated 60, the empirical lower-quantile policy treated 56, and the oracle treated all 229. The interval for the overall scenario gap includes zero. The segment counts show how penalizing uncertainty can deprioritize a high-benefit group in this setting. [Segment counts](evidence/summary.json) · [Segment construction](../docs/learning/synthetic-dgp.md#outcomes-and-causal-truth)

**Figure 1.** One prespecified weak-overlap replicate shows the effect distributions, true propensity overlap, standardized covariate differences, true versus predicted CATE, uplift, Qini and DR calibration. [Diagnostic panels](evidence/diagnostics.pdf) · [Replicate identity](evidence/summary.json)

**Figure 2.** The exploratory suite shows true value by budget, oracle regret by training size, refit coverage and width, fixed-penalty sensitivity, paired differences under confounding and weak overlap, and rare-segment treatment shares. [Sensitivity panels](evidence/policy-sensitivity.pdf) · [Source aggregates](evidence/summary.json)

### Public checks

Hillstrom compares men's email assignment with no email using a 3,000-row sample from the verified release. Criteo uses a 1,000-row corrected viewer preview and treats logged assignment as the intervention. The study reports offline contrasts under a hypothetical unit treatment cost. Hillstrom visit uses the same point and tuned decisions. The Criteo conversion test split had zero events, so the small model-derived estimates provide little evidence about incremental conversion. [Hillstrom challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) · [Criteo release](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) · [Public evidence](evidence/summary.json)

| Dataset and outcome | Test rows | Point versus no treatment | Tuned versus no treatment | Tuned minus point |
| --- | ---: | ---: | ---: | ---: |
| Hillstrom visit | 600 | 0.013083 | 0.013083 | 0.000000 |
| Hillstrom conversion | 600 | 0.003563 | 0.004168 | 0.000605 |
| Hillstrom spend | 600 | 0.240269 | 0.000297 | −0.239973 |
| Criteo visit | 200 | 0.020265 | 0.003242 | −0.017023 |
| Criteo conversion | 200 | −5.980e−7 | −2.624e−7 | 3.356e−7 |

Table 3 reports DR point estimates per eligible row in each outcome's units. Visits and conversions are risk differences. Hillstrom spend uses the release's recorded spending units. The evidence file also contains paired IPW and self-normalized IPW estimates and matching effective sample sizes. [Public contrasts and sample provenance](evidence/summary.json)

## Discussion

Refit-spread penalization can change both the ranking and the positive-score cutoff. The fall in treatment count helps explain why the tuned policy reached fewer harmful rows in absolute terms while achieving lower overall value. At equal counts the descriptive gap was smaller and remained negative. The policies still ranked some candidates differently. A useful comparison therefore reports incremental value, coverage, and harm among treated rows together. [Primary allocation summaries](evidence/summary.json)

The gap between policy value and the same-feasible-budget oracle indicates how much of the simulated opportunity remains unexploited. The rare-group analysis shows that uncertainty can coincide with large positive effects. Increasing support or improving calibration can be a more direct intervention than increasing the penalty. These mechanisms motivate future evaluation across effect surfaces, estimators, and trial designs.

## Threats to validity

- **Simulator dependence.** The primary result is conditional on the prespecified response and effect surfaces, training size, LightGBM settings, budget, and validation rule. Independent seeds vary the pipeline outcomes within that design.
- **Interpretation of uncertainty.** Refit variability can reflect model instability and changes in data support. Misspecification can also produce consistently biased effects across refits. Coverage diagnostics measure this behavior on synthetic CATEs.
- **Observational identification.** Hidden confounding can invalidate the offline identification assumptions even with accurate observed propensities. Poor overlap and clipping change the quality or target of estimates. The hidden-confounding experiment retains synthetic truth for evaluation.
- **Multiplicity.** Only the prespecified paired contrast is confirmatory. Exploratory intervals are unadjusted and report the uncertainty for each scenario separately. [Protocol and sensitivity assumptions](../docs/decisions/0010-frozen-study-and-sensitivity.md)

## Limitations

The public results use point estimates and bounded samples. Hillstrom's nominal probabilities and Criteo's release metadata leave assignment dependence unresolved, so the synthetic interval calculations remain specific to the simulator. The Criteo evidence covers the revision-checked viewer sample. Full-archive equivalence, documented grouping, and live campaign effects remain open. [Dataset limitations](../RESEARCH.md#dataset-evidence-and-open-provenance-questions) · [Reproduction and data use](REPRODUCE.md)

## Conclusion

In the frozen simulation, validation-tuned spread penalization reduced expected incremental outcomes relative to point uplift at the same budget. The estimate is compatible with both a loss smaller than the practical benchmark and a loss larger than the benchmark. The broader experiments show why policy reports should measure realized allocation, subgroup reach, and value alongside model uncertainty. The accompanying artifacts support an audit from replicate-level results to the reported comparisons. [Evidence index and reproduction](REPRODUCE.md)

## References

- Athey, S., Tibshirani, J., and Wager, S. (2019). *Generalized Random Forests*. [Author manuscript](https://arxiv.org/abs/1610.01271)
- Athey, S., and Wager, S. (2021). *Policy Learning With Observational Data*. [Econometrica](https://onlinelibrary.wiley.com/doi/full/10.3982/ECTA15732)
- Diemert, E., Betlei, A., Renaudin, C., and Amini, M.-R. (2018). *A Large Scale Benchmark for Uplift Modeling*. [Criteo release and workshop citation](https://ailab.criteo.com/criteo-uplift-prediction-dataset/)
- Dudík, M., Erhan, D., Langford, J., and Li, L. (2014). *Doubly Robust Policy Evaluation and Optimization*. [Author manuscript](https://arxiv.org/abs/1503.02834)
- Hillstrom, K. (2008). *The MineThatData E-Mail Analytics And Data Mining Challenge*. [Original challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
- Ji, Y., and Shafieezadeh, A. (2026). *Robust treatment assignment with uncertainty-aware causal forests*. [Expert Systems with Applications](https://www.sciencedirect.com/science/article/abs/pii/S0957417425041934)
- Jin, Y., Ren, Z., Yang, Z., and Wang, Z. (2025 revision). *Policy learning “without” overlap*. [arXiv](https://arxiv.org/abs/2212.09900)
- Kalashnov, G., Munro, E., Sun, H., Du, S., and Wager, S. (2026 revision). *Treatment Allocation under Uncertain Costs*. [Author manuscript](https://arxiv.org/abs/2103.11066v6)
- Künzel, S. R., Sekhon, J. S., Bickel, P. J., and Yu, B. (2019). *Metalearners for estimating heterogeneous treatment effects using machine learning*. [PNAS](https://www.pnas.org/doi/full/10.1073/pnas.1804597116)
- Swaminathan, A., and Joachims, T. (2015). *The Self-Normalized Estimator for Counterfactual Learning*. [NeurIPS](https://papers.neurips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html)
