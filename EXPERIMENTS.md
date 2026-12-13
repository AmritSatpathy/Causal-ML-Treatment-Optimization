# Experiments

## Evidence to date

M1 validates the simulator with deterministic checks and fixed-seed sampling tests. These checks establish implementation properties such as probability scale, rare-event behavior and support boundaries. They do not compare treatment policies or support claims about campaign outcomes.

### M2 public-data smoke runs

The Hillstrom summary comes from a uniform 2,000-row subset of the 42,613 eligible rows in the checksum-verified 64,000-row release. The Criteo summary comes from ten 100-row viewer windows at pinned revision `2424920019e49d52d72c13ac1143ec5d53af276b`. The subset and split seeds were 42 and 13.

| Input | Control / treated rows | Control / treated visits | Train / validation / test |
| --- | ---: | ---: | ---: |
| Hillstrom | 993 / 1,007 | 94 / 172 | 1,200 / 400 / 400 |
| Criteo viewer | 200 / 800 | 5 / 32 | 600 / 200 / 200 |

Both samples had zero missing feature cells. Hillstrom recorded 7 control and 17 treated conversions. The Criteo viewer sample recorded one conversion and 25 exposed users among treated rows, with zero conversions and exposures in control. These are descriptive observed counts from development samples. The Criteo windows reflect release ordering and may differ substantially from the full release. Neither comparison estimates a policy effect.

The JSON summaries under the ignored `artifacts/m2/` directory include checksums, source scope, missingness, assignment counts and split fingerprints. Reproduce them with the [public-data commands](QUICKSTART.md#public-data).

### M3 conventional baseline smoke runs

Three single-seed CPU development runs exercised all fixed comparators at treatment capacities of 20% and 100%. The randomized and observational runs used separately seeded training and test cohorts. Hillstrom used a 2,000-row uniform subset of the verified release and a stratified held-out split. In all runs, three response models supplied baseline-response and treated-response scores. No-treatment, random targeting, feasible treat-all and constant-ATE targeting completed the comparison.

| Run | Held-out rows | Crude treatment minus control | ATE estimate and 95% interval | Synthetic test CATE mean |
| --- | ---: | ---: | ---: | ---: |
| Randomized binary | 800 | 0.0150 | 0.0150 [−0.0327, 0.0631] | −0.0019 |
| Observational continuous | 800 | 1.0078 | 0.4871 [0.2698, 0.7043] | −0.0032 |
| Hillstrom visits | 400 | 0.0840 | 0.0860 [0.0254, 0.1467] | Unavailable |

Binary values are risk differences, and continuous values are in outcome units. The randomized interval uses Newcombe–Wilson. The other two are fixed-nuisance normal intervals for the Hájek estimate. The observational run clipped 110 of 800 estimated probabilities and had effective sample sizes of 210.1 control rows and 182.1 treated rows. The largest absolute SMD fell from 1.211 to 0.636. The adjusted interval still missed the synthetic test CATE mean, illustrating the limits of weighting under finite-sample weak overlap. The Hillstrom estimates are descriptive smoke-run output under the modeled propensity and independent-row assumptions.

Each directory under the ignored `artifacts/m3/` path contains the report with prediction scores, policy IPW point estimates, synthetic true values where available, and the source values for the two plots. These runs establish that the benchmark operates across both outcome scales. Policy comparisons and policy value uncertainty remain research questions. [Reproduction commands](QUICKSTART.md#conventional-baselines-and-diagnostics)

### M4 meta-learner checks

Each CPU run used seed 42, one thread, and independent synthetic cohorts of 1,200 training rows and 800 test rows. All nine learner-family combinations shared the same covariates and held-out truth within each run. The report includes CATE RMSE and signed ATE error per combination.

| Run | Training control / treated | X mixture source | Test CATE RMSE range |
| --- | ---: | --- | ---: |
| Randomized binary, nonlinear effects | 214 / 986 | Design probability 0.8 | 0.0487–0.2249 |
| Observational continuous, linear effects | 597 / 603 | Training-fitted logistic | 0.0799–0.5834 |

The ranges summarize single-seed implementation checks on different outcome scales. The isolated continuous-outcome reference check matched EconML 0.16.0 to a maximum absolute difference of zero for S, T and the two X weighting configurations on the aligned fixture. [Commands](QUICKSTART.md#s--t--and-x-learners)

### M5 cross-fitted learner checks

The three CPU runs used seed 42, three nuisance folds, one thread, and independently seeded cohorts of 1,600 training and 800 test rows. Each run shared its cohorts and folds across both learners. The observational simulator assigns treatment using measured covariates with no hidden confounding.

| Run | Trimmed training rows | Clipped retained rows | R test CATE RMSE | DR test CATE RMSE |
| --- | ---: | ---: | ---: | ---: |
| Observational continuous | 0 | 11 | 0.1229 | 0.1363 |
| Same observational cohort, raw propensity trim at 0.12 | 497 | 0 | 0.1715 | 0.1634 |
| Randomized binary, known propensity 0.3 | 0 | 0 | 0.0513 | 0.0509 |

The trimmed and untrimmed fits use the same full synthetic test cohort, so predictions can include extrapolation outside retained training support. The randomized and observational outcome scales differ. These single-seed checks verify the code paths. In a separate continuous fixture with 60 evaluation rows, the maximum absolute effect differences versus EconML were 1.17 × 10⁻¹⁵ for R and 2.22 × 10⁻¹⁶ for DR. [Reproduction commands](QUICKSTART.md#r--and-dr-learners)

### M6 causal forest and common-split evaluation

Each run used seed 42, one CPU thread, 80 honest trees, and a 20% unit-cost cap. The forest and all five meta-learners shared each split and its intact evaluation nuisances. The two synthetic runs used independent training and test cohorts. Hillstrom used a uniform sample from the checksum-verified local release.

| Run | Train / test rows | Forest PEHE | Forest Qini coefficient | Forest DR incremental value and 95% score interval |
| --- | ---: | ---: | ---: | ---: |
| Randomized binary | 1,600 / 800 | 0.0557 | 0.0050 | 0.0028 [−0.0203, 0.0259] |
| Observational continuous | 1,600 / 800 | 0.2158 | 0.0735 | 0.0750 [0.0133, 0.1368] |
| Hillstrom visits | 1,800 / 600 | — | 0.0022 | 0.0125 [−0.0130, 0.0380] |

Value and Qini are outcomes per eligible row. Synthetic PEHE is in outcome units. The observational and Hillstrom score intervals condition on the fitted nuisance models and fixed decisions and assume independent evaluation units. The randomized and observational metrics come from different outcome scales. These are single-seed development checks. JSON reports and curves are under `artifacts/m6/`. [Reproduction commands](QUICKSTART.md#honest-forest-and-held-out-evaluation)

### M7 synthetic interval coverage and width

The continuous study used seed 42, four independent training replicates per scenario and size, 320 held-out rows per replicate, 24 attempts per refit method, and 48 honest forest trees. Each cell evaluates 1,280 held-out CATEs across four training fits. All 1,152 bootstrap and subsample refits completed. The intervals were requested at level 0.95.

| Scenario | Training rows | Bootstrap coverage / width | Subsample coverage / width | Forest coverage / width |
| --- | ---: | ---: | ---: | ---: |
| Linear effect | 240 | 91.3% / 0.642 | 67.6% / 0.334 | 55.7% / 0.402 |
| Linear effect | 720 | 92.1% / 0.361 | 63.6% / 0.181 | 81.6% / 0.468 |
| Weak overlap | 240 | 88.8% / 0.746 | 61.8% / 0.418 | 74.1% / 0.667 |
| Weak overlap | 720 | 94.1% / 0.427 | 62.2% / 0.211 | 90.7% / 0.685 |
| Nonlinear effect | 240 | 73.9% / 0.654 | 45.7% / 0.348 | 54.5% / 0.393 |
| Nonlinear effect | 720 | 53.6% / 0.376 | 27.3% / 0.191 | 73.8% / 0.446 |

Width is measured in outcome units. Under weak overlap at 240 rows, bootstrap coverage was 86.9% in the weak stratum and 90.8% in the adequate stratum. In the nonlinear case at 720 rows, bootstrap coverage was 47.5% for negative effects and 56.4% for positive effects. These runs illustrate how narrower refit ranges can coexist with undercoverage under model misspecification. Four fitting replicates per cell limit the precision of any comparisons.

A separate binary smoke run used level 0.90, two training replicates per scenario, 250 training rows and 180 test rows per replicate. All 120 refits completed. Both studies saved per-replicate coverage, stratum counts and widths, failed-attempt details, and a coverage-width figure under `artifacts/m7/`. The dotted line marks the requested interval level. [Reproduction commands](QUICKSTART.md#cate-uncertainty-and-coverage)

### M8 matched-budget optimizer checks

Both CPU runs used seed 42, a T-learner with 1,200 randomized binary training rows, and an independent cohort of 240 rows. Both used a budget of 36 and a conversion value of 16 in hypothetical currency units. Uniform costs were 1 per row. Heterogeneous costs were 0.5, 1, or 1.5 by pretreatment group. Top-k solved both uniform scenarios. The table shows heterogeneous scenarios and estimated totals over the full batch.

| Coverage cap | Objective | Greedy spend | Integer spend | Greedy score | Integer score | Fractional bound | Greedy gap |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | Incremental outcomes | 36 | 36 | 4.46930 | 4.46930 | 4.46983 | 0.00000 |
| 25% | Incremental net value | 35 | 35 | 35.51092 | 35.51092 | 35.51729 | 0.00000 |
| 10% | Incremental outcomes | 12 | 17.5 | 2.38813 | 2.55255 | 2.55255 | 0.16441 |
| 10% | Incremental net value | 12 | 12.5 | 26.21016 | 26.41212 | 26.41212 | 0.20196 |

At 10% coverage all four heterogeneous policies reached the 24-row cap. For net value in this run, greedy's synthetic oracle regret was 23.55, and the integer policy's was 24.55. These regret values use true simulated effects and the same feasible oracle, while the optimizer gap uses estimated scores. These are single-seed development checks with hypothetical economics. Both manifests are under `artifacts/m8/`. [Reproduction commands](QUICKSTART.md#budget-constrained-allocation)

### M9 uncertainty-aware policy checks

Both development runs used seed 42, 500 training rows, 700 validation rows and 360 test rows. All 24 randomized-run and 16 observational-run refits succeeded. The randomized run used a linear T-learner and unit costs. The observational run used a LightGBM T-learner and group costs of 0.5, 1.0 or 1.5 with a conversion value of 24. Test budgets were 72 and 43.2 respectively, and both used a 20% coverage cap. Validation DR selected penalties of 0.5 and 2.0.

| Run | Policy | Treated | Spend | True objective per eligible row | Oracle regret per eligible row |
| --- | --- | ---: | ---: | ---: | ---: |
| Randomized outcome | Point uplift | 72 | 72 | 0.008423 | 0.005649 |
| Randomized outcome | Empirical lower quantile | 65 | 65 | 0.007425 | 0.006647 |
| Randomized outcome | Spread penalized | 72 | 72 | 0.007689 | 0.006382 |
| Observational net value | Point uplift | 40 | 43 | −0.015324 | 0.117103 |
| Observational net value | Empirical lower quantile | 15 | 18.5 | 0.007895 | 0.093884 |
| Observational net value | Spread penalized | 10 | 14 | 0.002003 | 0.099776 |

The randomized spread-penalized policy achieved 0.734 fewer true incremental outcomes per 1,000 eligible rows than point uplift. Its paired offline DR estimate was 0.871 more per 1,000, with a conditional 95% interval of [−5.839, 7.582]. The observational results use a different objective and hypothetical economics. Its uncertainty-adjusted policies treated fewer rows. Both runs are single-seed development checks.

In a separate fixed-cohort check with 400 rows and 500 independent redraws of assignments and outcomes, the nominal 95% intervals covered the true paired contrast 478 times for IPW, 481 for self-normalized IPW and 480 for DR. This check used known propensities and true conditional means for the DR nuisance inputs. [Reproduction commands](QUICKSTART.md#uncertainty-aware-policy-comparison)

### M10 frozen primary and sensitivity study

The confirmatory study completed 100 independent replicate pairs and all 10,000 LightGBM bootstrap refits. Each replicate used 500 training rows, 3,000 validation rows, and 10,000 independent test rows. The two uplift policies shared a 20% unit-cost budget. The primary manifest was written before fitting. On an AMD Ryzen 7 6800HS the run took 296.46 seconds with six CPU workers and one thread per fit. The full manifest and results are generated in `artifacts/m10/primary/`. [Primary evidence](report/evidence/summary.json) · [Reproduction guide](report/REPRODUCE.md)

| Policy | Mean true outcomes per 1,000 | 10th percentile of true outcomes per 1,000 | Mean treated out of 10,000 | Mean oracle regret per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Point uplift | 5.213 | 2.500 | 2,000.00 | 8.568 |
| Validation-tuned spread | 4.257 | 1.173 | 1,674.52 | 9.524 |
| Empirical lower quantile | 1.819 | 0.183 | 518.50 | 11.962 |
| Feasible synthetic oracle | 13.781 | 13.660 | 2,000.00 | 0.000 |

The prespecified tuned-minus-point difference was **−0.956 true outcomes per 1,000 eligible rows**, with a two-sided paired 95% Student t interval of **[−1.234, −0.679]**. The interval lies below zero and crosses the loss benchmark of −1 outcome per 1,000. Validation selected a positive penalty in 70 of 100 replicates. At a common treated count, the descriptive mean difference was −0.310 per 1,000. The tuned policy treated fewer negative-CATE rows on average, 457.55 versus 534.68, alongside lower overall treatment coverage.

The exploratory study completed 18 scenarios across eight shared seeds and all 1,728 refits. In the rare high-benefit case, 101 training rows across the eight replicates were treated members of the segment. Of 229 test segment rows, point uplift selected 93, the tuned policy selected 60, the lower-quantile policy selected 56, and the oracle selected all 229. The exploratory intervals are unadjusted. [Exploratory evidence](report/evidence/summary.json) · [Ablation table](report/evidence/ablation.csv) · [Diagnostic figures](report/evidence/diagnostics.pdf) · [Sensitivity figures](report/evidence/policy-sensitivity.pdf)

The public comparisons used 3,000 rows from the verified Hillstrom release and 1,000 rows from the verified Criteo viewer preview. All five outcome runs used 16 successful refits each. The visit, conversion and spend results are offline paired point estimates with hypothetical unit treatment costs. Criteo conversion had zero events in the 200-row test split, which limits its interpretation. [Public evidence](report/evidence/summary.json) · [Reproduction commands](report/REPRODUCE.md#reproduce-the-public-data-results)
