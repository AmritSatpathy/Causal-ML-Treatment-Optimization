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

## Planned runs

| Stage | Data | Output |
| --- | --- | --- |
| Development | Small synthetic scenarios and approved small public subsets | Validate model interfaces, runtime, split isolation and estimator sanity. |
| Confirmatory | Prespecified randomized binary synthetic design | Paired test-set value and interval under a common 20% budget. |
| Exploratory | Synthetic sensitivity grid, Hillstrom and corrected Criteo | Report effect sizes, allocation behavior, coverage, overlap and policy value with design-specific caveats. |

Freeze the comparison and seed manifest before opening final holdouts. Store configuration, package and dataset versions, seeds, split identities, hardware, workers, machine-readable metrics and plot inputs with each run. Follow the [research protocol](RESEARCH.md#primary-comparison-and-evaluation-conventions) for metrics and multiplicity.
