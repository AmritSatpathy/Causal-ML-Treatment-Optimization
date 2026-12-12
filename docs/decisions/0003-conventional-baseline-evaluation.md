# 0003 · Evaluate response predictions and treatment decisions separately

**Status** Accepted for M3

## Common benchmark

Use the same training sample, held-out cohort, feature transformation, budget and thread limit for each baseline. Training fits an imputer and encoder, then three pooled response models for $E[Y\mid X,T]$. The linear model uses logistic regression for binary outcomes and ridge for continuous outcomes. Random forest and LightGBM support both scales. The models hold the same preprocessing fixed and get assignment as an explicit predictor at outcome-fitting time. At scoring time, substituting $T=0$ and $T=1$ produces two response scores. The policy uses one of those levels as its ranking. Factual prediction metrics compare the prediction at actual assignment with the observed outcome.

The budget is a cap of $\lfloor bn\rfloor$ treated customers at unit cost. Random and response-based policies fill that cap using a common seeded, assignment-independent tie order. Treat-all requires capacity for every row. A positive constant training ATE fills the budget in the same seeded order as random targeting. A nonpositive estimate selects nobody. The cutoff is applied to the training estimate only. For modeled propensities, the constant uses a normalized training-sample plug-in estimate. It serves as a policy baseline and carries no training-sample inference.

## Diagnostics and held-out estimation

- Report arm counts, sample shares, event counts for binary outcomes, and outcome quantiles at 0%, 25%, 50%, 75% and 100%. Use Wilson intervals for binary arm means and t intervals for continuous arm means. With independent arms, use Newcombe's hybrid Wilson interval for a binary risk difference and the Welch interval for a continuous mean difference. When exchangeability is unsupported, the crude contrast describes observed arm differences. [Newcombe (1998)](https://pubmed.ncbi.nlm.nih.gov/9595617/) · [SciPy Welch reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)
- Compute signed SMD using the treated minus control mean and $\sqrt{(s_1^2+s_0^2)/2}$ from unweighted sample variances. Keep that denominator for the weighted comparison so weighting changes the numerator. Use observed numeric values and separate missingness indicators, plus an indicator per categorical level. A term with inadequate observations or unequal constants and zero pooled variance is undefined. Plot absolute magnitudes with 0.1 as a descriptive reference. [Austin and Stuart (2015)](https://doi.org/10.1002/sim.6607)
- Report raw propensity distributions by actual assignment arm. The common range intersects empirical minima and maxima. Report tail counts, score endpoints, changed probabilities and arm-specific Kish effective sample size using weights actually applied. The raw range and balance can reveal sparse support or measured differences. They cannot establish exchangeability, positivity across the entire population, consistency, or absence of interference. With estimated scores, clipping bounds variance at the cost of possible bias. It retains the same rows. The runner leaves known randomization probabilities unaltered.

With training-fitted propensities $\widehat e_i$, let $h_{1i}=T_i/\widehat e_i$ and $h_{0i}=(1-T_i)/(1-\widehat e_i)$ using the recorded clip if configured. The adjusted Hájek estimate is $\widehat\mu_1-\widehat\mu_0$ where $\widehat\mu_t=\sum_i h_{ti}Y_i/\sum_i h_{ti}$. The fixed-nuisance standard error uses the sample standard deviation of
$$
h_{1i}(Y_i-\widehat\mu_1)/\overline h_1-h_{0i}(Y_i-\widehat\mu_0)/\overline h_0
$$
divided by $\sqrt n$. Its normal interval assumes independent evaluation units, adequate support and a suitable assignment model. It does not account for nuisance estimation error or bias from clipping. With a single observed outcome class in either binary arm, the adjusted point estimate remains available and its interval is undefined. [IPW misspecification and bias](https://pmc.ncbi.nlm.nih.gov/articles/PMC10087564/)

For a policy's decisions $a_i$, the held-out IPW value relative to treat-none is $n^{-1}\sum_i a_iY_i(h_{1i}-h_{0i})$, per eligible row. Synthetic runs additionally evaluate $n^{-1}\sum_i a_i\tau(X_i)$, using oracle effects only in evaluation. Known design probabilities or assumptions appropriate to observational IPW are required to interpret the estimated value causally. M3 reports policy point estimates. Batch-aware policy value intervals and doubly robust evaluation are scheduled for later milestones.

Hillstrom's nominal arm probability remains provenance, so its M3 result uses training-fitted probabilities for adjustment. Criteo development windows may violate independent-unit and support assumptions. The release notes and the IPW model cannot resolve those issues for a preview. Development runs verify implementation behavior and provide no live campaign evidence.
