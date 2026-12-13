# 0005 · Cross-fit nuisance models for R and DR

**Status** Accepted for M5

Each training row is scored by models fit outside its seeded, assignment-stratified fold. Each nuisance fold fits its own imputer, category encoder and outcome models. Assignment uses a known constant randomization probability when provided. Otherwise each fold fits scaled logistic regression on its training covariates. The public nuisance function returns raw propensities, the held-out fold ID for every row and the outcome predictions used by the selected learner. Prediction after fitting takes only pretreatment covariates.

## Score construction

The R-learner fits the marginal mean $m(X)=E[Y\mid X]$ on each nuisance training fold. The final stage uses the target $Z=(Y-\widehat m(X))/(T-\widehat e(X))$ and weight $w=(T-\widehat e(X))^2$. Thus $w(Z-\tau(X))^2$ equals the squared R-loss row by row. This implementation checks for numerical degeneracy in the residuals and targets before fitting. It uses weighted least squares for the linear final stage and forwards sample weights to random forest or LightGBM. [Nie and Wager (2021)](https://doi.org/10.1093/biomet/asaa076)

The DR-learner fits separate mean models for the two assignment arms, then regresses the out-of-fold augmented inverse-propensity contrast on covariates. With outcome means $\widehat\mu_t$ and propensity $\widehat e$, the score is

$$
\widehat\mu_1(X)-\widehat\mu_0(X)
+\frac{T(Y-\widehat\mu_1(X))}{\widehat e(X)}
-\frac{(1-T)(Y-\widehat\mu_0(X))}{1-\widehat e(X)}.
$$

Under identification, its conditional mean equals the CATE if the propensity is correct or both arm means are correct. The fitted final regression still depends on its model class, the available support and finite-sample error. Binary outcome nuisances are probabilities, including when one training arm has a single outcome class. Binary final effect predictions are projected to $[-1,1]$. [Kennedy (2023)](https://arxiv.org/abs/2004.14497)

## Overlap and reporting

Trimming is optional. The final fit retains rows inside the inclusive interval $[a,1-a]$ using raw out-of-fold propensities and requires both arms. The final transform is fit on those retained rows. Clipping comes after trimming and bounds only the retained estimated scores, with a default interval of $[0.01,0.99]$. It preserves known design probabilities. With clipping disabled, the scores require propensities strictly inside $(0,1)$.

Clipping can reduce numerical instability and variance while perturbing the score and its population identity. Trimming changes the population used for the final training objective. The fitted surface can extrapolate outside that support. The smoke reports evaluate the entire independent synthetic test cohort even when training uses trimming. They record the raw propensity range and clipped, trimmed and retained row counts so the evaluation scope stays explicit.

Causal interpretation still requires consistency, conditional exchangeability, positivity and an appropriate interference assumption. The fold splitter operates on rows and suits independent units. The estimators provide point effects. The isolated EconML checks align the same folds, linear final-stage features and nuisance specifications for continuous outcomes. The DR reference uses a small adapter because its library interface takes pooled covariates plus assignment. [EconML LinearDML](https://www.pywhy.org/EconML/_autosummary/econml.dml.LinearDML.html) · [EconML DRLearner](https://www.pywhy.org/EconML/_autosummary/econml.dr.DRLearner.html)
