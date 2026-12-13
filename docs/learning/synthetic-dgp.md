# Synthetic data-generating process

## Covariates and assignment

Draw $X_0,X_1,X_2$ independently from $\mathrm{Unif}(-1,1)$, category code $G$ uniformly from $\{0,1,2\}$, and an independent hidden sign $U\in\{-1,+1\}$ with equal probabilities. Export $G$ as the unordered category $\{\mathrm{a},\mathrm{b},\mathrm{c}\}$. Optional irrelevant features are independent standard normal draws. Define

$$
r(X)=0.8X_0-0.6X_1+0.4(G-1),\qquad
b(X)=\texttt{outcome\_intercept}+r(X)+0.5X_0X_2+0.4X_2^2.
$$

Randomized assignment samples $T$ with a constant Bernoulli probability. Observational assignment uses conditional probability $\sigma(\eta(X)+\gamma U)$, where $\sigma$ is the logistic sigmoid, $\eta(X)=\texttt{treatment\_logit\_intercept}+\texttt{observed\_confounding}\cdot r(X)$, and $\gamma=\texttt{hidden\_confounding}$. The risk score $r(X)$ is shared with the outcome model and introduces measured confounding in observational mode. With the cutoff $d$ set, rows with $X_0\le-d$ receive control and rows with $X_0\ge d$ receive treatment. The oracle propensity in the stochastic region integrates over $U$,

$$
e(X)=\tfrac{1}{2}\big[\sigma(\eta(X)-\gamma)+\sigma(\eta(X)+\gamma)\big].
$$

Substantial measured-confounding strength alone can yield weak overlap with both arms theoretically possible. The deterministic cutoff creates regions with structurally missing counterfactual arm data. The oracle propensity can still be computed under hidden confounding, where $\gamma>0$ makes $U$ a common cause in observational mode.

## Outcomes and causal truth

Each unit has a signed effect surface $\delta(X)=\texttt{effect\_scale}\cdot h(X)$, with these bounded shapes.

| Effect | Shape $h(X)$ |
| --- | --- |
| Constant | $1$ |
| Linear | $0.6X_0+0.4X_1$ |
| Nonlinear | $0.55\sin(\pi X_0)+0.30X_1X_2+0.15(G-1)$ |
| Sparse | $X_0\mathbf{1}\{G=2,\,X_2>0.5\}$ |
| Rare high benefit | $1$ when $G=2$ and $X_1>0.7$, and $0.4$ times the nonlinear shape elsewhere |

For continuous outcomes define $Y(t)=b(X)+\gamma U+t\delta(X)+\epsilon$, where $\epsilon\sim N(0,\texttt{noise\_std}^2)$ independently of assignment. The conditional potential outcome means given $X$ are $b(X)$ and $b(X)+\delta(X)$.

For binary outcomes let $q=\sigma(b(X)+\gamma U)$ and $m=1-\lvert\delta(X)\rvert$. With $\lvert\texttt{effect\_scale}\rvert\le1$, define

$$
p_0(X,U)=m q+\max(-\delta(X),0),\qquad
p_1(X,U)=m q+\max(\delta(X),0).
$$

Each probability lies in $[0,1]$ and the difference is $\delta(X)$ for every $U$, so averaging over $U$ preserves that risk difference. This construction gives a constant probability-scale effect in the constant setting. A constant log-odds shift would generally give a varying risk difference. The baseline intercept controls $q$ on the log-odds scale. The reserved probability mass for signed effects also affects the arm-specific rates, so use a suitably small effect scale for rare-outcome scenarios. Binary noise comes from Bernoulli draws. The continuous noise parameter applies only in continuous mode.

One outcome is drawn under the realized assignment. Oracle outputs are $\tau(X)=\delta(X)$, $e(X)$ and the two arm means averaged over $U$. In the confounded scenario the latent distribution conditional on observed treatment is generally different from its distribution given $X$ alone. A factual arm's conditional sample mean can therefore differ from its oracle potential outcome mean. Individual binary potential outcome realizations and their joint distribution are unnecessary for this estimand.

## Reproducibility and example settings

Use a distinct sample seed for each independent dataset. Separate RNG streams cover covariates and hidden signs, assignment, outcomes and irrelevant features. At a fixed size and seed, adding irrelevant features leaves the core sample unchanged. For paired comparisons, keep the sample size and seed fixed while changing the assignment or outcome configuration. Sample generation is in memory with $O(n(1+p))$ space for $p$ irrelevant features.

| Scenario | Settings beyond defaults |
| --- | --- |
| Constant benefit or harm | effect="constant", effect_scale=0.2 or -0.2 |
| Signed linear effects | effect="linear" |
| Sparse effects | effect="sparse" |
| Underrepresented high-benefit segment | effect="rare_high", effect_scale=0.30 |
| Strong observed confounding and weak overlap | assignment="observational", observed_confounding=7.0 |
| Strict support violation | assignment="observational", deterministic_overlap_cutoff=0.6 |
| Hidden confounding | assignment="observational", hidden_confounding=1.5 |
| Rare events and assignment imbalance | outcome="binary", effect="constant", outcome_intercept=-5.0, effect_scale=0.008, randomized_propensity=0.15 |
