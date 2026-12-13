# 0004 · Fit S-, T- and X-learners on a common observed-data interface

**Status** Accepted for M4

The fitter takes training covariates, binary assignment and the observed outcome. It fits one imputer and encoder on training covariates, then keeps that transform fixed at prediction. The fitted learner takes pretreatment covariates to predict a treatment-minus-control point estimate. The linear family uses logistic regression for binary response and ridge for continuous response. Random forest and LightGBM support both response types. X uses regression for pseudo-effects, with an independently selectable family. The base-model defaults and CPU thread limits are shared with the conventional benchmark.

## Estimators

- **S.** Fit a pooled response model on the transformed covariates and the assignment indicator. Predict once with the indicator set to 1 and again with it set to 0, then subtract. The default linear specification has an additive assignment term. For logistic regression the term is additive on the logit scale, while the probability difference can vary with baseline risk.
- **T.** Fit one response model per observed assignment arm, then subtract their predicted means. For binary outcomes, use the class-1 probabilities. A single-class response fit predicts its observed class with certainty.
- **X.** Fit the same two response surfaces, impute the effects for each arm with the other arm's response model and regress each imputed effect within its own arm. The two stages share a training-covariate transform. Each imputation uses a response model that was fit on the opposite arm's outcomes.

For control units the pseudo-effect is $\widehat\mu_1(X)-Y$. For treated units it is $Y-\widehat\mu_0(X)$. Given the corresponding regressions $\widehat\tau_0$ and $\widehat\tau_1$, the combined prediction is

$$
\widehat\tau(X)
= e(X)\widehat\tau_0(X)+[1-e(X)]\widehat\tau_1(X).
$$

Here $e(X)=P(T=1\mid X)$. A documented constant randomization probability supplies this weight directly. Otherwise a scaled logistic classifier fits assignment on training covariates. The weights enter a convex combination without inverse denominators. M4 leaves these mixture weights as fitted and retains the evaluation cohort. For a binary outcome, project the final X prediction onto the feasible risk-difference range $[-1,1]$. This bounds extrapolated values and can create ties at the boundary. [Künzel et al. (2019)](https://arxiv.org/abs/1706.03461)

## Scope and validation

Causal interpretation requires consistency, conditional exchangeability, overlap and an appropriate no-interference assumption. A single-class binary fallback keeps small-arm predictions defined. It carries the risk of poor calibration when an arm has very few observations. Limited overlap can force extrapolation in outcome and effect regressions, even when estimated propensity weights are interior. Cross-fitted orthogonal scores and effect uncertainty are later milestones.

The isolated EconML check aligns continuous-outcome ridge settings and numerical features. EconML's pooled learner receives both arm indicators by default. The reference adapter removes the redundant control indicator before scaling so the penalty acts on the same columns. The X check covers both fitted logistic mixture weights and a 0.8 constant reference prior on a fixture with exactly 80% treated. Binary behavior is validated separately with analytical probability-scale tests. The checks establish agreement for these specifications. [EconML S](https://www.pywhy.org/EconML/_autosummary/econml.metalearners.SLearner.html) · [EconML T](https://www.pywhy.org/EconML/_autosummary/econml.metalearners.TLearner.html) · [EconML X](https://www.pywhy.org/EconML/_autosummary/econml.metalearners.XLearner.html)
