# 0007 · Evaluate CATE intervals across independent training cohorts

**Status** Accepted for M7

## Estimators and interpretation

The bootstrap draws $n$ observed training rows with replacement. The repeated-fit method draws $\lfloor fn\rfloor$ rows without replacement, with default $f=0.8$. Each attempt has reproducible sampling and model seeds. Both methods refit preprocessing and the S-, T-, or X-learner on that draw. The bootstrap is unstratified so the draw preserves variability in treatment-arm counts. A draw that loses an arm is recorded as a failure. Attempts are counted once, and at least two successful draws are required for a summary.

For fixed covariates $x$, the summary uses the sample mean and sample standard deviation of refit predictions, with equal-tail empirical quantiles at a configurable level. The full-training point estimate is kept separate. These ranges describe variability across the refitting procedure and are heuristic. The subsample method uses raw quantiles at its smaller training size. Bias, extrapolation, limited refits and failed draws can all affect observed coverage. The ensemble implementation accepts S, T and X directly. A bootstrap extension to cross-fitted learners needs a fold strategy that keeps duplicate copies of an original row together. [Bootstrap inference limitations under bias](https://cris.unibo.it/retrieve/95afbfbf-9494-455b-a8bb-6e50f68e0a37/Bootstrap%20Inference%20in%20the%20Presence%20of%20Bias.pdf#page=2)

The forest path wraps the existing nominal pointwise EconML interval at the same requested level. Its validity depends on the forest and nuisance assumptions, and finite-sample coverage is checked empirically. The coverage check concerns conditional average effects at evaluation covariates. Outcome noise, variation of the true CATE across customers, and the sampling error of aggregate policy value are different quantities with different targets. [EconML forest inference](https://www.pywhy.org/EconML/_autosummary/econml.grf.CausalForest.html)

## Development protocol

The default study compares two training cohort sizes across three observational simulations with no hidden confounding. At a given size and replicate, the scenarios share their random streams. The linear and weak-overlap cases differ in the strength of assignment dependence on measured covariates. The nonlinear case changes the effect surface while keeping the lower-confounding assignment design. Each replicate has independent training and test cohorts. Within a replicate the bootstrap, subsample and forest methods use the same training and test cohorts.

All models receive the same fixed pretreatment feature basis, including $X_0X_2$ and $X_2^2$. With continuous outcomes and the default linear T-learner, the two conditional response surfaces are representable in the linear-effect scenario. The nonlinear effect is outside that model family. The binary smoke run checks the probability scale and a different nominal level. It uses the same diagnostic structure.

Coverage and width use synthetic CATE as the target. Reports show the overall results and separate slices for negative, near-zero, and positive truth and for weak versus adequate overlap. Weak overlap is defined on the **true** propensity by scores outside $[0.1,0.9]$ by default, and effect cutoffs are configurable in outcome units. Empty strata have zero rows and undefined metrics. Aggregate coverage and mean width weight the evaluated rows across successful independent training fits. Rows sharing a fit can have correlated coverage. The report gives per-replicate results and success counts without a row-level binomial interval. Synthetic truth is used only for evaluation and stratified reporting.
