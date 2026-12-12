# 0001 · Keep synthetic oracle data outside observed training inputs

**Status** Accepted for M1

Synthetic evaluation needs exact effects and assignment probabilities. An estimator in a prospective real-data workflow receives only pretreatment covariates, assignment, observed outcomes and design information. The simulator therefore returns an observed object with that interface and a distinct oracle object with the population-conditional targets. Estimator APIs will receive the observed object or its fields directly.

The hidden variable affects both assignment and outcome in the unmeasured confounding scenario. The exported propensity averages its contribution to assignment over the distribution of the hidden variable given observed covariates. This is the real analyst's propensity estimand. Weighting by it cannot restore exchangeability when the hidden variable affects the outcome. The simulator returns conditional means and their difference. It does not return row-level potential outcome realizations.

Keeping the two objects row-aligned simplifies synthetic metric code. Splits and row reordering must apply the same indices to both objects wherever an evaluation routine uses truth. The two objects are a software interface boundary. Tests check the observed schema and absence of truth fields.
