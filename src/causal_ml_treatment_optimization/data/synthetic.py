"""Structural data-generating process with analytic observed-X causal truth."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .types import BinaryArray, FloatArray, ObservedData

Assignment = Literal["randomized", "observational"]
OutcomeKind = Literal["continuous", "binary"]
EffectShape = Literal["constant", "linear", "nonlinear", "sparse", "rare_high"]
HIGH_BENEFIT_THRESHOLD = 0.7


@dataclass(frozen=True, slots=True)
class SyntheticConfig:
    """Configuration for one independent sample from the synthetic DGP."""

    n_samples: int = 1_000
    seed: int = 0
    assignment: Assignment = "randomized"
    outcome: OutcomeKind = "continuous"
    effect: EffectShape = "nonlinear"
    effect_scale: float = 0.2
    outcome_intercept: float = 0.0
    noise_std: float = 1.0
    randomized_propensity: float = 0.5
    treatment_logit_intercept: float = 0.0
    observed_confounding: float = 1.0
    hidden_confounding: float = 0.0
    deterministic_overlap_cutoff: float | None = None
    n_irrelevant: int = 0

    def __post_init__(self) -> None:
        for name, minimum in (("n_samples", 1), ("seed", 0), ("n_irrelevant", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.assignment not in ("randomized", "observational"):
            raise ValueError("assignment must be randomized or observational")
        if self.outcome not in ("continuous", "binary"):
            raise ValueError("outcome must be continuous or binary")
        if self.effect not in ("constant", "linear", "nonlinear", "sparse", "rare_high"):
            raise ValueError("effect must be constant, linear, nonlinear, sparse, or rare_high")
        for name in (
            "effect_scale", "outcome_intercept", "treatment_logit_intercept",
            "noise_std", "observed_confounding", "hidden_confounding",
        ):
            if not isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        for name in ("noise_std", "observed_confounding", "hidden_confounding"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be nonnegative")
        if self.outcome == "binary" and abs(self.effect_scale) > 1.0:
            raise ValueError("binary effect_scale must be in [-1, 1]")
        if not 0.0 < self.randomized_propensity < 1.0:
            raise ValueError("randomized_propensity must be strictly between 0 and 1")
        cutoff = self.deterministic_overlap_cutoff
        if cutoff is not None and (self.assignment != "observational" or not 0 < cutoff < 1):
            raise ValueError(
                "deterministic_overlap_cutoff requires observational assignment and a value in (0, 1)"
            )


@dataclass(frozen=True, slots=True)
class SyntheticTruth:
    """Oracle arrays for evaluation, each conditional on observed features X."""

    cate: FloatArray
    propensity: FloatArray
    mean_control: FloatArray
    mean_treated: FloatArray


@dataclass(frozen=True, slots=True)
class SyntheticSample:
    observed: ObservedData
    truth: SyntheticTruth


def _sigmoid(logit: FloatArray) -> FloatArray:
    return np.exp(-np.logaddexp(0.0, -logit))


def _effect_shape(
    effect: EffectShape, x0: FloatArray, x1: FloatArray, x2: FloatArray, group: NDArray[np.int8]
) -> FloatArray:
    if effect == "constant":
        return np.ones_like(x0)
    if effect == "linear":
        return 0.6 * x0 + 0.4 * x1
    if effect == "sparse":
        return (group == 2) * (x2 > 0.5) * x0
    nonlinear = 0.55 * np.sin(np.pi * x0) + 0.30 * x1 * x2 + 0.15 * (group - 1)
    if effect == "rare_high":
        return np.where((group == 2) & (x1 > HIGH_BENEFIT_THRESHOLD), 1.0, 0.4 * nonlinear)
    return nonlinear


def generate_synthetic(config: SyntheticConfig) -> SyntheticSample:
    """Draw observed data and oracle targets using separate reproducible RNG streams."""
    streams = np.random.SeedSequence(config.seed).spawn(4)
    feature_rng, treatment_rng, outcome_rng, irrelevant_rng = map(np.random.default_rng, streams)
    n = config.n_samples
    x0, x1, x2 = feature_rng.uniform(-1.0, 1.0, size=(3, n))
    group = feature_rng.integers(0, 3, n, dtype=np.int8)
    hidden_sign = 2 * feature_rng.integers(0, 2, n, dtype=np.int8) - 1
    hidden_shift = config.hidden_confounding * hidden_sign

    risk = 0.8 * x0 - 0.6 * x1 + 0.4 * (group - 1)
    if config.assignment == "randomized":
        known_propensity = config.randomized_propensity
        propensity = np.full(n, known_propensity)
        assignment_probability = propensity
    else:
        known_propensity = None
        assignment_logit = config.treatment_logit_intercept + config.observed_confounding * risk
        assignment_probability = _sigmoid(assignment_logit + hidden_shift)
        propensity = 0.5 * (
            _sigmoid(assignment_logit - config.hidden_confounding)
            + _sigmoid(assignment_logit + config.hidden_confounding)
        )
        if (cutoff := config.deterministic_overlap_cutoff) is not None:
            left, right = x0 <= -cutoff, x0 >= cutoff
            assignment_probability[left], propensity[left] = 0.0, 0.0
            assignment_probability[right], propensity[right] = 1.0, 1.0
    treatment = (treatment_rng.random(n) < assignment_probability).astype(np.int8)

    cate = config.effect_scale * _effect_shape(config.effect, x0, x1, x2, group)
    baseline = config.outcome_intercept + risk + 0.5 * x0 * x2 + 0.4 * x2**2
    outcome: FloatArray | BinaryArray
    if config.outcome == "binary":
        # Reserve probability mass for the signed risk difference, leaving the
        # remaining mass for shared baseline risk in both treatment arms.
        shared_mass = 1.0 - np.abs(cate)
        control_floor = np.maximum(-cate, 0.0)
        treated_floor = np.maximum(cate, 0.0)
        shared_mean = shared_mass * 0.5 * (
            _sigmoid(baseline - config.hidden_confounding)
            + _sigmoid(baseline + config.hidden_confounding)
        )
        mean_control = control_floor + shared_mean
        mean_treated = treated_floor + shared_mean
        observed_probability = (
            np.where(treatment == 1, treated_floor, control_floor)
            + shared_mass * _sigmoid(baseline + hidden_shift)
        )
        outcome = (outcome_rng.random(n) < observed_probability).astype(np.int8)
    else:
        mean_control = baseline
        mean_treated = baseline + cate
        noise = config.noise_std * outcome_rng.standard_normal(n)
        outcome = baseline + hidden_shift + treatment * cate + noise

    irrelevant = {
        f"irrelevant_{i}": irrelevant_rng.standard_normal(n) for i in range(config.n_irrelevant)
    }
    features = pd.DataFrame({
        "x0": x0,
        "x1": x1,
        "x2": x2,
        "group": pd.Categorical.from_codes(group, categories=["a", "b", "c"]),
        **irrelevant,
    })
    return SyntheticSample(
        observed=ObservedData(features, treatment, outcome, known_propensity),
        truth=SyntheticTruth(cate, propensity, mean_control, mean_treated),
    )
