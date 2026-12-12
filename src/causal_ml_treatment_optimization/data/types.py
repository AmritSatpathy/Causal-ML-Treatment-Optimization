"""Data available to model fitting and offline evaluation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BinaryArray = NDArray[np.int8]


@dataclass(frozen=True, slots=True)
class ObservedData:
    """Row-aligned pretreatment features, assignment, and observed outcome."""

    features: pd.DataFrame
    treatment: BinaryArray
    outcome: FloatArray | BinaryArray
    # By-design Bernoulli probability, when constant and available to the analyst.
    randomized_propensity: float | None = None
