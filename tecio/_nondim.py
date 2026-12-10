"""Scales for nondimensionalizing the variables of a dataset."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "METHODS",
    "PAIRS",
    "STATISTICS",
    "check_scale",
    "statistic",
    "velocity_scale",
]

# How a scale was chosen
STATISTICS = ("min", "max", "mean", "median")
METHODS = ("reference", *STATISTICS, "value")
# Reference keywords that have a reference constant to divide by
PAIRS = ("pressure", "temperature", "density", "u", "v", "w")
VELOCITY = ("u", "v", "w")


def statistic(arrays: Sequence[npt.NDArray[Any]], method: str) -> float:
    """Return the *method* of all the values of *arrays*, missing values (NaN) left out.

    The values are not weighted: every value of every array counts once. Only the
    median needs a temporary array the size of all the values together.

    Raises:
        ValueError: If there are no values.
    """
    if not arrays or sum(a.size for a in arrays) == 0:
        raise ValueError("There are no values to take the scale from.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if method == "min":
            return float(min(np.nanmin(a) for a in arrays if a.size))
        if method == "max":
            return float(max(np.nanmax(a) for a in arrays if a.size))
        if method == "mean":
            total, count = 0.0, 0
            for a in arrays:
                total += float(np.nansum(a, dtype=np.float64))
                count += a.size - (int(np.isnan(a).sum()) if a.dtype.kind == "f" else 0)
            return total / count if count else math.nan
        if method == "median":
            return float(np.nanmedian(np.concatenate([a.ravel() for a in arrays])))
    raise ValueError(f"Unknown statistic {method!r}, use one of {STATISTICS}.")


def velocity_scale(constants: Mapping[str, float]) -> float:
    """Return the norm of the reference velocity, components that are not set are 0."""
    return math.sqrt(sum(float(constants.get(k, 0.0)) ** 2 for k in VELOCITY))


def check_scale(name: str, scale: float) -> float:
    """Return *scale* if it can divide by.

    Raises:
        ValueError: If it is zero or not finite.
    """
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError(
            f"The scale of {name!r} is {scale}, it must be finite and not zero."
        )
    return scale
