"""Scales for nondimensionalizing the variables of a dataset."""

from __future__ import annotations

import math
import warnings
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "METHODS",
    "PAIRS",
    "STATISTICS",
    "NondimState",
    "carry_state",
    "check_scale",
    "get_state",
    "set_state",
    "statistic",
    "velocity_scale",
]

# How a scale was chosen
STATISTICS = ("min", "max", "mean", "median")
METHODS = ("reference", *STATISTICS, "value", "point")
# Reference keywords that have a reference constant to divide by
PAIRS = ("pressure", "temperature", "density", "u", "v", "w")
VELOCITY = ("u", "v", "w")

# The scale a variable was divided by and how it was chosen
NondimState = tuple[float, str]

# State of arrays that are nondimensional, by id. The state belongs to the array, so
# zones, datasets and shallow copies that hold it agree, and an array that replaces
# it is dimensional. An entry goes when its array does.
_STATES: dict[int, tuple[weakref.ref[Any], NondimState]] = {}


def get_state(values: npt.NDArray[Any] | None) -> NondimState | None:
    """Return the nondimensional state of *values*, ``None`` if dimensional."""
    if values is None:
        return None
    entry = _STATES.get(id(values))
    if entry is None or entry[0]() is not values:
        return None
    return entry[1]


def set_state(values: npt.NDArray[Any] | None, state: NondimState | None) -> None:
    """Make *values* nondimensional with *state*, or dimensional if ``None``."""
    if values is None:
        return
    key = id(values)
    if state is None:
        entry = _STATES.get(key)
        if entry is not None and entry[0]() is values:
            del _STATES[key]
        return

    def drop(ref: weakref.ref[Any], key: int = key) -> None:
        entry = _STATES.get(key)
        if entry is not None and entry[0] is ref:
            del _STATES[key]

    _STATES[key] = (weakref.ref(values, drop), state)


def carry_state(source: npt.NDArray[Any] | None, copy: npt.NDArray[Any] | None) -> None:
    """Give *copy*, made from the data of *source*, the state of *source*."""
    state = get_state(source)
    if state is not None and copy is not None:
        set_state(copy, state)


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
        if method in ("min", "max"):
            # An array with no value of its own gives NaN, and must not decide
            reduce = np.nanmin if method == "min" else np.nanmax
            found = [float(reduce(a)) for a in arrays if a.size]
            found = [value for value in found if not math.isnan(value)]
            if not found:
                return math.nan
            return min(found) if method == "min" else max(found)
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
