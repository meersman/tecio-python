"""Shared pieces of ``validate()`` on Dataset, Zone and Variable."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from ._constants import DataType
from ._writer import normalize_precision

_FORMATS = {
    "plt": "plt",
    "bin": "plt",
    "bbin": "plt",
    "bbin8": "plt",
    "szplt": "szplt",
    "dat": "dat",
}


def check_format(format: str | None) -> str | None:  # noqa: A002
    """Return *format* as ``"plt"``, ``"szplt"`` or ``"dat"``, ``None`` stays.

    Raises:
        ValueError: If *format* is not a Tecplot file format.
    """
    if format is None:
        return None
    key = str(format).lower().lstrip(".")
    try:
        return _FORMATS[key]
    except KeyError:
        raise ValueError(
            f"format={format!r} is not recognized, use 'plt', 'szplt' or 'dat'."
        ) from None


def check_precision(precision: DataType | str | None) -> DataType | None:
    """Return the storage precision FLOAT or DOUBLE, ``None`` to choose it from data."""
    return normalize_precision(precision, allow_none=True)


#: Variable types that single precision holds exactly
_SINGLE_TYPES: frozenset[DataType] = frozenset({
    DataType.FLOAT,
    DataType.INT16,
    DataType.BYTE,
})


def _needs_double(kind: DataType | npt.DTypeLike, fmt: str | None) -> bool:
    """Return whether a variable of type *kind* needs a double-precision file."""
    if isinstance(kind, DataType):
        if fmt == "dat":
            return kind is DataType.DOUBLE
        return kind not in _SINGLE_TYPES
    dtype = np.dtype(kind)
    if dtype.kind == "f":
        return dtype.itemsize > 4
    if dtype.kind in "biu":
        # DAT keeps integer variables at their own type
        return fmt != "dat" and dtype.itemsize > 2
    return True


def file_precision(
    kinds: Iterable[DataType | npt.DTypeLike], fmt: str | None
) -> DataType:
    """Return the narrowest file precision that holds every variable exactly.

    A PLT file stores every variable at one precision: single holds float, 16-bit
    and 8-bit integer values exactly, other types need double. A DAT file declares
    its floating-point variables at one precision and keeps integer variables at
    their own type, so only double floating-point variables need double.

    Args:
        kinds: The data type or NumPy dtype of each variable with values.
        fmt: ``"plt"`` or ``"dat"``.

    Returns:
        DataType: :attr:`DataType.FLOAT` or :attr:`DataType.DOUBLE`.
    """
    if any(_needs_double(kind, fmt) for kind in kinds):
        return DataType.DOUBLE
    return DataType.FLOAT


def finish(problems: list[str], raise_errors: bool) -> list[str]:
    """Return *problems*, or raise one error that lists them all.

    Raises:
        ValueError: If there are problems and *raise_errors* is set.
    """
    if problems and raise_errors:
        count = len(problems)
        head = "1 problem was found" if count == 1 else f"{count} problems were found"
        raise ValueError(f"{head}:\n" + "\n".join(f"  - {text}" for text in problems))
    return problems
