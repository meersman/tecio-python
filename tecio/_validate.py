"""Shared pieces of ``validate()`` on Dataset, Zone and Variable."""

from __future__ import annotations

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


def check_precision(precision: DataType | str) -> DataType:
    """Return the PLT storage precision, FLOAT or DOUBLE."""
    result = normalize_precision(precision, allow_none=False)
    assert result is not None  # narrowed: None is not allowed
    return result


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
