"""Mutable auxiliary data shared by :class:`~tecio.Dataset`, zones, and variables.

Tecplot attaches auxiliary data, ``{name: value}`` string pairs, to a dataset, a zone,
or a variable. :class:`AuxData` is the in-memory counterpart of
:class:`~tecio.TecplotAuxDataReader`: the same mapping interface and typed accessors,
plus assignment and deletion. One class serves all three levels so metadata is handled
the same way everywhere.

Values are stored as strings, the only type the file formats hold. Assigning a number
or a boolean stores its ``str()`` form.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from typing import Any

__all__ = ["AuxData"]


class AuxData(MutableMapping[str, str]):
    """Mutable ``{name: value}`` auxiliary data of a dataset, zone, or variable.

    Implements :class:`collections.abc.MutableMapping`, so ``get``, ``update``,
    ``pop``, ``setdefault``, ``in``, and ``len()`` all work as for a ``dict``.

    Args:
        data: Initial items, a mapping or an iterable of ``(name, value)`` pairs.

    Example:
        >>> aux = AuxData({"Common.Gamma": 1.4})
        >>> aux["Common.Incompressible"] = False
        >>> aux.as_float("Common.Gamma")
        1.4
    """

    __slots__ = ("_data",)

    def __init__(
        self, data: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None
    ) -> None:
        self._data: dict[str, str] = {}
        if data is not None:
            self.update(data)

    def __getitem__(self, key: str) -> str:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        """Store *value* under *key* as a string.

        Raises:
            TypeError: If *key* is not a non-empty string.
        """
        if not isinstance(key, str) or not key:
            raise TypeError(
                f"Auxiliary data names must be non-empty strings, got {key!r}"
            )
        self._data[key] = str(value)

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}({dict(self.items())!r})"

    def copy(self) -> AuxData:
        """Return an independent :class:`AuxData` holding the same items."""
        return AuxData(self)

    def as_int(self, key: str, default: int | None = None) -> int | None:
        """Return the value for *key* as :class:`int`, or *default* on failure."""
        try:
            return int(self[key])
        except (KeyError, ValueError):
            return default

    def as_float(self, key: str, default: float | None = None) -> float | None:
        """Return the value for *key* as :class:`float`, or *default* on failure."""
        try:
            return float(self[key])
        except (KeyError, ValueError):
            return default

    def as_bool(self, key: str, default: bool | None = None) -> bool | None:
        """Return the value for *key* as :class:`bool`, or *default* on failure.

        Recognizes ``true``/``t``/``yes``/``y``/``1`` as True and
        ``false``/``f``/``no``/``n``/``0`` as False, case-insensitively.
        """
        try:
            value = self[key].strip().lower()
        except KeyError:
            return default
        if value in ("true", "t", "yes", "y", "1"):
            return True
        if value in ("false", "f", "no", "n", "0"):
            return False
        return default
