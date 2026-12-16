"""Units and labels of the variables of a dataset, kept as variable auxiliary data."""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._dataset import Dataset

__all__ = ["LABEL_KEY", "UNITS_KEY", "VariableMeta"]

# The variable auxiliary data names Tecplot 360 users read with dynamic text
UNITS_KEY = "Units"
LABEL_KEY = "Label"


class VariableMeta(MutableMapping[str, str]):
    """Mapping of variable name or index to a string, for ``ds.units``, ``ds.labels``.

    The strings are stored as variable auxiliary data and written to a file with it.
    They are metadata only: nothing converts or checks them, and no operation of the
    dataset changes them. ``repr`` is a table of every variable, with the Tecplot
    dynamic text string that shows the value, ``&(AUXVAR[n]:name)``. The numbers
    are those of a file that holds the whole dataset, a subset write renumbers.

    Example:
        >>> ds.units["p"] = "Pa"
        >>> ds.units.update({"x": "m", 3: "K"})
        >>> ds.labels["p"] = "Static pressure"
    """

    __slots__ = ("_dataset", "_key")

    def __init__(self, dataset: Dataset, key: str) -> None:
        self._dataset = dataset
        self._key = key

    def _name(self, variable: int | str) -> str:
        ds = self._dataset
        if isinstance(variable, str):
            if variable not in ds._var_pos:
                raise KeyError(variable)
            return variable
        try:
            return ds._var_names[variable]
        except (IndexError, TypeError):
            raise KeyError(variable) from None

    def __getitem__(self, variable: int | str) -> str:
        name = self._name(variable)
        aux = self._dataset._var_aux.get(name)
        if aux is None or self._key not in aux:
            raise KeyError(variable)
        return aux[self._key]

    def __setitem__(self, variable: int | str, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"A {self._key.lower()} is a string, got {value!r}.")
        self._dataset._var_auxdata(self._name(variable))[self._key] = value

    def __delitem__(self, variable: int | str) -> None:
        name = self._name(variable)
        aux = self._dataset._var_aux.get(name)
        if aux is None or self._key not in aux:
            raise KeyError(variable)
        del aux[self._key]

    def __iter__(self) -> Iterator[str]:
        aux = self._dataset._var_aux
        return iter([
            n for n in self._dataset._var_names if self._key in aux.get(n, ())
        ])

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __contains__(self, variable: object) -> bool:
        if not isinstance(variable, (int, str)):
            return False
        try:
            self[variable]
        except KeyError:
            return False
        return True

    def __repr__(self) -> str:
        ds = self._dataset
        rows = []
        for i, name in enumerate(ds._var_names):
            value = ds._var_aux.get(name, {}).get(self._key, "")
            rows.append([str(i), name, value, f"&(AUXVAR[{i + 1}]:{self._key})"])
        if not rows:
            return "No variables."
        headers = ["index", "variable", self._key.lower(), "tecplot"]
        widths = [
            max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)
        ]
        lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))]
        lines.append("  ".join("-" * w for w in widths))
        lines.extend(
            "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip()
            for row in rows
        )
        return "\n".join(lines)
