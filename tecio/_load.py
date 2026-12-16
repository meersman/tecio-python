"""Functions that load files into a :class:`~tecio.Dataset`."""

from __future__ import annotations

from typing import Any

from ._aliases import Aliases
from ._dataset import Dataset, VariableKeys, ZoneKeys

__all__ = ["load_tecplot"]


def load_tecplot(
    source: Any,
    *,
    zones: ZoneKeys = None,
    variables: VariableKeys = None,
    title: str | None = None,
    reference: bool = True,
    aliases: Aliases = True,
) -> Dataset:
    """Load Tecplot files into a dataset, a thin wrapper of :class:`~tecio.Dataset`.

    Args:
        source: A path, an open reader, or a list of them, which are merged in
            order. A list combines variables by name, see :meth:`Dataset.merge`.
        zones: Zones to load, 0-based indices or titles. Defaults to all.
        variables: Variables to load, names or 0-based indices. Defaults to all.
        title: Dataset title, the title of the first file by default.
        reference: Take the grid and reference state of the files.
        aliases: Names that are the same variable, groups of names, an alias file
            path, or ``True`` to look for an alias file.

    Returns:
        The dataset.

    Example:
        >>> ds = tecio.load_tecplot(["grid.szplt", "flow.szplt"], variables=["x", "p"])
    """
    return Dataset(
        source,
        zones=zones,
        variables=variables,
        title=title,
        reference=reference,
        aliases=aliases,
    )
