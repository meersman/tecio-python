"""Variable name aliases for combining datasets.

Programs name the same quantity differently, such as ``P`` and ``pres``. An alias
file lists the names that mean the same variable, one group per line with the names
separated by semicolons::

    # Lines starting with "#" are comments
    P
    pres
    Pressure
    Cp
    Pressure_Coefficient

When datasets are combined, see :meth:`tecio.Dataset.merge`, a variable that is new to
the dataset is combined with the dataset variable it is an alias of instead of being
added under its own name.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

__all__ = ["ALIAS_FILE_NAME", "alias_groups", "find_alias_file", "read_alias_file"]

# Name of the alias file looked for when none is given.
ALIAS_FILE_NAME = "tecplot.alias"

Aliases = bool | str | os.PathLike | Iterable[Iterable[str]] | None


def find_alias_file() -> Path | None:
    """Return the first alias file found, or ``None``.

    Looks for :data:`ALIAS_FILE_NAME` in the current directory, its parent directory,
    and the user's home directory, in that order.
    """
    cwd = Path.cwd()
    for folder in (cwd, cwd.parent, Path.home()):
        path = folder / ALIAS_FILE_NAME
        if path.is_file():
            return path
    return None


def read_alias_file(path: str | os.PathLike) -> list[tuple[str, ...]]:
    """Return the groups of names in an alias file.

    Names may be enclosed in double quotes. Blank lines, comments, and lines with
    fewer than two names are skipped.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    groups: list[tuple[str, ...]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        names = [name.strip().strip('"').strip() for name in line.split(";")]
        group = tuple(dict.fromkeys(name for name in names if name))
        if len(group) > 1:
            groups.append(group)
    return groups


def alias_groups(aliases: Aliases) -> dict[str, tuple[str, ...]]:
    """Return ``{name: group}`` for every name that has aliases.

    Args:
        aliases: ``True`` to use the alias file found by :func:`find_alias_file`, if
            any. A path to use that alias file. Groups of names to use those.
            ``False`` or ``None`` for no aliases.

    Raises:
        FileNotFoundError: If *aliases* is a path to a file that does not exist.
        TypeError: If a group holds something other than names.
    """
    if aliases is None or aliases is False:
        return {}
    if aliases is True:
        path = find_alias_file()
        groups = [] if path is None else read_alias_file(path)
    elif isinstance(aliases, (str, os.PathLike)):
        groups = read_alias_file(aliases)
    else:
        groups = [tuple(group) for group in aliases]
    lookup: dict[str, tuple[str, ...]] = {}
    for group in groups:
        for name in group:
            if not isinstance(name, str) or not name:
                raise TypeError(f"Alias names must be non-empty strings, got {name!r}")
            # A name listed in several groups keeps the first one
            lookup.setdefault(name, group)
    return lookup
