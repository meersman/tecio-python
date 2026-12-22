"""Command-line tools for common Tecplot data file operations.

Binary data formats such as ``.plt`` and ``.szplt`` are opaque to standard shell
utilities, meaning any inspection or manipulation of their contents typically requires
either dedicated post-processing software or a non-trivial amount of scripting. For
routine tasks encountered in CFD and related workflows, verifying zone extents,
extracting a subset of variables, computing summary statistics, this overhead is
disproportionate to the complexity of the task itself.

The tools collected here address this by exposing the most common file-level operations
as console scripts, executable directly from the terminal and composable with standard
shell pipelines. Each tool is intentionally narrow in scope: it does one thing and
surfaces its result without requiring the user to open a GUI or write any Python.

All scripts are installed automatically alongside the :mod:`tecio` package and are
available on ``PATH`` immediately after installation. Every tool accepts ``--help`` for
a full description of its arguments.

"""

import sys
from pathlib import Path


def refuse_overwriting_input(dst: Path, *sources: Path) -> bool:
    """Print an error and return ``True`` if *dst* is one of the input files.

    The tools read their input zone by zone while they write, so writing over it would
    lose the zones not read yet.

    Returns:
        Whether *dst* is one of *sources*.
    """
    for src in sources:
        if dst.resolve() == src.resolve():
            print(
                f"Error: the output would overwrite the input file {src}; give another "
                "-o/--output.",
                file=sys.stderr,
            )
            return True
    return False


def distinct_names(names: list[str]) -> list[str]:
    """Return *names* with repeated ones numbered, ``p``, ``p (2)``, as a key per variable."""
    seen: dict[str, int] = {}
    keys: list[str] = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        keys.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return keys
