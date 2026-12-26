r"""Stack the time steps of a transient Tecplot file into zones with time as a dimension.

Transient CFD output holds one zone per time step: to see a wall's pressure as a
space-time map, or a probe's history, the steps have to be put side by side.
``tecstack`` writes each time series of the file as one static zone of one more
dimension, time the last: an I x J surface over T steps becomes an I x J x T volume,
an I line an I x T surface. A new variable (``t`` by default) holds the solution time
of each node. It is :meth:`tecio.Dataset.stack_time` from the command line.

A time series is, by default, one strand. Files that write every step as its own
strand, so that Tecplot does not show the steps together, are stacked with
``--group mesh`` (the zones of one type and size) or ``--group all``.

Volumes have no dimension left for time, and are not stacked: they are left out with
a warning. Instead, ``--point``, ``--line`` and ``--plane`` extract from the volume
zones a point, a line or a plane at every time step, and stack that: a point gives a
time history (a T line), a line an I x T surface and a plane a surface over time. Each
may be given several times, in any mix: every extraction is one output zone, in the
order given, and only the extractions are written. The volume is read a few time steps
at a time (see ``--memory``), so files larger than memory can be reduced. Extractions
use the zones whose cells have the dimension of the grid, at every time where they
are transient, all blocks of a time together.

* A point is probed in the cell holding it (:meth:`tecio.Dataset.probe`); outside the
  zones its values are NaN. A ``.plt`` file stores NaN as 0, with a warning: write
  ``.szplt`` or ``.dat`` to keep it.
* A line gives the points where it crosses the cell faces
  (:meth:`tecio.Dataset.slice_line`), or with ``--samples N``, ``N`` points evenly
  along it, probed. A moving mesh can change the crossings between steps, which
  cannot be stacked: give ``--samples`` then.
* A plane is a slice (:meth:`tecio.Dataset.slice`), all blocks joined into one zone.

:Usage:

.. code:: bash

    tecstack [-h] [--group {strand,mesh,all}] [--axis {i,j,k}] [--name NAME]
             [--point X,Y[,Z]] [--line X0,Y0[,Z0] X1,Y1[,Z1]] [--samples N]
             [--plane {x|y|z}=VALUE | A,B,C[,D]] [-v NAMES] [--memory GIB]
             [-o PATH] [-f] PATH

:Positional Arguments:
    ``PATH``
        Path to the input Tecplot file (``.plt``, ``.szplt`` or ``.dat``).

:Options:
    ``--group {strand,mesh,all}``
        How zones form a time series, when nothing is extracted: by strand (the
        default), by zone type and size, or all zones in one series.

    ``--axis {i,j,k}``
        The index of ordered zones that takes time, one of a single node, instead of
        the last.

    ``--name NAME``
        Name of the time variable. Defaults to ``t``.

    ``--point X,Y[,Z]``
        Extract the values at a point, one coordinate per grid variable. Repeatable.

    ``--line X0,Y0[,Z0] X1,Y1[,Z1]``
        Extract the straight line between two points, at the cell faces it crosses.
        Repeatable.

    ``--samples N``
        Extract every ``--line`` at ``N`` points evenly along it instead, 2 or more.

    ``--plane {x|y|z}=VALUE``, ``--plane A,B,C[,D]``
        Extract the plane where the first (``x``), second (``y``) or third (``z``)
        grid variable has a value, or the plane ``A x + B y + C z + D = 0`` (in a 2-D
        grid, ``A,B,D`` gives a line). ``D`` may be left out for 0. Repeatable.

    ``-v NAMES``, ``--variables NAMES``
        Comma-separated variables to keep, names or 0-based indices. The grid is
        always kept. Defaults to all.

    ``--memory GIB``
        About how much volume data, in GiB, to read at a time, which sets how many
        time steps are extracted together. It counts the values of the variables
        read, not the connectivity, the extractions nor what the reader library
        holds, so the process takes more; at least one step is read at a time.
        Defaults to 2.

    ``-o PATH``, ``--output PATH``
        Output file path; the extension sets the format (``.szplt``, ``.plt`` or
        ``.dat``). Defaults to ``<stem>_stacked<ext>`` next to the input.

    ``-f``, ``--force``
        Overwrite the output file if it exists.

:Returns:
    A new Tecplot file of the stacked zones. Exit code ``0`` on success and ``1`` if
    the file cannot be read, nothing can be stacked, a series does not match from step
    to step, or the output file exists and ``--force`` is not set. The output is
    written to a temporary file first: on an error, an existing output file is left
    as it was.

Examples:
    Stack every strand of a transient wall::

        $ tecstack wall.plt

    A file of one strand per step, stacked by mesh::

        $ tecstack --group mesh wall.plt -o wall_xt.szplt

    The history of two points and a plane of a transient volume, three zones::

        $ tecstack --point 0.4,0.07,0 --point 0.5,0.07,0 --plane z=0 flow.szplt

    A line of 200 points through a moving mesh::

        $ tecstack --line 0,0,0 1,0,0 --samples 200 flow.szplt

    Call directly from a Python session::

        from tecio.cli.tecstack import main as tecstack

        tecstack(["--plane", "x=0.4", "flow.szplt"])

See Also:
    :mod:`tecio.cli.tecslice` - Keep a window of solution times or of IJK indices.

"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tecio import Dataset
from tecio import open as tecio_open
from tecio._constants import ZoneType
from tecio._elements import CELL_SHAPE_DIMENSION
from tecio._zone import _CELL_DIMENSION
from tecio.cli import refuse_overwriting_input

_GIB = 1024**3


@dataclass
class _Extraction:
    """One extraction from the volume zones: a point, a line or a plane."""

    kind: str  # "point", "line" or "plane"
    text: str  # as given, for the zone title and messages
    point: tuple[float, ...] = ()
    end: tuple[float, ...] = ()
    samples: int = 0  # points along a line, 0 for the face crossings
    axis: str = ""  # x, y or z for a plane by value
    plane: tuple[float, ...] = ()

    @property
    def title(self) -> str:
        return f"{self.kind} {self.text}"

    def check(self, dimension: int) -> None:
        """Raise if the coordinates do not fit a grid of *dimension* variables.

        Raises:
            ValueError: If they do not.
        """
        for coords in (self.point, self.end):
            if coords and len(coords) != dimension:
                raise ValueError(
                    f"--{self.kind} {self.text}: give {dimension} coordinates, one "
                    "per grid variable."
                )
        if self.axis and "xyz".index(self.axis) >= dimension:
            raise ValueError(f"--plane {self.text}: the grid has {dimension} axes.")
        if not self.axis and self.plane:
            if len(self.plane) not in (dimension, dimension + 1):
                raise ValueError(
                    f"--plane {self.text}: give {dimension} or {dimension + 1} "
                    "coefficients."
                )
            if not any(self.plane[:dimension]):
                raise ValueError(f"--plane {self.text}: the normal is zero.")

    def extract(self, ds: Dataset, zones: list[int]) -> Dataset:
        """Return the extraction from *zones* of *ds*, a zone per time."""
        if self.kind == "point":
            return ds.probe(self.point, zones=zones)
        if self.kind == "line":
            if self.samples:
                along = np.linspace(0.0, 1.0, self.samples)[:, None]
                start, end = np.array(self.point), np.array(self.end)
                return ds.probe(start + along * (end - start), zones=zones)
            return ds.slice_line(self.point, self.end, zones=zones, group="all")
        if self.axis:
            value = self.plane[0]
            x, y, z = (value if self.axis == a else None for a in "xyz")
            return ds.slice(x, y, z, zones=zones, group="all")
        plane = list(self.plane)
        if len(plane) == len(ds.grid):
            plane.append(0.0)
        return ds.slice(plane=plane, zones=zones, group="all")


def _numbers(text: str, what: str) -> tuple[float, ...]:
    try:
        values = tuple(float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{what} {text!r}: give numbers separated by commas."
        ) from None
    if not all(math.isfinite(v) for v in values):
        raise argparse.ArgumentTypeError(f"{what} {text!r}: give finite numbers.")
    return values


class _Extract(argparse.Action):
    """Append a point, line or plane to one list, in the order given."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        kind = self.dest
        values = [values] if isinstance(values, str) else list(values)
        text = " ".join(values)
        try:
            item = self._parse(kind, values, text)
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
        found = getattr(namespace, "extractions", None) or []
        namespace.extractions = [*found, item]

    @staticmethod
    def _parse(kind: str, values: list[str], text: str) -> _Extraction:
        if kind == "point":
            return _Extraction("point", text, point=_numbers(values[0], "--point"))
        if kind == "line":
            start, end = _numbers(values[0], "--line"), _numbers(values[1], "--line")
            if len(start) != len(end):
                raise argparse.ArgumentTypeError(
                    f"--line {text!r}: the ends have different numbers of coordinates."
                )
            if start == end:
                raise argparse.ArgumentTypeError(f"--line {text!r}: the ends are one.")
            return _Extraction("line", text, point=start, end=end)
        spec = values[0].replace(" ", "")
        if "=" in spec:
            axis, _, value = spec.partition("=")
            axis = axis.lower()
            if axis not in ("x", "y", "z"):
                raise argparse.ArgumentTypeError(
                    f"--plane {text!r}: name the axis x, y or z (the first, second "
                    "or third grid variable)."
                )
            number = _numbers(value, "--plane")
            if len(number) != 1:
                raise argparse.ArgumentTypeError(
                    f"--plane {text!r}: give one value after {axis}=."
                )
            return _Extraction("plane", text, axis=axis, plane=number)
        plane = _numbers(spec, "--plane")
        if len(plane) < 2 or not any(plane):
            raise argparse.ArgumentTypeError(f"--plane {text!r}: no normal.")
        return _Extraction("plane", text, plane=plane)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tecstack",
        usage=(
            "%(prog)s [-h] [--group {strand,mesh,all}] [--axis {i,j,k}]\n"
            "       [--name NAME] [--point X,Y[,Z]] [--line P0 P1] [--samples N]\n"
            "       [--plane {x|y|z}=VALUE | A,B,C[,D]] [-v NAMES]\n"
            "       [--memory GIB] [-o PATH] [-f] filename"
        ),
        description=(
            "Stack the time steps of a transient Tecplot file into zones with\n"
            "time as their last dimension. Volumes are left out; extract a\n"
            "point, line or plane from them at every step instead."
        ),
        epilog=(
            "Example usage:\n"
            "  Stack each strand of a transient wall\n"
            "    $ tecstack <file>\n"
            "  A file of one strand per step\n"
            "    $ tecstack --group mesh <file>\n"
            "  Histories of a point and of a plane, two zones\n"
            "    $ tecstack --point 0.4,0.07,0 --plane z=0 <file>\n"
            "  A line of 200 points\n"
            "    $ tecstack --line 0,0,0 1,0,0 --samples 200 <file>\n"
        ),
        formatter_class=lambda prog: argparse.RawDescriptionHelpFormatter(
            prog, width=70, max_help_position=24
        ),
    )
    parser.add_argument("filename", type=str, help="Input Tecplot file.")
    parser.add_argument(
        "--group",
        choices=("strand", "mesh", "all"),
        default="strand",
        help="How zones form a time series (default: strand).",
    )
    parser.add_argument(
        "--axis",
        choices=("i", "j", "k"),
        default=None,
        help="Index of ordered zones that takes time (default: the last).",
    )
    parser.add_argument(
        "--name", default="t", help="Name of the time variable (default: t)."
    )
    parser.add_argument(
        "--point",
        action=_Extract,
        metavar="X,Y[,Z]",
        help="Extract a point from the volumes. Repeatable.",
    )
    parser.add_argument(
        "--line",
        action=_Extract,
        nargs=2,
        metavar=("P0", "P1"),
        help="Extract the line X0,Y0[,Z0] X1,Y1[,Z1]. Repeatable.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        metavar="N",
        help="Extract each line at N points evenly along it.",
    )
    parser.add_argument(
        "--plane",
        action=_Extract,
        metavar="SPEC",
        help="Extract a plane, x=VALUE or A,B,C[,D]. Repeatable.",
    )
    parser.add_argument(
        "-v",
        "--variables",
        default=None,
        metavar="NAMES",
        help="Comma-separated variables to keep (default: all).",
    )
    parser.add_argument(
        "--memory",
        type=float,
        default=2.0,
        metavar="GIB",
        help="About how much volume data to read at a time, in GiB (default: 2).",
    )
    parser.add_argument(
        "-o", "--output", default=None, metavar="PATH", help="Output file path."
    )
    parser.add_argument(
        "-f", "--force", action="store_true", help="Overwrite the output file."
    )
    parser.set_defaults(extractions=[])
    args = parser.parse_args(argv)
    if not args.memory > 0:
        parser.error("--memory must be positive.")
    if args.samples:
        if args.samples < 2:
            parser.error("--samples must be 2 or more.")
        lines = [e for e in args.extractions if e.kind == "line"]
        if not lines:
            parser.error("--samples is for --line.")
        for item in lines:
            item.samples = args.samples
    return args


def _cell_dimension(zone: Any) -> int:
    """Return the dimension of the cells of a zone of a reader, from its header."""
    if zone.zone_type is ZoneType.ORDERED:
        return sum(n > 1 for n in zone.dimensions)
    if zone.zone_type is ZoneType.FEMIXED:
        return max(CELL_SHAPE_DIMENSION[s] for s in zone.section_shapes)
    return _CELL_DIMENSION[zone.zone_type]


def _grid(ds: Dataset) -> dict[str, str]:
    """Return the grid variables of *ds* by axis keyword: ``{"x": "x", "z": "z"}``."""
    return {
        "xyz"[axis]: name for axis, name in zip(ds._grid_axes(), ds.grid, strict=True)
    }


def _variables(spec: str | None, names: list[str], grid: dict[str, str]) -> list[str]:
    """Return the variables to read: those named, and the grid.

    Raises:
        ValueError: If one is not a variable of the file.
    """
    if spec is None:
        return list(names)
    picked: list[str] = []
    for item in (s.strip() for s in spec.split(",") if s.strip()):
        if item.lstrip("-").isdigit():
            index = int(item)
            if not 0 <= index < len(names):
                raise ValueError(
                    f"variable index {index} out of range [0, {len(names) - 1}]."
                )
            picked.append(names[index])
            continue
        match = [n for n in names if n.lower() == item.lower()]
        if not match:
            raise ValueError(f"variable {item!r} not found. Available: {names}")
        picked.append(match[0])
    keep = set(picked) | set(grid.values())
    return [n for n in names if n in keep]


def _stack_zones(
    reader: Any, args: argparse.Namespace, grid: dict[str, str], names: list[str]
) -> Dataset:
    """Return the transient zones that are not volumes, stacked.

    Raises:
        ValueError: If there are none, or the series do not match.
    """
    transient = [i for i, z in enumerate(reader.zones) if z.strand_id != 0]
    volumes = [i for i in transient if _cell_dimension(reader.zones[i]) == 3]
    if volumes:
        print(
            f"Warning: {len(volumes)} volume zone(s) have no dimension left for time "
            "and are left out. Extract from them with --point, --line or --plane.",
            file=sys.stderr,
        )
    zones = [i for i in transient if i not in volumes]
    if not zones:
        raise ValueError(
            "no transient zones to stack"
            + (" other than volumes." if volumes else ": every zone is static.")
        )
    ds = Dataset(reader, zones=zones, variables=names)
    if grid:
        ds.set_grid(**grid)
    try:
        return ds.stack_time(name=args.name, axis=args.axis, group=args.group)
    except ValueError as exc:
        text = str(exc).replace("Pick its zones with zones=, or, when", "When")
        text = text.replace("group='mesh'", "--group mesh")
        raise ValueError(text.replace("group='all'", "--group all")) from exc


def _batches(reader: Any, zones: list[int], names: list[str], budget: float):
    """Yield the zones of a few time steps at a time, within *budget* bytes."""
    by_time: dict[float, list[int]] = {}
    for i in zones:
        by_time.setdefault(reader.zones[i].solution_time, []).append(i)
    times = sorted(by_time)
    step = max(
        sum(reader.zones[i].num_nodes for i in by_time[t]) * 8 * len(names)
        for t in times
    )
    count = max(1, int(budget // max(step, 1)))
    for first in range(0, len(times), count):
        yield [i for t in times[first : first + count] for i in by_time[t]]


def _extract(
    reader: Any, args: argparse.Namespace, grid: dict[str, str], names: list[str]
) -> Dataset:
    """Return each extraction from the volume zones, stacked, a zone each.

    Raises:
        ValueError: If the grid is not 2-D or 3-D, there are no transient volumes,
            an extraction misses them, or its zones do not match from step to step.
    """
    if len(grid) not in (2, 3):
        raise ValueError(
            "the file names no 2-D or 3-D grid to extract in (Common.XVar, ...), "
            "and none is found by name."
        )
    for item in args.extractions:
        item.check(len(grid))
    volumes = [
        i
        for i, z in enumerate(reader.zones)
        if z.strand_id != 0 and _cell_dimension(z) == len(grid)
    ]
    if not volumes:
        raise ValueError(
            f"no transient zones of {len(grid)}-D cells to extract from in a "
            f"{len(grid)}-D grid."
        )
    found: list[Dataset] = [Dataset() for _ in args.extractions]
    for zones in _batches(reader, volumes, names, args.memory * _GIB):
        ds = Dataset(reader, zones=zones, variables=names)
        ds.set_grid(**grid)
        picked = list(range(len(ds.zones)))
        for item, into in zip(args.extractions, found, strict=True):
            part = item.extract(ds, picked)
            _check_one_per_time(part, ds, item)
            into.merge(part)
        del ds
    out = Dataset()
    for item, series in zip(args.extractions, found, strict=True):
        for zone in series.zones:
            zone.strand_id = 1
        try:
            stacked = series.stack_time(name=args.name, group="all")
        except ValueError as exc:
            raise ValueError(f"{item.title}: {exc}") from exc
        stacked.zones[0].title = item.title
        out.merge(stacked)
    out.set_grid(**grid)
    return out


def _check_one_per_time(part: Dataset, ds: Dataset, item: _Extraction) -> None:
    """Raise if an extraction does not give one zone at each time of *ds*.

    Raises:
        ValueError: If it does not.
    """
    times = sorted({z.solution_time for z in ds.zones})
    have = [z.solution_time for z in part.zones]
    missing = [t for t in times if t not in have]
    if missing:
        raise ValueError(
            f"{item.title} misses the zones at solution time {missing[0]:g}"
            + (f" and {len(missing) - 1} more." if len(missing) > 1 else ".")
        )
    if len(have) != len(set(have)):
        raise ValueError(
            f"{item.title} gives several zones at one time."
        )  # pragma: no cover - slice(group="all") joins the blocks of a time


def _warn_nan(ds: Dataset, dst: Path) -> None:
    """Warn that a PLT file stores NaN, as probes outside the zones give, as 0."""
    if dst.suffix.lower() != ".plt":
        return
    count = 0
    for zone in ds.zones:
        for name in ds.variable_names:
            values = zone.get_array(name)
            if values is not None and np.issubdtype(values.dtype, np.floating):
                count += int(np.isnan(values).sum())
    if count:
        print(
            f"Warning: {count} value(s) are NaN, outside the zones at some times; a "
            ".plt file stores them as 0. Write .szplt or .dat to keep them NaN.",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Stack the time steps of a transient Tecplot file, or of extractions from it.

    Returns:
        Exit code -- ``0`` on success, ``1`` on error.
    """
    args = _parse_args(argv)
    src = Path(args.filename)
    if not src.exists():
        print(f"Error: input file not found: {src}", file=sys.stderr)
        return 1
    dst = (
        Path(args.output)
        if args.output is not None
        else src.with_stem(src.stem + "_stacked")
    )
    if refuse_overwriting_input(dst, src):
        return 1
    if dst.exists() and not args.force:
        print(
            f"Error: output file already exists: {dst}\nUse --force to overwrite.",
            file=sys.stderr,
        )
        return 1
    try:
        with tecio_open(str(src), "r") as reader:
            grid = _grid(Dataset(reader, zones=[]))
            names = _variables(args.variables, list(reader.variable_names), grid)
            if args.extractions:
                out = _extract(reader, args, grid, names)
            else:
                out = _stack_zones(reader, args, grid, names)
        _warn_nan(out, dst)
        out.write(dst)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Done. {len(out.zones)} zone(s) written to: {dst}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
