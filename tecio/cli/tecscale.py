r"""Scale and/or offset variable arrays, or rotate the grid, in a Tecplot data file.

CFD solvers and experimental data sources frequently produce output in differing unit
systems, and converting between them (e.g.pressure in Pa to kPa, temperature in Kelvin
to Celsius or lengths in meters to feet) is a routine step before visualisation or
comparison. Performing these transformations would otherwise require loading the file
in Tecplot or writing a dedicated script. ``tecscale`` applies the linear transformation

.. math::

    v' = a \cdot v + b

to every value in a selected variable array, where :math:`a` is the scale factor and
:math:`b` is the additive offset. Variable transformations with ``-v``/``--variable``
are repeatable for multiple scale and offset operations to be applied in a single pass
over the file. The transformation can be restricted to a single zone and the output
format is controlled by the output file extension, allowing unit conversion and format
conversion to be performed in a single step.

``--rotate`` turns the grid, and with it every vector and tensor of the file (see
:attr:`tecio.Dataset.vectors`), about ``--origin``. Vectors and tensors keep their
place and turn their components, :math:`v' = R v` and :math:`T' = R T R^T`. The grid
variables are those the file names (``Common.XVar``...), else found by name as
:meth:`tecio.Dataset.guess_grid` does. Scaling is applied before the rotation.

``--rotate`` is followed by one or more steps, each an axis flag and an angle in
degrees (``--radians`` for radians), applied in the order given, right-handed:

* ``-x``, ``-y``, ``-z`` turn about the fixed axes of the file (extrinsic).
* ``-X``, ``-Y``, ``-Z`` turn about the axes as the steps before have turned them
  (intrinsic, body axes). ``-Z 30 -Y 10 -X 5`` is yaw, pitch and roll, the same
  rotation as ``-x 5 -y 10 -z 30``.

Any order, any number of steps, and both kinds may be mixed. The steps end at the
first argument that is not an axis flag, so inside a rotation ``-z`` is an axis: put
``-z``/``--zone`` before ``--rotate``, or after a later option. Several ``--rotate``
are one rotation, their steps in order. A 2-D grid turns about z only. Scalar
variables are not changed; they stay with their nodes or cells.

:Usage:

.. code:: bash

    tecscale [-h] [-v INDEX_OR_NAME [-s SCALE] [--offset OFFSET]]
             [-v ... [-s ...] [--offset ...]]
             [--rotate {-x|-y|-z|-X|-Y|-Z} ANGLE [...]] [--origin X,Y[,Z]]
             [--radians] [-z INDEX] [-o PATH] [-f] PATH

:Positional Arguments:
    ``PATH``
        Path to the input Tecplot binary file (``.plt`` or ``.szplt``) to transform.

:Options:
    ``-v INDEX_OR_NAME``, ``--variable INDEX_OR_NAME``
        A variable to transform (index or name, case-insensitive), applied as ``new =
        old * scale + offset``. Repeatable: give one ``-v`` per variable to transform
        several variables in one pass. Transformations applied to the same variable more
        than once keeps only the last occurrence.

    ``-s SCALE``, ``--scale SCALE``
        Multiplicative scale factor :math:`s` for the most recent ``-v``. Defaults to
        ``1`` (no scaling). Must follow the ``-v`` it applies to.

    ``--offset OFFSET``
        Additive offset :math:`b` for the most recent ``-v``. Defaults to ``0`` (no
        shift). Must follow the ``-v`` it applies to.

    ``--rotate {-x|-y|-z|-X|-Y|-Z} ANGLE [...]``
        Rotate the grid, the vectors and the tensors by the steps that follow, see
        above.

    ``--origin X,Y[,Z]``
        Point the grid turns about. Defaults to the origin.

    ``--radians``
        The angles of ``--rotate`` are in radians.

    ``-z INDEX``, ``--zone INDEX``
        0-based zone index to restrict the transformation to. If omitted, all zones
        are processed.

    ``-o PATH``, ``--output PATH``
        Output file path. The extension controls the output format: ``.szplt``,
        ``.plt``, or ``.dat``. Defaults to ``<stem>_scaled<ext>`` in the same directory
        as the input file.

    ``-f``, ``--force``
        Overwrite the output file if it already exists. Without this flag the command
        exits with an error rather than silently clobbering an existing file.

:Returns:
    A new Tecplot file written to the output path with the selected variable(s)
    transformed in all processed zones. Exit code ``0`` on success and non-zero if the
    input file cannot be read, a variable cannot be resolved, a ``SCALE``/``OFFSET``
    isn't a valid number, or the output file already exists and ``--force`` is not set.

Examples:
    Convert pressure from kPa to psi by index (scale only, offset 0)::

        $ tecscale -v 3 -s 0.145038 flow.szplt

    Same conversion using the variable name::

        $ tecscale -v Pressure -s 0.145038 flow.szplt

    Shift temperature from Kelvin to Celsius in the second zone only (offset only)::

        $ tecscale -v Temperature --offset -273.15 -z 1 flow.szplt

    Scale pressure and shift temperature in a single pass::

        $ tecscale -v Pressure -s 0.145038 -v Temperature --offset -273.15 flow.szplt

    Scale and offset in one step, writing to ASCII DAT::

        $ tecscale -v 2 -s 0.3048 flow.szplt -o flow_ft.dat

    Turn a wing 5 degrees nose up about its quarter chord, about y::

        $ tecscale --rotate -y -5 --origin 0.25,0,0 wing.szplt

    Yaw 30 then pitch 10 degrees, about the body axes::

        $ tecscale --rotate -Z 30 -Y 10 flow.plt -o body.plt

    Turn 90 degrees about x, then 30 about the fixed y, in zone 2 only::

        $ tecscale -z 2 --rotate -x 90 -y 30 flow.plt

    Call directly from a Python session::

        from tecio.cli.tecscale import main as tecscale

        tecscale(["-v", "Pressure", "-s", "1e-3", "flow.szplt"])

See Also:
    :mod:`tecio.cli.teconvert` - Convert between Tecplot file formats without applying
    any variable transformation.

"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import Dataset
from .. import open as tecio_open
from .._copy import copy_zone
from .._vectors import (
    Tensor,
    Vector,
    group_labels,
    plane_axes,
    restrict_rotation,
    rotation_matrix,
    space_rotation,
)
from . import refuse_overwriting_input

# --------------------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------------------


class _AddVariable(argparse.Action):
    """Start a new ``[spec, scale, offset]`` entry with default scale 1, offset 0."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        """Append a default-valued entry for the variable spec in ``values``."""
        entries = getattr(namespace, self.dest, None) or []
        entries.append([values, "1", "0"])
        setattr(namespace, self.dest, entries)


class _SetField(argparse.Action):
    """Set one field of the most recent ``-v`` entry."""

    field = 0

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        """Store ``values`` in this action's field of the last ``-v`` entry."""
        entries = getattr(namespace, self.dest, None)
        if not entries:
            parser.error(f"{option_string} must follow a -v/--variable.")
        entries[-1][self.field] = values


class _SetScale(_SetField):
    field = 1


class _SetOffset(_SetField):
    field = 2


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tecscale",
        usage=(
            "%(prog)s [-h] [-v INDEX_OR_NAME [-s SCALE] [--offset OFFSET]] ...\n"
            "       [--rotate {-x|-y|-z|-X|-Y|-Z} ANGLE ...] [--origin X,Y[,Z]]\n"
            "       [--radians] [-z INDEX] [-o PATH] [-f] filename"
        ),
        description=(
            # -|-------------------|---------------------------------------------|
            "Scale and/or offset one or more variables in a Tecplot file.\n"
            "Transformation: new = old * scale + offset."
        ),
        epilog=(
            "Example usage:\n"
            "  Scale variable 3 by 1e-3 (Pa -> kPa)\n"
            "    $ tecscale -v 3 -s 1e-3 <file>\n"
            "  Same using variable name\n"
            "    $ tecscale -v Pressure -s 1e-3 <file>\n"
            "  Offset temperature in zone 1 only\n"
            "    $ tecscale -v Temperature --offset -273.15 -z 1 <file>\n"
            "  Scale two variables in one pass\n"
            "    $ tecscale -v Pressure -s 1e-3 -v Temperature --offset -273.15 <file>\n"
            "  Rotate 5 degrees about y, through x = 0.25\n"
            "    $ tecscale --rotate -y 5 --origin 0.25,0,0 <file>\n"
            "  Yaw 30 then pitch 10 degrees, about the body axes\n"
            "    $ tecscale --rotate -Z 30 -Y 10 <file>\n"
        ),
        formatter_class=lambda prog: argparse.RawDescriptionHelpFormatter(
            prog, width=70, max_help_position=24
        ),
    )
    parser.add_argument(
        "filename",
        type=str,
        help="Input Tecplot file.",
    )
    parser.add_argument(
        "-v",
        "--variable",
        dest="variable",
        action=_AddVariable,
        default=[],
        metavar="INDEX_OR_NAME",
        help=(
            "A variable to transform (0-based integer index or name, "
            "case-insensitive): new = old * SCALE + OFFSET, with SCALE and OFFSET "
            "from the -s/--scale and --offset that follow it (defaults 1 and 0). "
            "Repeatable: give one -v per variable to transform several in a "
            "single pass."
        ),
    )
    parser.add_argument(
        "-s",
        "--scale",
        dest="variable",
        action=_SetScale,
        metavar="SCALE",
        help="Scale factor for the preceding -v. Default 1 (no scaling).",
    )
    parser.add_argument(
        "--offset",
        dest="variable",
        action=_SetOffset,
        metavar="OFFSET",
        help="Additive offset for the preceding -v. Default 0 (no shift).",
    )
    parser.add_argument(
        "--rotate",
        action="store_true",
        help=(
            "Rotate the grid, vectors and tensors by the steps that follow: "
            "-x/-y/-z ANGLE about the fixed axes, -X/-Y/-Z ANGLE about the "
            "turned (body) axes, in the order given, as many as needed. "
            "Degrees. Inside the steps -z is the z axis, not --zone."
        ),
    )
    parser.add_argument(
        "--origin",
        default=None,
        metavar="X,Y[,Z]",
        help="Point the grid turns about. Default the origin.",
    )
    parser.add_argument(
        "--radians",
        action="store_true",
        help="The angles of --rotate are in radians.",
    )
    parser.add_argument(
        "-z",
        "--zone",
        type=int,
        default=None,
        metavar="INDEX",
        help=(
            "0-based zone index to apply the transformation to. Default is all zones."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Output file path. The extension controls the output format.  "
            "Defaults to <stem>_scaled<ext> in the same directory."
        ),
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        default=False,
        help="Overwrite the output file if it already exists.",
    )
    rest, steps = _split_rotations(list(sys.argv[1:] if argv is None else argv), parser)
    args = parser.parse_args(rest)
    args.rotate = steps
    if not args.variable and not args.rotate:
        parser.error("give a -v/--variable to scale or a --rotate.")
    return args


_AXIS_FLAGS = {f"-{axis}": axis for axis in "xyzXYZ"}
_NO_STEPS = (
    "--rotate needs steps: -x/-y/-z ANGLE (fixed axes) or -X/-Y/-Z ANGLE (turned "
    "axes), e.g. --rotate -x 90 -y 30."
)


def _split_rotations(
    argv: list[str], parser: argparse.ArgumentParser
) -> tuple[list[str], list[tuple[str, float]]]:
    """Take ``--rotate`` and the axis steps that follow it out of *argv*.

    Returns:
        The other arguments, and the steps as ``(axis, angle)`` in order; a lowercase
        axis is a fixed one, an uppercase one a turned one.
    """
    rest: list[str] = []
    steps: list[tuple[str, float]] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--":
            rest.extend(argv[i:])
            break
        i += 1
        # --rotate, or an abbreviation of it as argparse would take
        if len(token) < 4 or not "--rotate".startswith(token):
            rest.append(token)
            continue
        count = len(steps)
        while i < len(argv):
            flag, eq, value = argv[i].partition("=")
            if flag not in _AXIS_FLAGS:
                break
            if not eq:
                if i + 1 >= len(argv):
                    parser.error(f"--rotate {flag} needs an angle.")
                value = argv[i + 1]
            i += 1 if eq else 2
            try:
                steps.append((_AXIS_FLAGS[flag], float(value)))
            except ValueError:
                parser.error(f"--rotate {flag} needs an angle, got {value!r}.")
        if len(steps) == count:
            parser.error(_NO_STEPS)
    return rest, steps


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _resolve_variable(spec: str, var_names: list[str]) -> int | None:
    """Return a 0-based variable index from a name or 0-based integer string.

    Args:
        spec:      User-supplied string (e.g. ``"2"`` or ``"Pressure"``).
        var_names: Ordered list of variable names from the reader.

    Returns:
        int: 0-based variable index, or ``None`` if the name is not found (an error is
            printed to stderr).

    Raises:
        IndexError: If an integer spec is out of range.

    """
    # Try integer first.
    try:
        idx = int(spec)
        if idx < 0 or idx >= len(var_names):
            raise IndexError(
                f"Error: variable index {idx} out of range [0, {len(var_names) - 1}]."
            )
        return idx
    except ValueError:
        pass

    # Try case-insensitive name match.
    spec_lower = spec.lower()
    for i, name in enumerate(var_names):
        if name.lower() == spec_lower:
            return i

    print(
        f"Error: variable '{spec}' not found. Available: {var_names}",
        file=sys.stderr,
    )
    return None


def _resolve_transforms(
    raw_specs: list[list[str]], var_names: list[str]
) -> dict[int, tuple[float, float]] | None:
    """Resolve repeated ``-v`` entries into a ``{var_index: (scale, offset)}`` map.

    Args:
        raw_specs: ``args.variable`` as the argparse actions built it: one
            ``[spec, scale_str, offset_str]`` entry per ``-v`` occurrence, with the
            defaults ``"1"`` and ``"0"`` where ``-s``/``--offset`` were omitted.
        var_names: Ordered list of variable names from the reader.

    Returns:
        A mapping from 0-based variable index to ``(scale, offset)``, or ``None`` if
        any entry fails to resolve (an error is already printed to stderr). A variable
        named more than once keeps only its last occurrence.

    """
    transforms: dict[int, tuple[float, float]] = {}
    for spec, scale_str, offset_str in raw_specs:
        var_idx = _resolve_variable(spec, var_names)
        if var_idx is None:
            return None
        try:
            scale = float(scale_str)
            offset = float(offset_str)
        except ValueError:
            print(
                f"Error: scale/offset for variable '{spec}' must be numbers, "
                f"got scale={scale_str!r} offset={offset_str!r}.",
                file=sys.stderr,
            )
            return None
        transforms[var_idx] = (scale, offset)
    return transforms


def _numbers(text: str, what: str) -> list[float]:
    """Return the comma-separated numbers of *text*.

    Raises:
        ValueError: If one is not a number.
    """
    try:
        return [float(part) for part in text.split(",")]
    except ValueError:
        raise ValueError(
            f"{what} must be comma-separated numbers, got {text!r}."
        ) from None


def _rotation(steps: list[tuple[str, float]], radians: bool) -> npt.NDArray[np.float64]:
    """Return the matrix of the ``--rotate`` *steps*, applied in order.

    A lowercase axis turns about the fixed axes, ``step @ matrix``; an uppercase one
    about the turned axes, ``matrix @ step``.
    """
    matrix = np.eye(3)
    for axis, angle in steps:
        step = rotation_matrix(angle, axis.lower(), degrees=not radians)
        matrix = step @ matrix if axis.islower() else matrix @ step
    return matrix


# A grid, vector or tensor to rotate: kind, variable indices, matrix, origin
_Group = tuple[str, list[int], npt.NDArray[np.float64], npt.NDArray[np.float64] | None]


def _rotation_groups(
    reader: Any, matrix: npt.NDArray[np.float64], origin: str | None
) -> list[_Group]:
    """Return the grid, vectors and tensors of the file to rotate by *matrix*.

    Raises:
        ValueError: If the file has no grid, or the rotation does not fit one of them.
    """
    header = Dataset(reader, zones=[])
    grid = header.grid or header.guess_grid()
    if not grid:
        raise ValueError(
            "--rotate needs the grid variables, which the file does not name "
            "(Common.XVar...) and no variable is named like a coordinate."
        )
    names = list(header.variable_names)
    center = None
    if origin is not None:
        point = _numbers(origin, "--origin")
        if len(point) < len(grid) or any(point[len(grid) :]):
            raise ValueError(f"--origin needs {len(grid)} coordinates, got {origin!r}.")
        center = np.asarray(point[: len(grid)])
    axes = header._grid_axes()
    space = space_rotation(matrix, axes)
    groups: list[_Group] = [
        (
            "grid",
            [names.index(n) for n in grid],
            restrict_rotation(
                space,
                axes,
                "the grid",
                "The file has no {axis} coordinate: add a {axis} variable, 0 in "
                "every zone, and make it the grid's {AXIS} (Common.{AXIS}Var) first, "
                "with tecio.Dataset for example.",
            ),
            center,
        )
    ]
    for kind, found in (("vector", header.vectors), ("tensor", header.tensors)):
        for name, components in found.items():
            if components == grid:
                continue
            dim = (
                len(components)
                if kind == "vector"
                else (2 if len(components) < 6 else 3)
            )
            r = restrict_rotation(
                space,
                plane_axes(dim, axes),
                f"the {dim}-D {kind} {name!r}",
                f"Give the {kind} its {{AXIS}} components first, with tecio.Dataset "
                "for example.",
            )
            groups.append((kind, [names.index(n) for n in components], r, None))
    return groups


def _rotate_zone(
    zone: Any,
    groups: list[_Group],
    values: dict[int, Any],
    every_zone: bool,
    transforms: Mapping[int, tuple[float, float]],
) -> None:
    """Put the rotated grid, vectors and tensors of *zone* in *values*.

    A group shared whole from one other zone keeps the sharing when every zone
    turns, its source zone turns it. Components shared from different zones are
    read, scaled as *transforms* asks if the scaling left them to their source
    zone, and turned here.

    Raises:
        ValueError: If a group is passive in part.
    """
    for kind, indices, matrix, origin in groups:
        variables = [zone.variables[j] for j in indices]
        passive = [var.is_passive() for var in variables]
        if all(passive):
            continue
        if any(passive):
            raise ValueError(
                f"The {kind} of variables {indices} is passive in part in zone "
                f"{zone.title!r}."
            )
        # Shared whole from one zone, that zone turns it. Components shared from
        # different zones are a group no zone holds, it turns here
        sources = {var.shared_zone for var in variables}
        shared = len(sources) == 1 and None not in sources
        if shared and every_zone and not any(j in values for j in indices):
            continue
        # The values of the file are read only when not scaled already. A shared
        # component was left to its source zone, which scales it there: scaled here
        # too, the group no longer shares it
        arrays = []
        for j, var in zip(indices, variables, strict=True):
            if j in values:
                arrays.append(np.asarray(values[j], dtype=np.float64))
                continue
            array = np.asarray(var.values, dtype=np.float64)
            if j in transforms:
                scale, offset = transforms[j]
                array = array * scale + offset
            arrays.append(array)
        if kind == "tensor":
            labels = group_labels("tensor", len(arrays))
            rotated = Tensor(dict(zip(labels, arrays, strict=True))).rotate(matrix)
        elif origin is None:
            rotated = Vector(arrays).rotate(matrix)
        else:
            moved = [a - c for a, c in zip(arrays, origin, strict=True)]
            turned = Vector(moved).rotate(matrix)
            rotated = Vector([a + c for a, c in zip(turned, origin, strict=True)])
        for j, array in zip(indices, rotated.components, strict=True):
            values[j] = np.asarray(array)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Scale and/or offset one or more variables in a Tecplot file.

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
        else src.with_stem(src.stem + "_scaled")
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
            var_names: list[str] = reader.variable_names
            num_vars: int = reader.num_vars

            # Resolve every -v occurrence into {var_index: (scale, offset)}.
            transforms = _resolve_transforms(args.variable, var_names)
            if transforms is None:
                return 1
            groups: list[_Group] = []
            if args.rotate:
                matrix = _rotation(args.rotate, args.radians)
                groups = _rotation_groups(reader, matrix, args.origin)

            # Validate zone if specified.
            if args.zone is not None and (
                args.zone < 0 or args.zone >= reader.num_zones
            ):
                print(
                    f"Error: zone index {args.zone} out of range "
                    f"[0, {reader.num_zones - 1}].",
                    file=sys.stderr,
                )
                return 1

            for var_idx, (scale, offset) in sorted(transforms.items()):
                print(
                    f"Scaling '{var_names[var_idx]}' (var {var_idx}): "
                    f"new = old * {scale} + {offset}"
                )
            if groups:
                unit = "rad" if args.radians else "deg"
                steps = ", ".join(f"-{a} {v:g}" for a, v in args.rotate)
                print(f"Rotating {steps} ({unit}), matrix ", end="")
                print(f"{np.round(groups[0][2], 6).tolist()}:")
            for kind, indices, _, _ in groups:
                print(f"  {kind}: {', '.join(var_names[j] for j in indices)}")
            if args.zone is not None:
                print(f"  Zone {args.zone} only.")
            else:
                print(f"  All {reader.num_zones} zones.")

            with tecio_open(
                str(dst),
                "w",
                title=reader.title,
                variables=var_names,
                file_type=reader.file_type,
            ) as writer:
                # Forward dataset-level aux data.
                if len(reader.auxdata) > 0:
                    writer.add_auxdataset_dict(dict(reader.auxdata.items()))

                # Forward all variable-level aux data.
                auxvar: dict[int, dict[str, str]] = {}
                for i in range(num_vars):
                    var_aux = reader.get_var_auxdata(i)
                    if len(var_aux) > 0:
                        auxvar[i] = dict(var_aux.items())
                if auxvar:
                    writer.add_auxvar_dict(auxvar)

                every_zone = args.zone is None
                # Variables the one zone of -z changes: a zone sharing them from it
                # gets the values of the file instead.
                changed: set[int] = set()
                for zone_num, zone in enumerate(reader.zones):
                    # Every zone transformed: a variable shared from another zone keeps
                    # the sharing, its source zone transforms it. One zone: its shared
                    # variables are transformed and written as its own data.
                    scaled: dict[int, np.ndarray] = {}
                    if every_zone or zone_num == args.zone:
                        for j, (scale, offset) in transforms.items():
                            var = zone.variables[j]
                            if var.is_passive():
                                continue
                            if every_zone and var.shared_zone is not None:
                                continue
                            arr = var.values
                            if arr is None or arr.size == 0:
                                continue
                            # Promote to float64 to keep precision in the operation
                            scaled[j] = arr.astype(np.float64) * scale + offset
                        _rotate_zone(zone, groups, scaled, every_zone, transforms)
                        if not every_zone:
                            changed = set(scaled)
                    else:
                        for j in changed:
                            var = zone.variables[j]
                            if var.shared_zone == args.zone:
                                scaled[j] = np.asarray(var.values)
                    copy_zone(zone, writer, values=scaled)

    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        dst.unlink(missing_ok=True)
        return 1

    print(f"Done. Output written to: {dst}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
