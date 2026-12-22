r"""Dump the full contents of a Tecplot data file to standard output.

Inspecting the contents of a binary Tecplot file (variable names, zone metadata,
auxiliary data, and raw nodal or element values) ordinarily requires either opening the
file in Tecplot itself or writing a dedicated script against the TecIO API. For a quick
sanity check during a simulation or post-processing workflow, ``tecdump`` serializes
every record in the file to plain text, providing a complete and human-readable
representation of the file contents directly in the terminal. The output is structured
hierarchically: file header and auxiliary data first, followed by per-zone headers and,
optionally, the underlying variable and connectivity arrays.

By default all zones and variables are printed. However, the scope can be narrowed to a
single zone or variable using the ``-z``/``--zone`` and ``-v``/``--variable`` flags, or
the variable arrays can be suppressed entirely to focus on structural metadata.

A *Variables* section sorts the variables into the grid, the vectors and tensors of the
file (see :attr:`tecio.Dataset.vectors`) and the scalars, and names vectors and tensors
the file holds only in part. A vector is ``2D`` or ``3D`` by its number of components;
a ``3D symmetric`` tensor stores the 6 components of a symmetric 3 x 3 tensor (``2D
symmetric``: 3 of a 2 x 2 one). In each zone, the components of a vector or tensor are
printed together, one row per node or cell, and the ``VectorName``/``TensorName``
auxiliary items are left out of the variable auxiliary data.

:Usage:

.. code:: bash

    tecdump [-h] [--ignore-zones] [--ignore-variables] [-z INDEX] [-v INDEX_OR_NAME]
            [--maxvals INT] PATH

:Positional Arguments:
    ``PATH``
        Path to the Tecplot binary file (``.plt`` or ``.szplt``)
        to inspect.

:Options:
    ``--ignore-zones``
        Print only the file-level header and auxiliary data, then exit. Zone records
        and variable arrays are suppressed entirely. Useful for confirming file-level
        metadata such as solver, strand IDs, or global auxiliary entries without the
        overhead of parsing zone data.

    ``--ignore-variables``
        Print the file header and all zone headers, then exit. Variable arrays are
        suppressed. Used to survey zone names, types, and dimensions across a large file
        without printing any variable data.

    ``-z INDEX``, ``--zone INDEX``
        Restrict output to the zone at the given 0-based index. All other zones are
        skipped. If omitted, every zone is printed.

    ``-v INDEX_OR_NAME``, ``--variable INDEX_OR_NAME``
        Restrict variable array output to the variable at the given 0-based index, or
        of the given name, or to the components of the vector or tensor of the given
        name. Several may be given separated by commas. All other variable arrays are
        skipped. If omitted, every variable is printed.

    ``--maxvals INT``
        Maximum number of values to print from any variable or connectivity array before
        truncating with a summary line. Defaults to a small number suitable for a quick
        preview; set to a large value (e.g. ``1000000``) to print an array in full.

:Returns:
    Output is written to standard output. Exit code is ``0`` on success and non-zero if
    the file cannot be read or an invalid index is supplied.

Examples:
    Print the complete contents of a file, truncating long arrays at the default limit::

        $ tecdump flow.plt

    Print only file and zone headers with no variable data::

        $ tecdump --ignore-variables flow.szplt

    Inspect a single zone/variable combination in full::

        $ tecdump -z 1 -v 3 --maxvals 1000000 flow.plt

    Print the velocity vector of every zone, its components side by side::

        $ tecdump -v Velocity flow.szplt

See Also:
    * :mod:`tecio.cli.tecstats` - Compute per-zone min, max, and mean statistics without
      printing raw values.
    * :mod:`tecio.cli.tecfix` - Rewrite a file with invalid variable
      arrays set to passive once bad values have been identified.
"""

import argparse
import sys
import textwrap
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from .. import (
    Dataset,
    TecplotFEMixedZoneReader,
    TecplotFEZoneReader,
    TecplotOrderedZoneReader,
    TecplotPolyZoneReader,
)
from .. import open as tecio_open
from .._vectors import KINDS, find_groups, group_labels
from . import distinct_names

# The aux items that make variables a vector or tensor, shown in the Variables section
_GROUP_KEYS = frozenset(key for keys in KINDS.values() for key in keys)
_TENSOR_SHAPES = {3: "2D symmetric", 4: "2D", 6: "3D symmetric", 9: "3D"}

# A vector or tensor: kind, name, variable indices in component order, labels
_Group = tuple[str, str, list[int], tuple[str, ...]]


def _print_array(label: str, values: np.ndarray) -> None:
    """Print *values* under *label*, wrapped to line up with the label column."""
    prefix = f"  {label:<21}: "
    print(f"{prefix}{np.array2string(values, prefix=prefix, separator=', ')}")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dump all contents of a Tecplot file.",
        epilog=(
            # -|-------------------|---------------------------------------------|
            "Example usage:\n"
            "  Print all contents of file\n"
            "    $ tecdump <input file>\n"
            "  Print all values from zone 1 variable 3 (set maxval to large\n"
            "  number)\n"
            "    $ tecdump -z 1 -v 3 --maxvals 1000000 <input file>\n"
        ),
        formatter_class=lambda prog: argparse.RawDescriptionHelpFormatter(
            prog, width=70, max_help_position=24
        ),
    )
    parser.add_argument(
        "filename",
        help="Tecplot file to print all contents.",
        type=str,
    )
    parser.add_argument(
        "--ignore-zones",
        help="Print only file header and exit. No zone or variable records printed.",
        action="store_false",
        default=True,
        dest="print_zones",
    )
    parser.add_argument(
        "--ignore-variables",
        help=(
            "Print file header and zone headers then exits. No variable records "
            "printed."
        ),
        action="store_false",
        default=True,
        dest="print_vars",
    )
    parser.add_argument(
        "-z",
        "--zone",
        help="0-based index of the zone to dump. Default is all zones.",
        type=int,
        default=None,
        metavar="INDEX",
    )
    parser.add_argument(
        "-v",
        "--variable",
        help=(
            "Variable to dump data from: 0-based index, name, or the name of a "
            "vector or tensor for its components; several separated by commas. "
            "Default is all variables."
        ),
        type=str,
        default=None,
        metavar="INDEX_OR_NAME",
    )
    parser.add_argument(
        "--maxvals",
        help=(
            "Max number of values to print for variable and connectivity arrays before "
            "truncating"
        ),
        type=int,
        default=100,
        metavar="INT",
    )

    return parser.parse_args(argv)


def _shape(kind: str, count: int) -> str:
    """Return how a *kind* of *count* components is described: ``3D``, ...."""
    return f"{count}D" if kind == "vector" else _TENSOR_SHAPES[count]


def _file_groups(tec: Any) -> tuple[list[int], list[_Group], list[str]]:
    """Return the grid, the vectors and tensors, and the incomplete groups of *tec*.

    Returns:
        The grid variable indices, the groups, and one line per incomplete group.
    """
    # Repeated names are numbered, as the Dataset numbers them
    names = distinct_names(list(tec.variable_names))
    var_aux = {n: dict(tec.get_var_auxdata(i)) for i, n in enumerate(names)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # repeated names, said once in the header
        grid = [names.index(n) for n in Dataset(tec, zones=[]).grid or ()]
    groups: list[_Group] = []
    broken: list[str] = []
    for kind in KINDS:
        complete, incomplete = find_groups(kind, names, var_aux)
        for name, members in complete.items():
            labels = group_labels(kind, len(members))
            groups.append((kind, name, [names.index(m) for m in members], labels))
        for name, why in incomplete.items():
            members = [n for n in names if var_aux[n].get(KINDS[kind][0]) == name]
            broken.append(f"{kind} {name} ({', '.join(members)}): {why}")
    groups.sort(key=lambda g: g[2][0])
    return grid, groups, broken


def _print_variables(
    names: list[str],
    grid: list[int],
    groups: list[_Group],
    broken: list[str],
) -> None:
    """Print the Variables section: grid, vectors, tensors and scalars."""
    print("\n\nVariables")
    print("-" * 78)

    def numbered(index: int) -> str:
        return f"{names[index]}({index})"

    def show(label: str, text: str) -> None:
        print(
            textwrap.fill(
                text,
                width=78,
                initial_indent=f"  {label:<21}: ",
                subsequent_indent=" " * 25,
                break_on_hyphens=False,
            )
        )

    grouped: set[int] = set()
    if grid:
        grouped.update(grid)
        show("Grid", ", ".join(numbered(i) for i in grid))
    for kind, name, indices, labels in groups:
        grouped.update(indices)
        parts = ", ".join(
            f"{label}={numbered(i)}" for label, i in zip(labels, indices, strict=True)
        )
        show(f"{kind.title()} {name}", f"({_shape(kind, len(indices))}) {parts}")
    for line in broken:
        show("Incomplete", line)
    scalars = [numbered(i) for i in range(len(names)) if i not in grouped]
    if scalars:
        show("Scalars", ", ".join(scalars))


def _selected(spec: str | None, names: list[str], groups: list[_Group]) -> set[int]:
    """Return the 0-based variables ``-v`` *spec* names; all for ``None``.

    Raises:
        ValueError: If a token is not a variable number, a variable or a group.
    """
    if spec is None:
        return set(range(len(names)))
    lower = [n.lower() for n in names]
    by_group = {name.lower(): indices for _, name, indices, _ in groups}
    chosen: set[int] = set()
    for token in (t.strip() for t in spec.split(",")):
        if token.isdigit() and int(token) < len(names):
            chosen.add(int(token))
        elif token.lower() in lower:
            chosen.update(i for i, n in enumerate(lower) if n == token.lower())
        elif token.lower() in by_group:
            chosen.update(by_group[token.lower()])
        else:
            raise ValueError(
                f"-v {token!r} is not a variable index (0-{len(names) - 1}), a variable "
                "or a vector or tensor of the file."
            )
    return chosen


def _print_variable(index: int, var: Any) -> None:
    """Print the record of variable *index* of a zone."""
    print(f"  Variable {index:3}")
    print(f"    Name               : {var.name}")
    print(f"    Is Enabled         : {var.is_enabled()}")
    print(f"    Is Passive         : {var.is_passive()}")
    # Check if variable is shared or passive (no data)
    if (not var.is_passive()) and (var.values is not None):
        print(f"    Location           : {var.value_location}")
        print(f"    Shared Zone        : {var.shared_zone}")
        print(f"    Num Values         : {var.num_values}")
        print(f"    Data Type          : {var.data_type}")
        print(f"    NumPy Data Type    : {var.values.dtype}")
        print(f"    Array Shape        : {var.values.shape}")
        value_str = np.array2string(
            var.values, prefix="    Values             : ", separator=", "
        )
        print(f"    Values             : {value_str}")


def _print_group(group: _Group, variables: list[Any]) -> bool:
    """Print a vector or tensor of a zone, its components side by side.

    Returns:
        ``False``, printing nothing, if the components are passive or at different
        locations, to be printed one by one.
    """
    kind, name, indices, labels = group
    if any(v.is_passive() or v.values is None for v in variables):
        return False
    if len({str(v.value_location) for v in variables}) > 1:
        return False
    arrays = [np.ravel(v.values) for v in variables]
    if len({a.size for a in arrays}) > 1:
        return False
    print(f"  {kind.title()} {name} ({_shape(kind, len(indices))})")
    parts = ", ".join(
        f"{label}={v.name}({i})"
        for label, v, i in zip(labels, variables, indices, strict=True)
    )
    print(
        textwrap.fill(
            parts,
            width=78,
            initial_indent="    Components         : ",
            subsequent_indent=" " * 25,
        )
    )

    def common(label: str, values: list[Any]) -> None:
        if len({str(x) for x in values}) == 1:
            print(f"    {label:<19}: {values[0]}")
        else:
            each = ", ".join(
                f"{v.name}: {x}" for v, x in zip(variables, values, strict=True)
            )
            print(f"    {label:<19}: {each}")

    common("Is Enabled", [v.is_enabled() for v in variables])
    common("Location", [v.value_location for v in variables])
    common("Shared Zone", [v.shared_zone for v in variables])
    common("Num Values", [v.num_values for v in variables])
    common("Data Type", [v.data_type for v in variables])
    common("NumPy Data Type", [v.values.dtype for v in variables])
    print(f"    {'Columns':<19}: {', '.join(labels)}")
    value_str = np.array2string(
        np.column_stack(arrays),
        prefix="    Values             : ",
        separator=", ",
        max_line_width=1000,  # one row per node or cell
    )
    print(f"    Values             : {value_str}")
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """Print all available info for the given SZPLT file.

    Returns:
        int: ``0`` on success.
    """
    # Get command line input
    args = _parse_args(argv)

    # Set numpy array print option
    np.set_printoptions(threshold=args.maxvals)

    # Create tec reader object
    with tecio_open(args.filename, "r") as tec:
        names = list(tec.variable_names)
        grid, groups, broken = _file_groups(tec)
        try:
            selected = _selected(args.variable, names, groups)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if args.zone is not None and not 0 <= args.zone < tec.num_zones:
            print(
                f"Error: zone index {args.zone} out of range [0, {tec.num_zones - 1}].",
                file=sys.stderr,
            )
            return 1
        print("\nFile Record")
        print("=" * 78)
        print(f"File Type              : {tec.file_type}")
        print(f"Dataset Title          : {tec.title}")
        print(f"Num Vars               : {tec.num_vars}")
        print(f"Variables              : {tec.variable_names}")
        print(f"Num Zones              : {tec.num_zones}")
        print(f"Dataset Aux Items      : {tec.num_auxdata_items}")

        # Print dataset-level auxiliary data if available
        print("\n\nDataset Auxiliary Data")
        print("-" * 78)
        if len(tec.auxdata) > 0:
            for name, value in tec.auxdata.items():
                print(f"  {name:>20} : {value}")

        _print_variables(names, grid, groups, broken)

        # Print variable-level auxiliary data if available, but for the items that
        # make the vectors and tensors, shown above
        print("\n\nVariable Auxiliary Data")
        print("-" * 78)
        for i in range(tec.num_vars):
            var_aux = {
                k: v for k, v in tec.get_var_auxdata(i).items() if k not in _GROUP_KEYS
            }
            if len(var_aux) > 0:
                print(f"Var {i:3} Aux Data       : {var_aux}")
                for name, value in var_aux.items():
                    print(f"  {name:>20} : {value}")

        # Print zone record
        if args.print_zones:
            print("\n\nZone Record")
            print("-" * 78)
            for i in range(tec.num_zones):
                if (args.zone is None) or (i == args.zone):
                    zone = tec.zones[i]
                    print(f"\nZone {i:3}")
                    print(f"  Title                : {zone.title}")
                    print(f"  Zone Type            : {zone.zone_type}")
                    if isinstance(zone, TecplotOrderedZoneReader):
                        print(f"  I,J,K                : {zone.dimensions}")
                    elif isinstance(zone, TecplotFEZoneReader):
                        print(f"  Num Nodes            : {zone.num_nodes}")
                        print(f"  Num Elements         : {zone.num_elements}")
                    elif isinstance(zone, TecplotFEMixedZoneReader):
                        print(f"  Num Nodes            : {zone.num_nodes}")
                        print(f"  Num Elements         : {zone.num_elements}")
                        print(f"  Num Sections         : {zone.num_sections}")
                        for k, (shape, count) in enumerate(
                            zip(
                                zone.section_shapes,
                                zone.section_num_elements,
                                strict=True,
                            )
                        ):
                            print(f"  Section {k:2}           : {shape.name}, {count}")
                        print(f"  Shared Connectivity  : {zone.shared_connectivity}")
                    elif isinstance(zone, TecplotPolyZoneReader):
                        print(f"  Num Nodes            : {zone.num_nodes}")
                        print(f"  Num Elements         : {zone.num_elements}")
                        print(f"  Num Faces            : {zone.num_faces}")
                        print(f"  Num Boundary Faces   : {zone.num_boundary_faces}")
                        print(
                            f"  Num Boundary Conns   : {zone.num_boundary_connections}"
                        )
                        print(f"  Shared Connectivity  : {zone.shared_connectivity}")
                    print(f"  Is Enabled           : {zone.is_enabled()}")
                    print(f"  Solution Time        : {zone.solution_time}")
                    print(f"  Strand ID            : {zone.strand_id}")

                    # Print zone-level auxiliary data
                    if len(zone.auxdata) > 0:
                        print(f"  Zone Aux Data        : {dict(zone.auxdata)}")
                        for name, value in zone.auxdata.items():
                            print(f"  {name:>20} : {value}")

                    # Show node map for FE zones
                    if isinstance(zone, TecplotFEZoneReader):
                        print(f"  Shared Connectivity  : {zone.shared_connectivity}")
                        try:
                            print(f"  Nodes Per Cell       : {zone.nodes_per_cell}")
                        except ValueError:
                            # FEPOLYGON/FEPOLYHEDRON/FEMIXED have no fixed count.
                            print("  Nodes Per Cell       : N/A (variable per cell)")
                        if zone.node_map is not None:
                            print(f"  Node Map Shape       : {zone.node_map.shape}")
                            value_str = np.array2string(
                                zone.node_map,
                                prefix="  Node Map             : ",
                                separator=", ",
                            )
                            print(f"  Node Map             : {value_str}")

                        # Face-neighbor connections
                        print(f"  Face Neighbor Mode   : {zone.face_neighbor_mode}")
                        print(f"  Num Face Connections : {zone.num_face_connections}")
                        if zone.num_face_connections is not None:
                            face_connections = zone.get_face_connections()
                            assert face_connections is not None
                            value_str = np.array2string(
                                face_connections,
                                prefix="  Face Connections     : ",
                                separator=", ",
                            )
                            print(f"  Face Connections     : {value_str}")

                    # Show the section node maps for FEMIXED zones
                    if isinstance(zone, TecplotFEMixedZoneReader):
                        for k, node_map in enumerate(zone.node_maps):
                            _print_array(f"Section {k} Node Map", node_map)

                    # Show the face map and boundary connections for poly zones. Zones
                    # that share connectivity print the face map of their source zone.
                    if isinstance(zone, TecplotPolyZoneReader):
                        print(f"  Total Face Nodes     : {zone.face_nodes.size}")
                        _print_array("Face Node Counts", zone.face_node_counts)
                        _print_array("Face Nodes", zone.face_nodes)
                        _print_array("Face Left Elements", zone.face_left_elements)
                        _print_array("Face Right Elements", zone.face_right_elements)
                        if zone.num_boundary_faces > 0:
                            _print_array(
                                "Bndry Conn Counts", zone.boundary_connection_counts
                            )
                            _print_array(
                                "Bndry Conn Elements",
                                zone.boundary_connection_elements,
                            )
                            _print_array(
                                "Bndry Conn Zones", zone.boundary_connection_zones
                            )

                    # Print variable record, vectors and tensors as one
                    if args.print_vars:
                        first = {min(g[2]): g for g in groups}
                        done: set[int] = set()
                        for j in range(tec.num_vars):
                            if j in done or j not in selected:
                                continue
                            group = first.get(j)
                            if group is not None and selected.issuperset(group[2]):
                                members = [zone.variables[k] for k in group[2]]
                                if _print_group(group, members):
                                    done.update(group[2])
                                    continue
                            _print_variable(j, zone.variables[j])

    return 0


if __name__ == "__main__":  # pragma: no cover
    main()
