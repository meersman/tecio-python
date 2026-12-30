"""Helpers shared by the tests."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt


def reordered_node_maps(
    node_maps: Sequence[npt.NDArray[np.integer]],
    node_order: npt.NDArray[np.intp],
    cell_order: npt.NDArray[np.intp],
) -> list[npt.NDArray[np.integer]]:
    """Put the node maps of a zone in the node numbering and cell order of a reference.

    Args:
        node_maps: The node map of each section of the zone, 0-based.
        node_order: Result of ``tecio.match_nodes`` for the zone.
        cell_order: Result of ``tecio.match_cells`` for the zone.

    Returns:
        The node maps, which compare exactly with those of the reference zone.
    """
    renumber = np.argsort(node_order)
    reordered = []
    offset = 0
    for node_map in node_maps:
        cells = cell_order[offset : offset + len(node_map)] - offset
        reordered.append(renumber[node_map][cells])
        offset += len(node_map)
    return reordered


def scramble_zone(
    coords: Sequence[npt.NDArray[Any]],
    maps: Sequence[npt.NDArray[np.integer]],
    seed: int,
) -> tuple[
    list[npt.NDArray[Any]],
    list[npt.NDArray[np.integer]],
    npt.NDArray[np.intp],
    npt.NDArray[np.intp],
]:
    """Renumber the nodes and shuffle the cells of each section, as SZPLT may.

    Returns:
        The coordinates, the node maps, the node permutation (new node ``i`` is old
        node ``perm[i]``) and the cell permutation (new cell ``i`` is old cell
        ``cell_perm[i]``, counting through the sections).
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(coords[0]))
    inverse = np.argsort(perm)
    cell_perm = []
    scrambled = []
    offset = 0
    for node_map in maps:
        order = rng.permutation(len(node_map))
        scrambled.append(inverse[node_map][order])
        cell_perm.append(order + offset)
        offset += len(node_map)
    return [c[perm] for c in coords], scrambled, perm, np.concatenate(cell_perm)


# ======================================================================================
# Snapshots: compare a dataset before and after an operation that must not change it
# ======================================================================================

#: Zone attributes that describe its shape and connectivity; those a zone lacks are skipped.
_CONNECTIVITY = (
    "dimensions",
    "node_map",
    "node_maps",
    "section_shapes",
    "face_nodes",
    "face_node_counts",
    "face_left_elements",
    "face_right_elements",
    "boundary_connection_counts",
    "boundary_connection_elements",
    "boundary_connection_zones",
)


def _copied(value: Any) -> Any:
    """Return an independent copy of an array, or of a sequence of arrays."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], np.ndarray):
        return [np.array(v, copy=True) for v in value]
    return value


def snapshot_dataset(ds: Any) -> dict[str, Any]:
    """Record everything a failed operation must leave as it was in dataset *ds*.

    The arrays are copied, never referenced, so a change made in place shows. Which
    variables share memory is recorded separately from their values, because equal
    values do not prove sharing and sharing does not show in the values.

    Returns:
        A plain record to compare with :func:`assert_same_snapshot`.
    """
    zones = []
    stored = []  # (zone index, variable name, array) of every variable with data
    for index, zone in enumerate(ds.zones):
        variables = {}
        for var in zone.variables:
            values = var.get_values() if not var.is_passive() else None
            variables[var.name] = {
                "passive": var.is_passive(),
                "location": var.value_location,
                "shared_zone": var.shared_zone,
                "values": None if values is None else np.array(values, copy=True),
            }
            if values is not None:
                stored.append((index, var.name, np.asarray(zone[var.name])))
        connectivity = {}
        for name in _CONNECTIVITY:
            try:
                connectivity[name] = _copied(getattr(zone, name))
            except (AttributeError, TypeError, ValueError):
                continue
        zones.append({
            "title": zone.title,
            "zone_type": zone.zone_type,
            "num_nodes": zone.num_nodes,
            "num_elements": zone.num_elements,
            "solution_time": zone.solution_time,
            "strand_id": zone.strand_id,
            "shared_connectivity": zone.shared_connectivity,
            "reference": dict(zone.reference.property.items()),
            "aux": dict(zone.auxdata.items()),
            "variables": variables,
            "connectivity": connectivity,
        })
    sharing = sorted(
        (a[0], a[1], b[0], b[1])
        for i, a in enumerate(stored)
        for b in stored[i + 1 :]
        if np.shares_memory(a[2], b[2])
    )
    return {
        "title": ds.title,
        "file_type": ds.file_type,
        "variable_names": tuple(ds.variable_names),
        "grid": tuple(ds.grid),
        "vectors": {k: tuple(v) for k, v in ds.vectors.items()},
        "tensors": {k: tuple(v) for k, v in ds.tensors.items()},
        "reference": str(ds.reference),
        "reference_variable": dict(ds.reference.variable.items()),
        "reference_constant": dict(ds.reference.constant.items()),
        "reference_property": dict(ds.reference.property.items()),
        "units": str(ds.units),
        "labels": str(ds.labels),
        "aux": dict(ds.auxdata.items()),
        "var_aux": [dict(a.items()) for a in ds.var_auxdata],
        "zones": zones,
        "sharing": sharing,
    }


def assert_same_snapshot(before: dict[str, Any], after: dict[str, Any]) -> None:
    """Assert two snapshots are equal, arrays element by element with NaN masks."""

    def compare(a: Any, b: Any, where: str) -> None:
        if isinstance(a, dict):
            assert isinstance(b, dict), where
            assert a.keys() == b.keys(), f"{where}: {sorted(a)} != {sorted(b)}"
            for key in a:
                compare(a[key], b[key], f"{where}.{key}")
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            a_arr, b_arr = np.asarray(a), np.asarray(b)
            assert a_arr.shape == b_arr.shape, f"{where}: shape"
            assert a_arr.dtype == b_arr.dtype, f"{where}: dtype"
            np.testing.assert_array_equal(a_arr, b_arr, err_msg=where)
        elif isinstance(a, list) and a and isinstance(a[0], (dict, np.ndarray)):
            assert isinstance(b, list) and len(a) == len(b), where
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                compare(x, y, f"{where}[{i}]")
        else:
            assert a == b, f"{where}: {a!r} != {b!r}"

    compare(before, after, "dataset")


def open_descriptors(directory: str | os.PathLike) -> list[str] | None:
    """List the paths of this process's open file descriptors inside *directory*.

    Descriptors of files that have since been deleted or replaced are included: they
    are what a leaked handle to a replaced file looks like. Reads ``/proc/self/fd`` on
    Linux and uses ``fcntl(F_GETPATH)`` on macOS.

    Returns:
        The sorted paths, or ``None`` on a platform where descriptors cannot be listed.
    """
    root = os.path.realpath(directory)
    paths: list[str] = []
    if sys.platform.startswith("linux"):
        for name in os.listdir("/proc/self/fd"):
            try:
                target = os.readlink(f"/proc/self/fd/{name}")
            except OSError:
                continue
            paths.append(target.removesuffix(" (deleted)"))
    elif sys.platform == "darwin":
        import fcntl

        f_getpath = getattr(fcntl, "F_GETPATH", 50)
        for name in os.listdir("/dev/fd"):
            try:
                buf = fcntl.fcntl(int(name), f_getpath, bytes(1024))
            except OSError:
                continue
            paths.append(buf.split(b"\0", 1)[0].decode(errors="replace"))
    else:
        return None
    return sorted(p for p in paths if p == root or p.startswith(root + os.sep))
