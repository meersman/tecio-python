"""Conversion of variable data between nodes and cell centers.

Used by :meth:`~tecio.Located.as_nodal` and :meth:`~tecio.Located.as_cell_centered`.
All arrays are the stored arrays of one zone, a cell is a list of the nodes at its
corners. Corners are counted as the connectivity lists them.

Ordered zones average along one axis at a time, which gives the mean of the cells
around a node, and of the corners of a cell, with no connectivity at all. The other
zone types go through ``np.bincount`` over the corner lists.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._constants import ValueLocation, ZoneType
from ._zone import NodeMap, SectionMaps, _cell_dims

if TYPE_CHECKING:
    from ._zone import Zone

Array = npt.NDArray[Any]
# First cell and the node index of each corner of every cell, for a block of cells
Block = tuple[int, list[npt.NDArray[np.intp]]]


def _result_dtype(values: Array) -> np.dtype[Any]:
    return np.dtype(np.float32) if values.dtype == np.float32 else np.dtype(np.float64)


def _ordered_dims(zone: Zone) -> tuple[int, int, int]:
    dims = zone._dims
    if dims is None:
        raise ValueError(f"Zone {zone._title!r} has no dimensions yet.")
    return dims


def _ordered_block(dims: tuple[int, int, int]) -> Block:
    """Return the corner node indices of the cells of an ordered zone."""
    nodes = np.arange(math.prod(dims), dtype=np.intp).reshape(dims)
    cells = _cell_dims(dims)
    offsets = [(0, 1) if n > 1 else (0,) for n in dims]
    corners: list[npt.NDArray[np.intp]] = []
    for i in offsets[0]:
        for j in offsets[1]:
            for k in offsets[2]:
                corner = nodes[i : i + cells[0], j : j + cells[1], k : k + cells[2]]
                corners.append(corner.ravel())
    return 0, corners


def _blocks(zone: Zone) -> list[Block] | None:
    """Return the cell corners of a zone, ``None`` for a poly zone."""
    conn = zone._conn
    if zone._zone_type is ZoneType.ORDERED:
        return [_ordered_block(_ordered_dims(zone))]
    assert conn is not None  # narrowed: callers need the connectivity first
    if isinstance(conn, NodeMap):
        node_map = np.ascontiguousarray(conn.node_map.T, dtype=np.intp)
        return [(0, list(node_map))]
    if isinstance(conn, SectionMaps):
        blocks: list[Block] = []
        first = 0
        for node_map in conn.node_maps:
            columns = np.ascontiguousarray(node_map.T, dtype=np.intp)
            blocks.append((first, list(columns)))
            first += int(node_map.shape[0])
        return blocks
    return None


def _poly_pairs(zone: Zone) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Return ``(cells, nodes)``, each node once per cell of a poly zone."""
    conn = zone._conn
    assert conn is not None and not isinstance(conn, NodeMap | SectionMaps)
    counts = (
        conn.face_node_counts
        if conn.face_node_counts is not None
        else np.full(conn.num_faces, 2, dtype=np.intp)
    )
    face_of_node = np.repeat(np.arange(conn.num_faces, dtype=np.intp), counts)
    nodes = np.asarray(conn.face_nodes, dtype=np.intp)
    parts_c: list[npt.NDArray[np.intp]] = []
    parts_n: list[npt.NDArray[np.intp]] = []
    for side in (conn.face_left_elements, conn.face_right_elements):
        element = np.asarray(side, dtype=np.intp)[face_of_node]
        valid = (element >= 0) & (element < conn.num_elements)
        parts_c.append(element[valid])
        parts_n.append(nodes[valid])
    cells = np.concatenate(parts_c)
    node = np.concatenate(parts_n)
    # A node is listed once for every face of the cell it is on
    key = np.unique(cells.astype(np.int64) * conn.num_nodes + node)
    return (key // conn.num_nodes).astype(np.intp), (key % conn.num_nodes).astype(
        np.intp
    )


def _pairs(zone: Zone) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Return ``(cells, nodes)`` for every corner of every cell of a zone."""
    blocks = _blocks(zone)
    if blocks is None:
        return _poly_pairs(zone)
    cells: list[npt.NDArray[np.intp]] = []
    nodes: list[npt.NDArray[np.intp]] = []
    for first, corners in blocks:
        count = corners[0].size
        cells.append(
            np.tile(np.arange(first, first + count, dtype=np.intp), len(corners))
        )
        nodes.append(np.concatenate(corners))
    return np.concatenate(cells), np.concatenate(nodes)


def _separable(values: Array, dims: tuple[int, ...], *, to_nodes: bool) -> Array:
    """Average along every axis with more than one node, in float.

    Returns:
        The cell values for ``to_nodes=False``, the nodal values otherwise.
    """
    out = (
        values.astype(np.float64, copy=False) if values.dtype != np.float32 else values
    )
    for axis, count in enumerate(dims):
        if count == 1:
            continue
        low = [slice(None)] * 3
        high = [slice(None)] * 3
        low[axis] = slice(None, -1)
        high[axis] = slice(1, None)
        if not to_nodes:
            out = (out[tuple(low)] + out[tuple(high)]) * out.dtype.type(0.5)
            continue
        # Cells to nodes: interior nodes take the mean of two cells, end nodes one
        shape = list(out.shape)
        shape[axis] = count
        nodal = np.empty(shape, dtype=out.dtype)
        inner = [slice(None)] * 3
        inner[axis] = slice(1, -1)
        first = [slice(None)] * 3
        first[axis] = slice(0, 1)
        last = [slice(None)] * 3
        last[axis] = slice(-1, None)
        head = [slice(None)] * 3
        head[axis] = slice(0, 1)
        tail = [slice(None)] * 3
        tail[axis] = slice(-1, None)
        nodal[tuple(inner)] = (out[tuple(low)] + out[tuple(high)]) * out.dtype.type(0.5)
        nodal[tuple(first)] = out[tuple(head)]
        nodal[tuple(last)] = out[tuple(tail)]
        out = nodal
    return out


def nodal_to_cell(zone: Zone, values: Array) -> Array:
    """Return nodal *values* of *zone* averaged to the cells, a new array."""
    dtype = _result_dtype(values)
    zone._require_connectivity()
    if zone._zone_type is ZoneType.ORDERED:
        dims = _ordered_dims(zone)
        out = _separable(values.reshape(dims), dims, to_nodes=False)
        return out.astype(dtype, copy=False).reshape(zone.cell_shape)
    flat = values.reshape(-1)
    blocks = _blocks(zone)
    if blocks is None:
        cells, nodes = _poly_pairs(zone)
        count = zone.num_elements
        sums = np.bincount(cells, weights=flat[nodes], minlength=count)
        used = np.bincount(cells, minlength=count)
        out = np.divide(sums, used, out=np.full(count, np.nan), where=used > 0)
        return out.astype(dtype, copy=False)
    pieces: list[Array] = []
    for _, corners in blocks:
        total = np.zeros(corners[0].size, dtype=np.float64)
        for corner in corners:
            total += flat[corner]
        pieces.append(total / len(corners))
    out = pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
    return out.astype(dtype, copy=False)


def _coordinates(zone: Zone) -> list[npt.NDArray[np.float64]]:
    """Return the nodal coordinates of *zone*, one flat array per grid axis.

    Raises:
        ValueError: If there is no grid or a grid variable is not nodal.
    """
    from ._dataset import _guess_grid

    dataset = zone.dataset
    names = list(dataset.grid) if dataset is not None and dataset.grid else []
    if not names:
        names = _guess_grid([var._name for var in zone._vars])
    if not names:
        raise ValueError(
            "The inverse_distance method needs the grid variables, set them with "
            "Dataset.set_grid()."
        )
    coords: list[npt.NDArray[np.float64]] = []
    for name in names:
        var = zone.variables[name]
        if var._values is None or var._location is not ValueLocation.NODAL:
            raise ValueError(
                f"The inverse_distance method needs the grid variable {name!r} to "
                f"hold nodal data in zone {zone._title!r}."
            )
        coords.append(var._values.reshape(-1).astype(np.float64, copy=False))
    return coords


def cell_to_nodal(zone: Zone, values: Array, method: str) -> Array:
    """Return cell-centered *values* of *zone* combined to the nodes, a new array."""
    dtype = _result_dtype(values)
    zone._require_connectivity()
    if method == "average" and zone._zone_type is ZoneType.ORDERED:
        dims = _ordered_dims(zone)
        cells = _cell_dims(dims)
        out = _separable(values.reshape(cells), dims, to_nodes=True)
        return out.astype(dtype, copy=False).reshape(zone.shape)

    flat = values.reshape(-1)
    count = zone.num_nodes
    if method == "average":
        blocks = _blocks(zone)
        if blocks is not None:
            sums = np.zeros(count, dtype=np.float64)
            used = np.zeros(count, dtype=np.float64)
            for first, corners in blocks:
                part = flat[first : first + corners[0].size]
                for corner in corners:
                    sums += np.bincount(corner, weights=part, minlength=count)
                    used += np.bincount(corner, minlength=count)
            out = np.divide(sums, used, out=np.full(count, np.nan), where=used > 0)
            return out.astype(dtype, copy=False)
        cells, nodes = _poly_pairs(zone)
        weights = np.ones(nodes.size)
    else:
        cells, nodes = _pairs(zone)
        coords = _coordinates(zone)
        per_cell = np.bincount(cells, minlength=flat.size)
        distance = np.zeros(nodes.size)
        for axis in coords:
            centre = np.bincount(cells, weights=axis[nodes], minlength=flat.size)
            centre = np.divide(
                centre, per_cell, out=np.zeros(flat.size), where=per_cell > 0
            )
            distance += (axis[nodes] - centre[cells]) ** 2
        # A node at the cell center gets a very large, not an infinite, weight
        weights = 1.0 / np.sqrt(np.maximum(distance, 1e-300))
    sums = np.bincount(nodes, weights=weights * flat[cells], minlength=count)
    used = np.bincount(nodes, weights=weights, minlength=count)
    out = np.divide(sums, used, out=np.full(count, np.nan), where=used > 0)
    out = out.astype(dtype, copy=False)
    ordered = zone._zone_type is ZoneType.ORDERED
    return out.reshape(zone.shape) if ordered else out
