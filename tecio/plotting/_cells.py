"""The cells of a zone as polygons to draw, without a plotting library.

Every zone becomes blocks of polygons of one corner count, each with the cell it
belongs to: segments (2 corners) for line zones, faces for surface zones, and the
outer faces of volume zones. Corners index the nodes of the zone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from .._constants import FeCellShape, ZoneType
from .._elements import faces_by_element

if TYPE_CHECKING:
    from .._zone import Zone

__all__ = [
    "Blocks",
    "block_edges",
    "cell_blocks",
    "centers",
    "outer_faces",
    "polygon_edges",
    "triangles",
]

#: Polygons of one corner count: ``(corners (m, k), cells (m,))``
Blocks = list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]]

# Faces of the volume cells, by corners of a Tecplot cell
_FACES: dict[FeCellShape, tuple[tuple[int, ...], ...]] = {
    FeCellShape.TETRAHEDRON: ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)),
    FeCellShape.HEXAHEDRON: (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ),
    FeCellShape.PYRAMID: ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),
    FeCellShape.PRISM: ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
}
_SHAPE = {
    ZoneType.FELINESEG: FeCellShape.BAR,
    ZoneType.FETRIANGLE: FeCellShape.TRIANGLE,
    ZoneType.FEQUADRILATERAL: FeCellShape.QUADRILATERAL,
    ZoneType.FETETRAHEDRON: FeCellShape.TETRAHEDRON,
    ZoneType.FEBRICK: FeCellShape.HEXAHEDRON,
}
_ORDERED_SHAPE = {
    1: FeCellShape.BAR,
    2: FeCellShape.QUADRILATERAL,
    3: FeCellShape.HEXAHEDRON,
}


def _sections(zone: Zone) -> list[tuple[FeCellShape, npt.NDArray[np.int64], int]]:
    """Return the cells of a classic, FEMIXED or ordered zone by shape.

    Each is ``(shape, node map (m, k), index of the first cell)``. An ordered zone
    is numbered as :meth:`Zone.to_fe` numbers it.

    Raises:
        ValueError: If a classic FE zone has no node map yet.
    """
    zone_type = zone.zone_type
    if zone_type is ZoneType.ORDERED:
        from .._subset import _ordered_node_map

        dims = zone.dimensions
        axes = [axis for axis, n in enumerate(dims) if n > 1]
        if not axes:
            return []
        conn = _ordered_node_map(dims, axes)
        return [(_ORDERED_SHAPE[len(axes)], conn.node_map.astype(np.int64), 0)]
    if zone_type is ZoneType.FEMIXED:
        out = []
        first = 0
        for shape, node_map in zip(
            zone.section_shapes or (), zone.node_maps or (), strict=True
        ):
            out.append((shape, np.asarray(node_map, dtype=np.int64), first))
            first += len(node_map)
        return out
    node_map = zone.node_map
    if node_map is None:
        raise ValueError(f"Zone {zone.title!r} has no connectivity yet.")
    return [(_SHAPE[zone_type], np.asarray(node_map, dtype=np.int64), 0)]


def cell_blocks(zone: Zone) -> Blocks:
    """Return the cells of a line or surface zone as polygons.

    Line cells are segments, surface cells their corner loops. A polygonal zone
    has no corner loops, see :func:`polygon_fans`.

    Raises:
        ValueError: If the zone has no connectivity yet.
    """
    if zone.zone_type is ZoneType.FEPOLYGON:
        return polygon_fans(zone)
    return [
        (node_map, np.arange(first, first + len(node_map), dtype=np.int64))
        for _, node_map, first in _sections(zone)
    ]


def outer_faces(zone: Zone) -> Blocks:
    """Return the faces of a volume zone that are not shared by two of its cells.

    A face is matched by its set of nodes, so the faces of a brick that repeats
    nodes match those of its neighbors. Faces collapsed to an edge are left out.
    Each face keeps the cell it bounds.

    Raises:
        ValueError: If the zone has no connectivity yet.
    """
    if zone.zone_type is ZoneType.FEPOLYHEDRON:
        return _poly_outer_faces(zone)
    if zone.zone_type is ZoneType.ORDERED:
        return _ordered_outer_faces(zone)
    faces: list[npt.NDArray[np.int64]] = []
    owners: list[npt.NDArray[np.int64]] = []
    for shape, node_map, first in _sections(zone):
        cells = np.arange(first, first + len(node_map), dtype=np.int64)
        for face in _FACES[shape]:
            corners = node_map[:, face]
            if len(face) == 3:
                corners = corners[:, (0, 1, 2, 2)]
            faces.append(corners)
            owners.append(cells)
    if not faces:
        return []
    corners = np.concatenate(faces)
    cells = np.concatenate(owners)
    key = np.sort(corners, axis=1)
    distinct = np.concatenate(
        [np.ones((len(key), 1), bool), key[:, 1:] != key[:, :-1]], axis=1
    )
    key = np.sort(np.where(distinct, key, -1), axis=1)  # a repeated node counts once
    real = distinct.sum(axis=1) >= 3
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    outer = real & (counts[inverse.ravel()] == 1)
    corners, cells = corners[outer], cells[outer]
    triangle = corners[:, 2] == corners[:, 3]
    blocks: Blocks = []
    if triangle.any():
        blocks.append((corners[triangle][:, :3], cells[triangle]))
    if (~triangle).any():
        blocks.append((corners[~triangle], cells[~triangle]))
    return blocks


def _ordered_outer_faces(zone: Zone) -> Blocks:
    """Return the six I, J, K boundary planes of an ordered volume as quadrilaterals.

    Built from the planes alone, so the cost follows the surface, not the volume.
    """
    dims = zone.dimensions
    nodes = np.arange(int(np.prod(dims)), dtype=np.int64).reshape(dims, order="F")
    cell_dims = tuple(n - 1 for n in dims)
    cells = np.arange(int(np.prod(cell_dims)), dtype=np.int64).reshape(
        cell_dims, order="F"
    )
    corners, owners = [], []
    for axis in range(3):
        for side in (0, -1):
            plane = np.take(nodes, side, axis=axis)
            quads = np.stack(
                [plane[:-1, :-1], plane[1:, :-1], plane[1:, 1:], plane[:-1, 1:]],
                axis=-1,
            )
            corners.append(quads.reshape(-1, 4))
            owners.append(np.take(cells, side, axis=axis).reshape(-1))
    return [(np.concatenate(corners), np.concatenate(owners))]


def _poly_outer_faces(zone: Zone) -> Blocks:
    """Return the boundary faces of a polyhedral zone, by node count."""
    nodes = np.asarray(zone.face_nodes, dtype=np.int64)
    counts = np.asarray(zone.face_node_counts, dtype=np.int64)
    left = np.asarray(zone.face_left_elements, dtype=np.int64)
    right = np.asarray(zone.face_right_elements, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    outer = (left < 0) | (right < 0)
    owner = np.where(left >= 0, left, right)
    blocks: Blocks = []
    for count in np.unique(counts[outer]):
        picked = np.flatnonzero(outer & (counts == count))
        corners = nodes[starts[picked, None] + np.arange(count)]
        blocks.append((corners, owner[picked]))
    return blocks


def block_edges(blocks: Blocks) -> npt.NDArray[np.int64]:
    """Return the distinct edges of the polygons of *blocks*, ``(e, 2)``."""
    pairs = []
    for corners, _ in blocks:
        k = corners.shape[1]
        if k == 2:
            pairs.append(corners)
            continue
        for a in range(k):
            pairs.append(corners[:, (a, (a + 1) % k)])
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    every = np.sort(np.concatenate(pairs), axis=1)
    every = every[every[:, 0] != every[:, 1]]
    return np.unique(every, axis=0)


def polygon_edges(
    zone: Zone, kept: npt.NDArray[np.bool_] | None
) -> npt.NDArray[np.int64]:
    """Return the edges of a polygonal zone next to a kept cell, ``(e, 2)``."""
    nodes = np.asarray(zone.face_nodes, dtype=np.int64).reshape(-1, 2)
    if kept is None:
        return nodes
    left = np.asarray(zone.face_left_elements, dtype=np.int64)
    right = np.asarray(zone.face_right_elements, dtype=np.int64)
    near = np.zeros(len(nodes), bool)
    for side in (left, right):
        valid = side >= 0
        near[valid] |= kept[side[valid]]
    return nodes[near]


def polygon_fans(zone: Zone) -> Blocks:
    """Return a polygonal zone's cells as triangles to a node at each cell center.

    The third corner of each triangle, ``num_nodes + cell``, is the center of its
    cell, see :func:`centers`.
    """
    nodes = np.asarray(zone.face_nodes, dtype=np.int64).reshape(-1, 2)
    left = np.asarray(zone.face_left_elements, dtype=np.int64)
    right = np.asarray(zone.face_right_elements, dtype=np.int64)
    fans, cells = [], []
    for element in (left, right):
        valid = element >= 0
        fans.append(np.column_stack([nodes[valid], zone.num_nodes + element[valid]]))
        cells.append(element[valid])
    return [(np.concatenate(fans), np.concatenate(cells))]


def centers(zone: Zone, values: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Return the mean of the nodal *values* ``(n, d)`` over each polygonal cell."""
    offsets, faces = faces_by_element(
        np.asarray(zone.face_left_elements),
        np.asarray(zone.face_right_elements),
        zone.num_elements,
    )
    # Both ends of every edge: each corner counts twice, whichever way edges run
    ends = np.asarray(zone.face_nodes, dtype=np.int64).reshape(-1, 2)[faces]
    cell = np.repeat(np.arange(zone.num_elements), np.diff(offsets))
    total = np.zeros((zone.num_elements, values.shape[1]))
    np.add.at(total, cell, values[ends[:, 0]] + values[ends[:, 1]])
    return total / np.maximum(2 * np.diff(offsets), 1)[:, None]


def triangles(blocks: Blocks) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the polygons of *blocks* as triangles, fanned from their first corner.

    Triangles with a repeated corner, from cells that repeat nodes, are left out.

    Returns:
        The triangles ``(t, 3)`` and the cell of each.
    """
    out, cells = [], []
    for corners, owner in blocks:
        k = corners.shape[1]
        for a in range(1, k - 1):
            out.append(corners[:, (0, a, a + 1)])
            cells.append(owner)
    if not out:
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    tri = np.concatenate(out)
    cell = np.concatenate(cells)
    real = (
        (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    )
    return tri[real], cell[real]
