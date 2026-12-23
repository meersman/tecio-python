"""The cells of a zone as polygons to draw, without a plotting library.

Every zone becomes blocks of polygons of one corner count, each with the cell it
belongs to: segments (2 corners) for line zones, faces for surface zones, and the
outer faces of volume zones. Corners index the nodes of the zone.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from .._constants import FeCellShape, ZoneType

if TYPE_CHECKING:
    from .._zone import Zone

__all__ = [
    "Blocks",
    "block_edges",
    "cell_blocks",
    "outer_faces",
    "polygon_edges",
    "polygon_loops",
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

    Line cells are segments, surface cells their corner loops, see
    :func:`polygon_loops` for a polygonal zone.

    Raises:
        ValueError: If the zone has no connectivity yet.
    """
    if zone.zone_type is ZoneType.FEPOLYGON:
        return polygon_loops(zone)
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

    Node and cell numbers are computed for the planes alone, from the dimensions
    and the strides of Fortran order, so the cost follows the surface.
    """
    dims = zone.dimensions
    cell_dims = tuple(n - 1 for n in dims)
    stride = (1, dims[0], dims[0] * dims[1])
    cell_stride = (1, cell_dims[0], cell_dims[0] * cell_dims[1])
    corners, owners = [], []
    for axis in range(3):
        u, v = (b for b in range(3) if b != axis)
        iu, iv = np.meshgrid(
            np.arange(cell_dims[u], dtype=np.int64),
            np.arange(cell_dims[v], dtype=np.int64),
            indexing="ij",
        )
        iu, iv = iu.ravel(order="F"), iv.ravel(order="F")
        for node, cell in ((0, 0), (dims[axis] - 1, cell_dims[axis] - 1)):
            base = node * stride[axis] + iu * stride[u] + iv * stride[v]
            corners.append(
                np.column_stack([
                    base,
                    base + stride[u],
                    base + stride[u] + stride[v],
                    base + stride[v],
                ])
            )
            owners.append(
                cell * cell_stride[axis] + iu * cell_stride[u] + iv * cell_stride[v]
            )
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


def polygon_loops(zone: Zone) -> Blocks:
    """Return the cells of a polygonal zone as loops of corners, by corner count.

    Each cell's edges are chained into one loop: an edge of the cell on its left
    runs as stored, one with the cell on its right runs backwards. Cells whose
    edges do not make one closed loop are left out with a warning.
    """
    pairs = np.asarray(zone.face_nodes, dtype=np.int64).reshape(-1, 2)
    left = np.asarray(zone.face_left_elements, dtype=np.int64)
    right = np.asarray(zone.face_right_elements, dtype=np.int64)
    on_left, on_right = left >= 0, right >= 0
    cell = np.concatenate([left[on_left], right[on_right]])
    start = np.concatenate([pairs[on_left, 0], pairs[on_right, 1]])
    end = np.concatenate([pairs[on_left, 1], pairs[on_right, 0]])
    if not len(cell):
        return []
    order = np.lexsort((start, cell))
    cell, start, end = cell[order], start[order], end[order]
    span = np.int64(max(zone.num_nodes, 1))
    key = cell * span + start
    # The edge that goes on from where each edge ends, in the same cell
    wanted = cell * span + end
    following = np.minimum(np.searchsorted(key, wanted), len(key) - 1)
    chained = key[following] == wanted
    counts = np.bincount(cell, minlength=zone.num_elements)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    broken = np.zeros(zone.num_elements, dtype=bool)
    broken[cell[~chained]] = True
    broken[cell[1:][np.diff(key) == 0]] = True  # a corner where two edges start
    blocks: Blocks = []
    for k in np.unique(counts[counts >= 3]):
        cells = np.flatnonzero((counts == k) & ~broken)
        at = first[cells]
        corners = np.empty((len(cells), k), dtype=np.int64)
        early = np.zeros(len(cells), dtype=bool)
        for step in range(k):
            corners[:, step] = start[at]
            at = following[at]
            if step < k - 1:
                early |= at == first[cells]  # a loop of fewer than k edges
        # Back at the start after k edges, not before: one loop of them all
        closed = (at == first[cells]) & ~early
        broken[cells[~closed]] = True
        if closed.any():
            blocks.append((corners[closed], cells[closed]))
    lost = int((broken & (counts > 0)).sum() + ((counts > 0) & (counts < 3)).sum())
    if lost:
        warnings.warn(
            f"{lost} cell{'s' if lost > 1 else ''} of polygonal zone {zone.title!r} "
            "not one closed loop of edges, not drawn.",
            stacklevel=2,
        )
    return blocks


def triangles(
    blocks: Blocks, points: npt.NDArray[np.floating]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the polygons of *blocks* as triangles inside them, in the x-y plane.

    Convex polygons are fanned from their first corner, others are cut by ear
    clipping, so a concave cell is covered exactly. Triangles with a repeated
    corner, from cells that repeat nodes, are left out.

    Returns:
        The triangles ``(t, 3)`` and the cell of each.
    """
    out, cells = [], []
    xy = points[:, :2]
    failed = 0
    for corners, owner in blocks:
        k = corners.shape[1]
        convex = np.ones(len(corners), dtype=bool) if k == 3 else _convex(xy[corners])
        fan = corners[convex]
        for a in range(1, k - 1):
            out.append(fan[:, (0, a, a + 1)])
            cells.append(owner[convex])
        for loop, cell in zip(corners[~convex], owner[~convex], strict=True):
            clipped = _ear_clip(xy[loop], loop)
            if clipped is None:
                failed += 1
                continue
            out.append(clipped)
            cells.append(np.full(len(clipped), cell, dtype=np.int64))
    if failed:
        warnings.warn(
            f"{failed} polygonal cell{'s' if failed > 1 else ''} not a simple "
            "polygon, not drawn.",
            stacklevel=2,
        )
    if not out:
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    tri = np.concatenate(out)
    cell = np.concatenate(cells)
    real = (
        (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    )
    return tri[real], cell[real]


def _turns(xy: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Return the turn at each corner of polygons ``(m, k, 2)``, positive one way."""
    before = xy - np.roll(xy, 1, axis=1)
    after = np.roll(xy, -1, axis=1) - xy
    return before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]


def _convex(xy: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    """Return whether each polygon of ``(m, k, 2)`` turns one way at every corner.

    Straight corners, as at a repeated node, count as either way.
    """
    turns = _turns(xy - xy[:, :1])  # relative to a corner: no large coordinates
    scale = np.abs(turns).max(axis=1, keepdims=True) * 1e-12
    return np.asarray(~((turns > scale).any(axis=1) & (turns < -scale).any(axis=1)))


def _ear_clip(
    xy: npt.NDArray[np.floating], loop: npt.NDArray[np.int64]
) -> npt.NDArray[np.int64] | None:
    """Return a simple polygon *loop* with corners *xy* ``(k, 2)`` as triangles.

    Coordinates are taken relative to the first corner, so cells far from the
    origin lose no precision. ``None`` if the polygon is not simple, no ear is
    left to cut.
    """
    xy = xy - xy[0]
    x, y = xy[:, 0], xy[:, 1]
    sense = np.sign(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) or 1.0
    left = list(range(len(loop)))
    out = []
    while len(left) > 3:
        for i in range(len(left)):
            a, b, c = left[i - 1], left[i], left[(i + 1) % len(left)]
            turn = (xy[b, 0] - xy[a, 0]) * (xy[c, 1] - xy[b, 1]) - (
                xy[b, 1] - xy[a, 1]
            ) * (xy[c, 0] - xy[b, 0])
            if turn * sense <= 0:
                continue  # a reflex corner is no ear
            others = [j for j in left if j not in (a, b, c)]
            if others and _inside(xy[others], xy[a], xy[b], xy[c]).any():
                continue
            out.append((loop[a], loop[b], loop[c]))
            del left[i]
            break
        else:  # no ear: not a simple polygon
            return None
    if len(left) == 3:
        out.append(tuple(loop[left]))
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def _inside(
    p: npt.NDArray[np.floating],
    a: npt.NDArray[np.floating],
    b: npt.NDArray[np.floating],
    c: npt.NDArray[np.floating],
) -> npt.NDArray[np.bool_]:
    """Return whether points *p* ``(n, 2)`` are in triangle *a*, *b*, *c* or on it."""

    def side(u: Any, v: Any) -> Any:
        return (v[0] - u[0]) * (p[:, 1] - u[1]) - (v[1] - u[1]) * (p[:, 0] - u[0])

    d1, d2, d3 = side(a, b), side(b, c), side(c, a)
    negative = (d1 < 0) | (d2 < 0) | (d3 < 0)
    positive = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(negative & positive)
