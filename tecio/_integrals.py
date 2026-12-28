"""Integrals, fluxes, averages, forces and moments over the cells of zones.

Used by :meth:`Zone.cell_measures <tecio.Zone.cell_measures>` and the integral
methods of :class:`~tecio.Dataset`. Arrays are the stored arrays of one zone,
flattened in C order, see :mod:`tecio._convert`.

Quadrature
    Every cell is split into simplices: a curve into its segment, a surface cell into
    triangles from the mean of its listed corners (the apex) to each edge, a volume
    cell into tetrahedra from the apex to triangles from the mean of each face's
    listed corners to each edge of the face. A value at an apex or a face center is
    the same mean of the values at the corners, so a field linear in space is
    integrated exactly, in every cell shape, collapsed corners included: a
    tetrahedron stored as a brick, ``(0, 1, 2, 2, 3, 3, 3, 3)``, is exact. Faces are
    split the same way in the two cells they bound, so the cells of a mesh fill its
    volume without gaps. The quadrature of a cell is a weight for each listed corner,
    the integral of a nodal value the sum of the weights times the values at the
    corners; on a 1-D line it is :func:`scipy.integrate.trapezoid` along the arc
    length. A cell-centered value is the value times the cell's measure.

    Coordinates are taken relative to the apex of each cell before the products, so
    cells far from the origin keep their digits. A volume is the sum of the signed
    volumes of its tetrahedra, made positive per cell, so cells numbered
    left-handed and either convention of polyhedron faces give positive volumes; a
    nonconvex cell keeps the negative tetrahedra that cancel the parts it does not
    cover. The area of a surface cell is the sum of the areas of its triangles,
    each counted negative where it faces against the cell's area vector, which
    keeps nonconvex planar cells exact and counts the true area of warped ones.

Area vectors
    A cell of one dimension less than the grid (a surface in 3-D, a curve in 2-D)
    also has vector weights, the area vectors of its triangles shared over their
    corners, oriented as :meth:`Zone.normals <tecio.Zone.normals>` orients them,
    which give fluxes and pressure forces. Their sum over a cell is its area vector,
    ``(p2 - p0) x (p3 - p1) / 2`` for a quadrilateral.

Lines and planes of ordered zones
    ``over`` integrates an ordered zone along some of its index directions only: the
    cells of those directions at each node of the others, a J-line at every I, or
    a JK-plane at every I. Cell-centered values are integrated at each cell of the
    other directions, on the mid-surface between its node planes, with nodal values
    averaged onto it.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._constants import FeCellShape, ValueLocation, ZoneType
from ._zone import FaceMap, NodeMap, SectionMaps

if TYPE_CHECKING:
    from ._dataset import Dataset
    from ._zone import Zone

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]

# Elements whose weights are computed at once, bounds the temporary memory
_CHUNK = 1 << 16

# Faces of a brick in Tecplot node order, each listed counterclockwise seen from
# outside, so the right-hand rule points out of the cell
_BRICK_FACES = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)

# Corners of each cell as a brick, quadrilateral loop or segment, repeating nodes
_AS_CORNERS: dict[FeCellShape, tuple[int, ...]] = {
    FeCellShape.BAR: (0, 1),
    FeCellShape.TRIANGLE: (0, 1, 2, 2),
    FeCellShape.QUADRILATERAL: (0, 1, 2, 3),
    FeCellShape.TETRAHEDRON: (0, 1, 2, 2, 3, 3, 3, 3),
    FeCellShape.PYRAMID: (0, 1, 2, 3, 4, 4, 4, 4),
    FeCellShape.PRISM: (0, 1, 2, 2, 3, 4, 5, 5),
    FeCellShape.HEXAHEDRON: (0, 1, 2, 3, 4, 5, 6, 7),
}
_CLASSIC: dict[ZoneType, tuple[int, ...]] = {
    ZoneType.FELINESEG: _AS_CORNERS[FeCellShape.BAR],
    ZoneType.FETRIANGLE: _AS_CORNERS[FeCellShape.TRIANGLE],
    ZoneType.FEQUADRILATERAL: _AS_CORNERS[FeCellShape.QUADRILATERAL],
    ZoneType.FETETRAHEDRON: _AS_CORNERS[FeCellShape.TETRAHEDRON],
    ZoneType.FEBRICK: _AS_CORNERS[FeCellShape.HEXAHEDRON],
}
_WIDTH_DIMENSION = {2: 1, 4: 2, 8: 3}

# Corners of an ordered cell in the order of its index offsets, (0, 0), (0, 1),
# (1, 0), (1, 1), taken as a loop (first direction crossed with the second) or as a
# brick (I, J, K as the brick's x, y, z)
_ORDERED_ORDER = {1: (0, 1), 2: (0, 2, 3, 1), 3: (0, 4, 6, 2, 1, 5, 7, 3)}

_MEASURE_NAMES = {1: "length", 2: "area", 3: "volume"}


# --------------------------------------------------------------------------------------
# Quadrature weights
# --------------------------------------------------------------------------------------


@dataclass
class Entries:
    """Quadrature of some elements: one weight per listed corner.

    The elements are ``start`` to ``start + size``.

    Attributes:
        element: The element of each entry.
        node: The point of each entry.
        weight: The share of the element's measure, so a nodal value integrates as
            ``sum(weight * value[node])`` per element.
        vector: ``(n, 3)`` shares of the element's area vector, for elements of one
            dimension less than the grid, else ``None``.
        start: The first element.
        size: The number of elements.
        station: The station of each element, ``None`` for one station.
    """

    element: IntArray
    node: IntArray
    weight: FloatArray
    vector: FloatArray | None
    start: int
    size: int
    station: IntArray | None = None

    @property
    def area(self) -> FloatArray:
        """The area vector weights; only asked of elements that have them."""
        assert self.vector is not None
        return self.vector


@dataclass
class Mesh:
    """Elements to integrate over, with the points of their corners.

    Attributes:
        points: ``(N, 3)`` coordinates of the points, ``float64``.
        count: Number of elements.
        dimensions: Dimension of the cells of each element block.
        codim1: Whether the elements have area vectors.
        entries: Yields the quadrature of the elements, in parts.
        num_stations: Number of stations, the lines or planes of ``over``, which
            the entries give for each element.
    """

    points: FloatArray
    count: int
    dimensions: set[int]
    codim1: bool
    entries: Callable[[], Iterator[Entries]]
    num_stations: int = 1


def _cross(a: FloatArray, b: FloatArray) -> FloatArray:
    """Return the cross products of the rows of ``(n, 3)`` *a* and *b*."""
    return np.stack(
        [
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ],
        axis=1,
    )


def _dot(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.einsum("ij,ij->i", a, b)


def _segments(
    local: FloatArray, codim1: bool, plane: tuple[int, ...]
) -> tuple[FloatArray, FloatArray | None]:
    """Return the weights ``(n, 2)`` and area vectors ``(n, 2, 3)`` of segments.

    *local* holds the corners ``(n, 2, 3)`` of each segment from a point near it.
    The area vector of a segment in the grid plane *plane* is its tangent turned by
    90 degrees, ``(t1, -t0)`` in the grid's coordinates, as long as the segment.
    """
    d = local[:, 1] - local[:, 0]
    half = 0.5 * np.sqrt(_dot(d, d))
    weight = np.column_stack([half, half])
    if not codim1:
        return weight, None
    turned = np.zeros_like(d)
    turned[:, plane[0]] = d[:, plane[1]]
    turned[:, plane[1]] = -d[:, plane[0]]
    vector = np.repeat(0.5 * turned[:, None, :], 2, axis=1)
    return weight, vector


def _loops(local: FloatArray, codim1: bool) -> tuple[FloatArray, FloatArray | None]:
    """Return the weights ``(n, k)`` and area vectors ``(n, k, 3)`` of polygon loops.

    *local* holds the corners ``(n, k, 3)`` of each loop from a point near it. Each
    loop is split into triangles from the mean of its corners to each edge.
    """
    n, k = local.shape[:2]
    # Coordinates as (3, k, n): each corner's row of each axis is contiguous
    q = np.ascontiguousarray(local.transpose(2, 1, 0))
    q -= q.mean(axis=1, keepdims=True)
    x, y, z = q
    areas = np.empty((k, 3, n))
    for i in range(k):
        j = (i + 1) % k
        areas[i, 0] = 0.5 * (y[i] * z[j] - z[i] * y[j])
        areas[i, 1] = 0.5 * (z[i] * x[j] - x[i] * z[j])
        areas[i, 2] = 0.5 * (x[i] * y[j] - y[i] * x[j])
    total = areas.sum(axis=0)  # (3, n)
    norm = np.sqrt((total * total).sum(axis=0))
    unit = np.divide(total, norm, out=np.zeros_like(total), where=norm > 0)
    size = np.sqrt((areas * areas).sum(axis=1))  # (k, n)
    facing = (areas * unit).sum(axis=1)
    signed = np.where(facing < 0, -size, size) / 3.0
    # Triangle i, from the apex to edge (i, i + 1), gives a third to each corner of
    # the edge and a third over all k corners, for the apex
    weight = signed + np.roll(signed, 1, axis=0) + signed.sum(axis=0) / k
    vector = None
    if codim1:
        third = areas / 3.0
        vector = third + np.roll(third, 1, axis=0) + third.sum(axis=0) / k  # (k, 3, n)
        vector = np.ascontiguousarray(vector.transpose(2, 0, 1))
    return np.ascontiguousarray(weight.T), vector


def _brick_tables() -> tuple[IntArray, IntArray, IntArray, FloatArray]:
    """Return the tetrahedra of a brick and the corner shares of their volumes.

    Each tetrahedron joins the apex, the center of a face and an edge of the face.
    Returns the face and the two corners of the edge of each, and ``(24, 8)``
    shares: a quarter of its volume to each corner of the edge, a quarter over the
    four corners of the face and a quarter over the eight corners of the brick.
    """
    faces, firsts, seconds = [], [], []
    shares = np.zeros((24, 8))
    for f, face in enumerate(_BRICK_FACES):
        for i in range(4):
            t = len(faces)
            a, b = face[i], face[(i + 1) % 4]
            faces.append(f)
            firsts.append(a)
            seconds.append(b)
            shares[t, a] += 1.0
            shares[t, b] += 1.0
            shares[t, list(face)] += 0.25
            shares[t] += 0.125
    return np.array(faces), np.array(firsts), np.array(seconds), shares / 4.0


_BRICK_TETS = _brick_tables()
_FACE_TABLE = np.array(_BRICK_FACES)


def _bricks(local: FloatArray) -> FloatArray:
    """Return the weights ``(n, 8)`` of bricks in Tecplot node order.

    *local* holds the corners ``(n, 8, 3)`` of each brick from a point near it.
    """
    face, first, second, shares = _BRICK_TETS
    # Coordinates as (3, 8, n): each corner's row of each axis is contiguous
    q = np.ascontiguousarray(local.transpose(2, 1, 0))
    q -= q.mean(axis=1, keepdims=True)
    x, y, z = q
    centres = q[:, _FACE_TABLE].mean(axis=2)  # (3, 6, n)
    volumes = np.empty((24, local.shape[0]))
    for t in range(24):
        a, b, f = first[t], second[t], face[t]
        volumes[t] = (
            centres[0, f] * (y[a] * z[b] - z[a] * y[b])
            + centres[1, f] * (z[a] * x[b] - x[a] * z[b])
            + centres[2, f] * (x[a] * y[b] - y[a] * x[b])
        )
    volumes /= 6.0
    sign = np.where(volumes.sum(axis=0) < 0, -1.0, 1.0)
    # einsum rather than matmul: NumPy 2.0's BLAS on macOS warns on clean values
    return np.einsum("tk,tn->nk", shares, volumes) * sign[:, None]


def _corners(points: FloatArray, part: IntArray) -> FloatArray:
    """Return the corners *part* ``(n, k)`` from each cell's first corner, ``(n, k, 3)``.

    Differences of nearby coordinates are exact, so cells far from the origin keep
    their shape.
    """
    local = points[part]
    return local - local[:, :1]


def _chunk(
    local: FloatArray,
    first: int,
    part: IntArray,
    codim1: bool,
    plane: tuple[int, ...],
    station: IntArray | None = None,
) -> Entries:
    """Return the quadrature of cells *part*, of 2, 4 or 8 listed corners each.

    *local* holds the corners ``(n, k, 3)`` of each cell from a point near it.
    """
    k = part.shape[1]
    if k == 2:
        weight, vector = _segments(local, codim1, plane)
    elif k == 4:
        weight, vector = _loops(local, codim1)
    else:
        weight, vector = _bricks(local), None
    return Entries(
        np.repeat(np.arange(first, first + len(part)), k),
        part.reshape(-1),
        weight.reshape(-1),
        None if vector is None else vector.reshape(-1, 3),
        first,
        len(part),
        station,
    )


def _fixed_entries(
    points: FloatArray,
    first: int,
    node_map: npt.NDArray[np.integer],
    order: tuple[int, ...],
    codim1: bool,
    plane: tuple[int, ...],
) -> Iterator[Entries]:
    """Yield the quadrature of the cells of *node_map*, its corners as *order* lists."""
    for start in range(0, len(node_map), _CHUNK):
        part = np.asarray(node_map[start : start + _CHUNK], dtype=np.intp)[:, order]
        yield _chunk(_corners(points, part), first + start, part, codim1, plane)


def _ordered_entries(
    points: FloatArray,
    vdims: Sequence[int],
    over: tuple[int, ...],
    rest: tuple[int, ...],
    codim1: bool,
    plane: tuple[int, ...],
    nodes: tuple[FloatArray, Sequence[int]] | None = None,
) -> Iterator[Entries]:
    """Yield the quadrature of the cells along *over* of an ordered grid *vdims*.

    Elements are numbered in C order over the grid with one node less along
    *over*, their corners and stations found from their indices a part at a time.
    For a grid of mid-surfaces, *nodes* holds the zone's nodes and dimensions: each
    corner is then the mean of its nodes taken from a node of the cell, not a
    midpoint rounded far from the origin.
    """

    def offsets_of(strides: Sequence[int], axes: Sequence[int]) -> IntArray:
        return np.array([
            sum(bit * strides[axis] for axis, bit in zip(axes, bits, strict=True))
            for bits in itertools.product((0, 1), repeat=len(axes))
        ])

    strides = (vdims[1] * vdims[2], vdims[2], 1)
    edims = tuple(vdims[a] - 1 if a in over else vdims[a] for a in range(3))
    order = list(_ORDERED_ORDER[len(over)])
    offsets = offsets_of(strides, over)[order]
    if nodes is not None:
        source, dims = nodes
        source_strides = (dims[1] * dims[2], dims[2], 1)
        # each corner's nodes: its corner of the cell, and the nodes across *rest*
        source_offsets = (
            offsets_of(source_strides, over)[order][:, None]
            + offsets_of(source_strides, rest)[None, :]
        )
    count = math.prod(edims)
    for start in range(0, count, _CHUNK):
        index = np.unravel_index(np.arange(start, min(start + _CHUNK, count)), edims)
        base = sum(i * stride for i, stride in zip(index, strides, strict=True))
        part = np.asarray(base, dtype=np.intp)[:, None] + offsets[None, :]
        if nodes is None:
            local = _corners(points, part)
        else:
            first = sum(
                i * stride for i, stride in zip(index, source_strides, strict=True)
            )
            node = np.asarray(first, dtype=np.intp)[:, None, None] + source_offsets
            local = (source[node] - source[node[:, :1, :1]]).mean(axis=2)
        station = None
        if rest:
            station = np.zeros(len(part), dtype=np.intp)
            for axis in rest:
                station = station * vdims[axis] + index[axis]
        yield _chunk(local, start, part, codim1, plane, station)


def _poly_entries(zone: Zone, points: FloatArray, codim1: bool) -> Entries:
    """Return the quadrature of the cells of a polygon or polyhedron zone.

    A polygon is split into triangles from the mean of its nodes to each edge, a
    polyhedron into tetrahedra from the mean of its nodes to triangles from the
    mean of each face's nodes to each edge. Faces count positive for their left
    element and negative for the right; references outside the zone, boundary
    connections, are no cells of it.
    """
    from ._convert import _poly_pairs

    conn = zone._conn
    assert isinstance(conn, FaceMap)
    count = zone.num_elements
    cells, cell_nodes = _poly_pairs(zone)
    per_cell = np.maximum(np.bincount(cells, minlength=count), 1)
    # Each cell and face is measured from one of its nodes: means of coordinates
    # far from the origin would round
    _, first_pair = np.unique(cells, return_index=True)
    reference = np.zeros(count, dtype=np.intp)
    reference[cells[first_pair]] = cell_nodes[first_pair]
    apex = (
        _sums(cells, points[cell_nodes] - points[reference[cells]], count)
        / per_cell[:, None]
    )
    nodes = np.asarray(conn.face_nodes, dtype=np.intp)
    polyhedra = conn.face_node_counts is not None
    sizes = (
        np.asarray(conn.face_node_counts, dtype=np.intp)
        if polyhedra
        else np.full(conn.num_faces, 2, dtype=np.intp)
    )
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    face = np.repeat(np.arange(conn.num_faces), sizes)
    following = nodes[
        offsets[face] + (np.arange(len(nodes)) - offsets[face] + 1) % sizes[face]
    ]
    if not polyhedra:  # an edge is one segment, not a loop back
        first = offsets[:-1]
        face, nodes, following = face[first], nodes[first], following[first]
    sides = []
    for elements, sign in (
        (conn.face_left_elements, 1.0),
        (conn.face_right_elements, -1.0),
    ):
        owner = np.asarray(elements, dtype=np.intp)[face]
        real = (owner >= 0) & (owner < count)
        sides.append((owner[real], nodes[real], following[real], face[real], sign))
    owner = np.concatenate([s[0] for s in sides])
    a = np.concatenate([s[1] for s in sides])
    b = np.concatenate([s[2] for s in sides])
    f = np.concatenate([s[3] for s in sides])
    sign = np.concatenate([np.full(len(s[0]), s[4]) for s in sides])
    base = points[reference[owner]]
    o = apex[owner]
    qa, qb = (points[a] - base) - o, (points[b] - base) - o
    if polyhedra:
        all_nodes = np.asarray(conn.face_nodes, dtype=np.intp)
        face_first = all_nodes[offsets[:-1]]
        of_face = np.repeat(np.arange(conn.num_faces), sizes)
        centre = (
            _sums(
                of_face, points[all_nodes] - points[face_first[of_face]], conn.num_faces
            )
            / sizes[:, None]
        )
        # the face center from the cell's apex
        arm = (points[face_first[f]] - base) + centre[f] - o
        # a quarter of each tetrahedron's volume, the share of each of its corners
        share = sign * _dot(arm, _cross(qa, qb)) / 24.0
        quarter = np.bincount(owner, weights=share, minlength=count)
        # the face center's share, over the face's nodes, per side of the face
        key = owner.astype(np.int64) * conn.num_faces + f
        pair, inverse = np.unique(key, return_inverse=True)
        on_pair = np.bincount(inverse, weights=share, minlength=len(pair))
        pair_owner, pair_face = pair // conn.num_faces, pair % conn.num_faces
        repeat = sizes[pair_face]
        start = np.repeat(offsets[pair_face], repeat)
        within = np.arange(repeat.sum()) - np.repeat(np.cumsum(repeat) - repeat, repeat)
        element = np.concatenate([owner, owner, np.repeat(pair_owner, repeat), cells])
        node = np.concatenate([a, b, all_nodes[start + within], cell_nodes])
        weight = np.concatenate([
            share,
            share,
            np.repeat(on_pair / repeat, repeat),
            (quarter / per_cell)[cells],
        ])
        flip = np.where(quarter < 0, -1.0, 1.0)
        return Entries(element, node, weight * flip[element], None, 0, count)
    area = sign[:, None] * 0.5 * _cross(qa, qb)
    total = _sums(owner, area, count)
    norm = np.sqrt(_dot(total, total))
    unit = np.divide(
        total, norm[:, None], out=np.zeros_like(total), where=norm[:, None] > 0
    )
    size = np.sqrt(_dot(area, area))
    third = np.where(_dot(area, unit[owner]) < 0, -size, size) / 3.0
    apex_weight = np.bincount(owner, weights=third, minlength=count)
    element = np.concatenate([owner, owner, cells])
    node = np.concatenate([a, b, cell_nodes])
    weight = np.concatenate([third, third, (apex_weight / per_cell)[cells]])
    vector = None
    if codim1:
        thirds = area / 3.0
        apex_vector = _sums(owner, thirds, count) / per_cell[:, None]
        vector = np.concatenate([thirds, thirds, apex_vector[cells]])
    return Entries(element, node, weight, vector, 0, count)


def _sums(index: IntArray, values: FloatArray, count: int) -> FloatArray:
    """Return the sums of the rows of ``(n, c)`` *values* by *index*, ``(count, c)``."""
    if values.ndim == 1:
        return np.bincount(index, weights=values, minlength=count).astype(np.float64)
    out = np.empty((count, values.shape[1]))
    for i in range(values.shape[1]):
        out[:, i] = np.bincount(index, weights=values[:, i], minlength=count)
    return out


# --------------------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------------------


def grid_points(zone: Zone) -> FloatArray:
    """Return the ``(N, 3)`` coordinates of the nodes of *zone*, see ``positions``."""
    from ._geometry import positions

    return np.column_stack(positions(zone, 3))


def _codim1(zone: Zone, dimension: int) -> bool:
    """Return whether cells of *dimension* in *zone* have area vectors."""
    dataset = zone.dataset
    assert dataset is not None
    return dimension >= 1 and dimension == len(dataset.grid) - 1


def _plane(zone: Zone) -> tuple[int, ...]:
    dataset = zone.dataset
    assert dataset is not None
    return dataset._grid_axes()


def _check_grid(zone: Zone, dimension: int) -> None:
    """Raise if cells of *dimension* do not fit the grid of *zone*.

    Raises:
        ValueError: If the grid has fewer coordinates than the cells dimensions.
    """
    dataset = zone.dataset
    assert dataset is not None
    if dimension > len(dataset.grid):
        raise ValueError(
            f"Zone {zone.title!r} has {dimension}-D cells in a grid of "
            f"{len(dataset.grid)} coordinates, {dataset.grid}; set the grid with "
            "Dataset.set_grid()."
        )


def zone_mesh(zone: Zone, points: FloatArray | None = None) -> Mesh:
    """Return the cells of *zone* as a mesh, one element per cell."""
    zone._require_connectivity()
    if points is None:
        points = grid_points(zone)
    if zone.zone_type is ZoneType.ORDERED:
        axes = tuple(a for a in range(3) if zone._ordered_dims()[a] > 1)
        if not axes:
            # A single node: one cell, of no length, area or volume
            return Mesh(points, zone.num_elements, {0}, False, lambda: iter(()))
        return ordered_mesh(zone, points, axes, cells=False)
    conn = zone._conn
    count = zone.num_elements
    plane = _plane(zone)
    if isinstance(conn, FaceMap):
        dimension = 3 if conn.face_node_counts is not None else 2
        _check_grid(zone, dimension)
        codim1 = _codim1(zone, dimension)
        return Mesh(
            points,
            count,
            {dimension},
            codim1,
            lambda: iter([_poly_entries(zone, points, codim1)]),
        )
    blocks: list[tuple[int, npt.NDArray[np.integer], tuple[int, ...]]] = []
    if isinstance(conn, NodeMap):
        blocks.append((0, conn.node_map, _CLASSIC[zone.zone_type]))
    else:
        assert isinstance(conn, SectionMaps)
        first = 0
        for shape, node_map in zip(conn.section_shapes, conn.node_maps, strict=True):
            blocks.append((first, node_map, _AS_CORNERS[shape]))
            first += len(node_map)
    dimensions = {_WIDTH_DIMENSION[len(order)] for _, _, order in blocks}
    _check_grid(zone, max(dimensions))
    flags = {d: _codim1(zone, d) for d in dimensions}

    def entries() -> Iterator[Entries]:
        for first, node_map, order in blocks:
            d = _WIDTH_DIMENSION[len(order)]
            yield from _fixed_entries(points, first, node_map, order, flags[d], plane)

    return Mesh(points, count, dimensions, any(flags.values()), entries)


def _mid(values: npt.NDArray[Any], axes: Sequence[int]) -> npt.NDArray[Any]:
    """Return *values* averaged between neighbors along each of *axes*."""
    for axis in axes:
        n = values.shape[axis]
        values = 0.5 * (
            np.take(values, np.arange(n - 1), axis=axis)
            + np.take(values, np.arange(1, n), axis=axis)
        )
    return values


@dataclass
class Stations:
    """The lines or planes of an ordered zone that ``over`` integrates over.

    Attributes:
        over: The index axes integrated over, ascending.
        rest: The other active axes, those of the stations.
        cells: Whether stations are at cells of the other axes, else at nodes.
        shape: Shape of the stations, the dimensions of the result zone.
    """

    over: tuple[int, ...]
    rest: tuple[int, ...]
    cells: bool
    shape: tuple[int, ...]


def stations(zone: Zone, over: tuple[int, ...], cells: bool) -> Stations:
    dims = zone._ordered_dims()
    rest = tuple(a for a in zone.active_axes if a not in over and dims[a] > 1)
    shape = tuple(dims[a] - 1 if cells else dims[a] for a in rest)
    return Stations(over, rest, cells, shape)


def to_stations(
    zone: Zone, values: npt.NDArray[Any], where: Stations
) -> npt.NDArray[Any]:
    """Return nodal *values* ``(N, ...)`` on the points of a station mesh."""
    if not where.cells:
        return values
    dims = zone._ordered_dims()
    shaped = values.reshape(*dims, *values.shape[1:])
    return _mid(shaped, where.rest).reshape(-1, *values.shape[1:])


def ordered_mesh(
    zone: Zone, points: FloatArray, over: Sequence[int], *, cells: bool
) -> Mesh:
    """Return the cells of an ordered zone along the axes *over*, at each station.

    With *cells*, the stations are the cells of the other axes and the points their
    mid-surfaces; elements are then numbered as the cells of the zone.
    """
    dims = zone._ordered_dims()
    over = tuple(sorted(over))
    where = stations(zone, over, cells)
    grid = to_stations(zone, points, where)
    vdims = list(dims)
    if cells:
        for a in where.rest:
            vdims[a] -= 1
    dimension = len(over)
    _check_grid(zone, dimension)
    codim1 = _codim1(zone, dimension)
    plane = _plane(zone)
    count = math.prod(vdims[a] - 1 if a in over else vdims[a] for a in range(3))
    return Mesh(
        grid,
        count,
        {dimension},
        codim1,
        lambda: _ordered_entries(
            grid,
            vdims,
            over,
            where.rest,
            codim1,
            plane,
            (points, dims) if cells else None,
        ),
        math.prod(where.shape),
    )


# --------------------------------------------------------------------------------------
# Accumulation
# --------------------------------------------------------------------------------------

Term = Callable[[Entries], FloatArray]


def _reduce(e: Entries, values: FloatArray) -> FloatArray:
    """Return the sums of *values*, one or more per entry, over each element of *e*."""
    return _sums(e.element - e.start, values, e.size)


def accumulate(mesh: Mesh, terms: Sequence[Term]) -> list[FloatArray]:
    """Return the sums per element of each term over the quadrature of *mesh*.

    A term maps entries to one value, ``(n,)``, or several, ``(n, c)``, per entry.
    """
    out: list[FloatArray | None] = [None] * len(terms)
    for e in mesh.entries():
        for i, term in enumerate(terms):
            sums = _reduce(e, term(e))
            target = out[i]
            if target is None:
                target = out[i] = np.zeros((mesh.count, *sums.shape[1:]))
            target[e.start : e.start + e.size] += sums
    return [
        np.zeros(mesh.count) if o is None else o  # a zone of no cells
        for o in out
    ]


def station_sums(mesh: Mesh, terms: Sequence[Term]) -> list[FloatArray]:
    """Return the sums per station of each term over the quadrature of *mesh*."""
    out: list[FloatArray | None] = [None] * len(terms)
    for e in mesh.entries():
        for i, term in enumerate(terms):
            sums = _reduce(e, term(e))
            total = out[i]
            if total is None:
                total = out[i] = np.zeros((mesh.num_stations, *sums.shape[1:]))
            _station_add(total, e.station, sums)
    return [np.zeros(mesh.num_stations) if o is None else o for o in out]


def measures(mesh: Mesh) -> FloatArray:
    """Return the length, area or volume of each element."""
    return accumulate(mesh, [lambda e: e.weight])[0]


# --------------------------------------------------------------------------------------
# Integrands
# --------------------------------------------------------------------------------------

#: The kinds of integrand: of a scalar ``g`` (the product of scalar fields, 1 for
#: none) and a vector ``u``; ``dA`` is the area vector, ``dV`` the measure, ``r``
#: the position relative to the origin of the moments.
#:
#: - ``"scalar"``: ``∫ g dV``
#: - ``"flux"``: ``∫ g u·dA``
#: - ``"area"``: ``∫ g dA``, a vector
#: - ``"vector"``: ``∫ g u dV``, a vector
#: - ``"area_moment"``: ``∫ r × g dA``
#: - ``"vector_moment"``: ``∫ r × g u dV``
_AREA_KINDS = frozenset({"flux", "area", "area_moment"})
_MOMENTS = frozenset({"area_moment", "vector_moment"})


@dataclass(frozen=True)
class Integrand:
    kind: str
    scalars: tuple[str, ...] = ()
    vector: str | None = None

    @property
    def vec(self) -> str:
        """The vector field; only asked of integrands that have one."""
        assert self.vector is not None
        return self.vector


@dataclass
class Field:
    """Values of a zone: ``(N,)`` or ``(N, 3)`` at nodes or cells."""

    values: FloatArray
    nodal: bool


@dataclass
class Setup:
    """How the integrands of one zone are evaluated."""

    over: tuple[int, ...] | None = None
    toward: list[Zone] | None = None
    origin: FloatArray = field(default_factory=lambda: np.zeros(3))
    surfaces: bool = False


def _needs_vectors(integrands: Sequence[Integrand]) -> bool:
    return any(i.kind in _AREA_KINDS for i in integrands)


def _rest_direction(zone: Zone, points: FloatArray, rest: int) -> FloatArray:
    """Return the derivative of the nodes along the index axis *rest*, ``(N, 3)``."""
    dims = zone._ordered_dims()
    shaped = points.reshape(*dims, 3)
    return np.gradient(shaped, axis=rest).reshape(-1, 3)


def _toward_signs(zone: Zone, volumes: list[Zone]) -> FloatArray:
    from ._geometry import area_vectors
    from ._geometry import toward as turn_toward

    cell = area_vectors(zone)
    turned, missing = turn_toward(zone, cell, volumes)
    if missing.any():
        import warnings

        warnings.warn(
            f"{int(missing.sum())} of {missing.size} cells of zone {zone.title!r} "
            "have their nodes in no cell of the volume zones given, and keep their "
            "direction.",
            stacklevel=4,
        )
    dots = sum(t * c for t, c in zip(turned, cell, strict=True))
    return np.where(dots < 0, -1.0, 1.0)


def _station_add(
    total: FloatArray, station: IntArray | None, values: FloatArray
) -> None:
    """Add *values* of elements to their stations in *total*, in place.

    Only the stations of the elements are touched, so a part of a mesh costs its
    own size, not that of all the stations.
    """
    if station is None:
        total[0] += values.sum(axis=0)
        return
    touched, inverse = np.unique(station, return_inverse=True)
    total[touched] += _sums(inverse.reshape(-1), values, len(touched))


def _require_surfaces(
    zone: Zone, integrands: Sequence[Integrand], setup: Setup, codim1: bool
) -> None:
    """Raise if fluxes or loads are asked of cells with no area vectors.

    Raises:
        ValueError: If the cells are not of one dimension less than the grid.
    """
    if (setup.surfaces or _needs_vectors(integrands)) and not codim1:
        raise ValueError(
            f"Zone {zone.title!r}: fluxes and loads need cells of one dimension less "
            "than the grid, surfaces in a 3-D grid or curves in a 2-D one."
        )


def evaluate(
    zone: Zone,
    integrands: Sequence[Integrand],
    fields: dict[str, Field],
    setup: Setup,
) -> tuple[list[FloatArray], Stations | None]:
    """Return the sums of *integrands* over *zone* per station, and the stations.

    Each integrand is integrated on its own: its nodal factors with the quadrature
    of the cells, its cell-centered factors multiplying the integral of the nodal
    part over each cell. Elements where any integrand is not finite, as cells
    blanked by NaN, are left out of all of them.

    Raises:
        ValueError: If a flux or load is asked of cells that are not surfaces of
            the grid, or a flux over lines or planes has no single direction to
            face.
    """
    points = grid_points(zone)
    used = {
        n for i in integrands for n in (*i.scalars, *([i.vector] if i.vector else ()))
    }
    nodal = all(fields[n].nodal for n in used)
    where = None
    if setup.over is None:
        mesh = zone_mesh(zone, points)
    else:
        where = stations(zone, setup.over, cells=not nodal)
        mesh = ordered_mesh(zone, points, setup.over, cells=not nodal)
    _require_surfaces(zone, integrands, setup, mesh.codim1)

    def nodal_values(name: str) -> FloatArray:
        values = fields[name].values
        return values if where is None else to_stations(zone, values, where)

    moments = any(i.kind in _MOMENTS for i in integrands)
    relative = (mesh.points - setup.origin) if moments else None
    direction = None
    if setup.over is not None and _needs_vectors(integrands):
        assert where is not None
        if len(where.rest) != 1:
            raise ValueError(
                f"Zone {zone.title!r}: a flux over {_axes_label(setup.over)} needs one "
                "other index direction to orient it by."
            )
        rest = where.rest[0]
        if where.cells:
            # From one bounding plane of the cell layer to the other: the layers
            # beside it have no say in which way it faces
            shaped = points.reshape(*zone._ordered_dims(), 3)
            direction = np.diff(shaped, axis=rest).reshape(-1, 3)
        else:
            direction = _rest_direction(zone, points, rest)
    toward = None
    if setup.toward is not None and _needs_vectors(integrands):
        toward = _toward_signs(zone, setup.toward)
    values = {n: nodal_values(n) for n in used if fields[n].nodal}
    totals = [
        np.zeros(
            (mesh.num_stations,)
            if i.kind in ("scalar", "flux")
            else (mesh.num_stations, 3)
        )
        for i in integrands
    ]
    for e in mesh.entries():
        lo, hi = e.start, e.start + e.size
        results = [_term(i, e, fields, values, relative, lo, hi) for i in integrands]
        sign = None
        if direction is not None:
            facing = _dot(
                _reduce(e, e.area), _reduce(e, e.weight[:, None] * direction[e.node])
            )
            sign = np.where(facing < 0, -1.0, 1.0)
        elif toward is not None:
            sign = toward[lo:hi]
        if sign is not None:
            results = [
                (r * (sign if r.ndim == 1 else sign[:, None]))
                if i.kind in _AREA_KINDS
                else r
                for r, i in zip(results, integrands, strict=True)
            ]
        valid = np.ones(e.size, dtype=bool)
        for r in results:
            valid &= np.isfinite(r) if r.ndim == 1 else np.isfinite(r).all(axis=1)
        for total, r in zip(totals, results, strict=True):
            r = np.where(valid if r.ndim == 1 else valid[:, None], r, 0.0)
            _station_add(total, e.station, r)
    return totals, where


def _scalar(
    e: Entries, names: Sequence[str], values: dict[str, FloatArray]
) -> FloatArray:
    """Return the product of the nodal fields *names* at the entries."""
    g = np.ones(len(e.node))
    for n in names:
        g = g * values[n][e.node]
    return g


def _term(
    i: Integrand,
    e: Entries,
    fields: dict[str, Field],
    values: dict[str, FloatArray],
    relative: FloatArray | None,
    lo: int,
    hi: int,
) -> FloatArray:
    """Return integrand *i* over each element of *e*.

    The nodal factors are integrated over the element by its quadrature, and the
    result multiplied by the cell-centered factors: exact for any cell-centered
    value constant over the cell, as a uniform pressure on a warped face.
    """
    nodal = [n for n in i.scalars if fields[n].nodal]
    factor = np.ones(e.size)
    for n in i.scalars:
        if not fields[n].nodal:
            factor = factor * fields[n].values[lo:hi]
    g = _scalar(e, nodal, values)
    cell_vector = None
    if i.vector is not None and not fields[i.vector].nodal:
        cell_vector = fields[i.vector].values[lo:hi]
    if i.kind == "scalar":
        out = _reduce(e, e.weight * g)
    elif i.kind == "flux":
        if cell_vector is None:
            out = _reduce(e, _dot(e.area, values[i.vec][e.node]) * g)
        else:
            out = _dot(_reduce(e, e.area * g[:, None]), cell_vector)
    elif i.kind == "area":
        out = _reduce(e, e.area * g[:, None])
    elif i.kind == "vector":
        if cell_vector is None:
            out = _reduce(e, e.weight[:, None] * values[i.vec][e.node] * g[:, None])
        else:
            out = _reduce(e, e.weight * g)[:, None] * cell_vector
    else:
        assert relative is not None
        if i.kind == "area_moment":
            out = _reduce(e, _cross(relative[e.node], e.area * g[:, None]))
        elif cell_vector is None:
            out = _reduce(
                e,
                _cross(
                    relative[e.node],
                    e.weight[:, None] * values[i.vec][e.node] * g[:, None],
                ),
            )
        else:
            arm = _reduce(e, (e.weight * g)[:, None] * relative[e.node])
            out = _cross(arm, cell_vector)
    return out * (factor if out.ndim == 1 else factor[:, None])


def _per(total: FloatArray, measure: FloatArray) -> FloatArray:
    """Return *total* divided by *measure*, NaN where the measure is 0."""
    m = measure if total.ndim == 1 else measure[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(m != 0, total / np.where(m != 0, m, 1.0), np.nan)


def _axes_label(axes: Sequence[int]) -> str:
    return "".join("ijk"[a] for a in axes)


def _arc_lengths(shaped: FloatArray, axis: int) -> FloatArray:
    """Return the length along index *axis* from the first node, of nodes ``(..., 3)``."""
    steps = np.sqrt((np.diff(shaped, axis=axis) ** 2).sum(axis=-1))
    zero = np.zeros_like(np.take(steps, [0], axis=axis))
    return np.cumsum(np.concatenate([zero, steps], axis=axis), axis=axis)


def _roundings(zone: Zone) -> FloatArray:
    """Return the machine epsilon of each coordinate ``(3,)`` as stored.

    At least that of float64, the precision of the arithmetic.
    """
    from ._geometry import grid_names

    dataset = zone.dataset
    assert dataset is not None
    eps64 = float(np.finfo(np.float64).eps)
    out = np.full(3, eps64)
    for name, axis in zip(grid_names(zone), dataset._grid_axes(), strict=True):
        values = zone.variables[name]._values
        if values is not None and np.issubdtype(values.dtype, np.floating):
            out[axis] = max(eps64, float(np.finfo(values.dtype).eps))
    return out


_NOT_RECTILINEAR = (
    "method='simpson' integrates over a rectilinear grid: straight, orthogonal "
    "lines of the same spacing. Use method='trapezoid'."
)


def _bent(steps: FloatArray, reference: FloatArray, rounding: FloatArray) -> bool:
    """Return whether any of *steps* ``(n, 3)`` is not parallel to *reference*.

    In each plane of two coordinates, the 2x2 minor of a step and the reference
    must be within what the roundings of those two coordinates, *rounding*
    ``(3,)``, can make of it, so the rounding of a third coordinate excuses
    nothing, however the grid is turned.
    """
    norms = np.sqrt(_dot(steps, steps)) * float(np.sqrt(reference @ reference))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        sa, sb, ra, rb = steps[:, a], steps[:, b], reference[a], reference[b]
        minor = np.abs(sa * rb - sb * ra)
        bound = (
            (np.abs(sa) + abs(ra)) * rounding[b]
            + (np.abs(sb) + abs(rb)) * rounding[a]
            + 2.0 * rounding[a] * rounding[b]
            + 1e-9 * norms
        )
        if (minor > bound).any():
            return True
    return False


def _rectilinear(
    shaped: FloatArray, over: Sequence[int], eps: FloatArray
) -> list[FloatArray]:
    """Return the unit direction of each index axis of *over*, of a rectilinear grid.

    The lines of each axis must be straight and parallel, the axes orthogonal, and
    the spacing along each axis the same on all its lines. Every step must point
    along its axis to ``1e-9`` of its own length, and the spacing agree to ``1e-9``
    of the axis's length, plus 4 roundings of the coordinates as stored, *eps*
    ``(3,)`` each, each coordinate allowed only the roundings that project onto
    it, and each step parallel to the longest in every plane of two coordinates
    to what their own roundings allow. A step shorter than 100 times the
    roundings, along it or across it, cannot give a direction, and the grid is
    refused.

    Raises:
        ValueError: If the grid is not rectilinear along *over*, or too fine for its
            stored precision to tell.
    """
    flat = shaped.reshape(-1, 3)
    rounding = 4.0 * eps * np.abs(flat).max(axis=0)  # (3,)
    units, angles = [], []
    for axis in over:
        steps = np.diff(shaped, axis=axis)
        rows = steps.reshape(-1, 3)
        lengths = np.sqrt(_dot(rows, rows))
        unit = rows[np.argmax(lengths)] / lengths.max()
        # the longest line along the axis: its scale, wherever it points
        length = float(
            np.moveaxis(lengths.reshape(steps.shape[:-1]), axis, 0).sum(0).max()
        )
        geometric = 1e-9 * length
        projected = float(np.abs(unit) @ rounding)
        # the uncertainty of a step in any direction, across it included
        uncertain = float(np.sqrt(rounding @ rounding))
        if uncertain > 1e-2 * lengths.min():
            raise ValueError(
                f"method='simpson' cannot tell the grid rectilinear: its steps along "
                f"{_axes_label([axis])} are within 100 roundings of the coordinates "
                "as stored. Use method='trapezoid'."
            )
        across = rows - np.outer(rows @ unit, unit)
        # Each coordinate across the axis is allowed only the roundings that reach
        # it: a large Y cannot excuse a bend in Z. A step rounds by them, and the
        # direction, from the longest step, by them over its length.
        reach = np.abs(np.eye(3) - np.outer(unit, unit)) @ rounding  # (3,)
        allowed = 1e-9 * lengths[:, None] + reach[None, :] * (
            1.0 + lengths[:, None] / lengths.max()
        )
        along = np.moveaxis(steps @ unit, axis, 0)
        along = along.reshape(along.shape[0], -1)
        if (
            (np.abs(across) > allowed).any()
            or _bent(rows, rows[np.argmax(lengths)], rounding)
            or (np.abs(along - along[:, :1]) > geometric + projected).any()
        ):
            raise ValueError(_NOT_RECTILINEAR)
        units.append(unit)
        angles.append(uncertain / lengths.min())
    for i, a in enumerate(units):
        for j in range(i + 1, len(units)):
            if abs(float(a @ units[j])) > 1e-9 + angles[i] + angles[j]:
                raise ValueError(_NOT_RECTILINEAR)
    return units


def _check_apart(zone: Zone, over: Sequence[int], lengths: list[FloatArray]) -> None:
    """Raise if consecutive nodes of a line coincide, which Simpson's rule cannot take.

    Raises:
        ValueError: If the arc length along a line does not grow at every node.
    """
    for axis, length in zip(over, lengths, strict=True):
        if not (np.diff(length, axis=axis) > 0).all():
            raise ValueError(
                f"method='simpson' needs nodes apart along each line; zone "
                f"{zone.title!r} has consecutive nodes at one place along "
                f"{_axes_label([axis])}. Use method='trapezoid'."
            )


def evaluate_simpson(
    zone: Zone,
    integrands: Sequence[Integrand],
    fields: dict[str, Field],
    setup: Setup,
) -> tuple[list[FloatArray], Stations | None]:
    """Return the sums of *integrands* by Simpson's rule, :func:`scipy.integrate.simpson`.

    Along one index direction, the values are integrated over the arc length of each
    line, the sum of its segments; fourth order on straight lines. Over two or three
    directions the grid must be rectilinear, and the values are integrated along
    each direction in turn. NaN values give NaN.

    Raises:
        ValueError: If the zone is not ordered, a value is cell-centered, *toward*
            is given, the grid is not rectilinear over two or three directions, or
            a flux has no area vectors to take.
    """
    from scipy.integrate import simpson

    if zone.zone_type is not ZoneType.ORDERED:
        raise ValueError(
            f"method='simpson' integrates ordered zones; zone {zone.title!r} is "
            f"{zone.zone_type.name}."
        )
    used = {
        n for i in integrands for n in (*i.scalars, *([i.vector] if i.vector else ()))
    }
    if not all(fields[n].nodal for n in used):
        raise ValueError(
            "method='simpson' integrates nodal values; average cell-centered ones to "
            "the nodes first, or use method='trapezoid'."
        )
    if setup.toward is not None:
        raise ValueError(
            "method='simpson' takes no toward=; the normals follow the grid."
        )
    dims = zone._ordered_dims()
    points = grid_points(zone)
    shaped = points.reshape(*dims, 3)
    over = (
        setup.over
        if setup.over is not None
        else tuple(a for a in range(3) if dims[a] > 1)
    )
    where = None if setup.over is None else stations(zone, over, cells=False)
    _require_surfaces(zone, integrands, setup, _codim1(zone, len(over)))
    if not over:  # a single node: nothing to integrate over
        return [
            np.zeros(1) if i.kind in ("scalar", "flux") else np.zeros((1, 3))
            for i in integrands
        ], where
    dimension = len(over)
    codim1 = _codim1(zone, dimension)
    if dimension == 1:
        lengths = [_arc_lengths(shaped, over[0])]
        _check_apart(zone, over, lengths)
        tangent = np.gradient(shaped, axis=over[0]).reshape(-1, 3)
        normal = None
        if codim1:
            plane = _plane(zone)
            normal = np.zeros_like(tangent)
            normal[:, plane[0]] = tangent[:, plane[1]]
            normal[:, plane[1]] = -tangent[:, plane[0]]
            size = np.sqrt(_dot(normal, normal))
            normal = np.divide(
                normal,
                size[:, None],
                out=np.zeros_like(normal),
                where=size[:, None] > 0,
            )
    else:
        lengths = [_arc_lengths(shaped, a) for a in over]
        _check_apart(zone, over, lengths)
        # the directions checked, of the longest steps, not of the first ones
        units = _rectilinear(shaped, over, _roundings(zone))
        normal = None
        if codim1:
            normal = np.broadcast_to(np.cross(units[0], units[1]), points.shape)
    if _needs_vectors(integrands):
        if normal is None:
            raise ValueError(
                f"Zone {zone.title!r}: fluxes need cells of one dimension less than "
                "the grid, surfaces in a 3-D grid or curves in a 2-D one."
            )
        if where is not None:
            if len(where.rest) != 1:
                raise ValueError(
                    f"Zone {zone.title!r}: a flux over {_axes_label(over)} needs one "
                    "other index direction to orient it by."
                )
            direction = _rest_direction(zone, points, where.rest[0])
            normal = normal * np.where(_dot(normal, direction) < 0, -1.0, 1.0)[:, None]
    out = []
    for i in integrands:
        g = np.ones(len(points))
        for n in i.scalars:
            g = g * fields[n].values
        if i.kind == "flux":
            assert normal is not None and i.vector is not None
            g = g * _dot(fields[i.vector].values, normal)
        elif i.kind != "scalar":
            raise ValueError(
                f"method='simpson' does not integrate {i.kind} integrands."
            )
        g = g.reshape(dims)
        # The last axis first, so the others keep their place
        for axis, length in sorted(zip(over, lengths, strict=True), reverse=True):
            for done in sorted((a for a in over if a > axis), reverse=True):
                length = np.take(length, 0, axis=done)
            g = simpson(g, x=length, axis=axis)
        out.append(np.asarray(g, dtype=np.float64).reshape(-1))
    return out, where


# --------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------

FieldSpec = Callable[["Zone"], Field]
Combine = Callable[[list[FloatArray]], dict[str, FloatArray]]


def scalar_field(name: str, offset: float = 0.0) -> FieldSpec:
    """Return the values of the variable *name* in a zone, minus *offset*."""

    def get(zone: Zone) -> Field:
        var = zone.variables[name]
        if var._values is None:
            raise ValueError(f"Variable {name!r} is passive in zone {zone.title!r}.")
        values = var._values.reshape(-1).astype(np.float64)
        if offset:
            values = values - offset
        return Field(values, var._location is ValueLocation.NODAL)

    return get


def vector_field(components: Sequence[tuple[int, str]]) -> FieldSpec:
    """Return the vector of the variables *components*, ``(axis, name)``, in a zone."""

    def get(zone: Zone) -> Field:
        parts = [scalar_field(name)(zone) for _, name in components]
        if len({p.nodal for p in parts}) > 1:
            raise ValueError(
                f"The components {[n for _, n in components]} of a vector are at "
                f"different locations in zone {zone.title!r}."
            )
        values = np.zeros((len(parts[0].values), 3))
        for (axis, _), part in zip(components, parts, strict=True):
            values[:, axis] = part.values
        return Field(values, parts[0].nodal)

    return get


def parse_over(over: str | None) -> tuple[int, ...] | None:
    """Return the axes of *over*, as ``"j"`` or ``"jk"``, ascending.

    Raises:
        TypeError: If *over* is not a string.
        ValueError: If it names other than distinct axes of ``"ijk"``.
    """
    if over is None:
        return None
    if not isinstance(over, str) or not over:
        raise TypeError(
            f"over takes index axes as a string, as 'j' or 'jk', not {over!r}."
        )
    letters = over.lower()
    if set(letters) - set("ijk") or len(set(letters)) != len(letters):
        raise ValueError(
            f"over takes distinct index axes of 'i', 'j' and 'k', not {over!r}."
        )
    return tuple(sorted("ijk".index(c) for c in letters))


def _check_over(zone: Zone, over: tuple[int, ...]) -> None:
    if zone.zone_type is not ZoneType.ORDERED:
        raise ValueError(
            f"over integrates ordered zones along index axes; zone {zone.title!r} is "
            f"{zone.zone_type.name}."
        )
    dims = zone._ordered_dims()
    flat = [a for a in over if dims[a] < 2]
    if flat:
        raise ValueError(
            f"Zone {zone.title!r} has dimensions {dims}: over={_axes_label(over)!r} "
            f"takes axes of more than one node."
        )
    if all(a in over for a in range(3) if dims[a] > 1):
        raise ValueError(
            f"over={_axes_label(over)!r} covers every axis of zone {zone.title!r}; "
            "leave over out to integrate the whole zone."
        )


def _dimension(zone: Zone, over: tuple[int, ...] | None) -> int:
    if over is not None:
        return len(over)
    conn = zone._conn
    if isinstance(conn, SectionMaps):
        from ._elements import CELL_SHAPE_DIMENSION

        dims = {CELL_SHAPE_DIMENSION[s] for s in conn.section_shapes}
        if len(dims) > 1:
            raise ValueError(
                f"Zone {zone.title!r} has cells of dimensions {sorted(dims)}; integrals "
                "take cells of one dimension."
            )
    return zone.cell_dimension


def measure_name(dataset: Dataset, zones: Any, over: str | None) -> str:
    """Return ``"length"``, ``"area"`` or ``"volume"``, the measure of the first zone."""
    indices = dataset._zone_indices(zones)
    if not indices:
        return "integral"
    try:
        dimension = _dimension(dataset._zones[indices[0]], parse_over(over))
    except ValueError:
        return "integral"  # run() raises with the reason
    return _MEASURE_NAMES.get(dimension, "integral")


def run(
    dataset: Dataset,
    zones: Any,
    integrands: Sequence[Integrand],
    specs: dict[str, FieldSpec],
    combine: Combine,
    *,
    title: str,
    over: str | None = None,
    method: str = "trapezoid",
    toward: Any = None,
    origin: FloatArray | None = None,
    surfaces: bool = False,
) -> dict[str, float] | Dataset:
    """Integrate *integrands* over *zones*, and combine the sums into results.

    Returns:
        The results of static zones as ``{name: value}``; a dataset of the results
        at each solution time when some zones are transient, or of the results at
        each station of *over*.

    Raises:
        ValueError: If no zone is selected, *method* is unknown, the zones have no
            grid or cells of different dimensions, or *over* or *toward* do not
            fit them.
    """
    from ._zone import Zone as ZoneClass

    if method not in ("trapezoid", "simpson"):
        raise ValueError(f"method is 'trapezoid' or 'simpson', not {method!r}.")
    axes = parse_over(over)
    indices = dataset._zone_indices(zones)
    if not indices:
        raise ValueError("No zones are selected.")
    picked = [dataset._zones[i] for i in indices]
    from ._geometry import grid_names

    grid_names(picked[0])  # raises without a grid
    volumes = None
    if toward is not None:
        if axes is not None:
            raise ValueError(
                "toward= orients whole zones; a flux over= faces the next station."
            )
        if isinstance(toward, ZoneClass):
            volumes = [toward]
        elif isinstance(toward, (list, tuple)) and all(
            isinstance(t, ZoneClass) for t in toward
        ):
            volumes = list(toward)
        else:
            volumes = [dataset._zones[i] for i in dataset._zone_indices(toward)]
        for volume in volumes:
            volume._require_connectivity()
    dimensions = set()
    for zone in picked:
        zone._require_connectivity()
        if axes is not None:
            _check_over(zone, axes)
        dimensions.add(_dimension(zone, axes))
    if len(dimensions) > 1:
        raise ValueError(
            f"The zones have cells of dimensions {sorted(dimensions)}; integrate zones "
            "of one dimension at a time."
        )
    if max(dimensions) > len(dataset.grid):
        raise ValueError(
            f"The zones have {max(dimensions)}-D cells in a grid of "
            f"{len(dataset.grid)} coordinates, {dataset.grid}; set the grid with "
            "Dataset.set_grid()."
        )
    if volumes is not None:
        poly = [z.title for z in picked if isinstance(z._conn, FaceMap)]
        if poly:
            raise ValueError(
                f"toward= turns cells of triangles, quadrilaterals or segments; the "
                f"polygon zones {poly} keep the direction of their faces."
            )
    evaluator = evaluate_simpson if method == "simpson" else evaluate
    if surfaces and volumes is not None:
        dimension = dimensions.pop()
        for volume in volumes:
            if volume.cell_dimension != dimension + 1:
                raise ValueError(
                    f"toward: zone {volume.title!r} has {volume.cell_dimension}-D cells; "
                    f"the {dimension}-D cells integrated turn into zones of "
                    f"{dimension + 1}-D cells."
                )
    origin3 = np.zeros(3) if origin is None else origin
    # Zones along over= are each a zone of the result, of their own time
    times = [] if axes is not None else _output_times(picked)
    static_volumes: list[Zone] = []
    volumes_by_time: dict[float, list[Zone]] = {}
    for volume in volumes or ():
        if volume.strand_id == 0:
            static_volumes.append(volume)
        else:
            volumes_by_time.setdefault(volume.solution_time, []).append(volume)

    def turned(zone: Zone, time: float | None) -> list[Zone] | None:
        """Return the volumes *zone* turns into: static, and those at *time*.

        Raises:
            ValueError: If there is none.
        """
        if volumes is None:
            return None
        at = static_volumes + ([] if time is None else volumes_by_time.get(time, []))
        if not at:
            raise ValueError(
                f"toward: no volume zone is static or at the solution time "
                f"{time} of zone {zone.title!r}."
            )
        return at

    # Each part is (zone, time or None for every time, sums, stations)
    parts: list[tuple[Zone, float | None, list[FloatArray], Stations | None]] = []
    for zone in picked:
        fields = {name: spec(zone) for name, spec in specs.items()}

        def run_at(
            time: float | None, fields: dict[str, Field] = fields, zone: Zone = zone
        ) -> tuple[list[FloatArray], Stations | None]:
            setup = Setup(axes, turned(zone, time), origin3, surfaces)
            return evaluator(zone, integrands, fields, setup)

        if zone.strand_id != 0:
            sums, where = run_at(zone.solution_time)
            parts.append((zone, zone.solution_time, sums, where))
        elif volumes is None or not volumes_by_time:
            # Static volumes or none: the same at every time
            sums, where = run_at(None)
            parts.append((zone, None, sums, where))
        elif times:
            # Transient volumes turn a static surface differently at each time
            done: dict[tuple[int, ...], list[FloatArray]] = {}
            for time in times:
                key = tuple(id(v) for v in volumes_by_time.get(time, []))
                if key not in done:
                    done[key] = run_at(time)[0]
                parts.append((zone, time, done[key], None))
        elif len(volumes_by_time) == 1:
            sums, where = run_at(next(iter(volumes_by_time)))
            parts.append((zone, None, sums, where))
        else:
            raise ValueError(
                f"toward: the static zone {zone.title!r} turns into volumes at the "
                f"solution times {sorted(volumes_by_time)}, but no zone integrated "
                "is at one of them to say which; select the transient surfaces too, "
                "or volumes of one time."
            )
    if axes is not None:
        return _station_dataset(
            dataset,
            [(z, sums, where) for z, _, sums, where in parts],
            combine,
            axes,
            title,
        )
    if len(times) <= 1:  # static, or one time: no series
        totals = [
            np.sum([sums[i] for _, _, sums, _ in parts], axis=0)
            for i in range(len(integrands))
        ]
        return {k: float(v[0]) for k, v in combine(totals).items()}
    # One pass: parts of every time once, the others into their time
    every = [np.zeros_like(x) for x in parts[0][2]]
    at: dict[float, list[FloatArray]] = {
        t: [np.zeros_like(x) for x in parts[0][2]] for t in times
    }
    for _, time, sums, _ in parts:
        target = every if time is None else at[time]
        for total, part in zip(target, sums, strict=True):
            total += part
    columns: dict[str, list[float]] = {}
    for t in times:
        totals = [a + b for a, b in zip(at[t], every, strict=True)]
        for k, v in combine(totals).items():
            columns.setdefault(k, []).append(float(v[0]))
    from ._dataset import Dataset as DatasetClass

    out = DatasetClass(title=title)
    time_name = "time" if "t" in columns else "t"
    out.create_ordered_zone(
        title=title,
        data={
            time_name: np.array(times),
            **{k: np.array(v) for k, v in columns.items()},
        },
    )
    out.set_grid(x=time_name)
    return out


def _output_times(picked: list[Zone]) -> list[float]:
    """Return the solution times of the transient zones of *picked*, ascending.

    Raises:
        ValueError: If the strands are not all at the same times; the message names
            a few of the strands and times missing, not all of them.
    """
    by_strand: dict[int, set[float]] = {}
    for zone in picked:
        if zone.strand_id != 0:
            by_strand.setdefault(zone.strand_id, set()).add(zone.solution_time)
    times = set().union(*by_strand.values()) if by_strand else set()
    short = [
        strand for strand, present in by_strand.items() if len(present) < len(times)
    ]
    if short:
        shown = 3
        detail = "; ".join(
            f"strand {strand} has no zone at t = "
            f"{sorted(times - by_strand[strand])[:shown]}"
            + (" and others" if len(times) - len(by_strand[strand]) > shown else "")
            for strand in sorted(short)[:shown]
        )
        more = f" ({len(short)} strands in all)" if len(short) > shown else ""
        raise ValueError(
            f"The strands are at different times, so the times would sum different "
            f"surfaces: {detail}{more}. Select zones of the same times."
        )
    return sorted(times)


def _station_dataset(
    dataset: Dataset,
    per_zone: list[tuple[Zone, list[FloatArray], Stations | None]],
    combine: Combine,
    axes: tuple[int, ...],
    title: str,
) -> Dataset:
    """Return a dataset of a zone of the results at the stations of each zone.

    A result named as a grid variable, which holds the centroids of the stations,
    is named with ``_`` and *title* appended, ``x_integral``.
    """
    from ._dataset import Dataset as DatasetClass

    grid = dataset.grid
    plane = dataset._grid_axes()
    out = DatasetClass(title=dataset.title)
    for zone, sums, where in per_zone:
        assert where is not None
        points = grid_points(zone)
        mesh = ordered_mesh(zone, points, axes, cells=False)
        # Each station is measured from its first node, so a coordinate constant
        # along it is kept exactly, however far from the origin
        first = points.reshape(*zone._ordered_dims(), 3)[
            tuple(slice(0, 1) if a in axes else slice(None) for a in range(3))
        ].reshape(-1, 3)

        def local(
            e: Entries, p: FloatArray = points, r: FloatArray = first
        ) -> FloatArray:
            at = 0 if e.station is None else e.station[e.element - e.start]
            return p[e.node] - r[at]

        size, moment, corners, hits = station_sums(
            mesh,
            [
                lambda e: e.weight,
                lambda e: e.weight[:, None] * local(e),
                local,
                lambda e: np.ones(len(e.node)),
            ],
        )
        # A station of no length or area is placed at the mean of its corners
        centre = first + np.where(
            size[:, None] > 0, _per(moment, size), _per(corners, hits)
        )
        node_shape = stations(zone, axes, cells=False).shape
        data: dict[str, npt.NDArray[Any]] = {
            name: centre[:, axis].reshape(node_shape)
            for name, axis in zip(grid, plane, strict=True)
        }
        values = combine(sums)
        shape = where.shape
        locations = {}
        for k, v in values.items():
            name = f"{k}_{title}" if k in grid else k
            data[name] = v.reshape(shape)
            if where.cells:
                locations[name] = "cell_centered"
        out.create_ordered_zone(
            title=zone.title,
            data=data,
            locations=locations,
            solution_time=zone.solution_time,
            strand_id=zone.strand_id,
        )
    out.set_grid(**{"xyz"[axis]: name for name, axis in zip(grid, plane, strict=True)})
    return out
