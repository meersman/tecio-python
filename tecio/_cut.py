"""Geometry of slices and isosurfaces: cut the cells of a zone and chain the pieces.

A plane ``A x + B y + C z + D = 0`` is a value ``f`` at every node. A node is on
the positive side when ``f >= 0``, so a node on the plane counts as positive and a
cell is cut only when its nodes take both sides. A zone with nodes on the plane
and the others all on its positive side has ``f`` turned around first, so a plane
on its boundary cuts it whichever side the zone is on. An edge between nodes of both
sides is cut at ``w = f(p) / (f(p) - f(q))``; a node on the plane is the point
itself. Points are keyed by the edge or node they come from, so cells that share
an edge share the point, and a slice has no holes where its zone has none.

Every cut is linear interpolation along the edges of the cells, kept as a sparse
matrix ``W`` from the nodes of the zone to the points of the slice. A value of the
zone is ``W @ values`` on the slice, the same matrix for every variable and for
every time of a grid that does not move. A second cut multiplies the matrices.

Cells are cut by their faces: a face crossed by the plane gives a segment between
the points on two of its edges, and the segments of a volume cell close into a
ring, the polygon of the cell on the plane. Surface cells give segments and line
cells give points. Classic and FEMIXED cells are handled as bricks,
quadrilaterals and bars with repeated nodes, which give zero-length segments that
are dropped. Polyhedra and polygons are cut through their faces.

An isosurface is the same cut of a field: ``f`` is the value of a variable less
the level, and a node at the level counts as above it. No face lies in a
field's level: points are keyed by their edge, so the cells close into rings as
the surface just below the level would, and points at a node merge after, as do
points next to each other in a ring, on edges with a node in common, both a
rounding from that node in each coordinate and, on an edge only a few
roundings long, nearly at it by weight. A face of a classic cell, cut once
for each of its two cells, crossed four times pairs its crossings by sign, each
run of nodes below the level cut off, the same from both cells. A face or
polygon of a poly zone is cut once: convex, it pairs them so too; concave, it
is cut into triangles of its nodes first and they are cut, so its contour stays
inside it, each coordinate by the extent of the face's cells, or of the
polygon, none of a polygon's less than the lesser of its other two. A cell with a node that
is not finite is not cut. The rings of an isosurface are not flat: those of
five points or more are fanned into triangles about a point added at their
middle, unless they do not wind once about it seen along their normal, as a
concave ring may not, when they are cut into triangles of their own points;
quadrilaterals split across their shorter diagonal unless it lies outside them.
A ring of a concave poly cell, whose middle or diagonals may be outside the
cell, is cut into triangles of its points wholly inside the cell, to within the
rounding of each coordinate and the warp of each face, each along the way it is
measured, or left out with a warning. Normals are taken from a ring's own first
point, so a mesh far from the origin is cut as one near it. The triangles of a
ring turn together to face the way the field grows at their points, along the
edges they are on, or where they are all at nodes along the edges the ring is
cut on. A layer of nodes at the level between cells below it on both sides is a
ring of each: two sheets, facing apart. An ordered piece, cut only where all
its lines cross from the same side, keeps at each point the edge it was cut on,
though the point is at a node.
"""

from __future__ import annotations

import hashlib
import itertools
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csgraph

from ._constants import FeCellShape, ZoneType
from ._elements import _BRICK_FACES

if TYPE_CHECKING:
    from ._zone import Zone

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]

# Corners of each cell as a brick, quadrilateral or bar, repeating nodes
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
    ZoneType.FELINESEG: (0, 1),
    ZoneType.FETRIANGLE: (0, 1, 2, 2),
    ZoneType.FEQUADRILATERAL: (0, 1, 2, 3),
    ZoneType.FETETRAHEDRON: (0, 1, 2, 2, 3, 3, 3, 3),
    ZoneType.FEBRICK: (0, 1, 2, 3, 4, 5, 6, 7),
}
_WIDTH_DIMENSION = {2: 1, 4: 2, 8: 3}
_CHUNK = 2**20


# ======================================================================================
# Zones as nodes and cells
# ======================================================================================


def var_position(zone: Zone, name: str) -> int:
    """Return the position of variable *name* in a zone of a dataset.

    Raises:
        ValueError: If the zone is in no dataset.
    """
    dataset = zone.dataset
    if dataset is None:
        raise ValueError(f"Zone {zone.title!r} is in no dataset.")
    return dataset._var_pos[name]


@dataclass
class Source:
    """The nodes and cells of one zone, as a slice or a probe needs them.

    Node and cell indices follow the arrays of the zone raveled in Fortran order,
    as a file stores them.
    """

    zone: Zone
    grid: tuple[npt.NDArray[Any], ...]  # raveled grid arrays, as stored
    dimension: int  # cell dimension
    dims: tuple[int, ...] | None = None  # natural dimensions of an ordered zone
    num_nodes: int = 0
    _precision: FloatArray | None = None
    _arithmetic: FloatArray | None = None

    @property
    def precision(self) -> FloatArray:
        """The rounding of each grid variable at its largest magnitude.

        A float32 wall at y = 0.07 is 3e-10 off that plane, a float32 wall at
        x = 1e6 is that far off in x only.
        """
        if self._precision is None:
            self._precision = np.array([_rounding(g) for g in self.grid])
        return self._precision

    def on_plane(self, normal: Sequence[float], offset: float) -> float:
        """Return how far from a plane a node may be and still be on it."""
        return _on_plane(self.precision, normal, offset)

    @property
    def arithmetic(self) -> FloatArray:
        """The rounding of float64 arithmetic on each grid variable, at its largest.

        A node is on a plane within this, by the rounding of computing where it
        is from the plane, not of how its coordinates are stored.
        """
        if self._arithmetic is None:
            self._arithmetic = np.array([_rounding64(g) for g in self.grid])
        return self._arithmetic

    @property
    def is_poly(self) -> bool:
        """Whether the cells are polygons or polyhedra, given by faces."""
        return self.zone.zone_type in (ZoneType.FEPOLYGON, ZoneType.FEPOLYHEDRON)

    def plane(self, normal: Sequence[float], offset: float) -> FloatArray:
        """Return ``normal . x + offset`` at every node, in float64."""
        f = np.full(self.num_nodes, float(offset))
        for coefficient, values in zip(normal, self.grid, strict=True):
            if coefficient:
                f += np.multiply(values, float(coefficient), dtype=np.float64)
        return f

    def coords(self) -> FloatArray:
        """Return the node coordinates ``(num_nodes, d)`` in float64."""
        return np.column_stack([np.asarray(g, dtype=np.float64) for g in self.grid])

    def blocks(self) -> Iterator[tuple[IntArray, IntArray]]:
        """Yield the cells in chunks, as ``(corners, cell ids)``.

        Corners are those of a brick, quadrilateral or bar, nodes repeated for other
        shapes. Polygonal zones have no fixed corners: use their faces.

        Raises:
            ValueError: For a polygonal zone.
        """
        zone = self.zone
        kind = zone.zone_type
        if kind is ZoneType.ORDERED:
            dims = self.dims or ()
            cell_dims = tuple(n - 1 for n in dims)
            total = int(np.prod(cell_dims))
            for lo in range(0, total, _CHUNK):
                ids = np.arange(lo, min(lo + _CHUNK, total), dtype=np.int64)
                index = np.unravel_index(ids, cell_dims, order="F")
                yield _ordered_corners(dims, index), ids
        elif kind in _CLASSIC:
            nodes = np.asarray(zone.node_map, dtype=np.int64)
            columns = list(_CLASSIC[kind])
            for lo in range(0, len(nodes), _CHUNK):
                ids = np.arange(lo, min(lo + _CHUNK, len(nodes)), dtype=np.int64)
                yield nodes[lo : lo + _CHUNK][:, columns], ids
        elif kind is ZoneType.FEMIXED:
            offset = 0
            for shape, maps in zip(
                zone.section_shapes or (), zone.node_maps or (), strict=True
            ):
                maps = np.asarray(maps, dtype=np.int64)
                columns = list(_AS_CORNERS[FeCellShape(shape)])
                for lo in range(0, len(maps), _CHUNK):
                    part = maps[lo : lo + _CHUNK]
                    ids = np.arange(len(part), dtype=np.int64) + offset + lo
                    yield part[:, columns], ids
                offset += len(maps)
        else:
            raise ValueError(f"Zone {zone.title!r} has no corner cells.")

    def faces(self) -> tuple[IntArray, IntArray, IntArray, IntArray]:
        """Return the faces of a poly zone: offsets, nodes, left and right cells."""
        zone = self.zone
        nodes = np.asarray(zone.face_nodes, dtype=np.int64)
        counts = zone.face_node_counts
        counts = (
            np.full(len(nodes) // 2, 2, dtype=np.int64)
            if counts is None
            else np.asarray(counts, dtype=np.int64)
        )
        offsets = np.concatenate([[0], np.cumsum(counts)])
        left = np.asarray(zone.face_left_elements, dtype=np.int64)
        right = np.asarray(zone.face_right_elements, dtype=np.int64)
        return offsets, nodes, left, right


def source_of(zone: Zone, grid: Sequence[str]) -> Source:
    """Return the nodes and cells of *zone* on the grid variables *grid*.

    Raises:
        ValueError: If a grid variable is passive in the zone, or the zone has no
            connectivity.
    """
    arrays = []
    for name in grid:
        values = zone._vars[var_position(zone, name)]._values
        if values is None:
            raise ValueError(
                f"Grid variable {name!r} is passive in zone {zone.title!r}."
            )
        arrays.append(np.ravel(values, order="F"))
    dims = None
    if zone.zone_type is ZoneType.ORDERED:
        dims = tuple(n for n in zone.dimensions if n > 1) or (1,)
        dimension = 0 if dims == (1,) else len(dims)
    else:
        dimension = zone.cell_dimension
    return Source(zone, tuple(arrays), dimension, dims, len(arrays[0]))


def _ordered_corners(dims: tuple[int, ...], index: tuple[IntArray, ...]) -> IntArray:
    """Return the corner nodes of ordered cells, as a brick, quadrilateral or bar."""
    strides = np.cumprod((1, *dims[:-1]))
    if len(dims) == 3:
        offsets = (
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        )
    elif len(dims) == 2:
        offsets = ((0, 0), (1, 0), (1, 1), (0, 1))
    else:
        offsets = ((0,), (1,))
    base = sum(
        np.asarray(i, dtype=np.int64) * s for i, s in zip(index, strides, strict=True)
    )
    shift = np.array([
        sum(o * s for o, s in zip(off, strides, strict=True)) for off in offsets
    ])
    return np.asarray(base, dtype=np.int64)[:, None] + shift[None, :]


def ordered_cells(dims: tuple[int, ...]) -> IntArray:
    """Return every cell of ordered *dims* as corners, in Fortran cell order."""
    cell_dims = tuple(n - 1 for n in dims)
    index = np.unravel_index(np.arange(int(np.prod(cell_dims))), cell_dims, order="F")
    return _ordered_corners(dims, index)


def crossed_cells(
    src: Source,
    positive: npt.NDArray[np.bool_],
    on: npt.NDArray[np.bool_] | None = None,
    need: int = 0,
) -> tuple[IntArray, IntArray, IntArray, IntArray]:
    """Return the corners and ids of the cells with nodes on both sides.

    With *on*, also the cells on the positive side with *need* or more corners
    on the plane, which may hold a face in it, from the same pass.

    Returns:
        The corners and ids of the crossed cells, and of those on the plane.
    """
    width = {3: 8, 2: 4}.get(src.dimension, 2)
    none = np.zeros((0, width), dtype=np.int64), np.zeros(0, dtype=np.int64)
    if src.zone.zone_type is ZoneType.ORDERED and src.dims is not None:
        dims = src.dims
        side = positive.reshape(dims, order="F")
        at = None if on is None else on.reshape(dims, order="F")
        cell_dims = tuple(n - 1 for n in dims)
        any_side = np.zeros(cell_dims, dtype=bool)
        all_side = np.ones(cell_dims, dtype=bool)
        count = np.zeros(cell_dims, dtype=np.int8) if at is not None else None
        for corner in np.ndindex(*(2,) * len(dims)):
            window = tuple(
                slice(c, c + n) for c, n in zip(corner, cell_dims, strict=True)
            )
            any_side |= side[window]
            all_side &= side[window]
            if count is not None and at is not None:
                count += at[window]
        out = []
        masks = [any_side & ~all_side]
        if count is not None:
            # A face inside the index range has a cell on either side: only a
            # cell at its edge can hold a face of the boundary
            edge = np.zeros(cell_dims, dtype=bool)
            for axis, size in enumerate(cell_dims):
                first = [slice(None)] * len(cell_dims)
                first[axis] = slice(0, 1)
                edge[tuple(first)] = True
                first[axis] = slice(size - 1, size)
                edge[tuple(first)] = True
            masks.append(all_side & (count >= need) & edge)
        for mask in masks:
            index = np.nonzero(mask)
            ids = np.ravel_multi_index(index, cell_dims, order="F").astype(np.int64)
            order = np.argsort(ids)
            index = tuple(i[order] for i in index)
            out += [_ordered_corners(dims, index), ids[order]]
        if count is None:
            out += list(none)
        return out[0], out[1], out[2], out[3]
    picked: list[list[IntArray]] = [[], [], [], []]
    for corners, ids in src.blocks():
        side = positive[corners]
        everywhere = side.all(axis=1)
        cut = side.any(axis=1) & ~everywhere
        picked[0].append(corners[cut])
        picked[1].append(ids[cut])
        if on is not None:
            quiet = everywhere & (on[corners].sum(axis=1) >= need)
            picked[2].append(corners[quiet])
            picked[3].append(ids[quiet])
    for k, empty in zip(range(4), (*none, *none), strict=True):
        picked[k] = picked[k] or [empty]
    a, b, c, d = (np.concatenate(p) for p in picked)
    return a, b, c, d


# ======================================================================================
# Cutting
# ======================================================================================


@dataclass
class Piece:
    """What a plane leaves of one zone, or of an earlier piece.

    ``weights`` gives the points from the nodes of the zone. Cells are rings of
    point indices, segments or single points, each with the cell of the zone it
    came from, -1 when it has none. An ordered piece has ``dims`` instead, its
    points in Fortran order.
    """

    weights: sparse.csr_array
    coords: FloatArray
    dimension: int
    cells: list[tuple[IntArray, IntArray]] = field(default_factory=list)
    dims: tuple[int, ...] | None = None
    polygons: bool = False  # from polyhedra, kept as polygons
    digest: str = ""  # which edges and cells the points and cells come from
    precision: FloatArray | None = None  # rounding of each grid variable
    up: FloatArray | None = (
        None  # the way a cut field grows, at an ordered piece's points
    )

    def __post_init__(self) -> None:
        self.weights = clean(self.weights)
        if not self.digest:
            parts: list[Any] = [
                self.dimension,
                self.weights.indptr,
                self.weights.indices,
            ]
            for corners, owners in self.cells:
                parts += [corners, owners]
            self.digest = digest(*parts)

    def on_plane(self, normal: Sequence[float], offset: float) -> float:
        """Return how far from a plane a point may be and be on it.

        By the rounding of the zone it is cut from, or of its own coordinates,
        along the normal.
        """
        own = np.array([_rounding(c) for c in self.coords.T])
        if self.precision is not None and len(self.precision) == len(own):
            own = np.maximum(own, self.precision)
        return _on_plane(own, normal, offset)

    @property
    def num_points(self) -> int:
        """Number of points."""
        return int(self.coords.shape[0])

    def fe_cells(self) -> list[tuple[IntArray, IntArray]]:
        """Return the cells, those of an ordered piece made explicit."""
        if self.dims is None:
            return self.cells
        if self.dims == (1,) or self.dimension == 0:
            ids = np.arange(self.num_points, dtype=np.int64)
            return [(ids[:, None], np.full(len(ids), -1, dtype=np.int64))]
        corners = ordered_cells(self.dims)
        return [(corners, np.full(len(corners), -1, dtype=np.int64))]


def clean(weights: Any) -> sparse.csr_array:
    """Return *weights* as a CSR array without explicit zeros.

    A weight of zero must not take its node's value at all: ``0 * nan`` is NaN,
    so a node on the plane would take the NaN of the node across the cell.
    """
    out = sparse.csr_array(weights)
    out.sum_duplicates()
    out.eliminate_zeros()
    return out


def digest(*parts: Any) -> str:
    """Return a short hash of arrays and values, to tell cuts apart."""
    h = hashlib.blake2b(digest_size=12)
    for part in parts:
        if isinstance(part, np.ndarray):
            h.update(str((part.dtype.str, part.shape)).encode())
            h.update(np.ascontiguousarray(part).tobytes())
        else:
            h.update(repr(part).encode())
        h.update(b"|")
    return h.hexdigest()


def _edge_keys(
    u: IntArray, v: IntArray, f: FloatArray, n: int, by_edge: bool = False
) -> IntArray:
    """Return the key of the point where the plane cuts each edge ``u``-``v``.

    A node on the plane is its own point, keyed by its index. Other points are
    keyed by their edge, the same for both directions, and with *by_edge* all
    are: a field's cells then close into rings as just below the level, and
    points at a node are merged after, see :func:`_at_nodes`.
    """
    low = np.minimum(u, v)
    high = np.maximum(u, v)
    if by_edge:
        return n + low * n + high
    on_u = f[u] == 0.0
    on_v = f[v] == 0.0
    return np.where(on_u, u, np.where(on_v, v, n + low * n + high))


def _cut_rings(
    rings: IntArray,
    owner: IntArray,
    positive: npt.NDArray[np.bool_],
    f: FloatArray,
    n: int,
    by_edge: bool = False,
) -> tuple[IntArray, IntArray]:
    """Cut closed rings of nodes, faces or polygons, into segments of point keys.

    A ring crossed twice gives one segment. One crossed four or more times, a
    warped quadrilateral or a concave polygon, pairs each crossing to the negative
    side with the next one back.

    Returns:
        The segments ``(s, 2)`` as point keys, and the owner of each.
    """
    if not len(rings):
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    width = rings.shape[1]
    side = positive[rings]
    cross = side != np.roll(side, -1, axis=1)
    counts = cross.sum(axis=1)
    segments, owners = [], []
    for count in np.unique(counts[counts > 0]):
        rows = np.flatnonzero(counts == count)
        positions = np.nonzero(cross[rows])[1].reshape(len(rows), int(count))
        leaving = side[rows, positions[:, 0]]  # first crossing leaves the positive side
        positions = np.where(
            leaving[:, None], positions, np.roll(positions, -1, axis=1)
        )
        u = np.take_along_axis(rings[rows], positions, axis=1)
        v = np.take_along_axis(rings[rows], (positions + 1) % width, axis=1)
        keys = _edge_keys(u, v, f, n, by_edge)
        segments.append(keys.reshape(-1, 2))
        owners.append(np.repeat(owner[rows], int(count) // 2))
    if not segments:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(segments), np.concatenate(owners)


def _points(keys: IntArray, f: FloatArray, n: int) -> tuple[IntArray, sparse.csr_array]:
    """Return the point index of each key, and the weights of the points.

    Returns:
        The index of each key among the points, shaped as *keys*, and the
        weights ``(points, n)``.
    """
    unique, inverse = np.unique(keys, return_inverse=True)
    node = unique < n
    edge = np.where(node, 0, unique - n)
    p = np.where(node, unique, edge // max(n, 1))
    q = np.where(node, unique, edge % max(n, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(node, 0.0, f[p] / (f[p] - f[q]))
    rows = np.arange(len(unique))
    weights = sparse.csr_array(
        (
            np.concatenate([1.0 - w, w]),
            (np.concatenate([rows, rows]), np.concatenate([p, q])),
        ),
        shape=(len(unique), n),
    )
    return inverse.reshape(keys.shape).astype(np.int64), weights


def _drop_zero_length(
    segments: IntArray, owners: IntArray
) -> tuple[IntArray, IntArray]:
    keep = segments[:, 0] != segments[:, 1]
    return segments[keep], owners[keep]


class Within:
    """What a cut returns for a zone or piece that lies in the plane."""


WITHIN = Within()


class Touch:
    """What a cut returns for a zone the plane only touches, at nodes or an edge."""


TOUCH = Touch()
_ROUNDINGS = 4.0  # roundings of a coordinate a point may be off a plane on it


def _rounding(values: npt.NDArray[Any]) -> float:
    """Return a few roundings of *values* at their largest magnitude, 0 if exact."""
    if not len(values) or not np.issubdtype(values.dtype, np.floating):
        return 0.0
    eps = float(np.finfo(values.dtype).eps)
    return _ROUNDINGS * eps * float(np.max(np.abs(values)))


def _rounding64(values: npt.NDArray[Any]) -> float:
    """Return a few roundings of float64 at the largest magnitude of *values*."""
    if not len(values):
        return 0.0
    eps = float(np.finfo(np.float64).eps)
    return _ROUNDINGS * eps * float(np.max(np.abs(values)))


def _on_plane(precision: FloatArray, normal: Sequence[float], offset: float) -> float:
    """Return how far from a plane is on it, for coordinates of *precision*.

    Only the coordinates along the normal count: a surface moved along the plane
    is as far from it as before, however large its coordinates.
    """
    n = np.abs(np.asarray(normal, dtype=np.float64))
    scale = float(np.linalg.norm(n)) or 1.0
    eps = float(np.finfo(np.float64).eps)
    return (float(n @ precision) + _ROUNDINGS * eps * abs(float(offset))) / scale


def snap(f: FloatArray, normal: Sequence[float], tolerance: float) -> FloatArray:
    """Return *f*, 0 at the nodes within *tolerance* of the plane: on it.

    A node off the plane by the rounding of float64 arithmetic is on it, as the
    edge of a box turned 45 degrees about it is on a plane through the edge.
    The rounding of float32 coordinates is not: it can be the size of a cell.
    """
    scale = float(np.linalg.norm(np.asarray(normal, dtype=np.float64)))
    near = np.abs(f) <= tolerance * scale
    if near.any():
        f = np.where(near, 0.0, f)
    return f


def _within(f: FloatArray, normal: Sequence[float], tolerance: float) -> bool:
    """Return whether every node is within *tolerance* of the plane."""
    scale = float(np.linalg.norm(np.asarray(normal, dtype=np.float64)))
    return not len(f) or float(np.abs(f).max()) <= tolerance * scale


def cut_source(
    src: Source, normal: Sequence[float], offset: float, ordered: bool = True
) -> Piece | Within | Touch | None:
    """Return what the plane leaves of a zone, ``None`` if it misses the zone.

    An ordered zone gives an ordered slice when *ordered* allows and one index
    crosses the plane once on every line, see :func:`ordered_cut`.

    Returns:
        The piece, ``None`` if the plane misses the zone, :data:`WITHIN` if the
        zone lies in the plane, or :data:`TOUCH` if it meets the zone only at
        nodes or along edges, as a plane through an edge of a box turned 45
        degrees about it.
    """
    f = src.plane(normal, offset)
    tolerance = src.on_plane(normal, offset)
    if src.dimension < 3 and _within(f, normal, tolerance):
        return WITHIN
    f = _sided(snap(f, normal, _on_plane(src.arithmetic, normal, offset)))
    positive = f >= 0.0
    if positive.all() or not positive.any():
        return None
    if ordered and src.dims is not None and src.dimension > 0:
        fast = ordered_cut(src.dims, f)
        if fast is not None:
            weights, dims, axis, _ = fast
            return _carry(
                _ordered_piece(
                    weights,
                    _apply(weights, src, None),
                    dims,
                    digest("ordered", src.dims, axis),
                ),
                src.precision,
            )
    piece = _carry(_cut(src, None, None, f, src.num_nodes), src.precision)
    return TOUCH if piece is None else piece


def cut_piece(
    piece: Piece, normal: Sequence[float], offset: float
) -> Piece | Within | None:
    """Cut a piece again, a surface to lines or lines to points.

    Points are kept where they are on the plane.

    Returns:
        The new piece, ``None`` if the plane misses it, or :data:`WITHIN` if the
        piece lies in the plane.
    """
    f = piece.coords @ np.asarray(normal, dtype=np.float64) + float(offset)
    tolerance = piece.on_plane(normal, offset)
    if _within(f, normal, tolerance):
        return WITHIN
    if piece.dimension == 0:
        scale = float(np.linalg.norm(np.asarray(normal, dtype=np.float64)))
        return _keep_points(piece, np.abs(f) <= tolerance * scale)
    own = np.array([_rounding64(c) for c in piece.coords.T])
    f = _sided(snap(f, normal, _on_plane(own, normal, offset)))
    if piece.dims is not None and piece.dimension > 0:
        fast = ordered_cut(piece.dims, f)
        if fast is not None:
            weights, dims, axis, _ = fast
            return _carry(
                _ordered_piece(
                    weights @ piece.weights,
                    weights @ piece.coords,
                    dims,
                    digest(piece.digest, "ordered", piece.dims, axis),
                ),
                piece.precision,
            )
    return _carry(
        _cut(None, piece, piece.fe_cells(), f, piece.num_points), piece.precision
    )


def cut_field(src: Source, f: FloatArray, ordered: bool = True) -> Piece | None:
    """Return where a field crosses its level in a zone, ``None`` if nowhere.

    *f* is the field less the level at every node; a node at the level counts as
    above it. Cells with a node not finite are not cut. An ordered zone whose
    lines of one index each cross the level once gives an ordered piece when
    *ordered* allows, see :func:`ordered_cut`.

    Returns:
        The piece: triangles facing the way the field grows, or an ordered
        piece knowing that way at each point.
    """
    finite = np.isfinite(f)
    positive = f >= 0.0
    if not positive.any() or not (finite & ~positive).any():
        return None
    if ordered and src.dims is not None and src.dimension > 0 and finite.all():
        fast = ordered_cut(src.dims, f)
        if fast is not None:
            weights, dims, axis, (p, q) = fast
            piece = _ordered_piece(
                weights,
                _apply(weights, src, None),
                dims,
                digest("ordered", src.dims, axis),
            )
            # From the edge each point is on, kept though the point is at a node
            piece.up = _edge_vectors(p, q, f, src.grid)
            return _carry(piece, src.precision)
    return _carry(_cut(src, None, None, f, src.num_nodes, field=True), src.precision)


def _carry(piece: Piece | None, precision: FloatArray | None) -> Piece | None:
    """Return *piece* holding the precision of what it was cut from."""
    if piece is not None:
        piece.precision = precision
    return piece


def _keep_points(piece: Piece, keep: npt.NDArray[np.bool_]) -> Piece | None:
    """Return the points of a piece of points where *keep*, ``None`` if none."""
    kept = []
    for corners, owners in piece.fe_cells():
        mask = keep[corners[:, 0]]
        if mask.any():
            kept.append((corners[mask], owners[mask]))
    if not kept:
        return None
    return Piece(piece.weights, piece.coords, 0, kept, precision=piece.precision)


def _sided(f: FloatArray) -> FloatArray:
    """Return *f*, turned around when the plane only touches its negative side.

    Nodes on the plane count as positive, so a zone lying on the positive side
    of a plane through its boundary would have no negative node and not be cut,
    while the same plane on the other side would. Turned around, the nodes on
    the plane are the positive ones and the boundary is cut either way.

    Returns:
        *f*, or ``-f``.
    """
    on = f == 0.0
    if on.any() and not on.all() and (f >= 0.0).all():
        return -f
    return f


def _ordered_piece(
    weights: sparse.csr_array, coords: FloatArray, dims: tuple[int, ...], key: str
) -> Piece:
    """Return an ordered piece.

    Its point ``(j, k)`` is where the grid line ``(j, k)`` meets the plane,
    whichever cell of the line that is, so *key* names the grid and the index
    cut rather than the cells.
    """
    dimension = 0 if dims == (1,) else len(dims)
    return Piece(weights, coords, dimension, dims=dims, digest=key)


def _cut(
    src: Source | None,
    piece: Piece | None,
    blocks: list[tuple[IntArray, IntArray]] | None,
    f: FloatArray,
    n: int,
    field: bool = False,
) -> Piece | None:
    """Cut the cells of a zone or a piece by the plane, or the field, of values *f*.

    With *field*, *f* is a field less its level rather than a plane: no face lies
    in it, points are keyed by their edge, cells with a node not finite are not
    cut, and rings become triangles and quadrilaterals, see :func:`_field_piece`.

    Returns:
        The new piece, ``None`` if the plane misses the cells.
    """
    positive = f >= 0.0
    if positive.all() or not positive.any():
        return None
    if src is not None:
        dimension = src.dimension
    else:
        assert piece is not None
        dimension = piece.dimension
    polygons = False
    on = f == 0.0
    finite = np.isfinite(f) if field else None
    # Faces in the plane are cut from the cells on its negative side; one on the
    # boundary with its cell on the positive side is cut from that cell. Only
    # when enough nodes are exactly on the plane to make a face
    in_plane = not field and dimension >= 2 and int(on.sum()) >= dimension
    if src is not None and src.is_poly:
        offsets, nodes, left, right = src.faces()
        segments, owners = _cut_faces(
            offsets, nodes, left, right, positive, f, src.grid, dimension, field
        )
        if finite is not None and not finite.all():
            keep = ~np.isin(
                owners, _cells_touching(~finite, offsets, nodes, left, right)
            )
            segments, owners = segments[keep], owners[keep]
        if in_plane:
            place = _places(on, src.grid)
            extra = _poly_faces_in_plane(
                offsets, nodes, left, right, f, dimension, place
            )
            segments, owners = _join(segments, owners, extra)
        polygons = dimension == 3 and not field
    else:
        quiet: list[tuple[IntArray, IntArray]] = []
        if blocks is None:
            assert src is not None
            corners, ids, on_corners, on_ids = crossed_cells(
                src, positive, on if in_plane else None, dimension
            )
            if finite is not None and not finite.all():
                whole = finite[corners].all(axis=1)
                corners, ids = corners[whole], ids[whole]
            blocks = [(corners, ids)]
            quiet = [(on_corners, on_ids)]
        segments, owners = _cut_blocks(blocks, positive, f, n, dimension, field)
        if in_plane:
            crossed = list(blocks)
            if src is None:  # a piece's cells: those with no node below are quiet
                crossed, quiet = [], []
                for corners, ids in blocks:
                    low = (f[corners] >= 0.0).all(axis=1)
                    crossed.append((corners[~low], ids[~low]))
                    quiet.append((corners[low], ids[low]))
            grid = piece.coords.T if piece is not None else src.grid if src else ()
            extra = _faces_in_plane(crossed, quiet, f, dimension, _places(on, grid))
            segments, owners = _join(segments, owners, extra)
    if not len(segments):
        return None
    if field:
        assert src is not None
        return _field_piece(segments, owners, f, n, src, dimension)
    if dimension == 1:  # line cells give points
        inverse, weights = _points(segments[:, 0], f, n)
        coords = _apply(weights, src, piece)
        point_owner = np.full(weights.shape[0], -1, dtype=np.int64)
        point_owner[inverse] = owners
        cells = [(np.arange(weights.shape[0], dtype=np.int64)[:, None], point_owner)]
        return _finish(weights, coords, 0, cells, piece)
    inverse, weights = _points(segments, f, n)
    inverse, owners = _drop_zero_length(inverse, owners)
    coords = _apply(weights, src, piece)
    if dimension == 2:
        return _finish(weights, coords, 1, [(inverse, owners)], piece)
    rings = rings_of(owners, inverse[:, 0], inverse[:, 1], weights.shape[0])
    if not rings:
        return None
    out = _finish(weights, coords, 2, rings, piece)
    out.polygons = polygons
    return out


def _field_piece(
    segments: IntArray,
    owners: IntArray,
    f: FloatArray,
    n: int,
    src: Source,
    dimension: int,
) -> Piece | None:
    """Return the piece of a field's segments, keyed by edge, points at nodes merged.

    The cells close into rings first, as the surface just below the level
    would, so a node at the level that several edges of a cell cut at does not
    break the ring. Its points are then one, rings and segments lose the repeats,
    and those left with no length or area go. Surfaces are triangles.

    Returns:
        The piece, ``None`` if nothing with length or area is left.
    """
    if dimension == 1:
        inverse, weights = _points(segments[:, 0], f, n)
        merged, weights = _at_nodes(weights)
        points, first = np.unique(merged[inverse], return_index=True)
        cells = [(points[:, None].astype(np.int64), owners[first])]
        return _finish(weights, _apply(weights, src, None), 0, cells, None)
    inverse, weights = _points(segments, f, n)
    inverse, owners = _drop_zero_length(inverse, owners)  # degenerate faces
    if dimension == 2:
        merged, weights = _at_nodes(weights)
        lines = merged[inverse]
        keep = lines[:, 0] != lines[:, 1]
        lines, owners = lines[keep], owners[keep]
        _, first = np.unique(np.sort(lines, axis=1), axis=0, return_index=True)
        first.sort()
        if not len(first):
            return None
        cells = [(lines[first], owners[first])]
        return _finish(weights, _apply(weights, src, None), 1, cells, None)
    found = rings_of(owners, inverse[:, 0], inverse[:, 1], weights.shape[0])
    if not found:
        return None
    # The way the field grows through each ring, from the edges it is cut on,
    # before points at nodes merge: a layer of nodes at the level between cells
    # below it is a ring of each, facing away from its cell
    edge_up = _edge_up(np.unique(segments), f, n, src.grid)
    ring_up = np.concatenate([edge_up[c].sum(axis=1) for c, _ in found])
    ring_owner = np.concatenate([o for _, o in found])
    starts = np.cumsum([0] + [len(c) for c, _ in found])
    tagged = [
        (c, np.arange(len(c), dtype=np.int64) + start)
        for (c, _), start in zip(found, starts, strict=False)
    ]
    merged, weights = _at_nodes(weights)
    rings = _squeeze(tagged, merged)
    if not rings:
        return None
    coords = _apply(weights, src, None)
    near = _coincident(rings, coords, weights, src.grid)
    if near is not None:  # apart by a rounding, as cut a rounding off a node
        merged, kept = near
        weights, coords = sparse.csr_array(weights[kept]), coords[kept]
        rings = _squeeze(rings, merged)
        if not rings:
            return None
    up = _uphill(weights, f, src.grid)
    concave = _ConcaveCells(src, ring_owner) if src.is_poly else None
    weights, coords, up, rings = _fan(weights, coords, up, rings, concave)
    if concave is not None and concave.dropped:
        warnings.warn(
            f"{concave.dropped} rings of concave cells could not be cut into "
            "triangles inside their cells, and were left out: the isosurface has "
            "holes there.",
            stacklevel=4,
        )
    if not rings:
        return None
    triangles, tags = [], []
    for corners, tag in rings:
        split, source = _split_quads(corners, coords)
        triangles.append(split)
        tags.append(tag[source])
    tri, tag = np.concatenate(triangles), np.concatenate(tags)
    # Each triangle faces the way the field grows at its points, or where they
    # are all at nodes, through its ring
    toward = up[tri].sum(axis=1)
    at_nodes = ~toward.any(axis=1)
    toward[at_nodes] = ring_up[tag[at_nodes]]
    tri = facing(tri, coords, toward, tag)
    return _finish(weights, coords, 2, [(tri, ring_owner[tag])], None)


def _edge_vectors(
    p: IntArray, q: IntArray, f: FloatArray, grid: Sequence[Any]
) -> FloatArray:
    """Return the edges ``p``-``q``, each from its node lower in *f* to the other.

    Returns:
        The vectors ``(len(p), d)``.
    """
    sign = np.where(f[q] >= f[p], 1.0, -1.0)
    return np.column_stack([
        (np.asarray(g[q], dtype=np.float64) - np.asarray(g[p], dtype=np.float64)) * sign
        for g in grid
    ]).reshape(len(p), len(grid))


def _edge_up(keys: IntArray, f: FloatArray, n: int, grid: Sequence[Any]) -> FloatArray:
    """Return the edge of each point key, from its node below the level to the other.

    Returns:
        The vectors ``(len(keys), d)``.
    """
    edge = keys - n
    return _edge_vectors(edge // max(n, 1), edge % max(n, 1), f, grid)


def _at_nodes(weights: Any) -> tuple[IntArray, sparse.csr_array]:
    """Merge the points at nodes: those whose weights are all on one node.

    Returns:
        The new index of each point, and the weights of the new points.
    """
    weights = clean(weights)
    count = weights.shape[0]
    single = np.diff(weights.indptr) == 1
    keys = weights.shape[1] + np.arange(count, dtype=np.int64)
    keys[single] = weights.indices[weights.indptr[:-1][single]]
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if len(first) == count:
        return np.arange(count, dtype=np.int64), weights
    order = np.argsort(first)  # keep the points in the order they first come
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[np.ravel(inverse)].astype(np.int64), sparse.csr_array(
        weights[first[order]]
    )


# How near 1 a point's weight on a node is, for it to be at the node: well
# above the rounding of a value a rounding off the node's, well below a half
NEAR_NODE = 2.0**-20
# How many roundings long an edge is, for the coordinates alone to tell
LONG_EDGE = 16.0


def _coincident(
    rings: list[tuple[IntArray, IntArray]],
    coords: FloatArray,
    weights: Any,
    grid: Sequence[Any],
) -> tuple[IntArray, IntArray] | None:
    """Merge points next to each other in a ring that are one but for rounding.

    A value a rounding off a node's cuts its edges a rounding from the node,
    as many points: points on edges with a node in common, both within a
    rounding of that node, in each coordinate of that coordinate and of their
    ring's extent in it, so of its own cells, not the zone's, nor of a
    far-off other coordinate. On an edge more than ``LONG_EDGE`` roundings
    long that puts a point near the node along the edge too; on a shorter one
    its weight on the node must also be within ``NEAR_NODE`` of 1. Points
    close to each other but not at a node they share, as halfway along short
    edges nearly side by side, are apart. Each
    merges into the least of those it is one with, keeping that one's
    weights, so the cells on either side of a face merge alike.

    Returns:
        The new index of each point and the points kept, ``None`` if none
        merge.
    """
    eps = float(np.finfo(np.float64).eps)

    def one(
        a: FloatArray, b: FloatArray, extent: FloatArray, roundings: float = 1.0
    ) -> npt.NDArray[np.bool_]:
        scale = np.maximum(np.abs(a), np.abs(b)) + extent
        return np.asarray((np.abs(a - b) <= roundings * 64.0 * eps * scale).all(-1))

    starts, ends, extents = [], [], []
    for corners, _ in rings:
        nearby = np.roll(corners, -1, axis=1)
        a, b = coords[corners], coords[nearby]
        extent = np.ptp(a, axis=1, keepdims=True)  # (r, 1, 3), each coordinate
        close = one(a, b, extent)
        starts.append(corners[close])
        ends.append(nearby[close])
        extents.append(np.broadcast_to(extent, a.shape)[close])
    start, end = np.concatenate(starts), np.concatenate(ends)
    if len(start):  # both at a node of both their edges
        shared = sparse.coo_array(weights[start].multiply(weights[end]))
        pair, node = shared.row[shared.data != 0], shared.col[shared.data != 0]
        points = np.column_stack([np.asarray(g, dtype=np.float64) for g in grid])
        at = points[node]
        extent = np.concatenate(extents)[pair]
        ok = one(coords[start[pair]], at, extent) & one(coords[end[pair]], at, extent)
        for side in (start, end):  # and near it along its edge, not halfway
            rows = sparse.csr_array(weights[side[pair]])
            counts = np.diff(rows.indptr)
            owner = np.repeat(np.arange(len(pair)), counts)
            on = np.zeros(len(pair))
            np.add.at(on, owner, np.where(rows.indices == node[owner], rows.data, 0))
            far = np.zeros(len(pair), dtype=np.int64)  # the edge's other node
            np.add.at(
                far, owner, np.where(rows.indices == node[owner], 0, rows.indices)
            )
            far = np.where(counts == 2, far, node)
            # On an edge many roundings long a point a rounding from its node
            # is near it along the edge too; on a short one only its weight
            # tells
            long = ~one(points[far], at, extent, LONG_EDGE)
            ok &= long | (on >= 1.0 - NEAR_NODE)
        common = np.zeros(len(start), dtype=bool)
        common[pair[ok]] = True
        start, end = start[common], end[common]
    if not len(start):
        return None
    count = len(coords)
    graph = sparse.csr_array((np.ones(len(start)), (start, end)), shape=(count, count))
    _, label = csgraph.connected_components(graph, directed=False)
    least = np.full(label.max() + 1, count, dtype=np.int64)
    np.minimum.at(least, label, np.arange(count, dtype=np.int64))
    kept, merged = np.unique(least[label], return_inverse=True)
    return np.ravel(merged).astype(np.int64), kept


def _squeeze(
    rings: list[tuple[IntArray, IntArray]], merged: IntArray
) -> list[tuple[IntArray, IntArray]]:
    """Return the rings of merged points, each a loop of distinct points.

    Repeats next to each other drop out, and a ring through a point twice, as
    pinched at a node at the level, splits there into loops. Loops of fewer
    than three points go.

    Returns:
        The rings, grouped by width.
    """
    groups: dict[int, tuple[list[IntArray], list[IntArray]]] = {}

    def add(corners: IntArray, owners: IntArray) -> None:
        group = groups.setdefault(corners.shape[1], ([], []))
        group[0].append(corners)
        group[1].append(owners)

    for corners, owners in rings:
        corners = merged[corners]
        repeat = corners == np.roll(corners, 1, axis=1)  # next to each other
        widths = corners.shape[1] - repeat.sum(axis=1)
        for width in np.unique(widths[widths >= 3]):
            rows = np.flatnonzero(widths == width)
            kept = corners[rows][~repeat[rows]].reshape(len(rows), int(width))
            ordered = np.sort(kept, axis=1)
            twice = (ordered[:, 1:] == ordered[:, :-1]).any(axis=1)
            if (~twice).any():
                add(kept[~twice], owners[rows[~twice]])
            for row in np.flatnonzero(twice):  # through a point twice: pinched
                for loop in _loops(kept[row]):
                    add(np.asarray([loop], dtype=np.int64), owners[rows[row]][None])
    return [
        (np.concatenate(c), np.concatenate(o)) for _, (c, o) in sorted(groups.items())
    ]


def _loops(ring: IntArray) -> list[list[int]]:
    """Split a closed walk through points into loops of three points or more.

    Returns:
        The loops, each in the order of the walk.
    """
    stack: list[int] = []
    where: dict[int, int] = {}
    out = []
    for point in (int(p) for p in ring):
        if point in where:
            start = where[point]
            loop = stack[start:]
            for other in loop[1:]:
                del where[other]
            del stack[start + 1 :]
            if len(loop) >= 3:
                out.append(loop)
        else:
            where[point] = len(stack)
            stack.append(point)
    if len(stack) >= 3:
        out.append(stack)
    return out


def _cells_touching(
    bad: npt.NDArray[np.bool_],
    offsets: IntArray,
    nodes: IntArray,
    left: IntArray,
    right: IntArray,
) -> IntArray:
    """Return the cells of a poly zone with a face at a *bad* node.

    Returns:
        The cells, sorted.
    """
    face_of = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    faces = np.unique(face_of[bad[nodes]])
    cells = np.concatenate([left[faces], right[faces]])
    return np.unique(cells[cells >= 0])


def _uphill(
    weights: sparse.csr_array, f: FloatArray, grid: Sequence[Any]
) -> FloatArray:
    """Return the way *f* grows at each point: along its edge, 0 at a node.

    A point between two nodes is on the edge from the one below the level to the
    one above it.
    """
    up = np.zeros((weights.shape[0], len(grid)))
    two = np.flatnonzero(np.diff(weights.indptr) == 2)
    p = weights.indices[weights.indptr[two]]
    q = weights.indices[weights.indptr[two] + 1]
    up[two] = _edge_vectors(p, q, f, grid)
    return up


def _fan(
    weights: sparse.csr_array,
    coords: FloatArray,
    up: FloatArray,
    rings: list[tuple[IntArray, IntArray]],
    concave: _ConcaveCells | None = None,
) -> tuple[sparse.csr_array, FloatArray, FloatArray, list[tuple[IntArray, IntArray]]]:
    """Fan rings of five points or more into triangles about their middles.

    The middle of a ring is a new point, the mean of its points: its value of
    any variable the mean of theirs, the level for the field cut. A ring that
    does not wind once about its middle seen along its normal, as a concave
    one may not, is cut into triangles of its own points instead, see
    :func:`_ear_clip`, unless it crosses itself seen so, as a ring bent like a
    saddle may: that one is fanned all the same, inside its cell if the cell is
    convex. A ring of a *concave* cell, whose middle or diagonals may be
    outside it, is cut instead into triangles of its points inside the cell,
    see :class:`_ConcaveCells`, or left out.

    Returns:
        The weights, coordinates and uphill directions with the middles after
        the points, and the triangles and quadrilaterals by width, each with the
        tag of its ring.
    """
    count = weights.shape[0]
    kept: dict[int, tuple[list[IntArray], list[IntArray]]] = {}
    rows_of, columns, values = [], [], []
    added = 0
    for corners, tags in rings:
        width = corners.shape[1]
        if concave is not None:
            careful = concave.of(tags)
            for row in np.flatnonzero(careful):
                inside = concave.triangulate(coords[corners[row]], int(tags[row]))
                if inside is not None:
                    group = kept.setdefault(3, ([], []))
                    group[0].append(corners[row][inside])
                    group[1].append(np.full(len(inside), tags[row], dtype=np.int64))
            corners, tags = corners[~careful], tags[~careful]
            if not len(corners):
                continue
        if width <= 4:
            group = kept.setdefault(width, ([], []))
            group[0].append(corners)
            group[1].append(tags)
            continue
        points = coords[corners]
        normals = _newell(points)
        star = _star_shaped(points, normals)
        for row in np.flatnonzero(~star):
            clipped = _ear_clip(points[row], normals[row])
            if clipped is None:  # crosses itself seen along its normal: fanned
                star[row] = True
                continue
            group = kept.setdefault(3, ([], []))
            group[0].append(corners[row][clipped])
            group[1].append(np.full(len(clipped), tags[row], dtype=np.int64))
        corners, tags = corners[star], tags[star]
        rows = len(corners)
        if not rows:
            continue
        local = added + np.arange(rows, dtype=np.int64)
        rows_of.append(np.repeat(local, width))
        columns.append(corners.ravel())
        values.append(np.full(corners.size, 1.0 / width))
        added += rows
        middle = np.broadcast_to((count + local)[:, None], corners.shape)
        triangles = np.stack([middle, corners, np.roll(corners, -1, axis=1)], axis=2)
        group = kept.setdefault(3, ([], []))
        group[0].append(triangles.reshape(-1, 3))
        group[1].append(np.repeat(tags, width))
    out = [(np.concatenate(c), np.concatenate(t)) for _, (c, t) in sorted(kept.items())]
    if not added:
        return weights, coords, up, out
    mean = sparse.csr_array(
        (
            np.concatenate(values),
            (np.concatenate(rows_of), np.concatenate(columns)),
        ),
        shape=(added, count),
    )
    return (
        sparse.csr_array(sparse.vstack([weights, mean @ weights])),
        np.vstack([coords, mean @ coords]),
        np.vstack([up, mean @ up]),
        out,
    )


def _newell(corners: FloatArray) -> FloatArray:
    """Return the normal of each ring of points ``(r, w, 3)``, twice its area.

    From the ring's first point, not the origin: far from the origin the cross
    products of the points themselves would cancel to rounding.
    """
    local = corners - corners[:, :1, :]
    return np.cross(local, np.roll(local, -1, axis=1)).sum(axis=1)


def _star_shaped(corners: FloatArray, normal: FloatArray) -> npt.NDArray[np.bool_]:
    """Return whether each ring of points winds once about its mean.

    Seen along its *normal*: whether the fan about the mean covers the ring and
    only it.
    """
    if corners.shape[2] != 3:
        return np.ones(len(corners), dtype=bool)
    middle = corners.mean(axis=1, keepdims=True)
    fan = np.cross(corners - middle, np.roll(corners, -1, axis=1) - middle)
    return (np.einsum("rwd,rd->rw", fan, normal) > 0.0).all(axis=1)


def _ear_clip(corners: FloatArray, normal: FloatArray) -> IntArray | None:
    """Cut a ring of points into triangles of its points, seen along its normal.

    An ear, three points in turn round the ring with none of the others inside
    them, is cut off until a triangle is left: a ring that does not cross
    itself, seen along its normal, always has one. The search starts at the
    least point by its coordinates and runs the way that turns the normal's
    largest component positive, so the triangles depend on the points, not
    on where the ring starts or which way it runs.

    Returns:
        The triangles ``(w - 2, 3)``, as positions in the ring, ``None`` if
        some ring left has no ear: it crosses itself.
    """
    width = len(corners)
    if not normal.any():
        return None
    axis = int(np.argmax(np.abs(normal)))
    way = 1 if normal[axis] > 0.0 else -1
    listed = corners.tolist()
    start = min(range(width), key=listed.__getitem__)
    position = (start + way * np.arange(width)) % width  # the walk, in the ring
    triangles = _clip_ears(corners[position], normal * way, axis)
    return None if triangles is None else position[triangles]


def _clip_ears(corners: FloatArray, normal: FloatArray, axis: int) -> IntArray | None:
    """Clip the ears of a ring of points running counterclockwise about *normal*.

    Returns:
        The triangles, as positions in the ring, ``None`` if it has no ear.
    """
    width = len(corners)
    u = np.zeros(3)
    u[(axis + 1) % 3] = 1.0
    u -= normal * (u @ normal) / (normal @ normal)
    v = np.cross(normal, u)
    local = corners - corners[0]  # small numbers, however far from the origin
    flat = list(zip((local @ u).tolist(), (local @ v).tolist(), strict=True))

    def turn(a: int, b: int, c: int) -> float:  # counterclockwise if positive
        (ax, ay), (bx, by), (cx, cy) = flat[a], flat[b], flat[c]
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    left = list(range(width))
    out: list[tuple[int, int, int]] = []
    while len(left) > 3:
        size = len(left)
        for k in range(size):
            a, b, c = left[k - 1], left[k], left[(k + 1) % size]
            if turn(a, b, c) <= 0.0:
                continue
            others = [p for p in left if p not in (a, b, c)]
            if any(
                turn(a, b, p) >= 0.0 and turn(b, c, p) >= 0.0 and turn(c, a, p) >= 0.0
                for p in others
            ):
                continue
            out.append((a, b, c))
            del left[k]
            break
        else:
            return None
    out.append((left[0], left[1], left[2]))
    return np.asarray(out, dtype=np.int64)


class _ConcaveCells:
    """The concave cells of a poly zone among those an isosurface cuts.

    A ring's points are on its cell's faces, so in a convex cell the fan about
    their mean, and any triangle of them, is inside the cell. In a concave one
    it may not be: its rings are cut into triangles of their own points that
    are inside the cell, see :func:`_inside_triangles`.
    """

    def __init__(self, src: Source, ring_owner: IntArray) -> None:
        self.offsets, self.nodes, self.left, self.right = src.faces()
        self.points = np.column_stack([
            np.asarray(g, dtype=np.float64) for g in src.grid
        ])
        self.ring_owner = ring_owner
        self.cells = _concave(
            np.unique(ring_owner),
            self.offsets,
            self.nodes,
            self.left,
            self.right,
            self.points,
        )
        # The faces of each concave cell, once: by cell, as runs of a sorted list
        own_left = np.isin(self.left, self.cells)
        own_right = np.isin(self.right, self.cells)
        owner = np.r_[self.left[own_left], self.right[own_right]]
        order = np.argsort(owner, kind="stable")
        self._owner = owner[order]
        self._face = np.r_[np.flatnonzero(own_left), np.flatnonzero(own_right)][order]
        self.dropped = 0
        self._boundary: dict[int, tuple[FloatArray, FloatArray]] = {}

    def of(self, tags: IntArray) -> npt.NDArray[np.bool_]:
        """Return which rings, by tag, are of concave cells."""
        if not len(self.cells):
            return np.zeros(len(tags), dtype=bool)
        return np.isin(self.ring_owner[tags], self.cells)

    def triangulate(self, corners: FloatArray, tag: int) -> IntArray | None:
        """Return triangles of a ring's points inside its cell, ``None`` if none."""
        cell = int(self.ring_owner[tag])
        if cell not in self._boundary:
            self._boundary[cell] = self._faces_of(cell)
        found = _inside_triangles(corners, *self._boundary[cell])
        if found is None:
            self.dropped += 1
        return found

    def _faces_of(self, cell: int) -> tuple[FloatArray, FloatArray]:
        """Return the faces of *cell* as triangles ``(t, 3, 3)``, facing out.

        Returns:
            The triangles, and for each how far the nodes of its face are off
            its plane, along each coordinate ``(t, 3)``: how well it stands
            for the face. Found in the cell's frame, see :func:`_frame`, as
            the faces are cut there, so a face of a cell thin one way is not
            taken to lean that way.
        """
        lo, hi = np.searchsorted(self._owner, [cell, cell + 1])
        rings = []
        for face in self._face[lo:hi].tolist():
            ring = self.nodes[self.offsets[face] : self.offsets[face + 1]]
            if self.right[face] == cell:  # its nodes run about the other cell
                ring = ring[::-1]
            rings.append(ring)
        if not rings:
            return np.zeros((0, 3, 3)), np.zeros((0, 3))
        origin, extent = _frame(self.points[np.concatenate(rings)])
        widest = max(len(ring) for ring in rings)
        out, frames, nodes, normals = [], [], [], []
        for ring in rings:
            corners = self.points[ring]
            scaled = (corners - origin) / extent
            normal = _newell(scaled[None])[0]
            # Cut in the cell's frame: seen along a normal leaning for the
            # cell's thinness, a face folds over itself
            local = None if len(ring) == 3 else _ear_clip(scaled, normal)
            if local is None:
                width = len(ring)
                local = np.column_stack([
                    np.zeros(width - 2, dtype=np.int64),
                    np.arange(1, width - 1),
                    np.arange(2, width),
                ])
            out.append(corners[local])
            frames.append(scaled[local])
            padded = np.concatenate([
                scaled,
                np.repeat(scaled[:1], widest - len(ring), 0),
            ])
            nodes.append(np.broadcast_to(padded, (len(local), widest, 3)))
            normals.append(np.broadcast_to(normal, (len(local), 3)))
        triangles, frame = np.concatenate(out), np.concatenate(frames)
        twice = np.cross(frame[:, 1] - frame[:, 0], frame[:, 2] - frame[:, 0])
        turned = np.einsum("ij,ij->i", twice, np.concatenate(normals)) < 0.0
        triangles[turned] = triangles[turned][:, ::-1]
        # How far each face's nodes, so points on its edges and segments between
        # them, are off each of its triangles' planes: along its normal
        unit = _unit_normals(frame)
        off = np.einsum("tjk,tk->tj", np.concatenate(nodes) - frame[:, :1], unit)
        return triangles, np.abs(off).max(axis=1)[:, None] * np.abs(unit) * extent


def _concave(
    cells: IntArray,
    offsets: IntArray,
    nodes: IntArray,
    left: IntArray,
    right: IntArray,
    points: FloatArray,
) -> IntArray:
    """Return those of *cells* of a poly zone that are concave.

    A cell is convex when each of its nodes is on the inner side of the plane
    of each of its faces, to a rounding of its size, or as far out as the
    face's own nodes are off it: a warped face has no plane, and its own nodes
    are not beyond it.

    Returns:
        The concave cells, sorted.
    """
    counts = np.diff(offsets)
    face_of = np.repeat(np.arange(len(counts)), counts)
    own_left, own_right = np.isin(left, cells), np.isin(right, cells)
    entries = np.flatnonzero((own_left | own_right)[face_of])
    if not len(entries):
        return np.zeros(0, dtype=np.int64)
    face = face_of[entries]
    following = np.where(entries + 1 == offsets[face + 1], offsets[face], entries + 1)
    anchor = points[nodes[offsets[face]]]
    turn = np.cross(points[nodes[entries]] - anchor, points[nodes[following]] - anchor)
    normal = np.zeros((len(counts), 3))
    for axis in range(3):
        normal[:, axis] = np.bincount(
            face, weights=turn[:, axis], minlength=len(counts)
        )
    length = np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    off = np.abs(np.einsum("ij,ij->i", points[nodes[entries]] - anchor, normal[face]))
    starts = np.flatnonzero(np.r_[True, face[1:] != face[:-1]])
    warp = np.zeros(len(counts))
    warp[face[starts]] = np.maximum.reduceat(off, starts) / length[face[starts], 0]
    # Each cell with its faces, facing out of it, and with its nodes
    row_face = np.r_[np.flatnonzero(own_left), np.flatnonzero(own_right)]
    row_cell = np.r_[left[own_left], right[own_right]]
    row_sign = np.r_[np.ones(own_left.sum()), -np.ones(own_right.sum())]
    in_left, in_right = own_left[face], own_right[face]
    span = np.int64(len(points))
    keys = np.unique(
        np.r_[left[face][in_left], right[face][in_right]] * span
        + np.r_[nodes[entries][in_left], nodes[entries][in_right]]
    )
    pairs = np.column_stack([keys // span, keys % span])
    lo = np.searchsorted(pairs[:, 0], row_cell, side="left")
    hi = np.searchsorted(pairs[:, 0], row_cell, side="right")
    count = hi - lo
    row = np.repeat(np.arange(len(row_cell)), count)
    within = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    node = pairs[np.repeat(lo, count) + within, 1]
    f = row_face[row]
    offset = points[node] - points[nodes[offsets[f]]]
    unit = normal[f] / length[f]
    out = np.einsum("ij,ij->i", offset, unit) * row_sign[row]
    scale = np.linalg.norm(offset, axis=1)
    beyond = out > 1e-9 * (scale + warp[f]) + warp[f] + 1e-300
    return np.unique(row_cell[row[beyond]])


_PAIRS = 1 << 16  # pairs of a tested point or triangle and a face triangle at once


def _batches(count: int, per: int) -> Iterator[slice]:
    """Yield slices of *count* items, so few that each pairs with *per* at once."""
    step = max(1, _PAIRS // max(per, 1))
    for start in range(0, count, step):
        yield slice(start, start + step)


class _Surface(NamedTuple):
    """A closed surface of triangles facing out, and how sure it is.

    Each triangle has a tolerance along each coordinate: how far its points,
    and points measured against it, may be off that way. A distance along a
    direction is within it when within its projection on the direction, see
    :func:`_along`, so a coordinate sure to a rounding is not unsure for
    another that is not.
    """

    triangles: FloatArray  # (t, 3, 3)
    tolerance: FloatArray  # (t, 3), along each coordinate
    unit: FloatArray  # (t, 3), the unit normals
    inward: FloatArray  # (t, 3, 3), in each plane, across side k, inward
    off_plane: FloatArray  # (t,), the tolerance along each normal
    off_side: FloatArray  # (t, 3), the tolerance across each side


def _along(directions: FloatArray, tolerance: FloatArray) -> FloatArray:
    """Return tolerances along each coordinate projected on unit *directions*."""
    return np.einsum("...k,...k->...", np.abs(directions), tolerance)


def _surface(triangles: FloatArray, tolerance: FloatArray) -> _Surface:
    """Return the closed surface of *triangles*, each with a *tolerance* ``(t, 3)``.

    Triangles with no area, no part of it, are left out.
    """
    unit = _unit_normals(triangles)
    keep = unit.any(axis=1)
    triangles, tolerance, unit = triangles[keep], tolerance[keep], unit[keep]
    sides = np.roll(triangles, -1, axis=1) - triangles
    length = np.maximum(np.linalg.norm(sides, axis=2, keepdims=True), 1e-300)
    inward = np.cross(unit[:, None], sides) / length
    return _Surface(
        triangles,
        tolerance,
        unit,
        inward,
        _along(unit, tolerance),
        _along(inward, tolerance[:, None]),
    )


def _locate(
    points: FloatArray, surface: _Surface
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Return which points are on the closed *surface*, and inside it.

    Returns:
        Whether each point is within the tolerance of the surface, and
        whether it is on it or inside.
    """
    on = np.zeros(len(points), dtype=bool)
    inside = np.zeros(len(points), dtype=bool)
    for part in _batches(len(points), len(surface.triangles)):
        near = _on_surface(points[part], surface)
        within = near.copy()
        within[~near] = np.abs(_winding(points[part][~near], surface.triangles)) > 0.5
        on[part], inside[part] = near, within
    return on, inside


def _winding(points: FloatArray, triangles: FloatArray) -> FloatArray:
    """Return how many times closed triangles ``(t, 3, 3)`` wind about each point.

    1 inside a closed surface of triangles facing out, 0 outside, a half on it:
    the sum of the solid angles the triangles take, over 4 pi.
    """
    a = triangles[None, :, 0] - points[:, None]
    b = triangles[None, :, 1] - points[:, None]
    c = triangles[None, :, 2] - points[:, None]
    la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c))
    top = np.einsum("ptk,ptk->pt", a, np.cross(b, c))
    bottom = (
        la * lb * lc
        + np.einsum("ptk,ptk->pt", a, b) * lc
        + np.einsum("ptk,ptk->pt", a, c) * lb
        + np.einsum("ptk,ptk->pt", b, c) * la
    )
    return 2.0 * np.arctan2(top, bottom).sum(axis=1) / (4.0 * np.pi)


def _on_surface(points: FloatArray, surface: _Surface) -> npt.NDArray[np.bool_]:
    """Return which points are on some triangle of *surface*, to its tolerance.

    Off its plane by no more than the tolerance along its normal, and off
    each of its sides, in its plane, by no more than the tolerance across it.
    """
    rel = points[:, None, None] - surface.triangles[None]  # from each corner
    height = np.einsum("ptk,tk->pt", rel[:, :, 0], surface.unit)
    near = np.abs(height) <= surface.off_plane
    inward = np.einsum("ptvk,tvk->ptv", rel, surface.inward)
    within = (inward >= -surface.off_side).all(axis=2)
    return (near & within).any(axis=1)


def _unit_normals(triangles: FloatArray) -> FloatArray:
    """Return the unit normals of triangles ``(t, 3, 3)``, 0 for a degenerate one."""
    normal = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    return np.divide(normal, length, out=np.zeros_like(normal), where=length > 0.0)


def _pierced(
    start: FloatArray, end: FloatArray, surface: _Surface
) -> npt.NDArray[np.bool_]:
    """Return which segments pass through the closed *surface*.

    Through the inside of one of its triangles, from strictly one side of its
    plane to strictly the other: the segment is then partly outside. One
    through an edge of the surface is not found here.
    """
    out = np.zeros(len(start), dtype=bool)
    triangles, unit = surface.triangles, surface.unit
    a = triangles[:, 0]
    level = surface.off_plane[None]
    for part in _batches(len(start), len(triangles)):
        p, q = start[part], end[part]
        dp = np.einsum("stk,tk->st", p[:, None] - a[None], unit)
        dq = np.einsum("stk,tk->st", q[:, None] - a[None], unit)
        s, t = np.nonzero(
            ((dp > level) & (dq < -level)) | ((dp < -level) & (dq > level))
        )
        if not len(s):
            continue
        frac = dp[s, t] / (dp[s, t] - dq[s, t])
        x = p[s] + (q[s] - p[s]) * frac[:, None]
        inward = np.einsum("mvk,mvk->mv", x[:, None] - triangles[t], surface.inward[t])
        through = (inward > surface.off_side[t]).all(axis=1)
        out[np.arange(len(start))[part][s[through]]] = True
    return out


def _crossed(
    triangles: FloatArray, surface: _Surface
) -> tuple[npt.NDArray[np.bool_], IntArray, IntArray]:
    """Return which triangles the closed *surface* crosses inside them.

    A triangle of *surface* with corners on both sides of one's plane meets
    that plane in a segment: through the triangle's inside, off its sides,
    the surface crosses it there, and it is partly outside.

    Returns:
        Whether each triangle is crossed, and the pairs of a triangle and a
        triangle of *surface* in its plane, to be looked at further.
    """
    crossed = np.zeros(len(triangles), dtype=bool)
    flat_t, flat_b = [], []
    boundary = surface.triangles
    a = triangles[:, 0]
    unit = _unit_normals(triangles)
    u = triangles[:, 1] - a
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
    v = np.cross(unit, u)
    # The triangles in their own planes, counterclockwise: (0, 0), (bx, 0), (cx, cy)
    flat = np.stack(
        [
            np.einsum("nvk,nk->nv", triangles - a[:, None], u),
            np.einsum("nvk,nk->nv", triangles - a[:, None], v),
        ],
        axis=2,
    )
    for part in _batches(len(triangles), len(boundary)):
        rows = np.arange(len(triangles))[part]
        offset = boundary[None] - a[part][:, None, None]  # (n, t, 3, 3)
        d = np.einsum("ntvk,nk->ntv", offset, unit[part])
        level = np.einsum("nk,tk->nt", np.abs(unit[part]), surface.tolerance)
        level = level[..., None]
        sign = np.where(d > level, 1, np.where(d < -level, -1, 0))
        n, t = np.nonzero((sign == 0).all(axis=2))
        flat_t.append(rows[n])
        flat_b.append(t)
        # A corner in the plane counts as above it: of two faces about an edge
        # in it, one on either side, just one crosses; a touch from below, as
        # a crossing, leaves out more triangles, never one outside
        below = d < -level
        hit = _crossings(
            below, d, level[..., 0], offset, flat[rows], u[rows], v[rows], surface
        )
        crossed[rows[hit]] = True
    if not flat_t:  # no triangles
        return crossed, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return crossed, np.concatenate(flat_t), np.concatenate(flat_b)


def _crossings(
    below: npt.NDArray[np.bool_],
    d: FloatArray,
    level: FloatArray,
    offset: FloatArray,
    flat: FloatArray,
    u: FloatArray,
    v: FloatArray,
    surface: _Surface,
) -> npt.NDArray[np.bool_]:
    """Return which triangles faces with corners *below* their plane and not cross.

    *d* are the distances of the faces' corners ``(n, t, 3)`` along each
    triangle's normal, sure to *level* ``(n, t)``, *offset* the corners from
    its first corner, *flat* the triangles in their planes along *u* and *v*.
    Where a face's side crosses a plane is as unsure as the plane, along the
    side, by as much more as the side is flatter to it.
    """
    out = np.zeros(len(flat), dtype=bool)
    n, t = np.nonzero(below.any(axis=2) & ~below.all(axis=2))
    if not len(n):
        return out
    dv, under, corners, sure = d[n, t], below[n, t], offset[n, t], level[n, t]
    ends, spreads, ok = [], [], []
    for k in range(3):
        j = (k + 1) % 3
        across = under[:, k] != under[:, j]
        rise = np.where(across, dv[:, k] - dv[:, j], 1.0)
        frac = np.clip(dv[:, k] / rise, 0.0, 1.0)
        side = corners[:, j] - corners[:, k]
        ends.append(corners[:, k] + side * frac[:, None])
        spreads.append(side * (sure / np.abs(rise))[:, None])
        ok.append(across)
    ok_all = np.stack(ok, axis=1)
    pick = np.arange(len(n))
    first = np.argmax(ok_all, axis=1)
    ok_all[pick, first] = False
    second = np.argmax(ok_all, axis=1)

    def in_plane(points: FloatArray) -> FloatArray:  # (m, 3, 3) -> (m, 2, 2)
        both = points[pick[:, None], np.column_stack([first, second])]
        return np.stack(
            [
                np.einsum("mek,mk->me", both, u[n]),
                np.einsum("mek,mk->me", both, v[n]),
            ],
            axis=2,
        )

    segment = in_plane(np.stack(ends, axis=1))
    spread = in_plane(np.stack(spreads, axis=1))
    met = _meets(flat[n], segment, spread, u[n], v[n], surface.tolerance[t])
    out[n[met]] = True
    return out


def _meets(
    triangles: FloatArray,
    segments: FloatArray,
    spread: FloatArray,
    u: FloatArray,
    v: FloatArray,
    tolerance: FloatArray,
) -> npt.NDArray[np.bool_]:
    """Return whether flat segments ``(m, 2, 2)`` meet flat triangles inside them.

    Off their sides by more than the tolerance across them: no side of the
    triangle, nor the segment's line, has both on one side of it. The
    triangles run counterclockwise in their planes along *u* and *v*; a
    distance across a direction there is sure beyond *tolerance* ``(m, 3)``
    projected on that direction, and beyond how far each end may be off,
    *spread* ``(m, 2, 2)``, across it.
    """

    def across(direction: FloatArray) -> FloatArray:  # flat unit directions
        return _along(direction[:, :1] * u + direction[:, 1:] * v, tolerance)

    def off(direction: FloatArray) -> FloatArray:  # (m, 2), each end
        return np.abs(np.einsum("mek,mk->me", spread, direction))

    apart = np.zeros(len(triangles), dtype=bool)
    for k in range(3):
        p, q = triangles[:, k], triangles[:, (k + 1) % 3]
        side = q - p
        length = np.maximum(np.linalg.norm(side, axis=1), 1e-300)
        normal = np.column_stack([-side[:, 1], side[:, 0]]) / length[:, None]
        level = across(normal)[:, None] + off(normal)
        inward = np.einsum("mek,mk->me", segments - p[:, None], normal)
        apart |= (inward <= level).all(axis=1)
    line = segments[:, 1] - segments[:, 0]
    length = np.linalg.norm(line, axis=1)
    safe = np.maximum(length, 1e-300)[:, None]
    normal = np.column_stack([-line[:, 1], line[:, 0]]) / safe
    level = (across(normal) + off(normal).max(axis=1))[:, None]
    off = np.einsum("mvk,mk->mv", triangles - segments[:, None, 0], normal)
    one_side = (off >= -level).all(axis=1) | (off <= level).all(axis=1)
    apart |= (length > across(line / safe)) & one_side
    return ~apart


def _clip(polygon: list[tuple[float, float]], p, q, keep_left: bool):
    """Return the part of a convex flat polygon on one side of the line *p* *q*."""

    def side(x):
        return (q[0] - p[0]) * (x[1] - p[1]) - (q[1] - p[1]) * (x[0] - p[0])

    out = []
    for k, x in enumerate(polygon):
        y = polygon[(k + 1) % len(polygon)]
        sx, sy = side(x), side(y)
        if not keep_left:
            sx, sy = -sx, -sy
        if sx >= 0.0:
            out.append(x)
        if (sx >= 0.0) != (sy >= 0.0):
            w = sx / (sx - sy)
            out.append((x[0] + w * (y[0] - x[0]), x[1] + w * (y[1] - x[1])))
    return out


def _area(polygon: list[tuple[float, float]]) -> float:
    """Return the area of a flat polygon, counterclockwise positive."""
    return 0.5 * sum(
        x[0] * y[1] - y[0] * x[1]
        for x, y in zip(polygon, polygon[1:] + polygon[:1], strict=True)
    )


def _uncovered(
    triangle: FloatArray, covers: list[FloatArray], least: float
) -> list[list[tuple[float, float]]]:
    """Return the parts of a flat triangle that flat triangles do not cover.

    As convex polygons, each of more than *least* area.
    """
    pieces = [[tuple(x) for x in triangle.tolist()]]
    for cover in covers:
        c = cover.tolist()
        if _area([tuple(x) for x in c]) < 0.0:
            c = c[::-1]
        left = []
        for piece in pieces:
            rest = piece
            for k in range(3):
                p, q = c[k], c[(k + 1) % 3]
                outside = _clip(rest, p, q, keep_left=False)
                if len(outside) >= 3 and _area(outside) > least:
                    left.append(outside)
                rest = _clip(rest, p, q, keep_left=True)
                if len(rest) < 3:
                    break
        pieces = left
    return pieces


def _contained(
    triangles: FloatArray,
    surface: _Surface,
    known: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.bool_]:
    """Return which triangles ``(n, 3, 3)`` are inside a closed surface or on it.

    One not crossed by the surface inside it, see :func:`_crossed`, is inside
    or outside all over, but where it touches the surface or lies on it: a
    point of it off the surface tells which. One on faces of the surface is
    inside where they cover it, and elsewhere a point of each part they leave
    tells. *known* marks those with a point on a side known to be inside, off
    the surface: no other is looked at.
    """
    if not len(triangles):
        return np.zeros(0, dtype=bool)
    crossed, level_t, level_b = _crossed(triangles, surface)
    out = ~crossed
    level = np.zeros(len(triangles), dtype=bool)
    level[level_t] = True
    # Plain ones: a point off the surface, of a few inside each
    plain = out & ~level
    if known is not None:
        plain &= ~known
    plain = np.flatnonzero(plain)
    weights = np.array([
        [1.0, 1.0, 1.0],
        [2.0, 1.0, 1.0],
        [1.0, 2.0, 1.0],
        [1.0, 1.0, 2.0],
    ])
    weights /= weights.sum(axis=1, keepdims=True)
    tests = np.einsum("sv,nvk->nsk", weights, triangles[plain]).reshape(-1, 3)
    on, inside = _locate(tests, surface)
    on, inside = on.reshape(-1, len(weights)), inside.reshape(-1, len(weights))
    first = np.argmin(on, axis=1)  # the first off the surface, if any
    out[plain] = inside[np.arange(len(plain)), first] | on.all(axis=1)
    # Those in the plane of some of the surface's triangles
    for row in np.flatnonzero(out & level).tolist():
        corners = triangles[row]
        a = corners[0]
        unit = _unit_normals(corners[None])[0]
        u = corners[1] - a
        u /= np.linalg.norm(u)
        v = np.cross(unit, u)
        frame = np.stack([u, v], axis=1)
        flat = (corners - a) @ frame
        under = level_b[level_t == row]
        covers = [(surface.triangles[b] - a) @ frame for b in under.tolist()]
        # Slivers thinner than sure along the plane's surer way are not left
        bound = surface.tolerance[under].max(axis=0)
        sure = min(float(_along(u, bound)), float(_along(v, bound)))
        pieces = _uncovered(flat, covers, sure * float(np.abs(flat).max()))
        if not pieces:
            continue
        middles = np.array([np.mean(piece, axis=0) for piece in pieces])
        _, inside = _locate(a + middles @ frame.T, surface)
        out[row] = inside.all()
    return out


_SEARCHED = 1 << 24  # pairs of a triangle and a face triangle searched at most
_CLIPPED = 12  # points of a ring above which its ears are clipped before a search


def _degenerate(triangles: FloatArray) -> npt.NDArray[np.bool_]:
    """Return which triangles ``(n, 3, 3)`` are flat to a rounding of their points.

    The corner off their longest side is no farther from it, across it in
    their plane, than rounding moves their points that way: in each
    coordinate a rounding of it and of the triangle's extent in it, so a thin
    triangle is not flat for being thin, nor one far from the origin in
    another coordinate.
    """
    eps = float(np.finfo(np.float64).eps)
    local = triangles - triangles[:, :1]
    normal = np.cross(local[:, 1], local[:, 2])
    twice = np.linalg.norm(normal, axis=1)
    sides = np.roll(triangles, -1, axis=1) - triangles
    lengths = np.linalg.norm(sides, axis=2)
    longest = np.argmax(lengths, axis=1)
    rows = np.arange(len(triangles))
    length = np.maximum(lengths[rows, longest], 1e-300)
    along = sides[rows, longest] / length[:, None]
    unit = np.divide(
        normal, twice[:, None], out=np.zeros_like(normal), where=twice[:, None] > 0.0
    )
    across = np.cross(unit, along)  # in the plane, across the longest side
    noise = 64.0 * eps * (np.abs(triangles).max(axis=1) + np.ptp(triangles, axis=1))
    return twice / length <= np.einsum("nk,nk->n", np.abs(across), noise)


def _clip_inside(
    corners: FloatArray, points: FloatArray, surface: _Surface
) -> IntArray | None:
    """Clip a ring's ears inside a closed surface, the least first.

    An ear is three points in turn round the ring. Each clipped leaves two new
    ears, so each ear is looked at once. *points* are the ring's *corners* in
    the frame of *surface*, where whether an ear is inside is found.

    Returns:
        The triangles, as positions in the ring, ``None`` if some ring left
        has no ear inside the surface.
    """
    left = list(range(len(corners)))
    found: dict[tuple[int, int, int], float] = {}
    out: list[tuple[int, int, int]] = []
    while True:
        size = len(left)
        ears = [(left[k - 1], left[k], left[(k + 1) % size]) for k in range(size)]
        if size == 3:
            ears = ears[1:2]  # the last triangle, once
        new = [e for e in ears if e not in found]
        if new:
            rows = np.asarray(new, dtype=np.int64)
            tri = corners[rows]
            area = 0.5 * np.linalg.norm(
                np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
            )
            ok = ~_degenerate(tri)
            ok[ok] = _contained(points[rows[ok]], surface)
            found.update(zip(new, np.where(ok, area, np.inf).tolist(), strict=True))
        k = min(range(len(ears)), key=lambda e: found[ears[e]])
        if not np.isfinite(found[ears[k]]):
            return None
        out.append(ears[k])
        if size == 3:
            return np.asarray(out, dtype=np.int64)
        del left[k]


def _frame(points: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the frame of a cell: its least point and its extent, by coordinate.

    In it each coordinate is from the cell's least by its extent, so the cell
    is about a unit cube there, however thin, or far from the origin.
    """
    origin = points.min(axis=0)
    extent = np.ptp(points, axis=0)
    return origin, np.maximum(extent, max(float(extent.max()), 1e-300) * 1e-300)


def _inside_triangles(
    corners: FloatArray, boundary: FloatArray, warp: FloatArray | None = None
) -> IntArray | None:
    """Cut a ring of points into triangles of them inside a closed surface.

    The ring's ear clipping seen along its normal, if its triangles are all
    inside *boundary*, see :func:`_contained`; else of the triangles of its
    points inside it, those of least area in all, by dynamic programming over
    the ring with no projection, so a ring bent round a cell's notch is cut
    along the cell and not across the notch. A long ring has its ears inside
    clipped first, the least first, and is searched only if small enough to
    be searched at a bounded cost. A triangle with a side through the surface
    is left out before it is looked at.

    All is found in the cell's frame, see :func:`_frame`. A point within a
    rounding of a triangle of the surface, as one interpolated on a face, is
    on it, and so is one within *warp*, how far the nodes of the face the
    triangle stands for are off its plane, along each coordinate, ``(3,)`` or
    ``(t, 3)`` for each triangle: each projected on the direction a distance
    is taken in, so a coordinate unsure for its rounding, or a face for its
    warp, makes no other unsure.

    Returns:
        The triangles ``(w - 2, 3)``, as positions in the ring, ``None`` if no
        such triangles cover the ring.
    """
    width = len(corners)
    # In the cell's own frame, each coordinate from its least by its extent:
    # inside, through and on are the same there, and a rounding of each
    # coordinate is one of its own, so a thin cell, or one far off in another
    # coordinate, is cut as a round one near the origin
    eps = float(np.finfo(np.float64).eps)
    origin, extent = _frame(boundary.reshape(-1, 3))
    noise = 64.0 * eps * (np.abs(origin) + extent) / extent
    off = np.zeros(3) if warp is None else np.asarray(warp, dtype=np.float64)
    off = np.broadcast_to(off, (len(boundary), 3))
    surface = _surface((boundary - origin) / extent, 1e-9 + noise + off / extent)
    points = (corners - origin) / extent

    def area(tri: FloatArray) -> FloatArray:
        return 0.5 * np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )

    clipped = _ear_clip(corners, _newell(corners[None])[0])
    if clipped is not None:
        tri = corners[clipped]
        inside = _contained(points[clipped], surface)
        if not _degenerate(tri).any() and inside.all():
            return clipped
    if width > _CLIPPED:
        clipped = _clip_inside(corners, points, surface)
        if clipped is not None:
            return clipped
        size = len(surface.triangles)
        if width * (width - 1) * (width - 2) // 6 * size > _SEARCHED:
            return None
    # Sides through the surface, or with their middle outside it, first
    i, j = np.triu_indices(width, 1)
    good = np.zeros((width, width), dtype=bool)
    through = _pierced(points[i], points[j], surface)
    on, inside = _locate((points[i] + points[j]) / 2.0, surface)
    good[i, j] = ~through & inside
    deep = np.zeros((width, width), dtype=bool)  # a middle off the surface
    deep[i, j] = inside & ~on
    triples = np.array(list(itertools.combinations(range(width), 3)), dtype=np.int64)
    p, m, q = triples.T
    triples = triples[good[p, m] & good[m, q] & good[p, q]]
    tri = corners[triples]
    size_ok = ~_degenerate(tri)
    triples, tri = triples[size_ok], tri[size_ok]
    cost = np.full((width, width, width), np.inf)
    if len(triples):
        p, m, q = triples.T
        known = deep[p, m] | deep[m, q] | deep[p, q]
        ok = _contained(points[triples], surface, known)
        p, m, q = triples[ok].T
        cost[p, m, q] = area(tri[ok])
    best = np.full((width, width), np.inf)
    best[np.arange(width - 1), np.arange(1, width)] = 0.0
    choice = np.zeros((width, width), dtype=np.int64)
    for span in range(2, width):
        for p0 in range(width - span):
            q0 = p0 + span
            values = (
                best[p0, p0 + 1 : q0]
                + best[p0 + 1 : q0, q0]
                + cost[p0, p0 + 1 : q0, q0]
            )
            pick = int(np.argmin(values))
            best[p0, q0] = values[pick]
            choice[p0, q0] = p0 + 1 + pick
    if not np.isfinite(best[0, width - 1]):
        return None
    out, stack = [], [(0, width - 1)]
    while stack:
        p0, q0 = stack.pop()
        if q0 - p0 < 2:
            continue
        m0 = int(choice[p0, q0])
        out.append((p0, m0, q0))
        stack += [(p0, m0), (m0, q0)]
    return np.asarray(out, dtype=np.int64)


def _join(
    segments: IntArray, owners: IntArray, extra: tuple[IntArray, IntArray]
) -> tuple[IntArray, IntArray]:
    """Return the segments and owners with *extra* ones after them.

    Returns:
        The segments and their owners.
    """
    if not len(extra[0]):
        return segments, owners
    return np.concatenate([segments, extra[0]]), np.concatenate([owners, extra[1]])


def _distinct_sorted(rows: IntArray) -> IntArray:
    """Return each row's distinct values, sorted, a repeat replaced by -1 first."""
    rows = np.sort(rows, axis=1)
    repeat = np.zeros(rows.shape, dtype=bool)
    repeat[:, 1:] = rows[:, 1:] == rows[:, :-1]
    return np.sort(np.where(repeat, -1, rows), axis=1)


def _ring_segments(rings: IntArray, owners: IntArray) -> tuple[IntArray, IntArray]:
    """Return the edges of node rings as segments, edges of a repeated node left out."""
    u, v = rings, np.roll(rings, -1, axis=1)
    keep = u != v
    return (
        np.column_stack([u[keep], v[keep]]),
        np.broadcast_to(owners[:, None], u.shape)[keep],
    )


def _places(
    on: npt.NDArray[np.bool_], grid: Sequence[npt.NDArray[Any]] | FloatArray
) -> IntArray:
    """Return a place for each node: nodes on the plane at one point share one.

    Cells meeting on the plane with nodes of their own there, as blocks joined
    without merging their nodes, have their faces in the plane at one place.
    Points within the rounding of float64 of each axis are at one place.
    """
    from scipy.spatial import KDTree

    place = np.arange(len(on), dtype=np.int64)
    idx = np.flatnonzero(on)
    if len(idx) < 2:
        return place
    xyz = np.column_stack([np.asarray(g, dtype=np.float64)[idx] for g in grid])
    # Within the rounding of each axis on its own: coordinates large along one
    # axis do not make nodes apart along another one place
    tol = _ROUNDINGS * float(np.finfo(np.float64).eps) * np.abs(xyz).max(axis=0)
    scaled = xyz / np.where(tol > 0.0, tol, 1.0)
    pairs = KDTree(scaled).query_pairs(1.0, p=np.inf, output_type="ndarray")
    if not len(pairs):
        return place
    _, label = csgraph.connected_components(
        sparse.coo_array(
            (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
            shape=(len(idx), len(idx)),
        ),
        directed=False,
    )
    first = np.full(int(label.max()) + 1, len(idx), dtype=np.int64)
    np.minimum.at(first, label, np.arange(len(idx)))
    place[idx] = idx[first[label]]
    return place


def _flat_faces(
    blocks: Iterator[tuple[IntArray, IntArray]] | list[tuple[IntArray, IntArray]],
    on: npt.NDArray[np.bool_],
    dimension: int,
    place: IntArray,
) -> tuple[IntArray, IntArray, IntArray]:
    """Return the faces of cells lying in the plane: keys, node rings and cells.

    Cells are given by corners, faces of bricks in 3-D, edges of their rings in
    2-D. A face needs *dimension* distinct nodes, so is not a point or an edge;
    its key is the distinct places of its nodes, sorted after -1 for each repeat.
    """
    keys, rings, owners = [], [], []
    for corners, ids in blocks:
        touch = on[corners].sum(axis=1) >= dimension
        if not touch.any():
            continue
        corners, ids = corners[touch], ids[touch]
        if dimension == 3:
            faces = corners[:, np.asarray(_BRICK_FACES)]  # (k, 6, 4)
        else:
            faces = np.stack([corners, np.roll(corners, -1, axis=1)], axis=2)
        per = faces.shape[1]
        faces = faces.reshape(-1, faces.shape[2])
        flat = on[faces].all(axis=1)
        faces, owner = faces[flat], np.repeat(ids, per)[flat]
        key = _distinct_sorted(place[faces])
        enough = (key >= 0).sum(axis=1) >= dimension
        keys.append(key[enough])
        rings.append(faces[enough])
        owners.append(owner[enough])
    if not keys:
        width = 4 if dimension == 3 else 2
        empty = np.zeros((0, width), dtype=np.int64)
        return empty, empty, np.zeros(0, dtype=np.int64)
    return np.concatenate(keys), np.concatenate(rings), np.concatenate(owners)


def _repeated(keys: IntArray) -> npt.NDArray[np.bool_]:
    """Return which rows of *keys* are equal to another row."""
    order = np.lexsort(keys.T[::-1])
    ranked = keys[order]
    same = np.zeros(len(keys), dtype=bool)
    if len(keys) > 1:
        equal = (ranked[1:] == ranked[:-1]).all(axis=1)
        same[order[1:][equal]] = True
        same[order[:-1][equal]] = True
    return same


def _faces_in_plane(
    crossed: list[tuple[IntArray, IntArray]],
    quiet: list[tuple[IntArray, IntArray]],
    f: FloatArray,
    dimension: int,
    place: IntArray,
) -> tuple[IntArray, IntArray]:
    """Return the boundary faces in the plane of cells on its positive side.

    A face of a *quiet* cell, one with no node below the plane, lying in it is
    the boundary unless a *crossed* cell has it too, which cuts it.

    Returns:
        The faces as segments of node keys, and the cell of each.
    """
    on = f == 0.0
    keys, rings, owners = _flat_faces(quiet, on, dimension, place)
    if not len(keys):
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    others, _, _ = _flat_faces(crossed, on, dimension, place)
    alone = ~_repeated(np.concatenate([keys, others]))[: len(keys)]
    if rings.shape[1] == 2:  # an edge, in 2-D, is its own segment
        return rings[alone], owners[alone]
    return _ring_segments(rings[alone], owners[alone])


def _poly_faces_in_plane(
    offsets: IntArray,
    nodes: IntArray,
    left: IntArray,
    right: IntArray,
    f: FloatArray,
    dimension: int,
    place: IntArray,
) -> tuple[IntArray, IntArray]:
    """Return the boundary faces in the plane of poly cells on its positive side.

    Unless another face in the plane is at the same place, as that of a cell
    across a seam whose nodes are not merged.

    Returns:
        The faces as segments of node keys, and the cell of each.
    """
    counts = np.diff(offsets)
    face_of = np.repeat(np.arange(len(counts)), counts)
    on_face = np.bincount(face_of, weights=f[nodes] == 0.0, minlength=len(counts))
    flat = (on_face == counts) & (counts >= dimension)
    boundary = flat & ((left < 0) | (right < 0))
    if not boundary.any():
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    # The lowest value at a node of each cell: no node below the plane
    cells = max(int(left.max(initial=-1)), int(right.max(initial=-1))) + 1
    low = np.full(cells, np.inf)
    face_low = np.minimum.reduceat(f[nodes], offsets[:-1]) if len(nodes) else low[:0]
    for side in (left, right):
        has = side >= 0
        np.minimum.at(low, side[has], face_low[has])
    # Every face in the plane by the places of its nodes, to find those met twice
    faces = np.flatnonzero(flat)
    width = int(counts[faces].max())
    keys = np.full((len(faces), width), -1, dtype=np.int64)
    for count in np.unique(counts[faces]):
        rows = np.flatnonzero(counts[faces] == count)
        ring = nodes[offsets[faces[rows]][:, None] + np.arange(count)]
        keys[rows, width - count :] = _distinct_sorted(place[ring])
    keys = np.sort(keys, axis=1)
    alone = ~_repeated(keys)
    segments, owners = [], []
    for count in np.unique(counts[faces]):
        rows = np.flatnonzero((counts[faces] == count) & boundary[faces] & alone)
        picked = faces[rows]
        cell = np.where(left[picked] >= 0, left[picked], right[picked])
        keep = low[cell] >= 0.0
        rings = nodes[offsets[picked[keep]][:, None] + np.arange(count)]
        if dimension == 2:
            seg = rings[:, :2]
            real = seg[:, 0] != seg[:, 1]
            segments.append(seg[real])
            owners.append(cell[keep][real])
        else:
            seg, own = _ring_segments(rings, cell[keep])
            segments.append(seg)
            owners.append(own)
    if not segments:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(segments), np.concatenate(owners)


def _apply(
    weights: sparse.csr_array, src: Source | None, piece: Piece | None
) -> FloatArray:
    if piece is not None:
        return weights @ piece.coords
    assert src is not None
    columns = [weights @ np.asarray(g, dtype=np.float64) for g in src.grid]
    return np.column_stack(columns)


def _finish(
    weights: sparse.csr_array,
    coords: FloatArray,
    dimension: int,
    cells: list[tuple[IntArray, IntArray]],
    piece: Piece | None,
) -> Piece:
    """Return the new piece, its weights taken back to the nodes of the zone."""
    parts: list[Any] = [dimension, weights.indptr, weights.indices]
    for corners, owners in cells:
        parts += [corners, owners]
    if piece is not None:  # owners are the cells of the zone already
        parts.insert(0, piece.digest)
        weights = sparse.csr_array(weights @ piece.weights)
    return Piece(weights, coords, dimension, cells, digest=digest(*parts))


def _cut_blocks(
    blocks: list[tuple[IntArray, IntArray]],
    positive: npt.NDArray[np.bool_],
    f: FloatArray,
    n: int,
    dimension: int,
    by_edge: bool = False,
) -> tuple[IntArray, IntArray]:
    """Cut cells given by corners into segments (or points, for bars).

    Returns:
        The segments as point keys, a bar's point twice, and their cells.
    """
    segments, owners = [], []
    for corners, ids in blocks:
        if not len(corners):
            continue
        if dimension == 1:  # bars: the crossing is a point, kept as a segment to itself
            side = positive[corners]
            cut = side[:, 0] != side[:, 1]
            keys = _edge_keys(corners[cut, 0], corners[cut, 1], f, n, by_edge)
            segments.append(np.column_stack([keys, keys]))
            owners.append(ids[cut])
            continue
        side = positive[corners]
        cut = side.any(axis=1) & ~side.all(axis=1)
        corners, ids = corners[cut], ids[cut]
        if dimension == 2:
            seg, own = _cut_rings(corners, ids, positive, f, n, by_edge)
        else:
            faces = corners[:, np.asarray(_BRICK_FACES)].reshape(-1, 4)
            seg, own = _cut_rings(
                faces, np.repeat(ids, len(_BRICK_FACES)), positive, f, n, by_edge
            )
        segments.append(seg)
        owners.append(own)
    if not segments:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(segments), np.concatenate(owners)


def _cut_faces(
    offsets: IntArray,
    nodes: IntArray,
    left: IntArray,
    right: IntArray,
    positive: npt.NDArray[np.bool_],
    f: FloatArray,
    grid: Sequence[npt.NDArray[Any]],
    dimension: int,
    field: bool = False,
) -> tuple[IntArray, IntArray]:
    """Cut the faces of a poly zone, the segments or points going to their cells.

    A face goes to each of its cells, left and right, that exists: a boundary
    face may have its cell on either side. A polygon or face crossed four times
    or more pairs its crossings along the line through them: the face is cut
    once, for both its cells, so they agree. For a *field*, every crossing is
    keyed by its edge, and faces and polygons are cut by their rings of nodes,
    see :func:`_pair_rings`.

    Returns:
        The segments as point keys, and the cell of each.
    """
    n = len(f)
    counts = np.diff(offsets)
    if dimension == 2:  # polygon edges: a crossing is a point of both cells
        start, end = nodes[offsets[:-1]], nodes[offsets[:-1] + 1]
        cut = positive[start] != positive[end]
        u, v = start[cut], end[cut]
        faces = np.flatnonzero(cut)
        cells, take = _sides(faces, left, right)
        u, v = u[take], v[take]
        if not field:
            return pair_crossings(
                _edge_keys(u, v, f, n), cells, _crossing(u, v, f, grid)
            )
        # A field's polygons are cut by their rings of nodes, see _pair_rings
        crossed = np.unique(cells)
        own_left, own_right = np.isin(left, crossed), np.isin(right, crossed)
        found = rings_of(
            np.concatenate([left[own_left], right[own_right]]),
            np.concatenate([start[own_left], start[own_right]]),
            np.concatenate([end[own_left], end[own_right]]),
            n,
        )
        return _stack([
            _pair_rings(r, c, positive, f, grid, _box_frames(_ring_points(r, grid)))
            for r, c in found
        ])
    segments, owners = [], []
    if field:  # the frames of the crossed faces alone, see _face_frames
        if len(nodes):
            first = np.minimum(offsets[:-1], len(nodes) - 1)  # empty faces: none
            above = np.add.reduceat(positive[nodes].astype(np.int64), first)
            above = np.where(counts > 0, above, 0)
        else:
            above = np.zeros(len(counts), dtype=np.int64)
        cut = np.flatnonzero((above > 0) & (above < counts))
        origin = np.zeros((len(counts), 3))
        extent = np.ones((len(counts), 3))
        origin[cut], extent[cut] = _face_frames(offsets, nodes, left, right, grid, cut)
    for count in np.unique(counts):
        faces = np.flatnonzero(counts == count)
        rings = nodes[offsets[faces][:, None] + np.arange(count)]
        side = positive[rings]
        crossings = (side != np.roll(side, -1, axis=1)).sum(axis=1)
        if field:  # by the rings of nodes, see _pair_rings
            crossed = crossings > 0
            frames = (origin[faces[crossed]], extent[faces[crossed]])
            seg, own = _pair_rings(
                rings[crossed], faces[crossed], positive, f, grid, frames
            )
            segments.append(seg)
            owners.append(own)
            continue
        simple = crossings == 2
        seg, own = _cut_rings(rings[simple], faces[simple], positive, f, n, field)
        segments.append(seg)
        owners.append(own)
        many = crossings > 2  # a concave face: pair its crossings along the line
        if many.any():
            cross = side[many] != np.roll(side[many], -1, axis=1)
            row, at = np.nonzero(cross)
            u = rings[many][row, at]
            v = rings[many][row, (at + 1) % count]
            seg, own = pair_crossings(
                _edge_keys(u, v, f, n, field),
                faces[many][row],
                _crossing(u, v, f, grid),
            )
            segments.append(seg)
            owners.append(own)
    if not segments:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    seg, face = np.concatenate(segments), np.concatenate(owners)
    cells, take = _sides(face, left, right)
    return seg[take], cells


def _stack(parts: list[tuple[IntArray, IntArray]]) -> tuple[IntArray, IntArray]:
    """Return segments and owners of *parts* one after another."""
    if not parts:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate([p for p, _ in parts]), np.concatenate([o for _, o in parts])


def _pair_rings(
    rings: IntArray,
    owners: IntArray,
    positive: npt.NDArray[np.bool_],
    f: FloatArray,
    grid: Sequence[npt.NDArray[Any]],
    frames: tuple[FloatArray, FloatArray],
) -> tuple[IntArray, IntArray]:
    """Cut a field's polygons or poly faces, rings of nodes of one width.

    A convex one joins the nodes above the level across it, cutting off each
    run of nodes below, as the faces of classic cells: by its nodes and not
    their numbers. A concave one, where a segment between two crossings may
    leave it, is cut into triangles of its nodes first, as
    :func:`_ear_clip` cuts a ring, the same whatever its numbering, and its
    triangles are cut: the contour stays inside it, through points on the
    diagonals. A face is cut once for both its cells, so they agree. One
    crossing itself, seen along its normal, is cut as a convex one. Whether
    convex, and how cut, is found in each ring's frame of *frames*, origins
    and extents ``(r, 3)``, see :func:`_face_frames`: the same for a zone
    scaled along a coordinate, and whatever its other cells.

    Returns:
        The segments as point keys, and the owner of each.
    """
    n = len(f)
    origin, extent = frames  # a cell thin one way as a round one
    corners = (_ring_points(rings, grid) - origin[:, None]) / extent[:, None]
    convex = _convex(corners) if rings.shape[1] > 3 else np.ones(len(rings), bool)
    normals = _newell(corners)
    triangles, of = [], []
    crossing = 0
    for row in np.flatnonzero(~convex):
        clipped = _ear_clip(corners[row], normals[row])
        if clipped is None:
            convex[row] = True
            crossing += 1
            continue
        triangles.append(rings[row][clipped])
        of.append(np.full(len(clipped), owners[row], dtype=np.int64))
    if crossing:
        warnings.warn(
            f"{crossing} concave faces cross themselves seen along their normals, "
            "and are cut as if convex: the isosurface may leave them there.",
            stacklevel=5,
        )
    found = [_cut_rings(rings[convex], owners[convex], positive, f, n, True)]
    if triangles:
        found.append(
            _cut_rings(
                np.concatenate(triangles), np.concatenate(of), positive, f, n, True
            )
        )
    return _stack(found)


def _box_frame(lo: FloatArray, hi: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return frames of boxes ``(..., 3)`` from their least and greatest points.

    As :func:`_frame`, but an extent no wider than a rounding of the box, as of
    a face flat along a coordinate, is taken as that rounding: it is not blown
    up to a unit.
    """
    eps = float(np.finfo(np.float64).eps)
    extent = hi - lo
    widest = extent.max(axis=-1, keepdims=True)
    rounding = 64.0 * eps * (np.maximum(np.abs(lo), np.abs(hi)) + widest)
    return lo, np.maximum(np.maximum(extent, rounding), 1e-300)


def _box_frames(corners: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the frame of each polygon, a ring of points ``(r, w, 3)``.

    By its own box, but no coordinate's extent less than the lesser of the
    other two: a polygon has two ways in its plane, and is thin across it.
    Scaled so, a polygon flat but for a bump off its plane, as by rounding,
    keeps that bump as small beside it, not blown up to its own size; a
    plane polygon stays plane, however scaled, and a polygon thin one way in
    its plane is still as a round one.
    """
    lo, hi = corners.min(axis=1), corners.max(axis=1)
    extent = hi - lo
    others = np.minimum(np.roll(extent, 1, axis=-1), np.roll(extent, -1, axis=-1))
    return _box_frame(lo, lo + np.maximum(extent, others))


def _face_frames(
    offsets: IntArray,
    nodes: IntArray,
    left: IntArray,
    right: IntArray,
    grid: Sequence[npt.NDArray[Any]],
    faces: IntArray,
) -> tuple[FloatArray, FloatArray]:
    """Return the frame of each of *faces* of a poly zone, by the box of its cells.

    The box about both cells of a face, or its one: the same for either cell,
    and of them alone, not of other cells of the zone, however far. Only the
    faces of those cells are read, so a cut through few cells of a large zone
    costs little.

    Returns:
        The origin and extent of each of *faces* ``(len(faces), 3)``.
    """
    if not len(faces):
        return np.zeros((0, 3)), np.ones((0, 3))
    # No cell is -1, and -2 and below are boundary connections: none here
    left, right = np.maximum(left, -1), np.maximum(right, -1)
    total = int(max(left.max(initial=-1), right.max(initial=-1))) + 2
    sides = np.concatenate([left[faces], right[faces]])
    cells = np.unique(sides[sides >= 0])
    place = np.full(total, -1, dtype=np.int64)  # each cell's row, -1 for none
    place[cells] = np.arange(len(cells))
    mine = np.zeros(len(left), dtype=bool)  # the faces of those cells
    mine[faces] = True  # a face with no cell has its own box
    mine |= (place[left] >= 0) | (place[right] >= 0)
    counts = np.diff(offsets)
    of_cells = np.flatnonzero(mine & (counts > 0))
    counts = counts[of_cells]
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    at = np.repeat(offsets[of_cells] - starts, counts) + np.arange(counts.sum())
    lo, hi = np.zeros((len(of_cells), 3)), np.zeros((len(of_cells), 3))
    for axis, g in enumerate(list(grid)[:3]):
        values = np.asarray(g, dtype=np.float64)[nodes[at]]
        if len(of_cells):
            lo[:, axis] = np.minimum.reduceat(values, starts)
            hi[:, axis] = np.maximum.reduceat(values, starts)
    cell_lo = np.full((len(cells), 3), np.inf)
    cell_hi = np.full((len(cells), 3), -np.inf)
    for side in (left[of_cells], right[of_cells]):
        where = place[side]
        known = where >= 0
        np.minimum.at(cell_lo, where[known], lo[known])
        np.maximum.at(cell_hi, where[known], hi[known])
    row = np.full(len(left), -1, dtype=np.int64)
    row[of_cells] = np.arange(len(of_cells))
    row = row[faces]
    found = (row >= 0)[:, None]
    face_lo = np.where(found, lo[np.maximum(row, 0)], np.inf)  # faces are in lo
    face_hi = np.where(found, hi[np.maximum(row, 0)], -np.inf)
    for side in (left[faces], right[faces]):
        where = place[side]
        known = where >= 0
        face_lo[known] = np.minimum(face_lo[known], cell_lo[where[known]])
        face_hi[known] = np.maximum(face_hi[known], cell_hi[where[known]])
    return _box_frame(face_lo, face_hi)


def _ring_points(rings: IntArray, grid: Sequence[npt.NDArray[Any]]) -> FloatArray:
    """Return the points of rings of nodes ``(r, w, 3)``, 0 for a missing axis."""
    out = np.zeros((*rings.shape, 3))
    for axis, g in enumerate(list(grid)[:3]):
        out[..., axis] = np.asarray(g, dtype=np.float64)[rings]
    return out


def _convex(corners: FloatArray) -> npt.NDArray[np.bool_]:
    """Return whether each ring of points ``(r, w, 3)`` turns one way.

    Seen along its normal: convex, or straight at some points.
    """
    if not len(corners):
        return np.zeros(0, dtype=bool)
    normal = _newell(corners)
    edges = np.roll(corners, -1, axis=1) - corners
    turn = np.einsum("rwd,rd->rw", np.cross(np.roll(edges, 1, axis=1), edges), normal)
    scale = np.abs(turn).max(axis=1, keepdims=True)
    return (turn >= -1e-12 * scale).all(axis=1)


def _sides(
    faces: IntArray, left: IntArray, right: IntArray
) -> tuple[IntArray, IntArray]:
    """Return the cells of *faces* that exist, and the face entry of each."""
    entries = np.arange(len(faces))
    lc, rc = left[faces], right[faces]
    has_left, has_right = lc >= 0, rc >= 0
    return (
        np.concatenate([lc[has_left], rc[has_right]]),
        np.concatenate([entries[has_left], entries[has_right]]),
    )


def _crossing(
    u: IntArray, v: IntArray, f: FloatArray, grid: Sequence[npt.NDArray[Any]]
) -> FloatArray:
    """Return the points where the plane cuts the edges ``u``-``v``."""
    fu, fv = f[u], f[v]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(fu == 0.0, 0.0, np.where(fv == 0.0, 1.0, fu / (fu - fv)))
    return np.column_stack([
        np.asarray(g[u], dtype=np.float64) * (1.0 - w)
        + np.asarray(g[v], dtype=np.float64) * w
        for g in grid
    ])


def pair_crossings(
    keys: IntArray, cells: IntArray, xyz: FloatArray
) -> tuple[IntArray, IntArray]:
    """Pair the crossings of each polygon into segments, along the cutting line.

    A polygon, convex or not, is inside between its first and second crossing
    along the line, its third and fourth, and so on. A node touching the plane
    from one side is crossed twice at one point, and leaves no segment.

    Returns:
        The segments as point keys, and the cell of each.
    """
    if not len(keys):
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    order = np.lexsort((keys, cells))
    keys, cells, xyz = keys[order], cells[order], xyz[order]
    twice = (keys[1:] == keys[:-1]) & (cells[1:] == cells[:-1])
    drop = np.r_[twice, False] | np.r_[False, twice]
    keys, cells, xyz = keys[~drop], cells[~drop], xyz[~drop]
    if not len(keys):
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    # Position along the line: from the first crossing toward the farthest one
    starts = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
    sizes = np.diff(np.r_[starts, len(cells)])
    group = np.repeat(np.arange(len(starts)), sizes)
    offset = xyz - xyz[starts][group]
    far = np.lexsort((-np.einsum("ij,ij->i", offset, offset), group))
    farthest = far[starts]
    t = np.einsum("ij,ij->i", offset, offset[farthest][group])
    order = np.lexsort((t, group))
    keys, cells, group = keys[order], cells[order], group[order]
    even = np.repeat(sizes % 2 == 0, sizes)
    keys, cells = keys[even], cells[even]
    return keys.reshape(-1, 2), cells[::2]


# ======================================================================================
# Chaining segments into rings and lines
# ======================================================================================


def _walk(
    neighbors: IntArray, starts: IntArray
) -> tuple[list[IntArray], npt.NDArray[np.bool_]]:
    """Follow each start through vertices of at most two neighbors.

    Returns:
        The vertices of each walk, and whether it closed back on its start.
    """
    count = len(starts)
    current = starts.copy()
    previous = np.full(count, -1, dtype=np.int64)
    alive = np.ones(count, dtype=bool)
    closed = np.zeros(count, dtype=bool)
    steps = [current.copy()]
    limit = len(neighbors) + 1
    for _ in range(limit):
        first, second = neighbors[current, 0], neighbors[current, 1]
        following = np.where(first != previous, first, second)
        ended = alive & ((following < 0) | (following == starts))
        closed |= ended & (following == starts)
        alive &= ~ended
        if not alive.any():
            break
        previous = np.where(alive, current, previous)
        current = np.where(alive, following, current)
        steps.append(np.where(alive, current, -1))
    table = np.stack(steps, axis=1)
    return [row[row >= 0] for row in table], closed


def _neighbors(a: IntArray, b: IntArray, count: int) -> tuple[IntArray, IntArray]:
    """Return two neighbors of every vertex, -1 for missing, and the degrees."""
    ends = np.concatenate([a, b])
    others = np.concatenate([b, a])
    degree = np.bincount(ends, minlength=count)
    order = np.argsort(ends, kind="stable")
    ends, others = ends[order], others[order]
    first = np.searchsorted(ends, np.arange(count))
    table = np.full((count, 2), -1, dtype=np.int64)
    has1 = degree >= 1
    table[has1, 0] = others[first[has1]]
    has2 = degree >= 2
    table[has2, 1] = others[first[has2] + 1]
    return table, degree


def _components(a: IntArray, b: IntArray, count: int) -> IntArray:
    graph = sparse.coo_array(
        (np.ones(len(a), dtype=np.int8), (a, b)), shape=(count, count)
    )
    return csgraph.connected_components(graph, directed=False)[1].astype(np.int64)


def rings_of(
    owner: IntArray, a: IntArray, b: IntArray, num_points: int
) -> list[tuple[IntArray, IntArray]]:
    """Close the segments of each cell into rings of points.

    A cell whose segments do not close, a point of it in other than two of
    them, is left out.

    Returns:
        Rings grouped by length, as ``(rings, cells)``.
    """
    if not len(a):
        return []
    span = np.int64(num_points)
    keys, inverse = np.unique(
        np.concatenate([owner * span + a, owner * span + b]), return_inverse=True
    )
    half = len(a)
    u, v = inverse[:half], inverse[half:]
    neighbors, degree = _neighbors(u, v, len(keys))
    bad = degree != 2
    if bad.any():
        drop = np.unique(keys[bad] // span)
        keep = ~np.isin(owner, drop)
        return rings_of(owner[keep], a[keep], b[keep], num_points)
    labels = _components(u, v, len(keys))
    _, starts = np.unique(labels, return_index=True)
    walks, _ = _walk(neighbors, starts.astype(np.int64))
    groups: dict[int, tuple[list[IntArray], list[int]]] = {}
    for start, walk in zip(starts, walks, strict=True):
        if len(walk) < 3:
            continue
        rings, cells = groups.setdefault(len(walk), ([], []))
        rings.append(keys[walk] % span)
        cells.append(int(keys[start] // span))
    return [
        (np.stack(rings).astype(np.int64), np.asarray(cells, dtype=np.int64))
        for _, (rings, cells) in sorted(groups.items())
    ]


@dataclass
class Polyline:
    """Points of a chained line, and the cell of each of its segments."""

    points: IntArray
    cells: IntArray
    closed: bool


def polylines(segments: IntArray, cells: IntArray, num_points: int) -> list[Polyline]:
    """Chain segments into lines, open or closed, one per connected set.

    A point shared by more than two segments, where lines would branch, breaks
    the lines there: each line ends at it.

    Returns:
        The lines, with the points of a closed line not repeated.
    """
    if not len(segments):
        return []
    ends = np.array(segments, dtype=np.int64).ravel()
    degree = np.bincount(ends, minlength=num_points)
    branch = degree[ends] > 2
    point_of = np.r_[np.arange(num_points, dtype=np.int64), ends[branch]]
    ends[branch] = num_points + np.arange(int(branch.sum()))  # an end of its own
    a, b = ends[0::2], ends[1::2]
    num_points = len(point_of)
    used = np.unique(np.concatenate([a, b]))
    local = np.full(num_points, -1, dtype=np.int64)
    local[used] = np.arange(len(used))
    u, v = local[a], local[b]
    neighbors, degree = _neighbors(u, v, len(used))
    labels = _components(u, v, len(used))
    # Start an open line at its first end, a closed one at its first point
    order = np.lexsort((np.arange(len(used)), degree != 1, labels))
    _, first = np.unique(labels[order], return_index=True)
    starts = order[first]
    walks, closed = _walk(neighbors, starts.astype(np.int64))
    pair_keys = np.minimum(u, v) * len(used) + np.maximum(u, v)
    by_key = np.argsort(pair_keys)
    lines = []
    for walk, is_closed in zip(walks, closed, strict=True):
        ends = np.r_[walk, walk[:1]] if is_closed else walk
        steps = np.minimum(ends[:-1], ends[1:]) * len(used) + np.maximum(
            ends[:-1], ends[1:]
        )
        found = by_key[np.searchsorted(pair_keys, steps, sorter=by_key)]
        lines.append(Polyline(point_of[used[walk]], cells[found], bool(is_closed)))
    return lines


# ======================================================================================
# Ordered slices
# ======================================================================================


def ordered_cut(
    dims: tuple[int, ...], f: FloatArray
) -> tuple[sparse.csr_array, tuple[int, ...], int, tuple[IntArray, IntArray]] | None:
    """Return an ordered slice, if one index crosses the plane once on every line.

    Along that index, each line of the grid has one cell with nodes on both
    sides, all lines from the same side, so the slice keeps the other indices:
    an IJK zone cut across I is a JK zone. Lines crossing from either side
    would meet where they change, at faces whose nodes are above and below in
    turn, which the cells cut one by one join rightly. ``None`` when no index
    does, for an unstructured slice.

    Returns:
        The weights of the slice points, in Fortran order, their dimensions,
        the index cut, and the nodes of the edge each point is on.
    """
    values = f.reshape(dims, order="F")
    side = values >= 0.0
    strides = np.cumprod((1, *dims[:-1]))
    for axis in range(len(dims)):
        if dims[axis] < 2:
            continue
        change = np.diff(side, axis=axis)
        if not (change.sum(axis=axis) == 1).all():
            continue
        first = np.take(side, 0, axis=axis)  # crossing once, the first node tells
        if first.any() and not first.all():
            continue
        low = change.argmax(axis=axis)  # the cell crossing on each line
        others = [a for a in range(len(dims)) if a != axis]
        grids = np.indices(tuple(dims[a] for a in others))
        base = sum(
            np.ravel(grids[k], order="F") * strides[a] for k, a in enumerate(others)
        )
        lows = np.ravel(low, order="F")
        p = np.asarray(base + lows * strides[axis], dtype=np.int64)
        q = p + strides[axis]
        fp, fq = f[p], f[q]
        w = np.where(fp == 0.0, 0.0, fp / (fp - fq))
        rows = np.arange(len(p))
        weights = sparse.csr_array(
            (np.r_[1.0 - w, w], (np.r_[rows, rows], np.r_[p, q])),
            shape=(len(p), len(f)),
        )
        out = tuple(dims[a] for a in others) or (1,)
        return weights, out, axis, (p, q)
    return None


def clip_points(piece: Piece, normal: Sequence[float], offset: float) -> Piece | None:
    """Keep the points of a piece of points on the positive side of a plane.

    Returns:
        The points left, ``None`` if there are none.
    """
    f = piece.coords @ np.asarray(normal, dtype=np.float64) + float(offset)
    return _keep_points(piece, f >= 0.0)


def clip_lines(piece: Piece, normal: Sequence[float], offset: float) -> Piece | None:
    """Keep the part of a line piece on the positive side of a plane.

    A segment crossing the plane ends at it, at a new point.

    Returns:
        The clipped piece, ``None`` if nothing is left.
    """
    f = piece.coords @ np.asarray(normal, dtype=np.float64) + float(offset)
    blocks = piece.fe_cells()
    segments = np.concatenate([c for c, _ in blocks])
    owners = np.concatenate([o for _, o in blocks])
    side = f[segments] >= 0.0
    keep = side.all(axis=1)
    cross = side.any(axis=1) & ~keep
    inside, outside = segments[cross][side[cross]], segments[cross][~side[cross]]
    fp, fq = f[inside], f[outside]
    w = fp / (fp - fq)
    count = piece.num_points
    new = np.arange(len(inside), dtype=np.int64) + count
    # A segment from a point on the plane ends at that point: it has no length
    new = np.where(fp == 0.0, inside, new)
    rows = np.arange(len(inside))
    step = sparse.csr_array(
        (np.r_[1.0 - w, w], (np.r_[rows, rows], np.r_[inside, outside])),
        shape=(len(inside), count),
    )
    weights = sparse.csr_array(sparse.vstack([piece.weights, step @ piece.weights]))
    coords = np.vstack([piece.coords, step @ piece.coords])
    segments = np.concatenate([segments[keep], np.column_stack([inside, new])])
    owners = np.concatenate([owners[keep], owners[cross]])
    segments, owners = _drop_zero_length(segments, owners)
    if not len(segments):
        return None
    return Piece(weights, coords, 1, [(segments, owners)], precision=piece.precision)


# ======================================================================================
# Combining pieces
# ======================================================================================


def orient(rings: IntArray, coords: FloatArray, normal: Sequence[float]) -> IntArray:
    """Return *rings* turned so that each runs counterclockwise about *normal*."""
    if coords.shape[1] != 3 or not len(rings):
        return rings
    flip = _newell(coords[rings]) @ np.asarray(normal, dtype=np.float64) < 0
    rings = rings.copy()
    rings[flip] = rings[flip][:, ::-1]
    return rings


def _split_quads(rings: IntArray, coords: FloatArray) -> tuple[IntArray, IntArray]:
    """Split quadrilaterals across their shorter diagonals; triangles stay.

    Returns:
        The triangles, and the ring each came from.

    Raises:
        ValueError: For rings of other than three or four points.
    """
    count, width = rings.shape
    source = np.arange(count, dtype=np.int64)
    if width == 3:
        return rings, source
    if width != 4:
        raise ValueError(f"Rings of {width} points are not split here.")
    corners = coords[rings]
    first = corners[:, 0] - corners[:, 2]
    second = corners[:, 1] - corners[:, 3]
    shorter = np.einsum("ij,ij->i", first, first) <= np.einsum(
        "ij,ij->i", second, second
    )
    if corners.shape[2] == 3:  # a diagonal outside a concave one folds it
        normal = _newell(corners)  # the sum of the halves' normals, either way

        def unfolded(half: FloatArray) -> npt.NDArray[np.bool_]:
            along = np.einsum("ij,ij->i", half, normal)
            return (along > 0.0) & (along < np.einsum("ij,ij->i", normal, normal))

        by_first = unfolded(np.cross(corners[:, 1] - corners[:, 0], -first))
        by_second = unfolded(np.cross(corners[:, 2] - corners[:, 1], -second))
        shorter = np.where(by_first == by_second, shorter, by_first)
    split = np.where(
        shorter[:, None, None],
        np.array([[0, 1, 2], [0, 2, 3]]),
        np.array([[1, 2, 3], [1, 3, 0]]),
    )
    out = np.take_along_axis(rings[:, None, :], split, axis=2).reshape(-1, 3)
    return out, np.repeat(source, 2)


def facing(
    triangles: IntArray, coords: FloatArray, up: FloatArray, rings: IntArray
) -> IntArray:
    """Return *triangles* turned to run counterclockwise about *up*, ring by ring.

    The triangles of a ring run its way round, so they turn together: the way
    *up* takes them, weighted by area, decides. A ring where it is 0 is kept.
    *rings* numbers the ring of each triangle, from 0.
    """
    if coords.shape[1] != 3 or not len(triangles):
        return triangles
    corners = coords[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    vote = np.bincount(rings, weights=np.einsum("ij,ij->i", normal, up))
    flip = vote[rings] < 0.0
    triangles = triangles.copy()
    triangles[flip] = triangles[flip][:, ::-1]
    return triangles


def uphill_triangles(
    rings: IntArray, coords: FloatArray, up: FloatArray
) -> tuple[IntArray, IntArray]:
    """Split triangles and quadrilaterals into triangles facing the way *up* grows.

    *up* is at the points: the two triangles of a quadrilateral turn together,
    as :func:`facing` turns a ring's.

    Returns:
        The triangles, and the ring each came from.
    """
    triangles, source = _split_quads(rings, coords)
    return facing(triangles, coords, up[triangles].sum(axis=1), source), source


def quads_of(rings: IntArray) -> tuple[IntArray, IntArray]:
    """Split convex rings into quadrilaterals, a triangle repeating its last node.

    Returns:
        The quadrilaterals, and the ring each came from.
    """
    count, length = rings.shape
    pattern = []
    k = 1
    while k + 2 <= length - 1:
        pattern.append((0, k, k + 1, k + 2))
        k += 2
    if k + 1 == length - 1:
        pattern.append((0, k, k + 1, k + 1))
    columns = np.asarray(pattern)
    quads = rings[:, columns].reshape(-1, 4)
    source = np.repeat(np.arange(count, dtype=np.int64), len(pattern))
    return quads, source
