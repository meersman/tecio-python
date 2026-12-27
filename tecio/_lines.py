"""Many straight lines through the cells of zones, cell by cell.

:meth:`Dataset.slice_line <tecio.Dataset.slice_line>` cuts one line through the zones
by two planes that hold it (one in a 2-D grid), looking at every cell. Here a line
starts in one cell and steps to the neighbor behind the face where it leaves, so the
cost grows with the cells crossed, not with the zone. Every line of a batch takes its
step at once.

The points are those of ``slice_line``, cell by cell: with the same planes, a face is
cut by the first plane along two of its edges (the crossings paired as
:func:`tecio._cut._cut_rings` pairs them, so a warped face gives the same pieces to
both its cells), and that piece by the second plane. A point is linear along the
edges of the face, on at most four of its nodes, and the same from both cells. In a
2-D grid the face is an edge, and the point where the line's plane crosses it. The
start and the end are interpolated between the points of their cell around them,
as ``slice_line`` clips its line.

A line leaves a cell through the first face past where it came in. A line through a
node or along an edge can touch a cell at one point only; it then goes on in a cell
around the nodes of that point that holds a piece of the line after it. A node on a
plane counts as on its positive side, as for slices, so a line along a face goes
through the cells on the negative side of its first plane. On the boundary, where
that side has no cell, as past a step in a wall, the sides of its planes are
turned, and turned back where that side has a cell again: the cells
``slice_line`` takes. A first plane that only touches the cells at a line's
start, as along the edge of a box turned 45 degrees about it, gives way to other
planes through the line; so does one that only touches a zone ahead, where the
line passes through a node of its boundary. A node within the rounding of
float64 of a plane is on it.

Neighbors come from the index in ordered zones and from one pass over the faces of
other zones, once per grid and call.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._constants import ValueLocation, ZoneType
from ._cut import IntArray, Source, source_of, var_position
from ._elements import _BRICK_FACES
from ._nondim import NondimState, set_state
from ._probe import Locator

if TYPE_CHECKING:
    from ._dataset import Dataset
    from ._zone import Zone

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
StrArray = npt.NDArray[Any]  # of str

# How a line ended
END = "end"  # reached its end
LEFT = "left"  # left the zones before its end
OUTSIDE = "outside"  # no cell holds its start

# The sides of the planes a line along the boundary tries after its own, by the
# number of planes: its plane turned in a 2-D grid, either or both in 3-D
_TURNS = {1: ([-1.0],), 2: ([-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0])}
# Other planes through a line, for a 3-D line whose first plane only touches the
# cells at its start, as along an edge of a box turned 45 degrees about it
_ROTATIONS = ("swap", "half", "half swap")

_QUAD_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))
# The face across each face of an ordered cell, and the index it steps along
_ORDERED_STEP = {
    3: ((2, -1), (2, 1), (1, -1), (0, 1), (1, 1), (0, -1)),
    2: ((1, -1), (0, 1), (1, 1), (0, -1)),
}
_ORDERED_OPPOSITE = {3: (1, 0, 4, 5, 2, 3), 2: (2, 3, 0, 1)}
_HOPS = 64  # cells tried around a node or edge before a line is given up
_OUTSIDE = 1e-3  # how far, for the size of its cell, a start may be outside it
# Roundings of a coordinate a point may be off a plane and be on it, as for slices
_ROUNDINGS_EPS = 4.0 * float(np.finfo(np.float64).eps)
# A piece of a line shorter than this, for its length and coordinates, is a point
_SPAN = 1e3 * 16 * float(np.finfo(np.float64).eps)
# Roundings of float64 a distance along a line may be off by
_ROUNDING = 16 * float(np.finfo(np.float64).eps)


def line_planes(
    start: FloatArray, end: FloatArray
) -> tuple[FloatArray, float, list[FloatArray]]:
    """Return the unit direction, the length and the normals of the line's planes.

    In 3-D, two planes through the line, the first normal to the axis the line
    is least along; in 2-D, the line's own plane.

    Raises:
        ValueError: If the points are the same, or not of 2 or 3 coordinates.
    """
    direction = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if length == 0.0:
        raise ValueError("The line needs two different points.")
    unit = direction / length
    if len(unit) == 3:
        helper = np.eye(3)[int(np.argmin(np.abs(unit)))]
        first = np.cross(unit, helper)
        first /= np.linalg.norm(first)
        return unit, length, [first, np.cross(unit, first)]
    if len(unit) == 2:
        return unit, length, [np.array([-unit[1], unit[0]])]
    raise ValueError(f"A line needs 2 or 3 coordinates, got {len(unit)}.")


# ======================================================================================
# Cells and their neighbors
# ======================================================================================


class Mesh:
    """The cells of one zone, their faces and the neighbor behind each face.

    The faces of a cell are rings of nodes of one width, ``(faces, ring)``:
    classic and FEMIXED cells as bricks or quadrilaterals with repeated nodes, poly
    cells padded with their last node, and with faces of one node to their
    largest number of faces. A repeated node adds no crossing.
    """

    def __init__(self, zone: Zone, grid: Sequence[str]) -> None:
        self.src: Source = source_of(zone, grid)
        self.locator = Locator(self.src)
        self.dimension = self.src.dimension
        # Hold the grid arrays, whose ids key this mesh in its dataset's cache
        self._anchors = [zone._vars[var_position(zone, name)]._values for name in grid]
        self.poly = self.src.is_poly
        self.ordered = self.src.zone.zone_type is ZoneType.ORDERED
        self._table: tuple[IntArray, IntArray] | None = None
        self._boundary: _Boundary | None = None
        if self.poly:
            self._poly_faces()
        else:
            self.faces_of = np.asarray(
                _BRICK_FACES if self.dimension == 3 else _QUAD_EDGES, dtype=np.int64
            )
            self.width = len(self.faces_of)

    @property
    def num_cells(self) -> int:
        return int(self.src.zone.num_elements)

    def xyz(self, nodes: IntArray) -> FloatArray:
        """Return the coordinates of *nodes* in float64, ``(*nodes.shape, d)``."""
        return np.stack(
            [np.asarray(g[nodes], dtype=np.float64) for g in self.src.grid], axis=-1
        )

    def _poly_faces(self) -> None:
        offsets, nodes, left, right = self.src.faces()
        counts = np.diff(offsets)
        ring = int(counts.max(initial=2))
        last = offsets[1:] - 1
        slot = np.minimum(offsets[:-1, None] + np.arange(ring), last[:, None])
        self._face_rings = nodes[slot]  # (faces, ring)
        # The faces of each cell, in a table padded with -1
        face = np.arange(len(left), dtype=np.int64)
        cell = np.r_[left, right]
        both = np.r_[face, face]
        keep = cell >= 0
        cell, both = cell[keep], both[keep]
        order = np.argsort(cell, kind="stable")
        cell, both = cell[order], both[order]
        starts = np.searchsorted(cell, np.arange(self.num_cells + 1))
        per = np.diff(starts)
        self.width = int(per.max(initial=1))
        table = np.full((self.num_cells, self.width), -1, dtype=np.int64)
        local = np.arange(len(cell)) - np.repeat(starts[:-1], per)
        table[cell, local] = both
        self._cell_faces = table
        # The local index of each face in its left and right cell
        side = np.full((len(left), 2), -1, dtype=np.int64)
        is_left = (left[both] == cell) & ~(
            (right[both] == cell) & (left[both] == right[both])
        )
        side[both[is_left], 0] = local[is_left]
        side[both[~is_left], 1] = local[~is_left]
        self._left, self._right, self._side = left, right, side

    def rings(self, cells: IntArray) -> IntArray:
        """Return the node rings of the faces of *cells*, ``(cells, faces, ring)``."""
        if not self.poly:
            return self.locator.corners(cells)[:, self.faces_of]
        faces = self._cell_faces[cells]
        rings = self._face_rings[np.maximum(faces, 0)]
        # A missing face is the first node of the cell's first face, alone
        return np.where(faces[..., None] >= 0, rings, rings[:, :1, :1])

    def cell_nodes(self, cells: IntArray) -> IntArray:
        """Return the nodes of *cells*, some repeated."""
        if not self.poly:
            return self.locator.corners(cells)
        return self.rings(cells).reshape(len(cells), -1)

    def neighbors(self, cells: IntArray, faces: IntArray) -> tuple[IntArray, IntArray]:
        """Return the cell behind each face, and its face there, -1 for none."""
        if self.ordered:
            return self._ordered_neighbors(cells, faces)
        if self.poly:
            face = self._cell_faces[cells, faces]
            left, right = self._left[face], self._right[face]
            from_left = left == cells
            other = np.where(from_left, right, left)
            local = np.where(from_left, self._side[face, 1], self._side[face, 0])
            return np.where(other >= 0, other, -1), np.where(other >= 0, local, -1)
        cell_of, face_of = self._face_table()
        slot = cells * self.width + faces
        return cell_of[slot], face_of[slot]

    def _ordered_neighbors(
        self, cells: IntArray, faces: IntArray
    ) -> tuple[IntArray, IntArray]:
        dims = tuple(n - 1 for n in self.src.dims or ())
        index = np.array(np.unravel_index(cells, dims, order="F")).reshape(
            len(dims), -1
        )
        step = np.asarray(_ORDERED_STEP[len(dims)], dtype=np.int64)[faces]
        index[step[:, 0], np.arange(len(cells))] += step[:, 1]
        size = np.asarray(dims)[:, None]
        inside = np.all((index >= 0) & (index < size), axis=0)
        other = np.ravel_multi_index(
            tuple(np.clip(index, 0, size - 1)), dims, order="F"
        )
        opposite = np.asarray(_ORDERED_OPPOSITE[len(dims)], dtype=np.int64)[faces]
        return np.where(inside, other, -1), np.where(inside, opposite, -1)

    def _face_keys(self, rings: IntArray) -> tuple[IntArray, BoolArray]:
        """Return each face as its distinct nodes, sorted, and if it is a face."""
        key = np.sort(rings, axis=1)
        repeat = np.zeros(key.shape, dtype=bool)
        repeat[:, 1:] = key[:, 1:] == key[:, :-1]
        key = np.sort(np.where(repeat, -1, key), axis=1)
        # A face has 3 nodes, an edge 2: fewer is a corner of a collapsed cell
        return key, (key >= 0).sum(axis=1) >= self.dimension

    def _face_table(self) -> tuple[IntArray, IntArray]:
        """Match the faces of all cells, once.

        Returns:
            By ``cell * faces + face``, the cell behind the face and its face there,
            -1 for none.
        """
        if self._table is not None:
            return self._table
        count, width = self.num_cells, self.width
        rings = self.rings(np.arange(count, dtype=np.int64)).reshape(count * width, -1)
        key, real = self._face_keys(rings)
        order = np.lexsort(key.T[::-1])
        same = np.all(key[order][1:] == key[order][:-1], axis=1) & real[order][1:]
        a, b = order[:-1][same], order[1:][same]
        behind = np.full(count * width, -1, dtype=np.int64)
        behind[a], behind[b] = b, a
        self._real = real
        self._table = (
            np.where(behind >= 0, behind // width, -1),
            np.where(behind >= 0, behind % width, -1),
        )
        return self._table

    def cells_around(self, nodes: IntArray) -> tuple[IntArray, IntArray]:
        """Return the cells around *nodes*, as ``(entry, cell)`` pairs."""
        return self.locator._cells_of_nodes(nodes)

    # -- The boundary --------------------------------------------------------------

    @property
    def boundary(self) -> _Boundary:
        """The faces of the zone with no cell behind them."""
        if self._boundary is None:
            cells, faces = self._boundary_faces()
            x = self.xyz(self._rings_of(cells, faces))
            self._boundary = _Boundary(cells, faces, x.min(axis=1), x.max(axis=1))
        return self._boundary

    def _rings_of(self, cells: IntArray, faces: IntArray) -> IntArray:
        """Return the node rings of one face of each cell, ``(cells, ring)``."""
        if self.poly:
            return self._face_rings[self._cell_faces[cells, faces]]
        corners = self.locator.corners(cells)
        return np.take_along_axis(corners, self.faces_of[faces], axis=1)

    def _boundary_faces(self) -> tuple[IntArray, IntArray]:
        if self.ordered:
            dims = tuple(n - 1 for n in self.src.dims or ())
            cells, faces = [], []
            for face, (axis, step) in enumerate(_ORDERED_STEP[len(dims)]):
                index = [np.arange(n) for n in dims]
                index[axis] = np.array([0 if step < 0 else dims[axis] - 1])
                mesh = np.meshgrid(*index, indexing="ij")
                ids = np.ravel_multi_index(
                    tuple(m.ravel() for m in mesh), dims, order="F"
                )
                cells.append(ids)
                faces.append(np.full(len(ids), face, dtype=np.int64))
            cells_, faces_ = np.concatenate(cells), np.concatenate(faces)
            # Drop faces collapsed to an edge or a point
            _, real = self._face_keys(self._rings_of(cells_, faces_))
            return cells_[real], faces_[real]
        if self.poly:
            face = np.flatnonzero((self._left < 0) | (self._right < 0))
            cell = np.where(self._left[face] >= 0, self._left[face], self._right[face])
            local = np.where(
                self._left[face] >= 0, self._side[face, 0], self._side[face, 1]
            )
            return cell, local
        cell_of, _ = self._face_table()
        slots = np.flatnonzero((cell_of < 0) & self._real)
        return slots // self.width, slots % self.width


@dataclass
class _Boundary:
    """Faces with no cell behind them, and their boxes, in groups of boxes."""

    cells: IntArray
    faces: IntArray
    low: FloatArray
    high: FloatArray
    _groups: tuple[FloatArray, FloatArray] | None = None

    _GROUP = 64

    def groups(self) -> tuple[FloatArray, FloatArray]:
        """Return the boxes of groups of 64 faces.

        Returns:
            The low and high corners of the box of faces ``64 g`` to ``64 g + 63``.
        """
        if self._groups is None:
            n, size = len(self.cells), self._GROUP
            pad = -n % size
            low = np.r_[self.low, np.repeat(self.low[-1:], pad, axis=0)]
            high = np.r_[self.high, np.repeat(self.high[-1:], pad, axis=0)]
            self._groups = (
                low.reshape(-1, size, low.shape[1]).min(axis=1),
                high.reshape(-1, size, high.shape[1]).max(axis=1),
            )
        return self._groups

    def hits(self, a: FloatArray, b: FloatArray) -> tuple[IntArray, IntArray]:
        """Return the faces whose boxes the segments ``a``-``b`` pass through.

        Returns:
            ``(segment, face)`` pairs.
        """
        if not len(self.cells) or not len(a):
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        low, high = self.groups()
        seg, group = _segment_boxes(a, b, low, high)
        if not len(seg):
            return seg, group
        face = group[:, None] * self._GROUP + np.arange(self._GROUP)
        seg = np.repeat(seg, self._GROUP)
        face = face.ravel()
        ok = face < len(self.cells)
        seg, face = seg[ok], face[ok]
        keep = _segment_box(a[seg], b[seg], self.low[face], self.high[face])
        return seg[keep], face[keep]


def _segment_box(
    a: FloatArray, b: FloatArray, low: FloatArray, high: FloatArray
) -> BoolArray:
    """Return whether each segment ``a``-``b`` passes through its box (slabs)."""
    span = np.maximum(high - low, 0.0)
    pad = 1e-9 * (
        span.max(axis=1, keepdims=True) + np.abs(low).max(axis=1, keepdims=True)
    )
    low, high = low - pad, high + pad
    d = b - a
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (low - a) / d
        t1 = (high - a) / d
    flat = d == 0.0
    inside = (a >= low) & (a <= high)
    near = np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(t0, t1))
    far = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(t0, t1))
    enter = np.maximum(near.max(axis=1), 0.0)
    leave = np.minimum(far.min(axis=1), 1.0)
    return enter <= leave


def _segment_boxes(
    a: FloatArray,
    b: FloatArray,
    low: FloatArray,
    high: FloatArray,
    chunk: int = 1 << 22,
) -> tuple[IntArray, IntArray]:
    """Return ``(segment, box)`` pairs of segments through boxes, in parts."""
    per = max(1, chunk // max(len(low), 1))
    segs, boxes = [], []
    for first in range(0, len(a), per):
        part = np.arange(first, min(first + per, len(a)))
        seg = np.repeat(part, len(low))
        box = np.tile(np.arange(len(low)), len(part))
        keep = _segment_box(a[seg], b[seg], low[box], high[box])
        segs.append(seg[keep])
        boxes.append(box[keep])
    return np.concatenate(segs), np.concatenate(boxes)


def meshes_of(zones: Sequence[Zone], grid: Sequence[str]) -> list[Mesh]:
    """Return the cells of each zone for lines, made once for zones sharing a grid.

    They are made for one call of ``slice_lines``, its batches and their
    ``extend``, and go with them: the coordinates may change in place between
    calls, and the cells with them.
    """
    from ._slicing import _grid_key

    made: dict[tuple[Any, ...], Mesh] = {}
    out = []
    for zone in zones:
        key = _grid_key(zone, grid)
        if key not in made:
            made[key] = Mesh(zone, grid)
        out.append(made[key])
    return out


# ======================================================================================
# Where lines cross the faces of cells
# ======================================================================================


@dataclass
class _Lines:
    """The lines of a batch: start, direction, length and planes."""

    start: FloatArray  # (m, d)
    unit: FloatArray  # (m, d)
    length: FloatArray  # (m,)
    normals: FloatArray  # (m, planes, d)
    offsets: FloatArray  # (m, planes)
    # The planes as made, which a line along a face goes back to where it can
    base_normals: FloatArray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    base_offsets: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))

    def __post_init__(self) -> None:
        if self.base_normals.shape != self.normals.shape:
            self.base_normals = self.normals.copy()
            self.base_offsets = self.offsets.copy()

    def turned(self, rows: IntArray) -> BoolArray:
        """Return which lines of *rows* have planes other than as made."""
        return (self.normals[rows] != self.base_normals[rows]).any(axis=(1, 2))

    def turn(self, rows: IntArray, turn: Sequence[float]) -> None:
        """Turn the sides of the planes of lines *rows*: ``-1`` turns a plane."""
        sign = np.asarray(turn, dtype=np.float64)
        self.normals[rows] *= sign[None, :, None]
        self.offsets[rows] *= sign[None, :]

    def rotate(self, kind: str) -> None:
        """Make every line's two planes others through it.

        ``"swap"`` takes the second first, ``"half"`` and ``"half swap"`` the planes
        halfway between them, the sum first or second.
        """
        self.normals, self.offsets = _rotated(self.normals, self.offsets, kind)
        # The planes the line is made with, as ``slice_line`` keeps them
        self.base_normals = self.normals.copy()
        self.base_offsets = self.offsets.copy()

    def take(self, rows: IntArray) -> _Lines:
        return _Lines(
            self.start[rows],
            self.unit[rows],
            self.length[rows],
            self.normals[rows],
            self.offsets[rows],
            self.base_normals[rows],
            self.base_offsets[rows],
        )


def _rotated(
    normals: FloatArray, offsets: FloatArray, kind: str
) -> tuple[FloatArray, FloatArray]:
    """Return two planes through each line other than *normals* and *offsets*.

    ``"swap"`` takes the second first, ``"half"`` and ``"half swap"`` the planes
    halfway between them, the sum first or second.
    """
    n1, n2 = normals[:, 0], normals[:, 1]
    o1, o2 = offsets[:, 0], offsets[:, 1]
    if kind == "swap":
        pairs = ((n2, o2), (n1, o1))
    else:
        h = np.sqrt(0.5)
        plus, minus = (h * (n1 + n2), h * (o1 + o2)), (h * (n1 - n2), h * (o1 - o2))
        pairs = (plus, minus) if kind == "half" else (minus, plus)
    return (
        np.stack([pairs[0][0], pairs[1][0]], axis=1),
        np.stack([pairs[0][1], pairs[1][1]], axis=1),
    )


def _lines(starts: FloatArray, ends: FloatArray) -> _Lines:
    units, lengths, normals = [], [], []
    for a, b in zip(starts, ends, strict=True):
        unit, length, planes = line_planes(a, b)
        units.append(unit)
        lengths.append(length)
        normals.append(planes)
    normal = np.asarray(normals, dtype=np.float64)
    offset = -np.einsum("mpd,md->mp", normal, starts)
    return _Lines(
        starts.astype(np.float64),
        np.asarray(units),
        np.asarray(lengths),
        normal,
        offset,
    )


@dataclass
class _Crossings:
    """Points where lines cross the faces of cells: one row each."""

    row: IntArray  # the (line, cell) row
    face: IntArray  # the face of the cell
    t: FloatArray  # distance along the line from its start
    nodes: IntArray  # (k, 4) nodes of the point
    weights: FloatArray  # (k, 4)
    slack: FloatArray  # how far t may be off, by rounding

    def subset(self, keep: BoolArray) -> _Crossings:
        return _Crossings(
            self.row[keep],
            self.face[keep],
            self.t[keep],
            self.nodes[keep],
            self.weights[keep],
            self.slack[keep],
        )


def _edge_point(fu: FloatArray, fv: FloatArray) -> FloatArray:
    """Return where the plane cuts edges whose ends have values *fu*, *fv*."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(fu == 0.0, 0.0, np.where(fv == 0.0, 1.0, fu / (fu - fv)))


def crossings(
    mesh: Mesh,
    cells: IntArray,
    lines: _Lines,
    which: IntArray,
    rings: IntArray | None = None,
) -> _Crossings:
    """Return where each line ``which[r]`` crosses the faces of cell ``cells[r]``.

    Give *rings* ``(r, faces, ring)`` to look at those faces only.
    """
    if rings is None:
        rings = mesh.rings(cells)
    x = mesh.xyz(rings)  # (r, faces, ring, d)
    n1 = lines.normals[which, 0]
    # The sides of the first plane as slice_line takes them, the same at a node
    # from every cell, a node within the rounding of its coordinates on it; the
    # points from the line's start, so that their rounding is of their distance
    # from it, not of the size of the coordinates
    f1 = np.einsum("rfkd,rd->rfk", x, n1) + lines.offsets[which, 0][:, None, None]
    near = np.abs(f1) <= _on_planes(mesh, lines, which, 0)[:, None, None]
    if near.any():
        f1[near] = 0.0
    pos1 = f1 >= 0.0
    x -= lines.start[which][:, None, None, :]
    if mesh.dimension == 2:
        u, v = rings[..., 0], rings[..., 1]
        cut = pos1[..., 0] != pos1[..., 1]
        r, fc = np.nonzero(cut)
        w = _edge_point(f1[r, fc, 0], f1[r, fc, 1])
        p = (1 - w)[:, None] * x[r, fc, 0] + w[:, None] * x[r, fc, 1]
        nodes = np.column_stack([u[r, fc], v[r, fc]])
        weights = np.column_stack([1 - w, w])
    else:
        r, fc, nodes, weights, p = _face_pieces(
            rings,
            x,
            f1,
            pos1,
            lines,
            which,
            along=mesh.poly,
            on2=_on_planes(mesh, lines, which, 1),
        )
    t = np.einsum("kd,kd->k", p, lines.unit[which[r]])
    # The same point from the cells on either side of the face differs by the
    # rounding of the face's nodes from the start
    scale = np.abs(x[r, fc]).max(axis=(1, 2), initial=0.0)
    return _Crossings(r, fc, t, nodes, weights, _ROUNDING * (scale + np.abs(t)))


def _on_planes(mesh: Mesh, lines: _Lines, which: IntArray, plane: int) -> FloatArray:
    """Return how far from plane *plane* of each line a point is on it.

    By the rounding of float64 arithmetic on the zone's coordinates along the
    normal, and on the plane's offset, as :func:`tecio._cut.snap` takes it for
    ``slice_line``.
    """
    normals = lines.normals[which, plane]
    scale = np.linalg.norm(normals, axis=1)
    return (
        np.abs(normals) @ mesh.src.arithmetic
        + _ROUNDINGS_EPS * np.abs(lines.offsets[which, plane])
    ) / np.where(scale > 0, scale, 1.0)


def _face_pieces(
    rings, x, f1, pos1, lines: _Lines, which: IntArray, *, along: bool, on2: FloatArray
):
    """Cut faces by the first plane, and the pieces by the second.

    A face crossed twice gives one piece. A face crossed more often gives a piece
    between each crossing to the negative side and the next one back, as
    :func:`tecio._cut._cut_rings` pairs them, or, for the faces of polyhedra
    (*along*), between the first and second crossing along the cut, the third and
    fourth, and so on, as :func:`tecio._cut.pair_crossings` does.

    *x* is from the start of each line, so the second plane passes through 0.

    Returns:
        The row and face of each point, its nodes, weights and coordinates from
        the start of its line.
    """
    width = rings.shape[2]
    cross = pos1 != np.roll(pos1, -1, axis=2)
    count = cross.sum(axis=2)
    n2 = lines.normals[which, 1]
    parts: list[tuple[Any, ...]] = []
    for many in np.unique(count[count >= 2]):
        many = int(many)
        r, fc = np.nonzero(count == many)
        at = np.nonzero(cross[r, fc])[1].reshape(len(r), many)
        leaving = pos1[r, fc, at[:, 0]]
        at = np.where(leaving[:, None], at, np.roll(at, -1, axis=1))
        nxt = (at + 1) % width
        ru, fu_ = r[:, None], fc[:, None]
        u, v = rings[ru, fu_, at], rings[ru, fu_, nxt]
        w = _edge_point(f1[ru, fu_, at], f1[ru, fu_, nxt])
        xe = (1 - w)[..., None] * x[ru, fu_, at] + w[..., None] * x[ru, fu_, nxt]
        if along and many > 2:
            pairs = _pairs_along(u, v, w, xe)
        else:
            rows = np.repeat(np.arange(len(r)), many // 2)
            first = np.tile(np.arange(0, many, 2), len(r))
            pairs = (rows, first, first + 1)
        rows, ia, ib = pairs
        f2a = np.einsum("kd,kd->k", xe[rows, ia], n2[r[rows]])
        f2b = np.einsum("kd,kd->k", xe[rows, ib], n2[r[rows]])
        near = on2[r[rows]]
        f2a[np.abs(f2a) <= near] = 0.0
        f2b[np.abs(f2b) <= near] = 0.0
        cut = (f2a >= 0.0) != (f2b >= 0.0)
        if not cut.any():
            continue
        rows, ia, ib = rows[cut], ia[cut], ib[cut]
        w2 = _edge_point(f2a[cut], f2b[cut])
        wa, wb = w[rows, ia], w[rows, ib]
        nodes = np.column_stack([u[rows, ia], v[rows, ia], u[rows, ib], v[rows, ib]])
        weights = np.column_stack([
            (1 - w2) * (1 - wa),
            (1 - w2) * wa,
            w2 * (1 - wb),
            w2 * wb,
        ])
        p = (1 - w2)[:, None] * xe[rows, ia] + w2[:, None] * xe[rows, ib]
        parts.append((r[rows], fc[rows], nodes, weights, p))
    if not parts:
        d = x.shape[3]
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 4), dtype=np.int64),
            np.zeros((0, 4)),
            np.zeros((0, d)),
        )
    return tuple(np.concatenate(c) for c in zip(*parts, strict=True))


def _pairs_along(
    u: IntArray, v: IntArray, w: FloatArray, xe: FloatArray
) -> tuple[IntArray, IntArray, IntArray]:
    """Pair the crossings of concave faces along the cut, as ``pair_crossings``.

    A node on the plane met from one side is crossed twice at one point, and
    leaves no piece.

    Returns:
        The row, and the two crossings of each piece.
    """
    rows, ia, ib = [], [], []
    for row in range(len(u)):
        # The point of each crossing: a node on the plane is that node
        key = np.where(w[row] == 0.0, u[row], np.where(w[row] == 1.0, v[row], -1))
        key = np.where(key >= 0, key, -2 - np.arange(len(key)))
        unique, counts = np.unique(key, return_counts=True)
        keep = np.flatnonzero(~np.isin(key, unique[counts > 1]))
        if len(keep) % 2 or not len(keep):
            continue
        offset = xe[row, keep] - xe[row, keep[0]]
        far = offset[np.argmax(np.einsum("kd,kd->k", offset, offset))]
        keep = keep[np.argsort(offset @ far, kind="stable")]
        rows.append(np.full(len(keep) // 2, row))
        ia.append(keep[0::2])
        ib.append(keep[1::2])
    if not rows:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    return np.concatenate(rows), np.concatenate(ia), np.concatenate(ib)


# ======================================================================================
# Walking the lines
# ======================================================================================


@dataclass
class _Trace:
    """The points found so far, in the order found.

    A point where a line goes from one zone into the next is found in the zone it
    leaves; the same point in the zone it enters is kept as an alternate, for the
    values the first zone does not have.
    """

    line: list[IntArray] = field(default_factory=list)
    t: list[FloatArray] = field(default_factory=list)
    zone: list[IntArray] = field(default_factory=list)
    cell: list[IntArray] = field(default_factory=list)  # cell of the piece ending here
    nodes: list[IntArray] = field(default_factory=list)
    weights: list[FloatArray] = field(default_factory=list)
    size: int = 0  # the points so far
    last: dict[int, int] = field(default_factory=dict)  # each line's last point
    # Alternates: the point they are of, and the point in the zone entered
    other: list[IntArray] = field(default_factory=list)
    other_zone: list[IntArray] = field(default_factory=list)
    other_nodes: list[IntArray] = field(default_factory=list)
    other_weights: list[FloatArray] = field(default_factory=list)

    def add(self, line, t, zone, cell, nodes, weights) -> None:
        line = np.atleast_1d(line)
        self.line.append(line)
        self.t.append(np.atleast_1d(t))
        self.zone.append(np.broadcast_to(zone, line.shape).copy())
        self.cell.append(np.broadcast_to(cell, line.shape).copy())
        self.nodes.append(np.atleast_2d(nodes))
        self.weights.append(np.atleast_2d(weights))
        self.last.update(
            zip(line.tolist(), range(self.size, self.size + len(line)), strict=True)
        )
        self.size += len(line)

    def add_other(self, point, zone, nodes, weights) -> None:
        """Keep the point in the zone entered as an alternate of points *point*."""
        point = np.atleast_1d(point)
        self.other.append(point)
        self.other_zone.append(np.broadcast_to(zone, point.shape).copy())
        self.other_nodes.append(np.atleast_2d(nodes))
        self.other_weights.append(np.atleast_2d(weights))


def _blend(a_nodes, a_weights, b_nodes, b_weights, w):
    """Return the point ``(1 - w) a + w b`` as 8 nodes and weights."""
    return _compact(
        np.concatenate([a_nodes, b_nodes], axis=1),
        np.concatenate([(1 - w)[:, None] * a_weights, w[:, None] * b_weights], axis=1),
    )


def _compact(
    nodes: IntArray, weights: FloatArray, width: int = 8
) -> tuple[IntArray, FloatArray]:
    """Return points with each node once and no zero weight, *width* nodes wide.

    A point blends two points of faces, of 4 nodes each, so 8 is wide enough.
    """
    order = np.argsort(nodes, axis=1, kind="stable")
    nodes = np.take_along_axis(nodes, order, axis=1)
    weights = np.take_along_axis(weights, order, axis=1)
    rows, k = nodes.shape
    new = np.ones((rows, k), dtype=bool)
    new[:, 1:] = nodes[:, 1:] != nodes[:, :-1]
    group = np.cumsum(new, axis=1) - 1  # the slot of each node in its row
    summed = np.zeros((rows, k))
    np.add.at(summed, (np.repeat(np.arange(rows), k), group.ravel()), weights.ravel())
    first = np.zeros((rows, k), dtype=np.int64)
    first[np.repeat(np.arange(rows), k)[new.ravel()], group[new]] = nodes[new]
    keep = summed != 0.0
    # Move the kept slots to the left, in order
    rank = np.argsort(~keep, axis=1, kind="stable")
    summed = np.take_along_axis(summed, rank, axis=1)
    first = np.take_along_axis(first, rank, axis=1)
    kept = keep.sum(axis=1)
    out_nodes = np.repeat(first[:, :1], width, axis=1)
    out_weights = np.zeros((rows, width))
    slots = np.arange(width)[None, :] < kept[:, None]
    take = min(width, k)
    out_nodes[:, :take] = np.where(slots[:, :take], first[:, :take], first[:, :1])
    out_weights[:, :take] = np.where(slots[:, :take], summed[:, :take], 0.0)
    return out_nodes, out_weights


@dataclass
class _State:
    """Where each line of a batch is: its zone, cell and the last point found."""

    zone: IntArray
    cell: IntArray
    t: FloatArray  # distance of the last point found
    face: IntArray  # the face the line came in by, -1 at the start
    nodes: IntArray  # (m, 8) the last point emitted, its nodes and weights
    weights: FloatArray
    active: BoolArray
    status: StrArray
    hops: IntArray  # cells touched at one point in a row
    pending: BoolArray  # left a zone: look for the next zone ahead


def _first_cells(
    meshes: list[Mesh],
    lines: _Lines,
    zones: IntArray | None,
    cells: IntArray | None,
    tried: BoolArray | None = None,
) -> tuple[IntArray, IntArray]:
    """Return the zone and cell holding the start of each line, -1 for none.

    Zones ``tried[line, zone]`` are not looked in.
    """
    count = len(lines.length)
    if cells is not None:
        zone = np.zeros(count, dtype=np.int64) if zones is None else zones.copy()
        return zone, np.asarray(cells, dtype=np.int64).copy()
    if tried is None:
        tried = np.zeros((count, len(meshes)), dtype=bool)
    zone = np.full(count, -1, dtype=np.int64)
    cell = np.full(count, -1, dtype=np.int64)
    loose = np.zeros(count, dtype=bool)
    for z, mesh in enumerate(meshes):
        open_ = ~tried[:, z]
        if not open_.any():
            continue
        found, _, where, exact = mesh.locator.locate(lines.start)
        found &= open_
        take = found & ((zone < 0) | (loose & exact))
        zone[take], cell[take], loose[take] = z, where[take], ~exact[take]
    # A probe splits cells into tetrahedra, which leaves gaps where neighbors
    # split a warped face along other diagonals: test the cells around the
    # nearest nodes as the line cuts them instead
    for z, mesh in enumerate(meshes):
        lost = np.flatnonzero((zone < 0) & ~tried[:, z])
        if not len(lost):
            continue
        near = _near_cells(mesh, lines, lost)
        if near is None:
            continue
        owner, around = near
        _, c, _, after, inside = _pieces_at(
            mesh, around, lines, lost[owner], np.zeros(len(owner))
        )
        good = _near_start(mesh, around, c, after, inside)
        # A cell holding the start comes before one with it just outside
        good = np.flatnonzero(good)
        good = good[np.lexsort((~inside[good], owner[good]))]
        first = np.unique(owner[good], return_index=True)[1]
        zone[lost[owner[good][first]]] = z
        cell[lost[owner[good][first]]] = around[good][first]
    return zone, cell


def _near_cells(
    mesh: Mesh, lines: _Lines, which: IntArray, k: int = 8
) -> tuple[IntArray, IntArray] | None:
    """Return the cells around the *k* nodes nearest the starts of lines *which*.

    Returns:
        ``(entry, cell)`` pairs, the entry into *which*, or ``None`` if the zone
        is far from all of them.
    """
    from scipy.spatial import KDTree

    low, high, span = mesh.locator.extent
    start = lines.start[which]
    near = np.all((start >= low - 1e-9 * span) & (start <= high + 1e-9 * span), axis=1)
    if not near.any():
        return None
    if mesh.locator._tree is None:
        mesh.locator._tree = KDTree(mesh.locator.coords)
    k = min(k, mesh.src.num_nodes)
    _, nodes = mesh.locator._tree.query(start, k=k)
    nodes = np.asarray(nodes).reshape(len(which), -1)
    entry, cells = mesh.cells_around(nodes.ravel())
    pairs = np.unique(np.column_stack([entry // nodes.shape[1], cells]), axis=0)
    pairs = pairs[near[pairs[:, 0]]]
    return pairs[:, 0], pairs[:, 1]


def _near_start(
    mesh: Mesh, cells: IntArray, c: _Crossings, after: IntArray, inside: BoolArray
) -> BoolArray:
    """Return which cells hold their line's start, or have it just outside them.

    A start on a curved wall can be outside the faces of its cell, as the line
    cuts them, by rounding or by the curve of the face: up to a thousandth of
    the size of the cell.
    """
    out = ~inside & (after >= 0)
    if out.any():
        i = np.flatnonzero(out)
        x = mesh.xyz(mesh.cell_nodes(cells[i]))
        size = np.linalg.norm(x.max(axis=1) - x.min(axis=1), axis=1)
        out[i] = c.t[after[i]] <= _OUTSIDE * size
        # and in the cell past that crossing
        enter = np.full(len(cells), np.nan)
        enter[out] = c.t[after[out]]
        nxt = np.where(c.t > enter[c.row] + c.slack, c.t, np.inf)
        first = np.full(len(cells), np.inf)
        np.minimum.at(first, c.row, nxt)
        out &= _inside(c, len(cells), 0.5 * (enter + first))
    return inside | out


def _inside(c: _Crossings, rows: int, at: FloatArray) -> BoolArray:
    """Return whether the point at distance ``at[r]`` of each line is in cell ``r``.

    A line is in a cell, convex or not, past an odd number of its crossings.
    *at* should be between two crossings; NaN gives False.
    """
    before = c.t < at[c.row]
    count = np.bincount(c.row[before], minlength=rows)
    return (count % 2 == 1) & np.isfinite(at)


def _pieces_at(
    mesh: Mesh, cells: IntArray, lines: _Lines, which: IntArray, t: FloatArray
) -> tuple[BoolArray, _Crossings, IntArray, IntArray, BoolArray]:
    """Return which cells hold a piece of their line from *t* on.

    Returns:
        Whether each has a crossing after *t*, the crossings, and for each cell
        the crossing at or before *t* (-1 for none) and the first after it, and
        whether the line is in the cell just after *t*.
    """
    c = crossings(mesh, cells, lines, which)
    rows = len(cells)
    after = np.full(rows, -1, dtype=np.int64)
    before = np.full(rows, -1, dtype=np.int64)
    later = c.t > t[c.row] + c.slack
    if later.any():
        idx = np.flatnonzero(later)
        order = idx[np.lexsort((c.t[idx], c.row[idx]))]
        rr, first = np.unique(c.row[order], return_index=True)
        after[rr] = order[first]
    early = ~later
    if early.any():
        idx = np.flatnonzero(early)
        order = idx[np.lexsort((-c.t[idx], c.row[idx]))]
        rr, first = np.unique(c.row[order], return_index=True)
        before[rr] = order[first]
    holds = after >= 0
    middle = np.full(rows, np.nan)
    middle[holds] = 0.5 * (t[holds] + c.t[after[holds]])
    return holds, c, before, after, _inside(c, rows, middle)


def walk(
    meshes: list[Mesh],
    lines: _Lines,
    zones: IntArray | None = None,
    cells: IntArray | None = None,
) -> tuple[_Trace, StrArray, IntArray, IntArray]:
    """Follow every line from its start to its end, or until it leaves the zones.

    A line along a face takes the cells on the negative side of its planes. On the
    boundary of the zones, where that side has no cell, it is followed again with
    the sides of its planes turned, through the cells on the other side; in 3-D
    then with other planes through it, for a first plane that only touches the
    cells at its start.

    Returns:
        The points, the status of each line, and the zone and cell it ended in.
    """
    trace, status, zone, cell, first = _walk(meshes, lines, zones, cells)
    located = first[1] >= 0
    planes = lines.normals.shape[1]
    turns: list[list[float] | None] = list(_TURNS[planes])
    variants = [(None, turn) for turn in turns]
    if planes == 2:
        variants += [(r, t) for r in _ROTATIONS for t in [None, *turns]]
    touching: BoolArray | None = None
    for rotation, turn in variants:
        if rotation is not None and touching is None:
            # Other planes only for a first plane that touches the start's cell
            # without crossing it, as along the edge of a box turned about it
            touching = _touching(meshes, lines, *first)
        rows = np.flatnonzero(
            (status == OUTSIDE) & (located if rotation is None else touching)
        )
        if not len(rows):
            if rotation is None:
                continue
            break
        turned = lines.take(rows)
        if rotation is not None:
            turned.rotate(rotation)
        if turn is not None:
            turned.turn(np.arange(len(rows)), turn)
        again, status_of, zone_of, cell_of, _ = _walk(
            meshes,
            turned,
            None if zones is None else zones[rows],
            None if cells is None else np.asarray(cells)[rows],
        )
        # Only a piece of the line, not a point of it by rounding, counts
        real = _real(again, turned)
        new_index = np.full(again.size, -1, dtype=np.int64)
        at = 0
        for k, line in enumerate(again.line):
            keep = real[line]
            new_index[at : at + len(line)][keep] = trace.size + np.arange(
                int(keep.sum())
            )
            at += len(line)
            if keep.any():
                trace.add(
                    rows[line[keep]],
                    again.t[k][keep],
                    again.zone[k][keep],
                    again.cell[k][keep],
                    again.nodes[k][keep],
                    again.weights[k][keep],
                )
        for k, point in enumerate(again.other):
            keep = new_index[point] >= 0
            if keep.any():
                trace.add_other(
                    new_index[point[keep]],
                    again.other_zone[k][keep],
                    again.other_nodes[k][keep],
                    again.other_weights[k][keep],
                )
        took = rows[real]
        status[took], zone[took], cell[took] = (
            status_of[real],
            zone_of[real],
            cell_of[real],
        )
    return trace, status, zone, cell


def _real(trace: _Trace, lines: _Lines) -> BoolArray:
    """Return which lines have points apart by more than rounding along them."""
    count = len(lines.length)
    if not trace.line:
        return np.zeros(count, dtype=bool)
    line, t = np.concatenate(trace.line), np.concatenate(trace.t)
    low, high = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(low, line, t)
    np.maximum.at(high, line, t)
    size = lines.length + np.abs(lines.start).max(axis=1)
    return high - low > _SPAN * size


def _touching(
    meshes: list[Mesh], lines: _Lines, zone: IntArray, cell: IntArray
) -> BoolArray:
    """Return which lines' first plane meets the cell of their start, not crossing it.

    No node of the cell is on the far side of the plane, and one is on it.
    """
    out = np.zeros(len(cell), dtype=bool)
    for z, mesh in enumerate(meshes):
        rows = np.flatnonzero((zone == z) & (cell >= 0))
        if not len(rows):
            continue
        x = mesh.xyz(mesh.cell_nodes(cell[rows]))  # (r, k, d)
        f = np.einsum("rkd,rd->rk", x, lines.normals[rows, 0])
        f += lines.offsets[rows, 0][:, None]
        f = np.where(np.abs(f) <= _on_planes(mesh, lines, rows, 0)[:, None], 0.0, f)
        out[rows] = (f == 0.0).any(axis=1) & (
            (f >= 0.0).all(axis=1) | (f <= 0.0).all(axis=1)
        )
    return out


def _walk(
    meshes: list[Mesh],
    lines: _Lines,
    zones: IntArray | None,
    cells: IntArray | None,
) -> tuple[_Trace, StrArray, IntArray, IntArray, tuple[IntArray, IntArray]]:
    """Follow every line by the sides of its planes as they are.

    Returns:
        The points, the status of each line, the zone and cell it ended in, and
        the zone and cell holding its start, -1 for none.
    """
    count = len(lines.length)
    zone, cell = _first_cells(meshes, lines, zones, cells)
    first = zone.copy(), cell.copy()
    state = _State(
        zone=zone,
        cell=cell,
        t=np.zeros(count),
        face=np.full(count, -1, dtype=np.int64),
        nodes=np.zeros((count, 8), dtype=np.int64),
        weights=np.zeros((count, 8)),
        active=cell >= 0,
        status=np.where(cell >= 0, LEFT, OUTSIDE).astype("<U8"),
        hops=np.zeros(count, dtype=np.int64),
        pending=np.zeros(count, dtype=bool),
    )
    trace = _Trace()
    _start(meshes, lines, state, trace, state.active.copy())
    if cells is not None:
        # A cell given that holds no piece of its line from the start: search
        retry = (state.status == OUTSIDE) & (np.asarray(cells) >= 0)
        if retry.any():
            rows = np.flatnonzero(retry)
            zone_found, cell_found = _first_cells(meshes, lines.take(rows), None, None)
            ok = cell_found >= 0
            rows = rows[ok]
            state.zone[rows], state.cell[rows] = zone_found[ok], cell_found[ok]
            state.active[rows], state.status[rows] = True, LEFT
            selected = np.zeros(count, dtype=bool)
            selected[rows] = True
            _start(meshes, lines, state, trace, selected)
    # A start on a face between zones may be in a cell of the zone behind it: the
    # line goes on in the next zone holding a piece of it from the start
    tried = np.zeros((count, len(meshes)), dtype=bool)
    for _ in range(len(meshes) - 1):
        retry = (state.status == OUTSIDE) & (state.zone >= 0)
        tried[np.flatnonzero(retry), state.zone[retry]] = True
        retry &= ~tried.all(axis=1)
        if not retry.any():
            break
        rows = np.flatnonzero(retry)
        zone_found, cell_found = _first_cells(
            meshes, lines.take(rows), None, None, tried[rows]
        )
        state.zone[rows], state.cell[rows] = zone_found, cell_found
        ok = cell_found >= 0
        state.active[rows[ok]], state.status[rows[ok]] = True, LEFT
        selected = np.zeros(count, dtype=bool)
        selected[rows[ok]] = True
        _start(meshes, lines, state, trace, selected)
    while state.active.any() or state.pending.any():
        for z, mesh in enumerate(meshes):
            mine = np.flatnonzero(state.active & (state.zone == z))
            if len(mine):
                _step(z, mesh, lines, state, trace, mine)
        rows = np.flatnonzero(state.pending)
        if len(rows):
            _reenter(meshes, lines, state, trace, rows)
    return trace, state.status, state.zone, state.cell, first


def _start(
    meshes: list[Mesh], lines: _Lines, state: _State, trace: _Trace, rows: BoolArray
) -> None:
    """Put lines *rows* in a cell holding a piece from their start, and emit it."""
    for z, mesh in enumerate(meshes):
        mine = np.flatnonzero(state.active & (state.zone == z) & rows)
        if not len(mine):
            continue
        holds, c, before, after, inside = _pieces_at(
            mesh, state.cell[mine], lines, mine, np.zeros(len(mine))
        )
        # A start on a face or node may be in a cell the line only touches there
        lost = mine[~holds]
        if len(lost):
            found = _around(mesh, lines, state, lost, np.zeros(len(lost)))
            ok = found >= 0
            state.cell[lost[ok]] = found[ok]
            state.active[lost[~ok]] = False
            state.status[lost[~ok]] = OUTSIDE
            mine = mine[state.active[mine]]
            if not len(mine):
                continue
            holds, c, before, after, inside = _pieces_at(
                mesh, state.cell[mine], lines, mine, np.zeros(len(mine))
            )
        # A start behind the cell's first crossing, across a warped face from it,
        # is in the cell behind that face, unless it is a boundary face
        for _ in range(4):
            behind = holds & ~inside
            if not behind.any():
                break
            i = np.flatnonzero(behind)
            other, _face = mesh.neighbors(state.cell[mine[i]], c.face[after[i]])
            moved = i[other >= 0]
            if not len(moved):
                break
            _, _, _, _, better = _pieces_at(
                mesh, other[other >= 0], lines, mine[moved], np.zeros(len(moved))
            )
            if not better.any():
                break
            state.cell[mine[moved[better]]] = other[other >= 0][better]
            holds, c, before, after, inside = _pieces_at(
                mesh, state.cell[mine], lines, mine, np.zeros(len(mine))
            )
        holds = _near_start(mesh, state.cell[mine], c, after, inside)
        if not holds.all():  # no piece of the line from its start
            state.active[mine[~holds]] = False
            state.status[mine[~holds]] = OUTSIDE
            c, index = _subset(c, holds)
            after, before = index[after[holds]], index[before[holds]]
            inside = inside[holds]
            mine = mine[holds]
            if not len(mine):
                continue
        # The start: inside the cell, between the crossings around it
        n_nodes = np.zeros((len(mine), 8), dtype=np.int64)
        n_weights = np.zeros((len(mine), 8))
        start_t = np.zeros(len(mine))
        if inside.any():
            i = np.flatnonzero(inside)
            ta, tb = c.t[before[i]], c.t[after[i]]
            w = np.where(ta == 0.0, 0.0, -ta / (tb - ta))
            n_nodes[i], n_weights[i] = _blend(
                c.nodes[before[i]],
                c.weights[before[i]],
                c.nodes[after[i]],
                c.weights[after[i]],
                w,
            )
        # A start just outside its cell, as on a curved wall: the line starts on it
        outside = ~inside
        if outside.any():
            i = np.flatnonzero(outside)
            n_nodes[i] = _pad8(c.nodes[after[i]])
            n_weights[i] = _pad8(c.weights[after[i]])
            start_t[i] = c.t[after[i]]
            state.face[mine[i]] = c.face[after[i]]
        trace.add(mine, start_t, z, -1, n_nodes, n_weights)
        state.t[mine] = start_t
        state.nodes[mine], state.weights[mine] = n_nodes, n_weights
        # From a start inside, the line goes on to the next crossing of the cell;
        # from one on a face, the next step finds it
        i = np.flatnonzero(inside)
        if len(i):
            sub, index = _subset(c, inside)
            _advance(z, mesh, lines, state, trace, mine[i], sub, index[after[i]])


def _step(
    z: int, mesh: Mesh, lines: _Lines, state: _State, trace: _Trace, mine: IntArray
) -> None:
    """Take every line of *mine* through its current cell."""
    holds, c, _, after, _ = _pieces_at(
        mesh, state.cell[mine], lines, mine, state.t[mine]
    )
    # Leaving by the face it came in counts only past where it came in
    entry = (after >= 0) & (c.face[np.maximum(after, 0)] == state.face[mine])
    if entry.any():
        holds, after = _skip_entry(c, after, entry, state.face[mine], state.t[mine])
    lost = mine[~holds]
    if len(lost):
        found = _around(mesh, lines, state, lost, state.t[lost])
        ok = found >= 0
        state.cell[lost[ok]] = found[ok]
        state.face[lost[ok]] = -1
        state.hops[lost[ok]] += 1
        stuck = lost[ok & (state.hops[lost] > _HOPS)]
        state.active[stuck] = False
        state.status[stuck] = LEFT
        _leave(state, lost[~ok])
        c, index = _subset(c, holds)
        mine, after = mine[holds], index[after[holds]]
        if not len(mine):
            return
    _advance(z, mesh, lines, state, trace, mine, c, after)


def _skip_entry(
    c: _Crossings, after: IntArray, entry: BoolArray, faces: IntArray, t: FloatArray
) -> tuple[BoolArray, IntArray]:
    """Take, for rows leaving by their entry face, the next crossing of another.

    Returns:
        Whether each row has a crossing after *t*, and that crossing.
    """
    later = (c.t > t[c.row] + c.slack) & (c.face != faces[c.row])
    best = np.full(len(after), -1, dtype=np.int64)
    if later.any():
        idx = np.flatnonzero(later)
        order = idx[np.lexsort((c.t[idx], c.row[idx]))]
        rr, first = np.unique(c.row[order], return_index=True)
        best[rr] = order[first]
    after = np.where(entry, best, after)
    return after >= 0, after


def _subset(c: _Crossings, rows: BoolArray) -> tuple[_Crossings, IntArray]:
    """Return the crossings of the *rows* kept, and the new number of each crossing.

    Returns:
        The crossings, rows numbered among those kept, and for each old crossing
        its new number, -1 if dropped (so ``index[-1]`` stays -1).
    """
    new_row = np.cumsum(rows) - 1
    keep = rows[c.row]
    index = np.full(len(c.t) + 1, -1, dtype=np.int64)
    index[np.flatnonzero(keep)] = np.arange(int(keep.sum()))
    sub = c.subset(keep)
    sub.row = new_row[sub.row]
    return sub, index


def _advance(
    z: int,
    mesh: Mesh,
    lines: _Lines,
    state: _State,
    trace: _Trace,
    mine: IntArray,
    c: _Crossings,
    nxt: IntArray,
) -> None:
    """Emit the point where each line leaves its cell, or its end, and step on."""
    cells = state.cell[mine]
    t_exit = c.t[nxt]
    exit_nodes = _pad8(c.nodes[nxt])
    exit_weights = _pad8(c.weights[nxt])
    length = lines.length[mine]
    slack = c.slack[nxt]
    # An exit at the end, within rounding, is the end
    ending = t_exit >= length - slack
    if ending.any():
        i = np.flatnonzero(ending)
        rows = mine[i]
        ta = state.t[rows]
        # The end found already, as the exit of the cell before
        fresh = ta < length[i] - slack[i]
        span = t_exit[i] - ta
        w = np.clip(
            np.where(span > 0, (length[i] - ta) / np.where(span > 0, span, 1), 1.0),
            0.0,
            1.0,
        )
        nodes, weights = _blend(
            state.nodes[rows], state.weights[rows], exit_nodes[i], exit_weights[i], w
        )
        f = np.flatnonzero(fresh)
        trace.add(rows[f], length[i][f], z, cells[i][f], nodes[f], weights[f])
        state.active[rows] = False
        state.status[rows] = END
    i = np.flatnonzero(~ending)
    if not len(i):
        return
    rows = mine[i]
    emit = t_exit[i] > state.t[rows] + c.slack[nxt[i]]
    e = i[emit]
    if len(e):
        # The point as found, 2 or 4 nodes wide
        trace.add(mine[e], t_exit[e], z, cells[e], c.nodes[nxt[e]], c.weights[nxt[e]])
        state.nodes[mine[e]], state.weights[mine[e]] = exit_nodes[e], exit_weights[e]
        state.hops[mine[e]] = 0
    state.t[rows] = t_exit[i]
    back = _back(mesh, lines, state, rows)
    if back.any():
        i, rows = i[~back], rows[~back]
        if not len(i):
            return
    other, face = mesh.neighbors(cells[i], c.face[nxt[i]])
    off = other < 0
    state.cell[rows] = np.where(off, cells[i], other)
    state.face[rows] = np.where(off, c.face[nxt[i]], face)
    _leave(state, rows[off])


def _back(mesh: Mesh, lines: _Lines, state: _State, rows: IntArray) -> BoolArray:
    """Take lines with turned planes back to their planes as made, where they can.

    A line along a face whose side ended went on with its planes turned; where
    a cell on its own side holds a piece of it again, from the point it left
    its cell by, it goes on there, so it takes the cells ``slice_line`` takes.

    Returns:
        Which lines of *rows* went back, in a cell around the point.
    """
    out = np.zeros(len(rows), dtype=bool)
    turned = np.flatnonzero(lines.turned(rows))
    if not len(turned):
        return out
    which = rows[turned]
    normals, offsets = lines.normals[which].copy(), lines.offsets[which].copy()
    lines.normals[which] = lines.base_normals[which]
    lines.offsets[which] = lines.base_offsets[which]
    found = _around(mesh, lines, state, which, state.t[which])
    ok = found >= 0
    lines.normals[which[~ok]], lines.offsets[which[~ok]] = normals[~ok], offsets[~ok]
    state.cell[which[ok]], state.face[which[ok]] = found[ok], -1
    out[turned[ok]] = True
    return out


def _leave(state: _State, rows: IntArray) -> None:
    """Stop lines that left their zone, to look for the next zone ahead."""
    state.active[rows] = False
    state.pending[rows] = True


def _reenter(
    meshes: list[Mesh], lines: _Lines, state: _State, trace: _Trace, rows: IntArray
) -> None:
    """Take lines that left a zone into the first zone ahead, or end them.

    A line goes on through the first boundary face ahead of it, of any zone, whose
    cell holds a piece of it past the face: at the point where it left, into a
    zone next to the one it left, or further on, around a concave wall. A point
    is added where it comes in again; the piece outside has no cell. Where it
    comes in with no gap, the point in the zone entered is kept as an alternate
    of the point where it left.

    A line along the boundary of a zone ahead, where the sides of its planes have
    no cell, comes in with them turned when that is sooner, and keeps them turned.
    A line with turned planes comes in with its planes as made unless turned it
    comes in sooner.
    """
    state.pending[rows] = False
    touched = np.zeros(len(rows), dtype=bool)
    # Lines with turned planes come into the next zone with their planes as
    # made, on the side ``slice_line`` takes, unless turned they come in sooner
    which = np.flatnonzero(lines.turned(rows))
    kept = lines.normals[rows[which]].copy(), lines.offsets[rows[which]].copy()
    lines.normals[rows[which]] = lines.base_normals[rows[which]]
    lines.offsets[rows[which]] = lines.base_offsets[rows[which]]
    ahead = _ahead(meshes, lines, state, rows, touched)
    best, zone, cell, face, nodes, weights, slack = ahead
    if len(which):
        base = lines.normals[rows[which]].copy(), lines.offsets[rows[which]].copy()
        lines.normals[rows[which]], lines.offsets[rows[which]] = kept
        found = _ahead(meshes, lines, state, rows[which])
        sooner = found[0] < best[which]
        for whole, part in zip(ahead, found, strict=True):
            whole[which[sooner]] = part[sooner]
        late = rows[which[~sooner]]
        lines.normals[late], lines.offsets[late] = base[0][~sooner], base[1][~sooner]
    # No zone goes on at the point: a cell of the zone left may, on the other
    # side of the line, as past a step in a wall the line goes along
    on = _turn_around(meshes, lines, state, rows[best > state.t[rows] + slack])
    if len(on):
        keep = ~np.isin(rows, on)
        rows, touched = rows[keep], touched[keep]
        best, zone, cell, face, nodes, weights, slack = (
            a[keep] for a in (best, zone, cell, face, nodes, weights, slack)
        )
        if not len(rows):
            return
    # No zone ahead, or one past a gap: a zone along whose boundary the line goes
    # may be nearer with the sides of its planes turned. Every turn is tried from
    # the sides as they are, and the nearest kept
    lost = np.flatnonzero(best > state.t[rows] + slack)
    turns = _TURNS[lines.normals.shape[1]]
    chosen = np.full(len(rows), -1, dtype=np.int64)
    for k, turn in enumerate(turns if len(lost) else ()):
        lines.turn(rows[lost], turn)
        found = _ahead(meshes, lines, state, rows[lost])
        lines.turn(rows[lost], turn)  # back as they were
        ok = found[0] < best[lost]
        for whole, part in zip(
            (best, zone, cell, face, nodes, weights, slack), found, strict=True
        ):
            whole[lost[ok]] = part[ok]
        chosen[lost[ok]] = k
    for k, turn in enumerate(turns):
        lines.turn(rows[chosen == k], turn)
    # Still no zone ahead, or one past a gap: in 3-D a zone ahead may meet the
    # line where its planes only touch it, as along the edge of a box turned
    # about the line; other planes through the line may find it sooner
    lost = np.flatnonzero((best > state.t[rows] + slack) & touched)
    if len(lost) and lines.normals.shape[1] == 2:
        r = rows[lost]
        own = lines.normals[r].copy(), lines.offsets[r].copy()
        planes = own
        for kind, turn in ((k, t) for k in _ROTATIONS for t in [None, *turns]):
            lines.normals[r], lines.offsets[r] = _rotated(*own, kind)
            if turn is not None:
                lines.turn(r, turn)
            found = _ahead(meshes, lines, state, r)
            ok = found[0] < best[lost]
            for whole, part in zip(
                (best, zone, cell, face, nodes, weights, slack), found, strict=True
            ):
                whole[lost[ok]] = part[ok]
            planes = (
                np.where(ok[:, None, None], lines.normals[r], planes[0]),
                np.where(ok[:, None], lines.offsets[r], planes[1]),
            )
        lines.normals[r], lines.offsets[r] = planes
    found = zone >= 0
    gone = rows[~found]
    state.status[gone] = LEFT
    i = np.flatnonzero(found)
    if not len(i):
        return
    moved = rows[i]
    gap = best[i] > state.t[moved] + slack[i]
    if gap.any():
        g = i[gap]
        for z in np.unique(zone[g]):
            at = g[zone[g] == z]
            trace.add(rows[at], best[at], int(z), -1, nodes[at], weights[at])
    state.hops[moved] = np.where(gap, 0, state.hops[moved] + 1)
    stuck = moved[state.hops[moved] > _HOPS]
    state.status[stuck] = LEFT
    keep = state.hops[moved] <= _HOPS
    go = moved[keep]
    pick = i[keep]
    # The point where it left, in the zone it comes into
    joined = pick[~gap[keep]]
    joined = joined[[rows[j] in trace.last for j in joined]]
    for z in np.unique(zone[joined]):
        at = joined[zone[joined] == z]
        point = np.array([trace.last[int(r)] for r in rows[at]], dtype=np.int64)
        trace.add_other(point, int(z), nodes[at], weights[at])
    state.zone[go], state.cell[go], state.face[go] = zone[pick], cell[pick], face[pick]
    state.t[go] = np.maximum(best[pick], state.t[go])
    state.nodes[go], state.weights[go] = nodes[pick], weights[pick]
    state.active[go] = True


def _turn_around(
    meshes: list[Mesh], lines: _Lines, state: _State, rows: IntArray
) -> IntArray:
    """Go on, with the sides of their planes turned, in a cell around the point.

    A line along a face whose side ends, as at a step of a wall, goes on in a
    cell of the same zone on the other side of it, around the point where it
    left: one that holds a piece of it from there, not only the point. Each
    turn is tried from the sides the line has; the first that goes on is kept.

    Returns:
        The lines of *rows* that go on.
    """
    if not len(rows):
        return rows
    found = np.full(len(rows), -1, dtype=np.int64)
    chosen = np.full(len(rows), -1, dtype=np.int64)
    turns = _TURNS[lines.normals.shape[1]]
    for k, turn in enumerate(turns):
        open_ = np.flatnonzero(found < 0)
        if not len(open_):
            break
        lines.turn(rows[open_], turn)
        for z, mesh in enumerate(meshes):
            mine = open_[state.zone[rows[open_]] == z]
            if len(mine):
                cell = _around(mesh, lines, state, rows[mine], state.t[rows[mine]])
                found[mine], chosen[mine] = cell, np.where(cell >= 0, k, -1)
        lines.turn(rows[open_], turn)  # back as they were
    for k, turn in enumerate(turns):
        lines.turn(rows[chosen == k], turn)
    on = found >= 0
    go = rows[on]
    state.cell[go], state.face[go] = found[on], -1
    state.hops[go] += 1
    state.active[go] = True
    stuck = go[state.hops[go] > _HOPS]
    state.active[stuck] = False
    state.status[stuck] = LEFT
    return go


def _ahead(
    meshes: list[Mesh],
    lines: _Lines,
    state: _State,
    rows: IntArray,
    touched: BoolArray | None = None,
) -> tuple[FloatArray, IntArray, IntArray, IntArray, IntArray, FloatArray, FloatArray]:
    """Return the first boundary face ahead of each line whose cell holds it after.

    *touched*, if given, is set for lines through a node of a boundary face
    ahead of them: their planes may only touch its cell there.

    Returns:
        For each line: the distance of the point there, the zone, cell and face,
        -1 for none, the point's nodes and weights, and its slack.
    """
    count = len(rows)
    a = lines.start[rows] + state.t[rows][:, None] * lines.unit[rows]
    b = lines.start[rows] + lines.length[rows][:, None] * lines.unit[rows]
    best = np.full(count, np.inf)
    zone = np.full(count, -1, dtype=np.int64)
    cell = np.full(count, -1, dtype=np.int64)
    face = np.full(count, -1, dtype=np.int64)
    nodes = np.zeros((count, 8), dtype=np.int64)
    weights = np.zeros((count, 8))
    slack = np.zeros(count)
    for z, mesh in enumerate(meshes):
        bound = mesh.boundary
        seg, hit = bound.hits(a, b)
        if not len(seg):
            continue
        cells, faces = bound.cells[hit], bound.faces[hit]
        rings = mesh.rings(cells)[np.arange(len(hit)), faces][:, None, :]
        if touched is not None:
            _through(mesh, lines, state, rows, seg, rings[:, 0], touched)
        c = crossings(mesh, cells, lines, rows[seg], rings=rings)
        ahead = c.t >= state.t[rows[seg[c.row]]] - c.slack
        ahead &= c.t < best[seg[c.row]]
        # and before its end: a crossing is of the line through the end, too
        ahead &= c.t < lines.length[rows[seg[c.row]]] - c.slack
        if not ahead.any():
            continue
        k = np.flatnonzero(ahead)
        # The line comes into the cell there, so is in it just after
        _, _, _, _, inside = _pieces_at(
            mesh, cells[c.row[k]], lines, rows[seg[c.row[k]]], c.t[k]
        )
        k = k[inside]
        if not len(k):
            continue
        k = k[np.lexsort((c.t[k], seg[c.row[k]]))]
        line, first = np.unique(seg[c.row[k]], return_index=True)
        k = k[first]
        better = c.t[k] < best[line]
        line, k = line[better], k[better]
        best[line] = c.t[k]
        zone[line], cell[line] = z, cells[c.row[k]]
        face[line] = faces[c.row[k]]
        nodes[line], weights[line] = _pad8(c.nodes[k]), _pad8(c.weights[k])
        slack[line] = c.slack[k]
    return best, zone, cell, face, nodes, weights, slack


def _through(
    mesh: Mesh,
    lines: _Lines,
    state: _State,
    rows: IntArray,
    seg: IntArray,
    rings: IntArray,
    touched: BoolArray,
) -> None:
    """Set *touched* for lines ``rows[seg]`` through a node of *rings* ahead.

    A node is on a line when it is on both its planes, within rounding.
    """
    which = rows[seg]
    xyz = mesh.xyz(rings)  # (h, k, d)
    on = np.ones(rings.shape, dtype=bool)
    for p in range(lines.normals.shape[1]):
        f = np.einsum("hkd,hd->hk", xyz, lines.normals[which, p])
        f += lines.offsets[which, p][:, None]
        on &= np.abs(f) <= _on_planes(mesh, lines, which, p)[:, None]
    if not on.any():
        return
    t = np.einsum("hkd,hd->hk", xyz - lines.start[which][:, None], lines.unit[which])
    size = lines.length[which] + np.abs(lines.start[which]).max(axis=1)
    on &= t > (state.t[which] + _SPAN * size)[:, None]
    touched[seg[on.any(axis=1)]] = True


def _pad8(a: npt.NDArray[Any]) -> npt.NDArray[Any]:
    if a.shape[1] == 8:
        return a
    if np.issubdtype(a.dtype, np.integer):  # pad with the first node, weight 0
        return np.c_[a, np.repeat(a[:, :1], 8 - a.shape[1], axis=1)]
    return np.c_[a, np.zeros((len(a), 8 - a.shape[1]))]


def _around(
    mesh: Mesh, lines: _Lines, state: _State, which: IntArray, t: FloatArray
) -> IntArray:
    """Return a cell around the last point of each line holding a piece after *t*.

    A line through a node or along an edge touches cells there at one point; the
    one it goes on in shares a node with that point.

    Returns:
        The cell for each line, -1 for none.
    """
    out = np.full(len(which), -1, dtype=np.int64)
    corners = mesh.cell_nodes(state.cell[which])
    entry, around = mesh.cells_around(corners.ravel())
    owner = entry // corners.shape[1]
    pairs = np.unique(np.column_stack([owner, around]), axis=0)
    owner, around = pairs[:, 0], pairs[:, 1]
    keep = around != state.cell[which][owner]
    owner, around = owner[keep], around[keep]
    if not len(owner):
        return out
    _, _, _, _, good = _pieces_at(mesh, around, lines, which[owner], t[owner])
    # The line is in it just after t
    if good.any():
        g = np.flatnonzero(good)
        first = np.unique(owner[g], return_index=True)[1]
        out[owner[g][first]] = around[g][first]
    return out


# ======================================================================================
# Batches
# ======================================================================================


@dataclass(slots=True)
class LineBatch:
    """The points of a batch of lines, flat, line ``l`` at ``offsets[l]:offsets[l+1]``.

    Attributes:
        offsets: ``(m + 1,)`` where each line's points start.
        distance: Distance of each point from the start of its line.
        points: ``(n, d)`` the points, one coordinate per grid variable.
        values: The values of each variable: nodal variables at the points,
            cell-centered ones per piece between two points of a line, line
            ``l``'s at ``pieces[l]:pieces[l + 1]``.
        pieces: ``(m + 1,)`` where each line's pieces start, one fewer than
            its points.
        status: How each line ended: ``"end"`` at its end, ``"left"`` when it
            left the zones first, ``"outside"`` when no cell holds its start.
        lines: The index of each line among all the lines given.
    """

    offsets: IntArray
    distance: FloatArray
    points: FloatArray
    values: dict[str, FloatArray]
    status: StrArray
    lines: IntArray
    pieces: IntArray = field(default_factory=lambda: np.zeros(1, np.int64))
    _ends: FloatArray = field(repr=False, default_factory=lambda: np.zeros((0, 0)))
    _zone: IntArray = field(repr=False, default_factory=lambda: np.zeros(0, np.int64))
    _cell: IntArray = field(repr=False, default_factory=lambda: np.zeros(0, np.int64))
    _run: Any = field(repr=False, default=None)
    # The zone of each point, to tell values from passive variables
    _point_zone: IntArray = field(
        repr=False, default_factory=lambda: np.zeros(0, np.int64)
    )

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def line(self, index: int) -> slice:
        """Return the slice of the points of line *index* of the batch."""
        return slice(int(self.offsets[index]), int(self.offsets[index + 1]))

    def piece(self, index: int) -> slice:
        """Return the slice of the pieces of line *index*, for cell-centered values."""
        return slice(int(self.pieces[index]), int(self.pieces[index + 1]))

    def extend(self, ends: npt.ArrayLike) -> LineBatch:
        """Return the lines of the batch on from their ends to new *ends*, ``(m, d)``.

        A line that reached its end goes on from the cell it ended in, with no
        search; one that did not is searched for again at its end. Distances
        are from the old ends, and a new end must differ from the old.

        Raises:
            ValueError: If *ends* is not one point per line of the batch.
        """
        ends = np.asarray(ends, dtype=np.float64)
        if ends.shape != self._ends.shape:
            raise ValueError(
                f"Give one end per line, {self._ends.shape}, got {ends.shape}."
            )
        reached = self.status == END
        cells = np.where(reached, self._cell, -1)
        return self._run(self._ends, ends, self._zone, cells, self.lines)

    def to_dataset(self, *, distance: str = "distance") -> Dataset:
        """Return the lines as a dataset of one I-ordered zone per line.

        A zone has the grid variables, the values, and the distance from the start
        of its line, a new variable named *distance*; cell-centered values are per
        piece between two points. A line with fewer than two points gives no zone,
        so a batch of no such line gives a dataset of the variables and no zone.
        Zones are titled ``line <n>``, *n* the index of the line among all those
        given. A variable passive in every zone a line goes through is passive in
        its zone, as for :meth:`Dataset.slice_line`, though ``values`` holds NaN.

        The dataset keeps the metadata of the one the lines are from, as
        :meth:`Dataset.select` does: the grid and its axes, units, reference
        state and vectors. Values keep the normalized state of the variables
        they are from.

        Args:
            distance: Name of the variable of the distance along the lines.

        Returns:
            A new dataset.

        Raises:
            ValueError: If *distance* names a variable of the lines.
        """
        run = self._run
        if distance in run.states:
            raise ValueError(
                f"Variable {distance!r} exists, pick another distance= for the "
                "distance along the lines."
            )
        out = run.header.select(zones=[])
        out.add_variable(distance)
        for k in range(len(self)):
            points, pieces = self.line(k), self.piece(k)
            if points.stop - points.start < 2:
                continue
            data = {name: self.points[points, j] for j, name in enumerate(run.grid)}
            data[distance] = self.distance[points]
            locations = {}
            through = self._point_zone[points]
            for name in run.variables:
                if name in data or not run.has[name][through].any():
                    continue
                cell = run.locations.get(name) is ValueLocation.CELL_CENTERED
                data[name] = self.values[name][pieces if cell else points]
                if cell:
                    locations[name] = "cell"
            zone = out.create_ordered_zone(
                title=f"line {int(self.lines[k])}", data=data, locations=locations
            )
            for var in zone._vars:
                if var._values is not None:
                    set_state(var._values, run.states.get(var._name))
        return out


class _Stored:
    """The values of a variable as stored, read at nodes or cells numbered I first.

    Arrays read from a file are in that order, so are read as they are; others are
    read at their index, not copied.
    """

    def __init__(self, values: npt.NDArray[Any]) -> None:
        self.values = values
        self.flat = values.ndim <= 1 or values.flags.f_contiguous

    def take(self, index: IntArray) -> FloatArray:
        """Return the values at *index*, of any shape, in float64."""
        if self.flat:
            out = np.ravel(self.values, order="F")[index]
        else:
            at = np.unravel_index(index, self.values.shape, order="F")
            out = self.values[at]
        return np.asarray(out, dtype=np.float64)


class Run:
    """The zones and variables lines are followed through."""

    def __init__(
        self, ds: Dataset, zones: list[Zone], grid: Sequence[str], variables: list[str]
    ) -> None:
        from ._slicing import _state_of

        self.grid = tuple(grid)
        self.variables = variables
        # The normalized state of each variable, the same in every zone
        self.states: dict[str, NondimState | None] = {
            name: _state_of(
                name, [zone._vars[var_position(zone, name)] for zone in zones]
            )
            for name in dict.fromkeys([*grid, *variables])
        }
        # The dataset's metadata, for to_dataset: units, reference, vectors, grid
        self.header = ds.select(zones=[], variables=list(self.states))
        self.meshes = meshes_of(zones, grid)
        self.locations: dict[str, ValueLocation] = {}
        # Values as stored, not copied
        self.flat: list[dict[str, _Stored | None]] = [{} for _ in zones]
        # Whether each zone has data of a variable, or it is passive there
        self.has: dict[str, BoolArray] = {
            name: np.array(
                [
                    zone._vars[var_position(zone, name)]._values is not None
                    for zone in zones
                ],
                dtype=bool,
            )
            for name in variables
        }
        for name in variables:
            for k, zone in enumerate(zones):
                var = zone._vars[var_position(zone, name)]
                if var._values is None:
                    self.flat[k][name] = None
                    continue
                location = self.locations.setdefault(name, var._location)
                if var._location is not location:
                    raise ValueError(
                        f"Variable {name!r} is {location.name.lower()} in one zone "
                        f"and {var._location.name.lower()} in zone {zone.title!r}."
                    )
                self.flat[k][name] = _Stored(var._values)

    def batches(
        self, starts: FloatArray, ends: FloatArray, cells: Any, size: int
    ) -> Iterator[LineBatch]:
        zone_of, cell_of = cells
        for first in range(0, len(starts), size):
            part = slice(first, first + size)
            yield self(
                starts[part],
                ends[part],
                None if zone_of is None else zone_of[part],
                None if cell_of is None else cell_of[part],
                np.arange(first, min(first + size, len(starts))),
            )

    def __call__(
        self,
        starts: FloatArray,
        ends: FloatArray,
        zones: IntArray | None,
        cells: IntArray | None,
        index: IntArray,
    ) -> LineBatch:
        lines = _lines(starts, ends)
        if cells is not None:
            cells = np.asarray(cells, dtype=np.int64)
            missing = cells < 0
            if missing.any():  # search those again
                zone_found, cell_found = _first_cells(self.meshes, lines, None, None)
                zones = (
                    np.zeros(len(cells), dtype=np.int64)
                    if zones is None
                    else zones.copy()
                )
                zones[missing] = zone_found[missing]
                cells = np.where(missing, cell_found, cells)
        trace, status, zone, cell = walk(self.meshes, lines, zones, cells)
        return self._batch(trace, status, zone, cell, lines, ends, index)

    def _nodal(
        self, name: str, zones: IntArray, nodes: IntArray, weights: FloatArray
    ) -> FloatArray:
        """Return nodal variable *name* at points of zones *zones*, NaN if passive."""
        out = np.full(len(nodes), np.nan)
        for z in np.unique(zones):
            flat = self.flat[int(z)][name]
            if flat is None:
                continue
            rows = np.flatnonzero(zones == z)
            w = weights[rows]
            # A weight of 0 takes nothing, not even a NaN
            out[rows] = np.where(w != 0.0, flat.take(nodes[rows]) * w, 0.0).sum(axis=1)
        return out

    def _batch(self, trace, status, zone, cell, lines, ends, index) -> LineBatch:
        count = len(lines.length)
        if trace.line:
            line = np.concatenate(trace.line)
            t = np.concatenate(trace.t)
            zone_of = np.concatenate(trace.zone)
            cell_of = np.concatenate(trace.cell)
        else:
            line = np.zeros(0, dtype=np.int64)
            t = np.zeros(0)
            zone_of = cell_of = np.zeros(0, dtype=np.int64)
        order = np.lexsort((t, line))
        offsets = np.searchsorted(line[order], np.arange(count + 1))
        first = np.zeros(len(line), dtype=bool)
        first[order[offsets[:-1][offsets[:-1] < len(line)]]] = True
        values: dict[str, FloatArray] = {}
        for name in self.variables:
            centered = self.locations.get(name) is ValueLocation.CELL_CENTERED
            out = np.full(len(line), np.nan)
            if centered:
                for z in range(len(self.meshes)):
                    flat = self.flat[z][name]
                    has = (zone_of == z) & (cell_of >= 0)
                    if flat is not None and has.any():
                        out[has] = flat.take(cell_of[has])
            else:
                # Point by point as found, each part of the trace its own width
                at = 0
                for zones, nodes, weights in zip(
                    trace.zone, trace.nodes, trace.weights, strict=True
                ):
                    out[at : at + len(nodes)] = self._nodal(name, zones, nodes, weights)
                    at += len(nodes)
                # A point between zones: the first finite value, as slice_line
                for point, zones, nodes, weights in zip(
                    trace.other,
                    trace.other_zone,
                    trace.other_nodes,
                    trace.other_weights,
                    strict=True,
                ):
                    other = self._nodal(name, zones, nodes, weights)
                    out[point] = np.where(np.isfinite(out[point]), out[point], other)
            values[name] = out[order][~first[order]] if centered else out[order]
            set_state(values[name], self.states[name])
        line, t = line[order], t[order]
        points = lines.start[line] + t[:, None] * lines.unit[line]
        return LineBatch(
            offsets=offsets,
            distance=t,
            points=points,
            values=values,
            status=status,
            lines=index,
            pieces=np.concatenate([
                [0],
                np.cumsum(np.maximum(np.diff(offsets) - 1, 0)),
            ]),
            _ends=ends,
            _zone=zone,
            _cell=cell,
            _run=self,
            _point_zone=zone_of[order],
        )
