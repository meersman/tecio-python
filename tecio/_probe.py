"""Point probes: the cell holding each point, and the weights of its nodes.

Finding the cell is the costly part. A k-d tree of the nodes gives the nodes
nearest each point, and the cells around them are tested first. Cells far longer
than wide, as in a boundary layer, can hold a point whose nearest nodes are not
theirs, so points not found that way are tested against every cell whose
bounding box holds them, found through boxes of groups of boxes. Ordered zones
need no tree: their blocks of cells have boxes, searched the same way. The tree
is built once per grid, and the cell and weights of each point once per grid,
for all the variables and times on it.

A cell is split into simplices, tetrahedra in 3-D and triangles in 2-D, and the
value at a point is the linear interpolation of the simplex holding it, exact for
linear fields as the slices are. Only simplices of repeated nodes, as a triangle
stored as a quadrilateral has, hold no point: a long thin cell of a boundary
layer is as good as any.

A polygon or polyhedron is split around the mean of its face nodes, one simplex
per face (per triangle of a face in 3-D). In a concave cell that mean may lie
outside it, or on its boundary, and the simplices overlap, so they do not say
whether a point is in the cell: it is when on a face of the cell, or when the
faces wind around it, the angles (solid angles in 3-D) they are seen at from
the point adding up to a turn. A point on a face takes the weights of the
face's own nodes, of a node it is on first, then of an edge; a point inside,
those of a simplex holding it, of nodes of the cell and their mean, none
negative. Nodes and edges are those of the faces themselves, nodes in line
with others too. A point is on a face within a little of the cell's depth
across it, or the rounding of the coordinates as stored along each axis, as
far as that axis crosses the face, so the thin cells of a boundary layer hold
points inside them, in single precision too. That rounding only helps: cells
are tested against the coordinates as stored first, within the rounding of
float64 alone, and a point in or on a cell so is found there, before any cell
that holds it only within the stored rounding, in this zone or another. A
face is degenerate only to the rounding of float64, which holds stored float32
coordinates exactly. Faces are measured from one of their nodes, so faces far
from the origin are as good as any.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.spatial import KDTree

from ._constants import ZoneType
from ._cut import _AS_CORNERS, _CLASSIC, IntArray, Source, _ordered_corners, clean

FloatArray = npt.NDArray[np.float64]

# Simplices of a brick (6 tetrahedra about the diagonal 0-6), a quadrilateral and
# a bar, in corner positions
_SIMPLICES = {
    8: np.array([
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
        [0, 5, 1, 6],
    ]),
    4: np.array([[0, 1, 2], [0, 2, 3]]),
    2: np.array([[0, 1]]),
}
_NEAREST = (8, 64)
_BLOCK = 8
_GROUP = 32  # boxes per group of a box search
_TOLERANCE = 1e-9
_ROUNDINGS = 8.0  # roundings of float64 a computed distance may be off
_EPS64 = float(np.finfo(np.float64).eps)
_CHUNK = 2**18
_POINTS = 2**15  # points located at a time


@dataclass
class _Edges:
    """Points on nodes or edges of faces: each point's pair, edge, and place."""

    pair: IntArray
    a: IntArray
    b: IntArray
    t: FloatArray  # 0 on node a, 1 on node b
    rank: IntArray  # 0 on a node, 1 on an edge

    def __getitem__(self, which: Any) -> _Edges:
        return _Edges(
            self.pair[which],
            self.a[which],
            self.b[which],
            self.t[which],
            self.rank[which],
        )

    @staticmethod
    def join(first: _Edges, second: _Edges) -> _Edges:
        return _Edges(
            np.r_[first.pair, second.pair],
            np.r_[first.a, second.a],
            np.r_[first.b, second.b],
            np.r_[first.t, second.t],
            np.r_[first.rank, second.rank],
        )


@dataclass
class _Bounds:
    """Where points are on the faces of poly cells, and which cells hold them."""

    mu: FloatArray  # the weights of each face element's vertices
    on: npt.NDArray[np.bool_]  # by face element: the point is on it
    boundary: npt.NDArray[np.bool_]  # by pair: the point is on the cell's boundary
    inside: npt.NDArray[np.bool_]  # by pair: the point is in or on the cell
    rank: IntArray  # by face element, lower first
    edges: _Edges

    def empty_like(self) -> _Bounds:
        """Return bounds of the same shape that hold no point."""
        return _Bounds(
            self.mu.copy(),
            np.zeros_like(self.on),
            np.zeros_like(self.boundary),
            np.zeros_like(self.inside),
            np.full_like(self.rank, 4),
            _NO_EDGES,
        )


@dataclass
class _Found:
    """The cell and weights of each point found so far, and how."""

    cell: IntArray  # -1 if none
    loose: npt.NDArray[np.bool_]  # found within the stored rounding alone
    test: IntArray  # the test that found it, whose weights are kept
    rows: list[IntArray] = field(default_factory=list)
    cols: list[IntArray] = field(default_factory=list)
    vals: list[FloatArray] = field(default_factory=list)
    tags: list[IntArray] = field(default_factory=list)  # the test of each weight
    tests: int = 0

    @classmethod
    def empty(cls, count: int) -> _Found:
        none = np.full(count, -1, dtype=np.int64)
        return cls(none, np.zeros(count, dtype=bool), none.copy())

    @property
    def settled(self) -> npt.NDArray[np.bool_]:
        """Points found against the coordinates as stored, tested no more."""
        return (self.cell >= 0) & ~self.loose

    def add(self, rows: IntArray, cols: IntArray, vals: FloatArray) -> None:
        """Add the weights of the points the current test found."""
        self.rows.append(rows)
        self.cols.append(cols)
        self.vals.append(vals)
        self.tags.append(np.full(len(rows), self.tests, dtype=np.int64))

    def weights(self, nodes: int) -> sparse.csr_array:
        """Return the weights ``(points, nodes)``, those of each point's last cell."""
        count = len(self.cell)
        if not self.rows:
            return sparse.csr_array((count, nodes))
        rows = np.concatenate(self.rows)
        keep = np.concatenate(self.tags) == self.test[rows]
        return clean(
            sparse.csr_array(
                (
                    np.concatenate(self.vals)[keep],
                    (rows[keep], np.concatenate(self.cols)[keep]),
                ),
                shape=(count, nodes),
            )
        )


_LOOSE = 5  # added to the rank of a hit within the stored rounding alone
_EMPTY = np.zeros(0, dtype=np.int64)
_NO_EDGES = _Edges(_EMPTY, _EMPTY, _EMPTY, np.zeros(0), _EMPTY)


class Locator:
    """Find the cells of one zone holding points, and their interpolation weights."""

    def __init__(self, src: Source) -> None:
        self.src = src
        self._coords: FloatArray | None = None
        self._ordered_boxes: tuple[FloatArray, FloatArray] | None = None
        self._tree: KDTree | None = None
        self._incidence: tuple[IntArray, IntArray] | None = None
        self._faces: Any = None
        self._maps: Any = None
        self._extent: tuple[FloatArray, FloatArray, float] | None = None
        self._face_cells: tuple[IntArray, IntArray, IntArray] | None = None
        self._areas: FloatArray | None = None

    @property
    def extent(self) -> tuple[FloatArray, FloatArray, float]:
        """The low and high corners of the grid, and its largest extent."""
        if self._extent is None:
            low = np.array([float(np.min(g)) for g in self.src.grid])
            high = np.array([float(np.max(g)) for g in self.src.grid])
            self._extent = (low, high, float(np.max(high - low)) or 1.0)
        return self._extent

    @property
    def coords(self) -> FloatArray:
        """Node coordinates in float64, made when a tree or polyhedra need them."""
        if self._coords is None:
            self._coords = self.src.coords()
        return self._coords

    def _xyz(self, nodes: IntArray) -> FloatArray:
        """Return the coordinates of some nodes, without copying all of them."""
        return np.stack(
            [np.asarray(g[nodes], dtype=np.float64) for g in self.src.grid], axis=-1
        )

    # -- Cells ---------------------------------------------------------------------

    def corners(self, cells: IntArray) -> IntArray:
        """Return the corners of cells as bricks, quadrilaterals or bars."""
        zone = self.src.zone
        kind = zone.zone_type
        if kind is ZoneType.ORDERED:
            dims = self.src.dims or ()
            index = np.unravel_index(cells, tuple(n - 1 for n in dims), order="F")
            return _ordered_corners(dims, index)
        if kind in _CLASSIC:
            if self._maps is None:
                self._maps = np.asarray(zone.node_map, dtype=np.int64)
            return self._maps[cells][:, list(_CLASSIC[kind])]
        if self._maps is None:
            maps = [np.asarray(m, dtype=np.int64) for m in zone.node_maps or ()]
            offsets = np.cumsum([0, *(len(m) for m in maps)])
            self._maps = (list(zone.section_shapes or ()), maps, offsets)
        shapes, maps, offsets = self._maps
        section = np.searchsorted(offsets, cells, side="right") - 1
        width = {1: 2, 2: 4, 3: 8}[self.src.dimension]
        out = np.empty((len(cells), width), dtype=np.int64)
        for s, (shape, m) in enumerate(zip(shapes, maps, strict=True)):
            rows = section == s
            out[rows] = m[cells[rows] - offsets[s]][:, list(_AS_CORNERS[shape])]
        return out

    def _cells_of_nodes(self, nodes: IntArray) -> tuple[IntArray, IntArray]:
        """Return the cells around each node, as ``(entry, cell)`` pairs."""
        src = self.src
        if src.zone.zone_type is ZoneType.ORDERED:
            dims = src.dims or ()
            index = np.unravel_index(nodes, dims, order="F")
            cell_dims = tuple(n - 1 for n in dims)
            entries, cells = [], []
            for shift in np.ndindex(*(2,) * len(dims)):
                c = [i - s for i, s in zip(index, shift, strict=True)]
                ok = np.all(
                    [(x >= 0) & (x < n) for x, n in zip(c, cell_dims, strict=True)],
                    axis=0,
                )
                entries.append(np.flatnonzero(ok))
                cells.append(
                    np.ravel_multi_index(tuple(x[ok] for x in c), cell_dims, order="F")
                )
            return np.concatenate(entries), np.concatenate(cells).astype(np.int64)
        offsets, members = self._node_cells()
        starts, ends = offsets[nodes], offsets[nodes + 1]
        counts = ends - starts
        entries = np.repeat(np.arange(len(nodes)), counts)
        within = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        return entries, members[np.repeat(starts, counts) + within]

    def _node_cells(self) -> tuple[IntArray, IntArray]:
        """Return the cells of each node, compressed: offsets and cells."""
        if self._incidence is None:
            src = self.src
            if src.is_poly:
                offsets, nodes, left, right = self.faces()
                face = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
                node = np.r_[nodes, nodes]
                cell = np.r_[left[face], right[face]]
            else:
                parts = [(c, np.repeat(ids, c.shape[1])) for c, ids in src.blocks()]
                node = np.concatenate([c.ravel() for c, _ in parts])
                cell = np.concatenate([i for _, i in parts])
            keep = cell >= 0
            pairs = np.unique(np.column_stack([node[keep], cell[keep]]), axis=0)
            offsets = np.searchsorted(pairs[:, 0], np.arange(src.num_nodes + 1))
            self._incidence = (offsets.astype(np.int64), pairs[:, 1].astype(np.int64))
        return self._incidence

    def faces(self) -> Any:
        if self._faces is None:
            self._faces = self.src.faces()
        return self._faces

    # -- Locating ------------------------------------------------------------------

    def locate(
        self, points: FloatArray
    ) -> tuple[
        npt.NDArray[np.bool_], sparse.csr_array, IntArray, npt.NDArray[np.bool_]
    ]:
        """Return which points are in the zone, their weights and their cells.

        A point in or on a cell of the coordinates as stored is found there,
        before any cell that holds it only within their rounding.

        Returns:
            A mask of the points found, the weights ``(points, nodes)`` with empty
            rows for the others, the cell of each point, -1 if none, and a mask
            of the points found against the coordinates as stored.
        """
        count = len(points)
        found = _Found.empty(count)
        low, high, span = self.extent
        inside = np.all(
            (points >= low - 1e-9 * span) & (points <= high + 1e-9 * span), axis=1
        )
        # The points in parts: the pairs of points and boxes, or candidate cells, of
        # all of them at once can take many times the memory of the grid
        candidates = np.flatnonzero(inside)
        for first in range(0, len(candidates), _POINTS):
            self._locate(points, candidates[first : first + _POINTS], found)
        cell = found.cell
        return cell >= 0, found.weights(self.src.num_nodes), cell, found.settled

    def _locate(self, points: FloatArray, todo: IntArray, found: _Found) -> None:
        """Find the points *todo*, by the blocks of an ordered zone or the tree."""
        if self.src.zone.zone_type is ZoneType.ORDERED:
            self._locate_ordered(points, todo, found)
            return
        if self._tree is None:
            self._tree = KDTree(self.coords)
        for k in _NEAREST:
            if not len(todo):
                break
            k = min(k, len(self.coords))
            assert self._tree is not None
            _, near = self._tree.query(points[todo], k=k)
            near = np.asarray(near).reshape(len(todo), -1)
            entry, cells = self._cells_of_nodes(near.ravel())
            owner = todo[entry // near.shape[1]]
            pairs = np.unique(np.column_stack([owner, cells]), axis=0)
            self._test(points, pairs[:, 0], pairs[:, 1], found)
            todo = todo[~found.settled[todo]]
        if len(todo):
            self._scan(points, todo, found)

    def _locate_ordered(self, points, todo, found: _Found) -> None:
        """Find points in an ordered zone through the boxes of blocks of cells.

        The box of each block of ``8 x 8 x 8`` cells holds all of them, however
        stretched, so the cells of the blocks whose box holds a point are all the
        candidates there are.
        """
        dims = self.src.dims or ()
        cell_dims = tuple(n - 1 for n in dims)
        lo, hi = self._block_boxes()
        block_dims = lo.shape[:-1]
        flat_lo = lo.reshape(-1, lo.shape[-1], order="F")
        flat_hi = hi.reshape(-1, hi.shape[-1], order="F")
        owners, blocks = box_hits(points[todo], flat_lo, flat_hi)
        if not len(owners):
            return
        owners = todo[owners]
        # The cells of each block: its first cell plus the offsets inside a block
        start = np.stack(np.unravel_index(blocks, block_dims, order="F"), axis=1)
        local = np.stack(
            np.unravel_index(
                np.arange(_BLOCK ** len(cell_dims)), (_BLOCK,) * len(cell_dims)
            ),
            axis=1,
        )
        for first in range(0, len(owners), max(1, _CHUNK // len(local))):
            part = slice(first, first + max(1, _CHUNK // len(local)))
            index = start[part, None, :] * _BLOCK + local[None, :, :]
            valid = np.all(index < np.asarray(cell_dims), axis=2)
            pair, slot = np.nonzero(valid)
            cells = np.ravel_multi_index(
                tuple(index[pair, slot].T), cell_dims, order="F"
            ).astype(np.int64)
            mine = owners[part][pair]
            # Only cells whose own box holds the point go on to the exact test
            xyz = self._xyz(self.corners(cells))
            p = points[mine][:, None, :]
            pad = 1e-9 * self.extent[2]
            near = np.all(
                (xyz.min(axis=1) - pad <= p[:, 0]) & (p[:, 0] <= xyz.max(axis=1) + pad),
                axis=1,
            )
            self._test(points, mine[near], cells[near], found)

    def _block_boxes(self) -> tuple[FloatArray, FloatArray]:
        """Return the low and high corners of the box of each block of cells."""
        if self._ordered_boxes is None:
            dims = self.src.dims or ()
            pad = 1e-9 * self.extent[2]
            lows, highs = [], []
            for g in self.src.grid:
                values = np.asarray(g).reshape(dims, order="F")
                lows.append(_reduce_blocks(values, np.minimum).astype(np.float64) - pad)
                highs.append(
                    _reduce_blocks(values, np.maximum).astype(np.float64) + pad
                )
            self._ordered_boxes = (np.stack(lows, axis=-1), np.stack(highs, axis=-1))
        return self._ordered_boxes

    def _scan(self, points, todo, found: _Found) -> None:
        """Test the points left against every cell whose box holds them."""
        lo, hi, ids = self._boxes()
        owners, hits = box_hits(points[todo], lo, hi)
        owners = todo[owners]
        for first in range(0, len(owners), _CHUNK):
            part = slice(first, first + _CHUNK)
            self._test(points, owners[part], ids[hits[part]], found)

    def _boxes(self) -> tuple[FloatArray, FloatArray, IntArray]:
        if not hasattr(self, "_box_cache"):
            lows, highs, all_ids = [], [], []
            pad = 1e-9 * self.extent[2]
            if self.src.is_poly:
                offsets, nodes, left, right = self.faces()
                face = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
                cell = np.r_[left[face], right[face]]
                node = np.r_[nodes, nodes]
                keep = cell >= 0
                cell, node = cell[keep], node[keep]
                n = int(cell.max()) + 1
                lo = np.full((n, self.coords.shape[1]), np.inf)
                hi = np.full((n, self.coords.shape[1]), -np.inf)
                np.minimum.at(lo, cell, self.coords[node])
                np.maximum.at(hi, cell, self.coords[node])
                lows, highs, all_ids = [lo], [hi], [np.arange(n)]
            else:
                for corners, ids in self.src.blocks():
                    c = self._xyz(corners)
                    lows.append(c.min(axis=1))
                    highs.append(c.max(axis=1))
                    all_ids.append(ids)
            self._box_cache = (
                np.concatenate(lows) - pad,
                np.concatenate(highs) + pad,
                np.concatenate(all_ids),
            )
        return self._box_cache

    def _test(self, points, owners, cells, found: _Found) -> None:
        """Test points in candidate cells, keep the first cell holding each.

        A point found within the stored rounding alone is tested again, and
        moves to a cell that holds it against the coordinates as stored.
        """
        open_ = ~found.settled[owners]
        owners, cells = owners[open_], cells[open_]
        if not len(owners):
            return
        sides = None
        if self.src.is_poly:
            simplices, nodes, sides, faces_of, weights_of = self._poly_simplices(cells)
        else:
            corners = self.corners(cells)
            pattern = _SIMPLICES[corners.shape[1]]
            nodes = corners[:, pattern]  # (pairs, simplices, d + 1)
            simplices = None
            weights_of = None
            faces_of = None
        pair_of = np.repeat(np.arange(len(owners)), nodes.shape[1])
        verts = nodes.reshape(-1, nodes.shape[2])
        corners_xyz = (
            self._vertex_coords(verts, simplices)
            if simplices is not None
            else self._xyz(verts)
        )
        at = points[owners[pair_of]]
        lam, ok, det = _barycentric(corners_xyz, at, _repeats(verts))
        rank = np.zeros(len(ok), dtype=np.int64)
        edges = _NO_EDGES
        if sides is not None:
            ok, lam, rank, edges = self._poly_hits(
                at, pair_of, owners, corners_xyz, lam, ok, det, sides, faces_of
            )
        # The first hit of each point, by rank: a simplex holding it, or an edge
        # of a face it is on
        simplex = np.flatnonzero(ok)
        point_of = np.r_[owners[pair_of[simplex]], owners[edges.pair]]
        pair_ = np.r_[pair_of[simplex], edges.pair]
        ranks = np.r_[rank[simplex], edges.rank]
        order = np.lexsort((pair_, ranks, point_of))
        _, first = np.unique(point_of[order], return_index=True)
        chosen = order[first]
        # A point found before keeps its cell, but for a loose one found exactly
        exact = ranks[chosen] < _LOOSE
        before = found.cell[point_of[chosen]] >= 0
        chosen = chosen[~before | exact]
        exact = ranks[chosen] < _LOOSE
        found.tests += 1
        whose = point_of[chosen]
        found.cell[whose] = cells[pair_[chosen]]
        found.loose[whose] = ~exact
        found.test[whose] = found.tests
        hit = simplex[chosen[chosen < len(simplex)]]
        points_found = owners[pair_of[hit]]
        if simplices is None:
            found.add(
                np.repeat(points_found, verts.shape[1]),
                verts[hit].ravel(),
                lam[hit].ravel(),
            )
        else:
            assert weights_of is not None
            found.add(*weights_of(hit, lam[hit], points_found))
        on_edge = chosen[chosen >= len(simplex)] - len(simplex)
        if len(on_edge):
            on = owners[edges.pair[on_edge]]
            t = edges.t[on_edge]
            found.add(
                np.r_[on, on],
                np.r_[edges.a[on_edge], edges.b[on_edge]],
                np.r_[1.0 - t, t],
            )

    # -- Polygons and polyhedra ----------------------------------------------------

    def _poly_hits(self, at, pair_of, owners, corners, lam, ok, det, sides, faces_of):
        """Return which simplices of poly cells give points their weights.

        Whether a point is in the cell does not come from the simplices of the
        split, which overlap in a concave cell: it is on a face of the cell, or
        else the faces wind around it. A point on a face takes the weights of
        the face's nodes, a node's own first, then an edge's, then a triangle's,
        so the mean of the face nodes, which may lie on the boundary, takes no
        part there. A point is on a face within a little of the cell's depth
        across the face, so thin cells of a boundary layer hold points inside
        as well as any. That is first against the coordinates as stored; only
        for a point no cell holds so, within their rounding too, its hits
        ranked after every exact one.

        Returns:
            Whether each simplex holds its point, the weights, the rank of each
            hit (lower first), and the face edges and nodes points are on.
        """
        dimension = self.src.dimension
        count = len(owners)
        side = sides.ravel()
        # The cell's area or volume, and its depth across each face
        measure = np.abs(np.bincount(pair_of, weights=side * det, minlength=count))
        measure /= math.factorial(dimension)
        if dimension == 2:
            across = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
        else:
            across = self._face_areas()[np.maximum(faces_of.ravel(), 0)]
        depth = np.where(
            across > 0.0, measure[pair_of] / np.where(across > 0, across, 1), 0
        )
        # Against the coordinates as stored first, within the rounding of the
        # arithmetic alone: a point in or on the cell so is found there. Only
        # a point that is not, takes the rounding of the stored coordinates,
        # which helps find a point just off a face, and overrides nothing
        sides, faces_of = side, faces_of.ravel()
        exact = self._boundary(at, pair_of, count, corners, depth, sides, faces_of, 0)
        # Only for points no cell holds so, which are few: a loose hit comes
        # after every exact one
        held = np.zeros(owners.max() + 1, dtype=bool)
        held[owners[exact.inside]] = True
        some = ~held[owners[pair_of]]
        loose = exact.empty_like()
        if some.any():
            part = self._boundary(
                at[some],
                pair_of[some],
                count,
                corners[some],
                depth[some],
                sides[some],
                faces_of[some],
                self._eps,
            )
            loose.mu[some] = part.mu
            loose.on[some] = part.on
            loose.rank[some] = part.rank
            loose.boundary, loose.inside = part.boundary, part.inside
            loose.edges = part.edges
        strict = exact.inside[pair_of]
        on = np.where(strict, exact.on, loose.on)
        boundary = np.where(exact.inside, exact.boundary, loose.boundary)
        inside = exact.inside | loose.inside
        # Below every rank of an exact hit, so one in another cell comes first
        loose.rank += _LOOSE
        loose.edges.rank = loose.edges.rank + _LOOSE
        edges = _Edges.join(exact.edges, loose.edges[~exact.inside[loose.edges.pair]])
        ok = np.where(boundary[pair_of], on, ok & inside[pair_of])
        mu = np.where(strict[:, None], exact.mu, loose.mu)
        lam = np.where(on[:, None], np.c_[mu, np.zeros(len(mu))], lam)
        rank = np.where(strict, exact.rank, loose.rank)
        return ok, lam, rank, edges

    def _boundary(self, at, pair_of, count, corners, depth, sides, faces_of, eps):
        """Return where points are on poly cells, and which cells hold them.

        Points are on faces within the rounding of the arithmetic, a little of
        the depth across the face, and *eps* of the stored coordinates along
        each axis (0 for none).
        """
        dimension = self.src.dimension
        side = sides.ravel()
        real = side != 0
        face = faces_of.ravel()
        eps = np.broadcast_to(np.asarray(eps, dtype=np.float64), (dimension,))
        mu, on, level, degenerate, tol, near = _on_element(corners, at, depth, eps)
        on &= real & ~degenerate
        edges = _NO_EDGES
        if dimension == 3:
            positive = np.ones(len(on), dtype=bool)
            node = edge = np.zeros(len(on), dtype=bool)
            if on.any():
                in_face, positive, edges = self._in_faces(
                    at, face, pair_of, on, corners, tol, near, eps
                )
                on &= in_face
        else:
            positive = np.ones(len(on), dtype=bool)
            node = on & (mu == 1.0).any(axis=1)
            edge = on & ~node
        boundary = np.bincount(pair_of[on], minlength=count) > 0
        boundary[edges.pair] = True
        # A face element whose line or plane holds the point is seen at no
        # angle, or on it at none defined: it is left out of the winding
        turns = _winding(corners, at)
        turns = np.where(real & ~level & ~degenerate, side * turns, 0.0)
        winding = np.bincount(pair_of, weights=turns, minlength=count)
        inside = boundary | (np.abs(winding) > 0.5)
        rank = np.select([node, edge, positive & on, on], [0, 1, 2, 3], 4)
        return _Bounds(mu, on, boundary, inside, rank, edges)

    def _face_areas(self) -> FloatArray:
        """Return the area of every face of a polyhedral zone, by Newell's method."""
        if self._areas is None:
            offsets, nodes, _, _ = self.faces()
            sizes = np.diff(offsets)
            which = np.repeat(np.arange(len(sizes)), sizes)
            k = np.arange(len(nodes)) - offsets[which]
            ref = self.coords[nodes[offsets[:-1]]][which]
            a = self.coords[nodes] - ref
            b = self.coords[nodes[offsets[which] + (k + 1) % sizes[which]]] - ref
            cross = np.cross(a, b)
            normal = np.stack(
                [np.bincount(which, weights=w, minlength=len(sizes)) for w in cross.T],
                axis=1,
            )
            self._areas = 0.5 * np.linalg.norm(normal, axis=1)
        return self._areas

    @property
    def _eps(self) -> FloatArray:
        """The machine epsilon of each grid variable as stored, 0 if exact."""
        return np.array([
            float(np.finfo(g.dtype).eps) if np.issubdtype(g.dtype, np.floating) else 0.0
            for g in self.src.grid
        ])

    def _poly_simplices(self, cells: IntArray):
        """Split candidate poly cells around the mean of their face nodes.

        Returns:
            Marker, the simplices as vertex ids (a vertex past the nodes is the
            centroid of its pair's cell), the side of the cell each simplex's face
            has it on (1 left, -1 right, 0 for padding), the face of each
            simplex, and a function giving the weights.
        """
        offsets, nodes, left, right = self.faces()
        dimension = self.src.dimension
        if self._face_cells is None:
            face_cells = np.r_[left, right]
            face_ids = np.r_[np.arange(len(left)), np.arange(len(right))]
            face_side = np.r_[np.ones(len(left)), -np.ones(len(right))]
            order = np.argsort(face_cells, kind="stable")
            self._face_cells = (
                face_cells[order],
                face_ids[order],
                face_side[order].astype(np.int64),
            )
        sorted_cells, sorted_faces, sorted_sides = self._face_cells
        starts = np.searchsorted(sorted_cells, cells)
        ends = np.searchsorted(sorted_cells, cells, side="right")
        counts = ends - starts
        pair = np.repeat(np.arange(len(cells)), counts)
        within = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        faces = sorted_faces[np.repeat(starts, counts) + within]
        face_sides = sorted_sides[np.repeat(starts, counts) + within]
        sizes = offsets[faces + 1] - offsets[faces]
        centroid = len(self.coords) + pair  # virtual vertex per pair
        simplices = []
        owner_pair = []
        owner_side = []
        owner_face = []
        if dimension == 2:
            a = nodes[offsets[faces]]
            b = nodes[offsets[faces] + 1]
            simplices.append(np.column_stack([a, b, centroid]))
            owner_pair.append(pair)
            owner_side.append(face_sides)
            owner_face.append(faces)
        else:
            max_size = int(sizes.max()) if len(sizes) else 0
            for k in range(1, max_size - 1):
                use = sizes > k + 1
                f = faces[use]
                simplices.append(
                    np.column_stack([
                        nodes[offsets[f]],
                        nodes[offsets[f] + k],
                        nodes[offsets[f] + k + 1],
                        centroid[use],
                    ])
                )
                owner_pair.append(pair[use])
                owner_side.append(face_sides[use])
                owner_face.append(f)
        simplex_nodes = np.concatenate(simplices)
        simplex_pair = np.concatenate(owner_pair)
        simplex_side = np.concatenate(owner_side)
        simplex_face = np.concatenate(owner_face)
        # Centroid of each pair's cell: mean over its face nodes
        node_lists = [nodes[offsets[f] : offsets[f + 1]] for f in faces]
        lengths = np.array([len(n) for n in node_lists], dtype=np.int64)
        flat = np.concatenate(node_lists) if node_lists else np.zeros(0, dtype=np.int64)
        flat_pair = np.repeat(pair, lengths)
        sums = np.zeros((len(cells), self.coords.shape[1]))
        np.add.at(sums, flat_pair, self.coords[flat])
        hits = np.bincount(flat_pair, minlength=len(cells))
        self._centroids = sums / np.maximum(hits, 1)[:, None]
        self._poly_parts = (flat, flat_pair, hits)
        # Reorder simplices by pair, as the caller expects (pairs, simplices, d+1)
        order = np.argsort(simplex_pair, kind="stable")
        simplex_nodes, simplex_pair = simplex_nodes[order], simplex_pair[order]
        simplex_side = simplex_side[order]
        simplex_face = simplex_face[order]
        per = np.bincount(simplex_pair, minlength=len(cells))
        width = int(per.max()) if len(per) else 0
        table = np.full((len(cells), width, dimension + 1), -1, dtype=np.int64)
        sides = np.zeros((len(cells), width), dtype=np.int64)
        slot = np.arange(len(simplex_pair)) - np.repeat(np.cumsum(per) - per, per)
        table[simplex_pair, slot] = simplex_nodes
        sides[simplex_pair, slot] = simplex_side
        face_of = np.full((len(cells), width), -1, dtype=np.int64)
        face_of[simplex_pair, slot] = simplex_face
        # Missing simplices repeat the first of the pair, of no side: not counted
        missing = table[:, :, 0] < 0
        table[missing] = np.repeat(table[:, :1], width, axis=1)[missing]

        def weights_of(hit, lam, found):
            verts = table.reshape(-1, dimension + 1)[hit]
            rows, cols, vals = [], [], []
            for j in range(dimension + 1):
                v = verts[:, j]
                real = v < len(self.coords)
                rows.append(found[real])
                cols.append(v[real])
                vals.append(lam[real, j])
                virtual = np.flatnonzero(~real)
                if len(virtual):
                    p = v[virtual] - len(self.coords)
                    flat_, flat_pair_, hits_ = self._poly_parts
                    take = np.isin(flat_pair_, p)
                    member_pair = flat_pair_[take]
                    member_node = flat_[take]
                    share = np.zeros(len(cells))
                    share[p] = lam[virtual, j]
                    point_of_pair = np.full(len(cells), -1, dtype=np.int64)
                    point_of_pair[p] = found[virtual]
                    rows.append(point_of_pair[member_pair])
                    cols.append(member_node)
                    vals.append(share[member_pair] / hits_[member_pair])
            return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)

        return True, table, sides, face_of, weights_of

    def _in_faces(
        self,
        points: FloatArray,
        faces: IntArray,
        pair_of: IntArray,
        on: npt.NDArray[np.bool_],
        corners: FloatArray,
        tol: FloatArray,
        near: FloatArray,
        eps: FloatArray,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], _Edges]:
        """Return which triangles holding points are in their face, and facing it.

        A concave face's fan of triangles overlaps itself outside the face, so
        each point is tested once against each face whose triangle holds it.

        Returns:
            Whether the point of each triangle is in its face, whether the
            triangle turns the face's way, and the face edges points are on.
        """
        flat = np.flatnonzero(on)
        key = pair_of[flat] * np.int64(len(self.faces()[2])) + faces[flat]
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
        lead = flat[first]
        held, normal, edges = self._in_face(
            points[lead], faces[lead], tol[lead], near[lead], eps
        )
        edges.pair = pair_of[lead][edges.pair]
        in_face = np.zeros(len(on), dtype=bool)
        in_face[flat] = held[inverse]
        tri = corners[flat]
        own = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        facing = np.ones(len(on), dtype=bool)
        facing[flat] = np.einsum("ij,ij->i", own, normal[inverse]) > 0.0
        return in_face, facing, edges

    def _in_face(
        self,
        points: FloatArray,
        faces: IntArray,
        tol: FloatArray,
        near: FloatArray,
        eps: FloatArray,
    ) -> tuple[npt.NDArray[np.bool_], FloatArray, _Edges]:
        """Return whether points on a triangle of a face's fan are in the face.

        A point is off the face's plane by at most *tol*. It is on a node or an
        edge of the face within *near*, or the rounding *eps* of the stored
        coordinates across the edge, every node of the face counted, those in
        line with others too. Otherwise a
        plane face holds the point when the point is in its plane and its edges
        wind around it, seen along the axis its normal is nearest; a face not
        in one plane is its fan of triangles. Coordinates are taken from the
        face's first node, so a face far from the origin is as good as any.

        Returns:
            Whether each face holds its point, the face's normal, and the node
            or edge of the face each point is on, by the index of its face.
        """
        offsets, nodes, _, _ = self.faces()
        sizes = offsets[faces + 1] - offsets[faces]
        which = np.repeat(np.arange(len(faces)), sizes)
        k = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        start = offsets[faces][which]
        ids_a = nodes[start + k]
        ids_b = nodes[start + (k + 1) % sizes[which]]
        ref = self.coords[nodes[offsets[faces]]]
        a = self.coords[ids_a] - ref[which]
        b = self.coords[ids_b] - ref[which]
        p = points - ref
        # The face's normal by Newell's method, whatever its triangles' shapes
        normal = np.stack(
            [
                np.bincount(which, weights=w, minlength=len(faces))
                for w in np.cross(a, b).T
            ],
            axis=1,
        ).astype(np.float64)
        length_n = np.linalg.norm(normal, axis=1)
        unit = normal / np.where(length_n > 0.0, length_n, 1.0)[:, None]
        # The node or edge each point is on, a node first. The stored rounding
        # counts along each axis, by how much the axis crosses the edge
        rounding = eps * np.maximum(
            np.abs(self.coords[ids_a]), np.abs(self.coords[ids_b])
        )
        e = b - a
        q = p[which] - a
        length2 = np.einsum("ij,ij->i", e, e)
        length = np.sqrt(length2)
        safe = np.where(length > 0, length, 1.0)
        across = np.cross(unit[which], e) / safe[:, None]
        slack_across = np.maximum(
            near[which], np.einsum("ij,ij->i", np.abs(across), rounding)
        )
        slack_along = np.maximum(
            near[which], np.einsum("ij,ij->i", np.abs(e) / safe[:, None], rounding)
        )
        t = np.einsum("ij,ij->i", q, e) / (safe * safe)
        step = slack_along / safe
        t = np.where(np.abs(t) <= step, 0.0, np.where(np.abs(t - 1) <= step, 1.0, t))
        gap = np.linalg.norm(q - t[:, None] * e, axis=1)
        on_node = (np.abs(q) <= np.maximum(near[which][:, None], rounding)).all(axis=1)
        hit = (length2 > 0) & (gap <= slack_across) & (t >= 0.0) & (t <= 1.0)
        hit |= on_node
        t = np.where(on_node, 0.0, t)
        kind = np.where((t == 0.0) | (t == 1.0), 0, 1)
        hits = np.flatnonzero(hit)
        order = hits[np.lexsort((kind[hits], which[hits]))]
        _, best = np.unique(which[order], return_index=True)
        best = order[best]
        edges = _Edges(which[best], ids_a[best], ids_b[best], t[best], kind[best])
        off_plane = np.zeros(len(faces))
        np.maximum.at(off_plane, which, np.abs(np.einsum("ij,ij->i", a, unit[which])))
        level = (length_n > 0.0) & (off_plane <= tol)  # the face is in one plane
        held = np.abs(np.einsum("ij,ij->i", p, unit)) <= tol
        drop = np.argmax(np.abs(normal), axis=1)
        axes = np.array([[1, 2], [0, 2], [0, 1]])[drop][which]
        rows = np.arange(len(which))[:, None]
        pq = p[which][rows, axes]
        pa, pb = a[rows, axes] - pq, b[rows, axes] - pq
        cross = pa[:, 0] * pb[:, 1] - pa[:, 1] * pb[:, 0]
        dot = np.einsum("ij,ij->i", pa, pb)
        turns = np.bincount(
            which, weights=np.arctan2(cross, dot), minlength=len(faces)
        ) / (2.0 * np.pi)
        held &= np.abs(turns) > 0.5
        held = np.where(level, held, True).astype(bool)
        held[edges.pair] = True
        return held, normal, edges

    def _vertex_coords(self, verts: IntArray, _: Any) -> FloatArray:
        real = np.minimum(verts, len(self.coords) - 1)
        out = self.coords[real]
        virtual = verts >= len(self.coords)
        out[virtual] = self._centroids[verts[virtual] - len(self.coords)]
        return out


def box_hits(
    points: FloatArray, lo: FloatArray, hi: FloatArray
) -> tuple[IntArray, IntArray]:
    """Return the pairs ``(point, box)`` of points inside boxes.

    Boxes in their order are grouped by ``_GROUP``, each group in the box of its
    boxes, and so on until few are left. Points are tested against those, and
    then against the boxes of the groups that hold them, all at once in chunks:
    the cost grows with the points and the boxes that hold them, not with their
    product. Boxes near each other in the order, as cells of a mesh mostly are,
    make tight groups.

    Returns:
        The point and the box of each pair.
    """
    count = len(lo)
    if count <= _GROUP * _GROUP:
        return _all_hits(points, np.arange(len(points)), lo, hi, None)
    groups = (count + _GROUP - 1) // _GROUP
    pad = groups * _GROUP - count
    dims = lo.shape[1]
    group_lo = (
        np
        .concatenate([lo, np.full((pad, dims), np.inf)])
        .reshape(groups, _GROUP, dims)
        .min(axis=1)
    )
    group_hi = (
        np
        .concatenate([hi, np.full((pad, dims), -np.inf)])
        .reshape(groups, _GROUP, dims)
        .max(axis=1)
    )
    owners, group = box_hits(points, group_lo, group_hi)
    members = group[:, None] * _GROUP + np.arange(_GROUP)[None, :]
    return _all_hits(points, owners, lo, hi, members)


def _all_hits(
    points: FloatArray,
    owners: IntArray,
    lo: FloatArray,
    hi: FloatArray,
    members: IntArray | None,
) -> tuple[IntArray, IntArray]:
    """Test points against boxes: all of them, or the *members* of each point.

    Returns:
        The point and the box of each pair inside.
    """
    found_points, found_boxes = [], []
    if members is None:
        per = max(1, _CHUNK // max(len(lo), 1))
        for first in range(0, len(owners), per):
            mine = owners[first : first + per]
            p = points[mine][:, None, :]
            inside = np.all((lo[None] <= p) & (p <= hi[None]), axis=2)
            pair, box = np.nonzero(inside)
            found_points.append(mine[pair])
            found_boxes.append(box)
    else:
        per = max(1, _CHUNK // members.shape[1])
        for first in range(0, len(owners), per):
            mine = owners[first : first + per]
            boxes = members[first : first + per]
            real = boxes < len(lo)
            pair, slot = np.nonzero(real)
            box = boxes[pair, slot]
            p = points[mine[pair]]
            inside = np.all((lo[box] <= p) & (p <= hi[box]), axis=1)
            found_points.append(mine[pair[inside]])
            found_boxes.append(box[inside])
    if not found_points:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return (
        np.concatenate(found_points).astype(np.int64),
        np.concatenate(found_boxes).astype(np.int64),
    )


def _reduce_blocks(values: npt.NDArray[Any], reduce: Any) -> npt.NDArray[Any]:
    """Reduce node values over blocks of ``_BLOCK`` cells along every axis.

    A block of cells spans the nodes from its first to one past its last cell, so
    neighboring blocks share their boundary nodes.

    Returns:
        The reduced values, one per block.
    """
    out = values
    for axis in range(values.ndim):
        count = out.shape[axis] - 1
        starts = np.arange(0, max(count, 1), _BLOCK)
        reduced = reduce.reduceat(out, starts, axis=axis)
        if len(starts) > 1:
            bound = np.take(out, starts[1:], axis=axis)
            head = [slice(None)] * out.ndim
            head[axis] = slice(0, len(starts) - 1)
            reduced[tuple(head)] = reduce(reduced[tuple(head)], bound)
        out = reduced
    return out


def _repeats(verts: IntArray) -> npt.NDArray[np.bool_]:
    """Return which simplices repeat a vertex, as cells of repeated nodes do."""
    same = np.zeros(len(verts), dtype=bool)
    for a in range(verts.shape[1]):
        for b in range(a + 1, verts.shape[1]):
            same |= verts[:, a] == verts[:, b]
    return same


def _winding(corners: FloatArray, points: FloatArray) -> FloatArray:
    """Return how many times the first faces of simplices wind around points.

    The face of a simplex is all its vertices but the last: an edge in 2-D,
    seen from the point at an angle, a triangle in 3-D, at a solid angle. Over
    the faces of a closed boundary the sum is 1 for a point inside, 0 outside,
    up to the sign of the boundary's orientation, and in between only on it.
    """
    d = corners.shape[2]
    rel = corners[:, :d] - points[:, None, :]
    if d == 2:
        a, b = rel[:, 0], rel[:, 1]
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        return np.arctan2(cross, np.einsum("ij,ij->i", a, b)) / (2.0 * np.pi)
    a, b, c = rel[:, 0], rel[:, 1], rel[:, 2]
    la, lb, lc = np.linalg.norm(rel, axis=2).T
    triple = np.einsum("ij,ij->i", a, np.cross(b, c))
    under = (
        la * lb * lc
        + np.einsum("ij,ij->i", a, b) * lc
        + np.einsum("ij,ij->i", a, c) * lb
        + np.einsum("ij,ij->i", b, c) * la
    )
    return np.arctan2(triple, under) / (2.0 * np.pi)


def _on_element(
    corners: FloatArray, points: FloatArray, depth: FloatArray, eps: FloatArray
) -> tuple[
    FloatArray,
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    FloatArray,
    FloatArray,
]:
    """Return where points are on the first faces of simplices, and the weights.

    The face of a simplex is all its vertices but the last, an edge in 2-D, a
    triangle in 3-D, taken from its first vertex. A face of no length, or of
    nodes in one line, to the rounding of float64 the geometry is computed in,
    is degenerate: it holds no point and lies in no line or plane. A long thin
    face is not, however coarse the stored coordinates.

    A point is in the face's line or plane within a little of the cell's
    *depth* across the face, or the rounding of float64 there, or that of the
    coordinates as stored, of machine epsilon *eps* along each axis, as far as
    the axis crosses the face: float32 coordinates at x = 1e6 are coarse along
    x only.

    Returns:
        The weights of the face's vertices at the point, its nearest place in
        the face's line or plane, whether the point is on the face, whether it
        is in its line or plane, whether the face is degenerate, how far from
        its line or plane is on it, and that without the stored rounding.
    """
    d = corners.shape[2]
    base = corners[:, 0]
    q = points - base
    sides = corners[:, 1:d] - base[:, None]
    longest = np.linalg.norm(sides, axis=2).max(axis=1)
    if d == 3:
        longest = np.maximum(longest, np.linalg.norm(sides[:, 1] - sides[:, 0], axis=1))
    magnitude = np.abs(corners[:, :d]).max(axis=1)  # (n, d), along each axis
    computed = _ROUNDINGS * _EPS64 * (magnitude.max(axis=1) + longest)
    near = np.maximum(computed, _TOLERANCE * depth)
    if d == 2:
        edge = sides[:, 0]
        degenerate = longest <= computed
        safe = np.where(degenerate, 1.0, longest)
        t = np.einsum("ij,ij->i", q, edge) / (safe * safe)
        cross = edge[:, 0] * q[:, 1] - edge[:, 1] * q[:, 0]
        unit = np.abs(edge[:, ::-1]) / safe[:, None]
        tol = np.maximum(near, np.einsum("ij,ij->i", unit, eps * magnitude))
        level = ~degenerate & (np.abs(cross) / safe <= tol)
        mu = np.column_stack([1.0 - t, t])
    else:
        u, v = sides[:, 0], sides[:, 1]
        normal = np.cross(u, v)
        area = np.linalg.norm(normal, axis=1)
        degenerate = area <= computed * longest
        safe = np.where(degenerate, 1.0, area)
        unit = np.abs(normal) / safe[:, None]
        tol = np.maximum(near, np.einsum("ij,ij->i", unit, eps * magnitude))
        # By cross products, not differences of dot products, which cancel in
        # long thin triangles
        s = np.einsum("ij,ij->i", np.cross(q, v), normal) / (safe * safe)
        t = np.einsum("ij,ij->i", np.cross(u, q), normal) / (safe * safe)
        mu = np.column_stack([1.0 - s - t, s, t])
        distance = np.abs(np.einsum("ij,ij->i", q, normal)) / safe
        level = ~degenerate & (distance <= tol)
    on = level & (mu >= -_TOLERANCE).all(axis=1)
    mu = np.where(np.abs(mu) <= _TOLERANCE, 0.0, mu)
    total = mu.sum(axis=1, keepdims=True)
    mu = np.where(on[:, None], mu / np.where(total > 0.0, total, 1.0), mu)
    mu = np.where(np.abs(mu - 1.0) <= _TOLERANCE, 1.0, mu)
    return mu, on, level, degenerate, tol, near


def _barycentric(
    corners: FloatArray, points: FloatArray, repeated: npt.NDArray[np.bool_]
) -> tuple[FloatArray, npt.NDArray[np.bool_], FloatArray]:
    """Return the barycentric coordinates of points in simplices, and whether in.

    Simplices of *repeated* vertices, or of no volume at all, hold no point;
    any other does, however long and thin. Coordinates within the tolerance of
    zero are zero, so a point on a face or node takes nothing from the others.

    Returns:
        The coordinates, whether each point is in its simplex, and the
        determinant of its edges, d! times its signed area or volume.
    """
    d = corners.shape[2]
    base = corners[:, 0]
    e = corners[:, 1:] - base[:, None]  # (n, d, d), an edge per row
    q = points - base
    # The rows of the adjugate of the edges: the coordinates are their products
    # with the point over the determinant, which never fails as a solve of a
    # nearly singular simplex may
    if d == 1:
        adjugate = np.ones((len(e), 1, 1))
    elif d == 2:
        adjugate = np.stack([e[:, 1, ::-1] * [1, -1], e[:, 0, ::-1] * [-1, 1]], axis=1)
    else:
        adjugate = np.stack(
            [
                np.cross(e[:, 1], e[:, 2]),
                np.cross(e[:, 2], e[:, 0]),
                np.cross(e[:, 0], e[:, 1]),
            ],
            axis=1,
        )
    det = np.einsum("ij,ij->i", e[:, 0], adjugate[:, 0])
    good = ~repeated & np.isfinite(det) & (det != 0.0)
    lam = np.full((len(corners), d + 1), -1.0)
    if good.any():
        solved = np.einsum("nij,nj->ni", adjugate[good], q[good]) / det[good, None]
        lam[good, 1:] = solved
        lam[good, 0] = 1.0 - solved.sum(axis=1)
    inside = good & (lam >= -_TOLERANCE).all(axis=1)
    near = np.abs(lam) <= _TOLERANCE
    lam = np.where(near, 0.0, lam)
    total = lam.sum(axis=1, keepdims=True)
    lam = np.where(inside[:, None], lam / np.where(total > 0, total, 1.0), lam)
    return lam, inside, det


def as_points(points: Any, dimension: int) -> FloatArray:
    """Return probe points ``(n, dimension)`` in float64.

    Raises:
        ValueError: If the points do not have *dimension* coordinates.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != dimension:
        raise ValueError(
            f"Points need {dimension} coordinates, one per grid variable, got shape "
            f"{np.shape(points)}."
        )
    return array
