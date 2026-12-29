"""Gradients of the data of one zone.

Used by :meth:`Zone.gradient <tecio.Zone.gradient>`. Arrays are the stored arrays of
one zone, flattened in C order, and a cell is a list of the nodes at its corners, see
:mod:`tecio._convert`. Coordinates are taken relative to the zone's first node, in
``float64``, so coordinates far from the origin keep their differences.

Methods:
    ``"differences"``
        ORDERED zones. Values are differentiated along the grid lines, second order
        inside and at the ends (:func:`numpy.gradient`), and turned into derivatives
        in space with the grid metrics at each point: with ``J`` the derivatives of
        the coordinates along the grid lines, the gradient is ``J (JᵀJ)⁺`` times the
        derivatives of the values. Cell-centered values use the grid of the cell
        centroids, when every grid direction has at least two cells.
    ``"element"``
        A linear function is fitted to the corners of each cell (least squares about
        the corner mean, exact for a linear field), and for nodal values the cells
        around each node are averaged: on simplices the result of
        ``vtkGradientFilter``. Cell-centered values are averaged to the nodes first,
        which is not exact for a linear field.
    ``"least-squares"``
        A linear function is fitted about each point to its neighbors, weighted by
        the inverse square of their distance: for nodal values the nodes that share a
        cell with the node, for cell-centered values the cells that share a node with
        the cell, at their centroids. Exact for a linear field.
    ``"green-gauss"``
        Cell-centered values, the gradient of a finite-volume solver: the sum over
        the faces of the cell of the face value times the outward area vector,
        divided by the cell's volume. The value at a face between two cells is
        interpolated between their centroids, by their distances from the face along
        its normal; at a face with no cell behind it, it is extrapolated from the
        cell with its least-squares gradient. Exact for a linear field where the
        faces are planar and the line between the centroids of every two neighbors
        meets their face at its centroid, as on rectilinear grids of bricks; not on
        skewed or irregular cells, nor on warped faces.

A zone of lower dimension than its grid, a surface in 3-D, gives the gradient in its
tangent plane, with no component along the normal: the fits solve for the least-norm
gradient, and the area vectors of the edges of a surface cell lie in its plane.

Cell geometry
    Every face of a cell is split into triangles about the mean of its distinct
    nodes, which gives its area vector and centroid; the faces of the cell and the
    mean of its nodes split it into tetrahedra, which give its volume and centroid. An
    edge of a surface cell has the area vector ``edge x n`` with ``n`` the unit normal
    of the cell, a segment's ends the unit tangent pointing out. Cells given with
    repeated nodes (a tetrahedron as a brick) lose the faces that collapse. A cell
    whose faces enclose a negative volume (nodes in the mirrored order) has them
    turned around.

Faces are matched between the cells of one zone by their nodes: a face of a zone's
boundary, or between two zones, has no cell behind it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._constants import ValueLocation, ZoneType
from ._convert import _blocks, _pairs, cell_to_nodal
from ._geometry import _pinv_symmetric, positions

if TYPE_CHECKING:
    from ._zone import Zone

Array = npt.NDArray[Any]
IntArray = npt.NDArray[np.int64]

METHODS = ("auto", "differences", "element", "least-squares", "green-gauss")

# Cells or nodes solved at once, bounds the temporary memory
_CHUNK = 1 << 20

# Neighbor pairs formed at once by the least-squares fit
_PAIR_CHUNK = 1 << 20


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def resolve_method(zone: Zone, location: ValueLocation, method: str) -> str:
    """Return the method that *method* stands for, for values at *location*.

    Raises:
        ValueError: If *method* is unknown, or does not fit the zone or the location.
    """
    if method not in METHODS:
        raise ValueError(
            f"method must be one of {', '.join(repr(m) for m in METHODS)}, "
            f"not {method!r}."
        )
    ordered = zone.zone_type is ZoneType.ORDERED
    cell = location is ValueLocation.CELL_CENTERED
    if method == "auto":
        if ordered and (not cell or _cell_differences(zone)):
            return "differences"
        return "least-squares" if cell else "element"
    if method == "differences" and not ordered:
        raise ValueError(
            f"method='differences' needs an ORDERED zone, zone {zone.title!r} is "
            f"{zone.zone_type.name}."
        )
    if method == "differences" and cell and not _cell_differences(zone):
        raise ValueError(
            f"method='differences' of cell-centered values needs at least two cells "
            f"along every grid direction; zone {zone.title!r} has dimensions "
            f"{zone.dimensions}. Use method='least-squares'."
        )
    if method == "green-gauss" and not cell:
        raise ValueError(
            "method='green-gauss' differentiates cell-centered values; for nodal "
            "values use 'element' or 'least-squares'."
        )
    return method


def _cell_differences(zone: Zone) -> bool:
    """Return whether the cell centers of an ORDERED zone can be differenced."""
    return all(n == 1 or n > 2 for n in zone.dimensions)


def gradient(
    zone: Zone,
    values: list[Array],
    location: ValueLocation,
    dimension: int,
    method: str = "auto",
) -> list[list[Array]]:
    """Return the gradient of each array of *values*, at *location*.

    Args:
        zone: The zone that holds the values.
        values: The stored arrays, all at *location*.
        location: Where the values are, and the gradient is given.
        dimension: Number of space directions, at least that of the grid.
        method: One of :data:`METHODS`.

    Returns:
        ``out[m][d]``, the derivative of value *m* along axis *d*, flat ``float64``.

    Raises:
        ValueError: If there is no grid, a zone without connectivity, or a method
            that does not fit.
    """
    zone._require_connectivity()
    method = resolve_method(zone, location, method)
    coords = positions(zone, dimension)
    if method != "differences":  # differences need no origin, and no copy
        coords = [c - c[0] if c.size else c for c in coords]
    flat = [v.reshape(-1).astype(np.float64, copy=False) for v in values]
    cell = location is ValueLocation.CELL_CENTERED
    if method == "differences":
        if cell:
            cells = tuple(max(n - 1, 1) for n in zone.dimensions)
            centers = _ordered_centroids(zone.dimensions, coords)
            return _ordered_gradient(
                cells, [centers[:, d] for d in range(dimension)], flat
            )
        return _ordered_gradient(zone.dimensions, coords, flat)
    if method == "element":
        if cell:
            flat = [cell_to_nodal(zone, v, "average").reshape(-1) for v in flat]
            return _cell_gradient(zone, coords, flat)
        per_cell = _cell_gradient(zone, coords, flat)
        return [
            [cell_to_nodal(zone, g, "average").reshape(-1) for g in row]
            for row in per_cell
        ]
    if method == "least-squares":
        if cell:
            centers = _geometry(zone, coords).centroid
            points = [centers[:, d] for d in range(dimension)]
            return _least_squares(_incidence(zone), points, flat)
        return _least_squares(_incidence(zone).T.tocsr(), coords, flat)
    geometry = _geometry(zone, coords, faces=True)
    points = [geometry.centroid[:, d] for d in range(dimension)]
    fitted = _least_squares(_incidence(zone), points, flat)
    return _green_gauss(geometry, flat, fitted, dimension)


# --------------------------------------------------------------------------------------
# Differences along the grid lines
# --------------------------------------------------------------------------------------


def _ordered_gradient(
    dims: tuple[int, ...], coords: list[Array], values: list[Array]
) -> list[list[Array]]:
    """Return the gradients of *values* on the IJK grid *dims* of points *coords*.

    The grid is taken in slabs across its first axis of more than one point, with
    a point more on each side, which bounds the memory and gives the differences of
    the whole grid.
    """
    axes = [axis for axis, n in enumerate(dims) if n > 1]
    count = math.prod(dims)
    if not axes:
        zeros = np.zeros(count)
        return [[zeros.copy() for _ in coords] for _ in values]
    lead = axes[0]
    rows = dims[lead]
    plane = count // rows  # contiguous: the axes before *lead* have one point
    step = max(1, _CHUNK // (4 * plane))
    out = [[np.empty(count) for _ in coords] for _ in values]
    for lo in range(0, rows, step):
        hi = min(lo + step, rows)
        # A point more on each side, three at least for the second-order ends
        first, last = max(lo - 1, 0), min(hi + 1, rows)
        if last - first < 3:
            first, last = max(0, min(first, last - 3)), min(rows, max(last, first + 3))
        sub = list(dims)
        sub[lead] = last - first
        take = slice(first * plane, last * plane)
        keep = slice((lo - first) * plane, (hi - first) * plane)

        def along(
            array: Array, sub: list[int] = sub, take: slice = take, keep: slice = keep
        ) -> list[Array]:
            block = array[take].reshape(sub)
            return [
                np.asarray(
                    np.gradient(block, axis=a, edge_order=2 if dims[a] > 2 else 1)
                ).reshape(-1)[keep]
                for a in axes
            ]

        jac = [along(c) for c in coords]  # jac[d][a]
        # j: (n, d, a); the gradient of f is J (JᵀJ)⁺ df
        j = np.stack([np.stack(row, -1) for row in jac], 1)
        coef = j @ _pinv_symmetric(np.swapaxes(j, 1, 2) @ j)
        part = slice(lo * plane, hi * plane)
        for m, v in enumerate(values):
            df = np.stack(along(v), -1)
            g = np.einsum("nda,na->nd", coef, df)
            for d in range(len(coords)):
                out[m][d][part] = g[:, d]
    return out


def _ordered_centroids(dims: tuple[int, ...], coords: list[Array]) -> Array:
    """Return the centroids of the cells of an ORDERED zone, ``(n, 3)``, in slabs."""
    from ._convert import _ordered_block
    from ._integrals import _ORDERED_ORDER

    cells = tuple(max(n - 1, 1) for n in dims)
    count = math.prod(cells)
    p = np.zeros((math.prod(dims), 3))
    axes = [axis for axis, n in enumerate(dims) if n > 1]
    if not axes:
        for d, c in enumerate(coords[:3]):
            p[:, d] = c
        return p
    lead = axes[0]
    rows = cells[lead]
    node_plane = math.prod(dims) // dims[lead]
    cell_plane = count // rows
    step = max(1, _CHUNK // (8 * cell_plane))
    out = np.empty((count, 3))
    order = _ORDERED_ORDER[len(axes)]
    for lo in range(0, rows, step):
        hi = min(lo + step, rows)
        sub = list(dims)
        sub[lead] = hi - lo + 1
        nodes = slice(lo * node_plane, (hi + 1) * node_plane)
        q = np.zeros((nodes.stop - nodes.start, 3))
        for d, c in enumerate(coords[:3]):
            q[:, d] = c[nodes]
        _, corners = _ordered_block((sub[0], sub[1], sub[2]))
        listed = [corners[i] for i in order]
        size = listed[0].size
        mean = np.mean([q[c] for c in listed], axis=0)
        sides = [_corner_sides(0, listed)]
        out[lo * cell_plane : hi * cell_plane] = _assemble(
            sides, q, mean, size, faces=False
        ).centroid
    return out


# --------------------------------------------------------------------------------------
# A linear fit in each cell
# --------------------------------------------------------------------------------------


def _cell_gradient(
    zone: Zone, coords: list[Array], values: list[Array]
) -> list[list[Array]]:
    """Return the gradient in each cell of the linear fit to the nodal *values*."""
    count = zone.num_elements
    dim = len(coords)
    out = [[np.empty(count) for _ in range(dim)] for _ in values]
    blocks = _blocks(zone)
    if blocks is None:
        cells, nodes = _pairs(zone)
        _fit_pairs(cells, nodes, count, coords, values, out)
        return out
    for first, corners in blocks:
        size = corners[0].size
        for start in range(0, size, _CHUNK):
            stop = min(start + _CHUNK, size)
            rows = [corner[start:stop] for corner in corners]
            p = np.stack([np.stack([c[r] for c in coords], -1) for r in rows], 1)
            f = np.stack([np.stack([v[r] for v in values], -1) for r in rows], 1)
            p -= p.mean(axis=1, keepdims=True)
            f -= f.mean(axis=1, keepdims=True)
            pt = np.swapaxes(p, 1, 2)
            g = _pinv_symmetric(pt @ p) @ (pt @ f)  # (n, d, m)
            for m in range(len(values)):
                for d in range(dim):
                    out[m][d][first + start : first + stop] = g[:, d, m]
    return out


def _fit_pairs(
    cells: Array,
    nodes: Array,
    count: int,
    coords: list[Array],
    values: list[Array],
    out: list[list[Array]],
) -> None:
    """Fill *out* with the cell gradients of a poly zone from its (cell, node) pairs."""
    used = np.bincount(cells, minlength=count).astype(np.float64)
    used[used == 0] = 1.0

    def centered(array: Array) -> Array:
        mean = np.bincount(cells, weights=array[nodes], minlength=count) / used
        return array[nodes] - mean[cells]

    dp = [centered(c) for c in coords]
    df = [centered(v) for v in values]
    dim = len(coords)
    m = np.empty((count, dim, dim))
    for a in range(dim):
        for b in range(a, dim):
            m[:, a, b] = m[:, b, a] = np.bincount(
                cells, weights=dp[a] * dp[b], minlength=count
            )
    inv = _pinv_symmetric(m)
    for k, f in enumerate(df):
        rhs = np.stack(
            [
                np.bincount(cells, weights=dp[a] * f, minlength=count)
                for a in range(dim)
            ],
            -1,
        )
        g = np.einsum("nab,nb->na", inv, rhs)
        for d in range(dim):
            out[k][d][:] = g[:, d]


# --------------------------------------------------------------------------------------
# Weighted least squares over the neighbors
# --------------------------------------------------------------------------------------


def _incidence(zone: Zone) -> Any:
    """Return the cells-by-nodes incidence of *zone*, a CSR array of ones."""
    from scipy import sparse

    cells, nodes = _pairs(zone)
    matrix = sparse.csr_array(
        (np.ones(cells.size, dtype=np.int32), (cells, nodes)),
        shape=(zone.num_elements, zone.num_nodes),
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1
    return matrix


def _least_squares(
    incidence: Any, points: list[Array], values: list[Array]
) -> list[list[Array]]:
    """Return the weighted least-squares gradient of *values* at each row's point.

    The neighbors of a row are the other rows of *incidence* that share a column with
    it: the cells that share a node with a cell, the nodes that share a cell with a
    node. Each is weighted by the inverse square of its distance. A point with no
    neighbor at a distance has a NaN gradient, a direction no neighbor lies along a
    zero derivative.
    """
    count = incidence.shape[0]
    dim = len(points)
    out = [[np.empty(count) for _ in range(dim)] for _ in values]
    across = incidence.T.tocsr()
    per_row = np.diff(incidence.indptr)
    # Rows whose neighbor pairs fit in one chunk, estimated from their columns
    reach = per_row * max(1.0, across.nnz / max(across.shape[0], 1))
    bounds = np.searchsorted(np.cumsum(reach), np.arange(0, reach.sum(), _PAIR_CHUNK))
    edges = np.unique(np.r_[0, bounds, count])
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        block = (incidence[start:stop] @ across).tocoo()
        row = block.row.astype(np.int64)
        col = block.col.astype(np.int64)
        apart = row + start != col
        row, col = row[apart], col[apart]
        size = stop - start
        here = row + start
        d = [p[col] - p[here] for p in points]
        r2 = sum(x * x for x in d)
        weight = np.divide(1.0, r2, out=np.zeros_like(r2), where=r2 > 0)
        m = np.empty((size, dim, dim))
        for a in range(dim):
            for b in range(a, dim):
                m[:, a, b] = m[:, b, a] = np.bincount(
                    row, weights=weight * d[a] * d[b], minlength=size
                )
        inv = _pinv_symmetric(m)
        lost = ~np.any(m.reshape(size, -1) != 0, axis=1)
        for k, v in enumerate(values):
            df = (v[col] - v[here]) * weight
            rhs = np.stack(
                [
                    np.bincount(row, weights=df * d[a], minlength=size)
                    for a in range(dim)
                ],
                -1,
            )
            g = np.einsum("nab,nb->na", inv, rhs)
            g[lost] = np.nan
            g[~np.isfinite(v[start:stop])] = np.nan
            for a in range(dim):
                out[k][a][start:stop] = g[:, a]
    return out


# --------------------------------------------------------------------------------------
# Cell geometry and faces
# --------------------------------------------------------------------------------------

# Faces of a cell by its width as a brick (8), loop (4) or segment (2), as positions
# in its corners; brick faces point out by the right-hand rule
_FACES_BY_WIDTH: dict[int, tuple[tuple[int, ...], ...]] = {
    2: ((0,), (1,)),
    4: ((0, 1), (1, 2), (2, 3), (3, 0)),
    8: (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ),
}
_DIMENSION_OF_WIDTH = {2: 1, 4: 2, 8: 3}


@dataclass
class _Sides:
    """The faces of some cells, as seen from one cell each: a cell's side.

    Attributes:
        cell: The cell of each side.
        loop: ``(n, w)`` nodes of each side's face, in order around it, the last
            repeated to fill the width.
        sign: ``+1`` if the order of the loop runs around the outward normal, ``-1``
            if the other way, for a poly face given once for both its cells.
        face: For a poly zone, the face of each side, ``-1`` otherwise.
        dimension: The dimension of the cells.
    """

    cell: IntArray
    loop: IntArray
    sign: Array
    face: IntArray
    dimension: int


@dataclass
class Geometry:
    """The measure and centroid of each cell, and optionally its sides.

    Attributes:
        measure: Length, area or volume of each cell.
        centroid: ``(n, 3)`` centroid of each cell.
        cell: The cell of each side, for faces.
        area: ``(s, 3)`` outward area vector of each side.
        centre: ``(s, 3)`` centroid of each side's face.
        other: The side across the face, ``-1`` at a face with no cell behind it.
    """

    measure: Array
    centroid: Array
    cell: IntArray | None = None
    area: Array | None = None
    centre: Array | None = None
    other: IntArray | None = None


def _sides(zone: Zone) -> list[_Sides]:
    """Return the sides of every cell of *zone*, a list of one dimension each."""
    from ._integrals import _AS_CORNERS, _CLASSIC, _ORDERED_ORDER

    conn = zone._conn
    if zone.zone_type is ZoneType.ORDERED:
        blocks = _blocks(zone)
        assert blocks is not None  # narrowed: ordered zones have corners
        first, corners = blocks[0]
        order = _ORDERED_ORDER.get(len(corners).bit_length() - 1)
        if order is None:  # a single node
            return []
        listed = [(first, [corners[i] for i in order])]
    elif zone.zone_type is ZoneType.FEMIXED:
        listed = []
        for (first, corners), shape in zip(
            _blocks(zone) or [], zone.section_shapes or (), strict=True
        ):
            listed.append((first, [corners[i] for i in _AS_CORNERS[shape]]))
    elif zone.zone_type in _CLASSIC:
        first, corners = (_blocks(zone) or [])[0]
        listed = [(first, [corners[i] for i in _CLASSIC[zone.zone_type]])]
    else:
        return [_poly_sides(zone, conn)]
    return [_corner_sides(first, corners) for first, corners in listed]


def _corner_sides(first: int, corners: list[IntArray]) -> _Sides:
    """Return the sides of cells given as a brick, loop or segment of *corners*."""
    width = len(corners)
    count = corners[0].size
    table = _FACES_BY_WIDTH[width]
    span = max(len(face) for face in table)
    cells = np.arange(first, first + count, dtype=np.int64)
    loops = np.empty((len(table) * count, span), dtype=np.int64)
    for f, face in enumerate(table):
        rows = slice(f * count, (f + 1) * count)
        for k in range(span):
            loops[rows, k] = corners[face[min(k, len(face) - 1)]]
    dimension = _DIMENSION_OF_WIDTH[width]
    # A face collapsed to fewer nodes than a face has (the top of a tetrahedron
    # given as a brick) is no face
    real = (~_repeated(loops)).sum(axis=1) >= dimension
    return _Sides(
        cell=np.tile(cells, len(table))[real],
        loop=loops[real],
        sign=np.ones(int(real.sum())),
        face=np.full(int(real.sum()), -1, dtype=np.int64),
        dimension=dimension,
    )


def _repeated(loop: IntArray) -> npt.NDArray[np.bool_]:
    """Return where each node of *loop* repeats one before it in its row."""
    repeated = np.zeros(loop.shape, dtype=bool)
    for k in range(1, loop.shape[1]):
        repeated[:, k] = (loop[:, :k] == loop[:, k : k + 1]).any(axis=1)
    return repeated


def _poly_sides(zone: Zone, conn: Any) -> _Sides:
    """Return the sides of the cells of a FEPOLYGON or FEPOLYHEDRON zone."""
    left = np.asarray(conn.face_left_elements, dtype=np.int64)
    right = np.asarray(conn.face_right_elements, dtype=np.int64)
    nodes = np.asarray(conn.face_nodes, dtype=np.int64)
    if conn.face_node_counts is None:
        loops = nodes.reshape(-1, 2)
        dimension = 2
    else:
        counts = np.asarray(conn.face_node_counts, dtype=np.int64)
        span = int(counts.max()) if counts.size else 1
        starts = np.zeros(counts.size, dtype=np.int64)
        np.cumsum(counts[:-1], out=starts[1:])
        k = np.minimum(np.arange(span), counts[:, None] - 1)
        loops = nodes[starts[:, None] + k]
        dimension = 3
    faces = np.arange(left.size, dtype=np.int64)
    inside = (right >= 0) & (right < conn.num_elements)
    lefts = (left >= 0) & (left < conn.num_elements)
    return _Sides(
        cell=np.r_[left[lefts], right[inside]],
        loop=np.r_[loops[lefts], loops[inside]],
        sign=np.r_[np.ones(int(lefts.sum())), -np.ones(int(inside.sum()))],
        face=np.r_[faces[lefts], faces[inside]],
        dimension=dimension,
    )


def _geometry(zone: Zone, coords: list[Array], *, faces: bool = False) -> Geometry:
    """Return the measure and centroid of each cell, and with *faces* its sides."""
    p = np.zeros((zone.num_nodes, 3))
    for d, c in enumerate(coords[:3]):
        p[:, d] = c
    listed = _sides(zone)
    geometry = _assemble(listed, p, _means(zone, p), zone.num_elements, faces=faces)
    if faces:
        geometry.other = _match(listed)
    return geometry


def _means(zone: Zone, p: Array) -> Array:
    """Return the mean of the distinct nodes of each cell, ``(n, 3)``."""
    count = zone.num_elements
    blocks = _blocks(zone)
    if blocks is None:
        cells, nodes = _pairs(zone)
        width = max(zone.num_nodes, 1)
        cells, nodes = np.divmod(
            np.unique(cells.astype(np.int64) * width + nodes), width
        )
        used = np.maximum(np.bincount(cells, minlength=count), 1)[:, None]
        return (
            np.column_stack([
                np.bincount(cells, weights=p[nodes, d], minlength=count)
                for d in range(3)
            ])
            / used
        )
    mean = np.empty((count, 3))
    for first, corners in blocks:
        size = corners[0].size
        for start in range(0, size, max(1, _CHUNK // 8)):
            stop = min(start + max(1, _CHUNK // 8), size)
            loop = np.column_stack([c[start:stop] for c in corners])
            keep = (~_repeated(loop)).astype(np.float64)
            mean[first + start : first + stop] = (
                np.einsum("ik,ikd->id", keep, p[loop]) / keep.sum(axis=1)[:, None]
            )
    return mean


def _assemble(
    listed: list[_Sides], p: Array, mean: Array, count: int, *, faces: bool
) -> Geometry:
    """Return the measure and centroid of *count* cells from their sides."""
    measure = np.zeros(count)
    moment = np.zeros((count, 3))
    sided: list[tuple[_Sides, Array, Array]] = []
    for sides in listed:
        unit = _cell_normals(sides, p, mean, count) if sides.dimension == 2 else None
        total = len(sides.cell)
        step = max(1, _CHUNK // 4)
        # Kept for the faces, else one chunk's worth reused
        kept = total if faces else min(total, step)
        area = np.empty((kept, 3))
        centre = np.empty((kept, 3))
        # Sides at a time, which bounds the temporary memory
        for start in range(0, total, step):
            part = slice(start, min(start + step, total))
            held = sides.cell[part]
            into = part if faces else slice(0, part.stop - part.start)
            size, middle = _side_pieces(
                sides.loop[part],
                sides.sign[part],
                sides.dimension,
                p,
                mean[held],
                None if unit is None else unit[held],
                area[into],
                centre[into],
            )
            measure += np.bincount(held, weights=size, minlength=count)
            for d in range(3):
                moment[:, d] += np.bincount(
                    held, weights=size * middle[:, d], minlength=count
                )
        sided.append((sides, area, centre))
    flipped = measure < 0
    measure = np.abs(measure)
    centroid = np.divide(
        moment,
        np.where(flipped, -measure, measure)[:, None],
        out=mean.copy(),
        where=measure[:, None] > 0,
    )
    if not faces:
        return Geometry(measure, centroid)
    cell = (
        np.concatenate([s.cell for s, _, _ in sided])
        if sided
        else np.zeros(0, np.int64)
    )
    area = np.concatenate([a for _, a, _ in sided]) if sided else np.zeros((0, 3))
    centre = np.concatenate([c for _, _, c in sided]) if sided else np.zeros((0, 3))
    area[flipped[cell]] *= -1
    return Geometry(measure, centroid, cell, area, centre)


def _cell_normals(sides: _Sides, p: Array, mean: Array, count: int) -> Array:
    """Return the unit normal of each surface cell, from the triangles of its edges."""
    normal = np.zeros((count, 3))
    total = len(sides.cell)
    for start in range(0, total, max(1, _CHUNK // 4)):
        part = slice(start, min(start + max(1, _CHUNK // 4), total))
        held = sides.cell[part]
        loop = sides.loop[part]
        a, b = p[loop[:, 0]] - mean[held], p[loop[:, 1]] - mean[held]
        twice = np.cross(a, b) * sides.sign[part, None]
        for d in range(3):
            normal[:, d] += np.bincount(held, weights=twice[:, d], minlength=count)
    size = np.linalg.norm(normal, axis=1, keepdims=True)
    return np.divide(normal, size, out=np.zeros_like(normal), where=size > 0)


def _side_pieces(
    loop: IntArray,
    sign: Array,
    dimension: int,
    p: Array,
    base: Array,
    unit: Array | None,
    area: Array,
    centre: Array,
) -> tuple[Array, Array]:
    """Fill the outward *area* vector and *centre* of each side's face.

    Args:
        loop: The nodes of each side's face.
        sign: ``+1`` where the loop runs around the outward normal, else ``-1``.
        dimension: The dimension of the cells.
        p: ``(n, 3)`` nodal coordinates.
        base: The mean of the nodes of each side's cell.
        unit: The unit normal of each side's surface cell, for 2-D cells.
        area: Filled with the area vectors.
        centre: Filled with the centroids of the faces.

    Returns:
        The signed measure and the centroid of the piece of the cell from *base*
        through each side: half a segment, a triangle, or tetrahedra.
    """
    if dimension == 1:
        centre[:] = p[loop[:, 0]]
        out = centre - base
        length = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, length, out=area, where=length > 0)
        area[(length == 0)[:, 0]] = 0.0
        return np.einsum("ij,ij->i", area, out), base + 0.5 * out
    if dimension == 2:
        assert unit is not None
        a, b = p[loop[:, 0]], p[loop[:, 1]]
        area[:] = np.cross(b - a, unit) * sign[:, None]
        centre[:] = 0.5 * (a + b)
        # area · (centre - base) / 2 is the triangle's area, with the outward edge
        return 0.5 * np.einsum("ij,ij->i", area, centre - base), (base + a + b) / 3
    # A face: triangles from the mean of its distinct nodes to each edge, and the
    # tetrahedra from them to the cell's mean
    width = loop.shape[1]
    keep = ~_repeated(loop)
    middle = np.einsum("ik,ikd->id", keep.astype(np.float64), p[loop])
    middle /= keep.sum(axis=1)[:, None]
    area[:] = 0.0
    size = np.zeros(len(loop))
    moment = np.zeros_like(middle)
    triangles: list[tuple[Array, Array]] = []
    for k in range(width):
        a, b = p[loop[:, k]], p[loop[:, (k + 1) % width]]
        t = 0.5 * np.cross(a - middle, b - middle) * sign[:, None]
        c = (middle + a + b) / 3
        area += t
        v = np.einsum("ij,ij->i", t, c - base) / 3
        size += v
        moment += v[:, None] * (base + middle + a + b) / 4
        triangles.append((t, c))
    # The face's centroid weighs each triangle by its area along the face's normal
    norm = np.linalg.norm(area, axis=1, keepdims=True)
    face_unit = np.divide(area, norm, out=np.zeros_like(area), where=norm > 0)
    weighted = np.zeros_like(middle)
    shares = np.zeros(len(loop))
    for t, c in triangles:
        share = np.einsum("ij,ij->i", t, face_unit)
        weighted += share[:, None] * c
        shares += share
    np.divide(weighted, shares[:, None], out=centre, where=shares[:, None] != 0)
    centre[shares == 0] = middle[shares == 0]
    piece = np.divide(moment, size[:, None], out=base.copy(), where=size[:, None] != 0)
    return size, piece


def _match(sides: list[_Sides]) -> IntArray:
    """Return the side across the face of each side, ``-1`` if none.

    Poly faces name their cells. Other faces are matched by their distinct nodes; a
    face of fewer distinct nodes than the cell's dimension (an edge of a collapsed
    brick) has no side across, and neither has one shared by more than two cells.
    """
    total = sum(len(s.cell) for s in sides)
    other = np.full(total, -1, dtype=np.int64)
    if not total:
        return other
    if sides[0].face[0] >= 0:
        face = sides[0].face
        order = np.argsort(face, kind="stable")
        same = face[order][1:] == face[order][:-1]
        a, b = order[:-1][same], order[1:][same]
        other[a], other[b] = b, a
        return other
    keys: list[IntArray] = []
    span = max(s.loop.shape[1] for s in sides)
    unmatched = 0
    for s in sides:
        key = np.sort(s.loop, axis=1)
        repeat = np.zeros(key.shape, dtype=bool)
        repeat[:, 1:] = key[:, 1:] == key[:, :-1]
        key = np.where(repeat, -1, key)
        key = np.sort(key, axis=1)[:, ::-1]  # distinct nodes first, -1 after
        real = (key >= 0).sum(axis=1) >= s.dimension
        key = np.pad(key, ((0, 0), (0, span - key.shape[1])), constant_values=-1)
        # A key of its own, below -1, for a face that matches nothing
        lone = int((~real).sum())
        key[~real] = -2 - unmatched - np.arange(lone)[:, None]
        unmatched += lone
        keys.append(key)
    key = np.concatenate(keys)
    order = np.lexsort(key.T[::-1])
    key = key[order]
    same = np.all(key[1:] == key[:-1], axis=1)
    run = np.zeros(len(key) + 1, dtype=bool)
    run[1:-1] = same
    # Pairs: a match not preceded nor followed by another
    starts = np.flatnonzero(same & ~run[:-2] & ~run[2:])
    a, b = order[starts], order[starts + 1]
    cell = np.concatenate([s.cell for s in sides])
    apart = cell[a] != cell[b]
    a, b = a[apart], b[apart]
    other[a], other[b] = b, a
    return other


# --------------------------------------------------------------------------------------
# Green-Gauss
# --------------------------------------------------------------------------------------


def _green_gauss(
    geometry: Geometry, values: list[Array], fitted: list[list[Array]], dimension: int
) -> list[list[Array]]:
    """Return the Green-Gauss gradient of the cell-centered *values*.

    *fitted* are the least-squares gradients, which extrapolate the values to the
    faces with no cell behind them. The sum is of the face values less the cell's,
    equal for faces that close, so a large constant does not leak in.
    """
    assert geometry.cell is not None and geometry.area is not None
    assert geometry.centre is not None and geometry.other is not None
    cell, area, centre, other = (
        geometry.cell,
        geometry.area,
        geometry.centre,
        geometry.other,
    )
    count = geometry.measure.size
    centroid = geometry.centroid
    inner = other >= 0
    across = cell[np.where(inner, other, 0)]
    size = np.linalg.norm(area, axis=1)
    unit = np.divide(
        area, size[:, None], out=np.zeros_like(area), where=size[:, None] > 0
    )
    near = np.abs(np.einsum("ij,ij->i", centre - centroid[cell], unit))
    far = np.abs(np.einsum("ij,ij->i", centroid[across] - centre, unit))
    weight = np.divide(
        far, near + far, out=np.full(near.size, 0.5), where=near + far > 0
    )
    offset = centre - centroid[cell]
    out: list[list[Array]] = []
    for v, g in zip(values, fitted, strict=True):
        # Face values as differences from the cell's value: the area vectors of a
        # cell close only to rounding, which would leak a large constant
        outer = sum(g[d][cell] * offset[:, d] for d in range(dimension))
        jump = np.where(inner, (1 - weight) * (v[across] - v[cell]), outer)
        row = []
        for d in range(dimension):
            total = np.bincount(cell, weights=jump * area[:, d], minlength=count)
            row.append(
                np.divide(
                    total,
                    geometry.measure,
                    out=np.full(count, np.nan),
                    where=geometry.measure > 0,
                )
            )
        out.append(row)
    return out
