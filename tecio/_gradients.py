"""Gradients of the data of one zone, estimated from the stored values.

Used by :meth:`Zone.gradient <tecio.Zone.gradient>`. Arrays are the stored arrays of
one zone, flattened in C order, and a cell is a list of the nodes at its corners, see
:mod:`tecio._convert`.

Methods:
    ``"differences"``
        ORDERED zones. Values are differentiated along the grid lines, second order
        inside and at the ends (:func:`numpy.gradient`), and turned into derivatives
        in space with the grid metrics at each point: with ``J`` the derivatives of
        the coordinates along the grid lines, ``Jᵀ g`` is the derivatives of the
        values, solved for the gradient ``g`` in the span of ``J``. At an end where
        the second-order metric is less than half the step to the next point along
        it (a grid clustered toward the end, as ``x = i²``), that direction is
        differenced to first order instead. Cell-centered values use the grid of
        the cell centroids, when every grid direction has at least two cells.
    ``"element"``
        A linear function is fitted to the distinct corners of each cell (least
        squares about their mean, exact for a linear field), and for nodal values
        the cells around each node are averaged, each counted once: on simplices
        the result of ``vtkGradientFilter``. Cell-centered values are averaged to the
        nodes first, which is not exact for a linear field.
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
        meets their face at its centroid, as on rectilinear grids of bricks.
    ``"green-gauss-corrected"``
        As ``"green-gauss"``, with each interpolated face value corrected from the
        point between the centroids to the face's centroid with the least-squares
        gradients of the two cells, interpolated alike, and a warped face summed
        over its triangles with that gradient, ``Σ_t [∇φ_f · (x_t − x_f)] A_t``:
        exact for a linear field on volume cells of any shape, tetrahedra,
        skewed cells and warped faces included, and on planar surfaces, where
        every cell has neighbors along each direction. On a surface the cell
        across a shared edge is unfolded about it into the cell's plane for the
        correction, each cell's gradient taken in its own plane, so the two
        agree on the edge; on a curved surface a linear field of space is not
        linear along the surface, and the result has discretization error.

Solving
    Every fit is solved by the singular value decomposition of its weighted design
    matrix, not by normal equations, so a resolved direction keeps its precision on
    cells stretched a million to one. A point whose neighbors span fewer directions
    than its cells (a cell one layer thick, a singular axis of a grid) has, beyond
    a ratio of ``1e-9`` between the singular values, a NaN gradient and a warning,
    not a zero derivative in the direction it lacks.

    A zone of lower dimension than its grid, a surface in 3-D or a curve, is solved
    in the tangent plane or line of each point: a cell's own, a node's from the
    cells around it (the leading directions of their tangent projectors, weighted by
    their measures). The gradient has no component along the normal.

Precision
    Cell geometry is taken relative to a node of each cell, and the displacement
    between two cells as the difference of their nodes plus that of their local
    centroids, so coordinates far from the origin and the order of the nodes do not
    change the gradient.

Missing values
    A value that is not finite counts as NaN; its gradient is NaN, and so are the
    gradients that use it.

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
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._constants import ValueLocation, ZoneType
from ._convert import _blocks, _pairs
from ._geometry import positions

if TYPE_CHECKING:
    from ._zone import Zone

Array = npt.NDArray[Any]
IntArray = npt.NDArray[np.int64]

METHODS = (
    "auto",
    "differences",
    "element",
    "least-squares",
    "green-gauss",
    "green-gauss-corrected",
)
_GREEN_GAUSS = ("green-gauss", "green-gauss-corrected")

# Cells or nodes solved at once, bounds the temporary memory
_CHUNK = 1 << 20

# Neighbor pairs formed at once by the least-squares fit
_PAIR_CHUNK = 1 << 20

# Smallest ratio of the singular values of a fit that counts a direction as resolved
_RANK = 1e-9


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
    if method in _GREEN_GAUSS and not cell:
        raise ValueError(
            f"method={method!r} differentiates cell-centered values; for nodal "
            "values use 'element' or 'least-squares'."
        )
    return method


def _cell_differences(zone: Zone) -> bool:
    """Return whether the cell centers of an ORDERED zone can be differenced."""
    return all(n == 1 or n > 2 for n in zone.dimensions)


@dataclass
class _Space:
    """The coordinates of a zone and the dimensions of its space and its cells.

    Attributes:
        p: ``(n, 3)`` nodal coordinates, ``float64``, zero beyond the space.
        space: The number of coordinates of the gradient, 2 or 3.
        intrinsic: The dimension of the zone's cells.
    """

    p: Array
    space: int
    intrinsic: int

    @property
    def embedded(self) -> bool:
        """Whether the cells are of lower dimension than the space."""
        return 0 < self.intrinsic < self.space


def _space(zone: Zone, coords: list[Array]) -> _Space:
    """Return the coordinates *coords* of *zone* as a :class:`_Space`."""
    p = np.zeros((zone.num_nodes, 3))
    for d, c in enumerate(coords[:3]):
        p[:, d] = c
    return _Space(p, len(coords), zone.cell_dimension)


def centroids(zone: Zone, *, faces: bool = False) -> tuple[Array, Geometry]:
    """Return the centroid of each cell of *zone*, ``(n, 3)``, and its geometry."""
    space = _space(zone, positions(zone, 3))
    geometry = _geometry(zone, space, faces=faces)
    return space.p[geometry.ref] + geometry.local, geometry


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
    space = _space(zone, coords)
    flat = [
        np.where(np.isfinite(v), v, np.nan).reshape(-1).astype(np.float64)
        for v in values
    ]
    cell = location is ValueLocation.CELL_CENTERED
    if method == "differences":
        if cell:
            cells = tuple(max(n - 1, 1) for n in zone.dimensions)
            ref, local = _ordered_centroids(zone.dimensions, coords)
            out, lost = _ordered_gradient(cells, coords, flat, ref=ref, local=local)
        else:
            out, lost = _ordered_gradient(zone.dimensions, coords, flat)
    elif method == "element":
        out, lost = _element(zone, space, flat, cell)
    elif method == "least-squares":
        if cell:
            geometry = _geometry(zone, space)
            frames = _cell_frames(zone, space, geometry)
            out, ok = _least_squares(
                _incidence(zone), space, geometry.ref, geometry.local, frames, flat
            )
        else:
            frames = _node_frames(zone, space)
            out, ok = _least_squares(
                _incidence(zone).T.tocsr(), space, None, None, frames, flat
            )
        lost = int((~ok).sum())
    else:
        corrected = method == "green-gauss-corrected"
        geometry = _geometry(zone, space, faces=True, moments=corrected)
        frames = _cell_frames(zone, space, geometry)
        fitted, ok = _least_squares(
            _incidence(zone), space, geometry.ref, geometry.local, frames, flat
        )
        out, unknown = _green_gauss(geometry, space, flat, fitted, ok, corrected)
        lost = int(((geometry.measure <= 0) | unknown).sum())
    for v, row in zip(flat, out, strict=True):
        bad = np.isnan(v)
        if bad.any():
            for g in row:
                g[bad] = np.nan
    if lost:
        kind = "cells" if cell else "nodes"
        warnings.warn(
            f"{lost} {kind} of zone {zone.title!r} have neighbors along fewer "
            f"directions than the zone's {space.intrinsic}-D cells, or no measure: "
            "their gradients are NaN.",
            stacklevel=3,
        )
    return out


# --------------------------------------------------------------------------------------
# Solving fits
# --------------------------------------------------------------------------------------


def _solve(a: Array, b: Array) -> tuple[Array, npt.NDArray[np.bool_]]:
    """Return the least-squares solutions of the stacked systems ``a x = b``.

    Args:
        a: ``(n, r, k)`` design matrices, zero rows for padding.
        b: ``(n, r, m)`` right-hand sides.

    Returns:
        ``(n, k, m)`` solutions by singular value decomposition, NaN where the
        singular values are farther apart than :data:`_RANK`, and where they are
        not.
    """
    n, rows, k = a.shape
    if rows < k:
        a = np.concatenate([a, np.zeros((n, k - rows, k))], axis=1)
        b = np.concatenate([b, np.zeros((n, k - rows, b.shape[2]))], axis=1)
    if n == 0:
        return np.zeros((0, k, b.shape[2])), np.zeros(0, dtype=bool)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    top = s[:, :1]
    ok = (s[:, -1] > _RANK * top[:, 0]) & (top[:, 0] > 0)
    inverse = np.divide(1.0, s, out=np.zeros_like(s), where=s > _RANK * top)
    # In two steps: one einsum of four operands is many times slower
    ub = np.einsum("nrj,nrm->njm", u, b) * inverse[:, :, None]
    x = np.einsum("nji,njm->nim", vt, ub)
    x[~ok] = np.nan
    return x, ok


def _basis(normal: Array) -> Array:
    """Return two unit vectors across each unit *normal*, ``(n, 3, 2)``."""
    axis = np.argmin(np.abs(normal), axis=1)
    e = np.zeros_like(normal)
    e[np.arange(len(normal)), axis] = 1.0
    t1 = e - np.einsum("ij,ij->i", e, normal)[:, None] * normal
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(normal, t1)
    return np.stack([t1, t2], -1)


def _cell_frames(zone: Zone, space: _Space, geometry: Geometry) -> Array | None:
    """Return the tangent basis of each cell, ``(n, space, k)``, ``None`` if full."""
    if not space.embedded:
        return None
    if space.intrinsic == 2:
        assert geometry.normal is not None
        return _basis(geometry.normal)[:, : space.space]
    blocks = _blocks(zone)
    assert blocks is not None  # narrowed: curves are not poly zones
    tangent = np.empty((zone.num_elements, 3))
    for first, corners in blocks:
        t = space.p[corners[-1]] - space.p[corners[0]]
        tangent[first : first + len(t)] = t
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-300)
    return tangent[:, : space.space, None]


def _node_frames(zone: Zone, space: _Space) -> Array | None:
    """Return the tangent basis of each node, ``(n, space, k)``, ``None`` if full.

    The leading eigenvectors of the sum of the tangent projectors of the cells
    around the node, weighted by their measures.
    """
    if not space.embedded:
        return None
    geometry = _geometry(zone, space)
    frames = _cell_frames(zone, space, geometry)
    assert frames is not None
    cells, nodes = _distinct_pairs(zone)
    weight = geometry.measure[cells]
    d = space.space
    m = np.empty((zone.num_nodes, d, d))
    for i in range(d):
        for j in range(i, d):
            share = np.einsum("nk,nk->n", frames[:, i], frames[:, j])
            m[:, i, j] = m[:, j, i] = np.bincount(
                nodes, weights=weight * share[cells], minlength=zone.num_nodes
            )
    _, vectors = np.linalg.eigh(m)
    return vectors[:, :, d - space.intrinsic :]


# --------------------------------------------------------------------------------------
# Differences along the grid lines
# --------------------------------------------------------------------------------------


def _ordered_gradient(
    dims: tuple[int, ...],
    coords: list[Array],
    values: list[Array],
    *,
    ref: IntArray | None = None,
    local: Array | None = None,
) -> tuple[list[list[Array]], int]:
    """Return the gradients of *values* on the IJK grid *dims* of points *coords*.

    The points are the nodes, or with *ref* the node *ref* of each point plus its
    offset *local*: the cell centroids, kept so until neighbors are subtracted.
    The grid is taken in slabs across its first axis of more than one point, with
    a point more on each side, which bounds the memory and gives the differences of
    the whole grid.

    Returns:
        The gradients, and the number of points whose metrics are singular or
        that are next to a point on top of them.
    """
    axes = [axis for axis, n in enumerate(dims) if n > 1]
    count = math.prod(dims)
    if not axes:
        zeros = np.zeros(count)
        return [[zeros.copy() for _ in coords] for _ in values], 0
    lead = axes[0]
    rows = dims[lead]
    plane = count // rows  # contiguous: the axes before *lead* have one point
    step = max(1, _CHUNK // (16 * plane))
    out = [[np.empty(count) for _ in coords] for _ in values]
    lost = 0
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
        blocks_c: list[tuple[Array, Array | None]]
        if ref is None:
            blocks_c = [(c[take].reshape(sub), None) for c in coords]
        else:
            assert local is not None
            at = ref[take]
            blocks_c = [
                (c[at].reshape(sub), local[take, d].reshape(sub))
                for d, c in enumerate(coords)
            ]
        blocks_v = [v[take].reshape(sub) for v in values]
        # [a][d] and [a][m]: the derivatives along each axis
        jac: list[list[Array]] = []
        dval: list[list[Array]] = []
        apart = np.zeros(sub, dtype=bool)
        for a in axes:
            gc, gv, together = _along(blocks_c, blocks_v, a)
            apart |= together
            jac.append([g.reshape(-1)[keep] for g in gc])
            dval.append([g.reshape(-1)[keep] for g in gv])
        # j: (n, d, a); the gradient g solves Jᵀ g = df in the span of J
        j = np.stack([np.stack(column, -1) for column in jac], -1)
        dfs = [
            np.stack([dval[k][m] for k in range(len(axes))], -1)
            for m in range(len(values))
        ]
        solved, ok = _metric_solve(j, dfs)
        ok &= ~apart.reshape(-1)[keep]
        for g in solved:
            g[~ok] = np.nan
        part = slice(lo * plane, hi * plane)
        lost += int((~ok).sum())
        for m, g in enumerate(solved):
            for d in range(len(coords)):
                out[m][d][part] = g[:, d]
    return out, lost


def _metric_solve(
    j: Array, dfs: list[Array]
) -> tuple[list[Array], npt.NDArray[np.bool_]]:
    """Return the gradients ``g`` with ``Jᵀ g = df`` in the span of each ``J``.

    A square ``J`` of a 1-norm condition number below ``1e7`` is inverted, which
    is many times faster; the others are solved by singular value decomposition,
    NaN where their singular values are more than :data:`_RANK` apart.

    Returns:
        ``(n, d)`` gradients for each of *dfs*, and where every direction is
        resolved.
    """
    n, d, a = j.shape
    out = [np.empty((n, d)) for _ in dfs]
    hard = np.ones(n, dtype=bool)
    if a == d:
        with np.errstate(all="ignore"):
            try:
                inverse = np.linalg.inv(j)
            except np.linalg.LinAlgError:
                inverse = None
        if inverse is not None:
            norm = np.abs(j).sum(axis=1).max(axis=1)
            norm_inv = np.abs(inverse).sum(axis=1).max(axis=1)
            with np.errstate(all="ignore"):
                hard = ~(norm * norm_inv < 1e7)
            for g, df in zip(out, dfs, strict=True):
                g[:] = np.einsum("nad,na->nd", inverse, df)
    ok = np.ones(n, dtype=bool)
    if hard.any():
        u, s, vt = np.linalg.svd(j[hard], full_matrices=False)
        top = s[:, :1]
        resolved = s[:, -1] > _RANK * top[:, 0]
        scale = np.divide(1.0, s, out=np.zeros_like(s), where=s > _RANK * top)
        ok[hard] = resolved
        for g, df in zip(out, dfs, strict=True):
            x = np.einsum(
                "ndj,nj->nd", u, scale * np.einsum("nja,na->nj", vt, df[hard])
            )
            x[~resolved] = np.nan
            g[hard] = x
    return out, ok


def _along(
    coords: list[tuple[Array, Array | None]], values: list[Array], axis: int
) -> tuple[list[Array], list[Array], npt.NDArray[np.bool_]]:
    """Return the derivatives along grid *axis* of the coordinates and the values.

    Second order inside, ``(d[i-1] + d[i]) / 2``, and at the ends,
    ``1.5 d[0] - 0.5 d[1]``, the differences ``d`` taken between neighbors first so
    that no rounding of large coordinates or values enters (:func:`numpy.gradient`
    applies its end formula to the values themselves). A coordinate is a base plus
    an offset, differenced apart.

    At an end where the second-order derivative of the coordinates is less than
    half the first step along it (a grid clustered toward the end, ``x = i²``), or
    where the second step has no length, coordinates and values are differenced to
    first order.

    Returns:
        The derivatives of the coordinates and of the values, and where a point
        is next to one on top of it (a step of no length beside one that has
        length), whose values may differ: no derivative there.
    """
    steps = []
    for base, offset in coords:
        d = np.diff(base, axis=axis)
        if offset is not None:
            d = d + np.diff(offset, axis=axis)
        steps.append(np.moveaxis(d, axis, 0))
    jumps = [np.moveaxis(np.diff(v, axis=axis), axis, 0) for v in values]
    count = steps[0].shape[0] + 1
    length = np.sqrt(sum(d * d for d in steps))
    together = np.zeros((count, *length.shape[1:]), dtype=bool)

    def tiny(a: Array, b: Array) -> npt.NDArray[np.bool_]:
        # On top of each other: a step of no length beside one that has length;
        # two of no length leave the metric singular, which the solve finds
        return (a == 0) & (b > 0)

    def combine(d: Array) -> Array:
        g = np.empty((count, *d.shape[1:]))
        if count == 2:
            g[:] = d[0]
            return g
        g[1:-1] = 0.5 * (d[:-1] + d[1:])
        g[0] = 1.5 * d[0] - 0.5 * d[1]
        g[-1] = 1.5 * d[-1] - 0.5 * d[-2]
        return g

    gc = [combine(d) for d in steps]
    gv = [combine(d) for d in jumps]
    if count > 2:
        together[1:-1] = tiny(length[:-1], length[1:]) | tiny(length[1:], length[:-1])
        for near, step, second in ((0, 0, 1), (-1, -1, -2)):
            together[near] = tiny(length[step], length[second])
            along = sum(g[near] * d[step] for g, d in zip(gc, steps, strict=True))
            first = (along < 0.5 * length[step] ** 2) | tiny(
                length[second], length[step]
            )
            for g, d in zip(gc + gv, steps + jumps, strict=True):
                g[near][first] = d[step][first]
    back = [np.moveaxis(g, 0, axis) for g in gc], [np.moveaxis(g, 0, axis) for g in gv]
    return back[0], back[1], np.moveaxis(together, 0, axis)


def _ordered_centroids(
    dims: tuple[int, ...], coords: list[Array]
) -> tuple[IntArray, Array]:
    """Return the cell centroids of an ORDERED zone, in slabs.

    Returns:
        The first corner node of each cell, and the centroid from it, ``(n, 3)``.
    """
    from ._convert import _ordered_block
    from ._integrals import _ORDERED_ORDER

    cells = tuple(max(n - 1, 1) for n in dims)
    count = math.prod(cells)
    axes = [axis for axis, n in enumerate(dims) if n > 1]
    if not axes:
        return np.zeros(count, dtype=np.int64), np.zeros((count, 3))
    lead = axes[0]
    rows = cells[lead]
    node_plane = math.prod(dims) // dims[lead]
    cell_plane = count // rows
    step = max(1, _CHUNK // (8 * cell_plane))
    refs = np.empty(count, dtype=np.int64)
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
        ref = listed[0].astype(np.int64)
        mean = np.mean([q[c] - q[ref] for c in listed], axis=0)
        geometry = _assemble([_corner_sides(0, listed)], q, ref, mean, ref.size)
        part = slice(lo * cell_plane, hi * cell_plane)
        refs[part] = ref + nodes.start
        out[part] = geometry.local
    return refs, out


# --------------------------------------------------------------------------------------
# A linear fit in each cell
# --------------------------------------------------------------------------------------


def _element(
    zone: Zone, space: _Space, values: list[Array], cell: bool
) -> tuple[list[list[Array]], int]:
    """Return the element gradients: cell fits, averaged to the nodes for nodes."""
    cells, nodes = _distinct_pairs(zone)
    frames = None
    if space.embedded:
        frames = _cell_frames(zone, space, _geometry(zone, space))
    if cell:
        values = [_to_nodes(zone, cells, nodes, v) for v in values]
    per_cell, ok = _cell_fits(zone, space, values, frames)
    if cell:
        return per_cell, int((~ok).sum())
    weight = ok[cells].astype(np.float64)
    used = np.bincount(nodes, weights=weight, minlength=zone.num_nodes)
    out = []
    for row in per_cell:
        out.append([
            np.divide(
                np.bincount(
                    nodes, weights=np.where(ok, g, 0.0)[cells], minlength=zone.num_nodes
                ),
                used,
                out=np.full(zone.num_nodes, np.nan),
                where=used > 0,
            )
            for g in row
        ])
    node_frames = _node_frames(zone, space)
    if node_frames is not None:
        for row in out:
            g = np.stack(row, -1)
            g = np.einsum("ndk,nek,ne->nd", node_frames, node_frames, g)
            for d in range(len(row)):
                row[d][:] = g[:, d]
    return out, int((used == 0).sum())


def _to_nodes(zone: Zone, cells: IntArray, nodes: IntArray, values: Array) -> Array:
    """Return cell *values* averaged to the nodes, each cell once at each node."""
    used = np.bincount(nodes, minlength=zone.num_nodes)
    total = np.bincount(nodes, weights=values[cells], minlength=zone.num_nodes)
    return np.divide(total, used, out=np.full(zone.num_nodes, np.nan), where=used > 0)


def _cell_loops(zone: Zone) -> list[tuple[int, IntArray, npt.NDArray[np.bool_]]]:
    """Return the corners of the cells: first cell, ``(n, w)`` nodes, distinct mask.

    Repeated corners are masked; a poly cell's nodes are padded with its first.
    """
    blocks = _blocks(zone)
    if blocks is not None:
        out = []
        for first, corners in blocks:
            size = corners[0].size
            step = max(1, _CHUNK // (4 * len(corners)))
            for start in range(0, size, step):
                stop = min(start + step, size)
                loop = np.column_stack([c[start:stop] for c in corners]).astype(
                    np.int64
                )
                out.append((first + start, loop, ~_repeated(loop)))
        return out
    cells, nodes = _distinct_pairs(zone)
    count = zone.num_elements
    used = np.bincount(cells, minlength=count)
    width = int(used.max()) if used.size else 1
    starts = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(used, out=starts[1:])
    position = np.arange(cells.size) - starts[cells]
    loop = np.empty((count, max(width, 1)), dtype=np.int64)
    loop[:] = nodes[np.minimum(starts[:-1], max(cells.size - 1, 0))][:, None]
    loop[cells, position] = nodes
    mask = np.zeros(loop.shape, dtype=bool)
    mask[cells, position] = True
    return [(0, loop, mask)]


def _cell_fits(
    zone: Zone, space: _Space, values: list[Array], frames: Array | None
) -> tuple[list[list[Array]], npt.NDArray[np.bool_]]:
    """Return the gradient in each cell of the linear fit to the nodal *values*."""
    count = zone.num_elements
    d = space.space
    out = [[np.empty(count) for _ in range(d)] for _ in values]
    ok = np.zeros(count, dtype=bool)
    for first, loop, keep in _cell_loops(zone):
        rows = slice(first, first + len(loop))
        weight = keep.astype(np.float64)
        used = weight.sum(axis=1, keepdims=True)
        ref = loop[:, :1]
        q = (space.p[loop] - space.p[ref])[..., :d]
        q -= np.einsum("nw,nwd->nd", weight, q)[:, None] / used[..., None]
        q *= weight[..., None]
        f = np.stack([v[loop] - v[ref] for v in values], -1)
        f -= np.einsum("nw,nwm->nm", weight, f)[:, None] / used[..., None]
        f *= weight[..., None]
        if frames is not None:
            q = np.einsum("nwd,ndk->nwk", q, frames[rows])
        x, fitted = _solve(q, f)
        if frames is not None:
            x = np.einsum("ndk,nkm->ndm", frames[rows], x)
        ok[rows] = fitted
        for m in range(len(values)):
            for a in range(d):
                out[m][a][rows] = x[:, a, m]
    return out, ok


def _distinct_pairs(zone: Zone) -> tuple[IntArray, IntArray]:
    """Return ``(cells, nodes)``, each node of each cell once."""
    blocks = _blocks(zone)
    if blocks is None:
        cells, nodes = _pairs(zone)
        return cells.astype(np.int64), nodes.astype(np.int64)
    parts_c, parts_n = [], []
    for first, corners in blocks:
        loop = np.column_stack(corners).astype(np.int64)
        keep = ~_repeated(loop)
        rows = np.broadcast_to(
            np.arange(first, first + len(loop), dtype=np.int64)[:, None], loop.shape
        )
        parts_c.append(rows[keep])
        parts_n.append(loop[keep])
    return np.concatenate(parts_c), np.concatenate(parts_n)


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
    incidence: Any,
    space: _Space,
    ref: IntArray | None,
    local: Array | None,
    frames: Array | None,
    values: list[Array],
) -> tuple[list[list[Array]], npt.NDArray[np.bool_]]:
    """Return the weighted least-squares gradient of *values* at each row's point.

    The neighbors of a row are the other rows of *incidence* that share a column with
    it: the cells that share a node with a cell, the nodes that share a cell with a
    node. Each is weighted by the inverse square of its distance. A row's point is
    the node *ref* plus the offset *local*, or the node of the row itself.

    Returns:
        The gradients, NaN where the neighbors leave a direction unresolved, and
        where they resolve every direction.
    """
    count = incidence.shape[0]
    d = space.space
    k = d if frames is None else frames.shape[2]
    out = [[np.empty(count) for _ in range(d)] for _ in values]
    ok = np.zeros(count, dtype=bool)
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
        order = np.argsort(row, kind="stable")
        row, col = row[order], col[order]
        here = row + start
        if ref is None:
            delta = space.p[col] - space.p[here]
        else:
            assert local is not None
            delta = space.p[ref[col]] - space.p[ref[here]] + (local[col] - local[here])
        delta = delta[:, :d]
        distance = np.linalg.norm(delta, axis=1)
        weight = np.divide(
            1.0, distance, out=np.zeros_like(distance), where=distance > 0
        )
        if frames is not None:
            delta = np.einsum("nd,ndk->nk", delta, frames[here])
        design = delta * weight[:, None]
        rhs = np.stack([(v[col] - v[here]) * weight for v in values], -1)
        size = stop - start
        counts = np.bincount(row, minlength=size)
        first = np.zeros(size + 1, dtype=np.int64)
        np.cumsum(counts, out=first[1:])
        position = np.arange(row.size) - first[row]
        # Rows of a similar number of neighbors solved together, padded to the most
        bucket = np.ceil(np.log2(np.maximum(counts, 1))).astype(np.int64)
        for b in np.unique(bucket):
            members = np.flatnonzero(bucket == b)
            slot = np.full(size, -1, dtype=np.int64)
            slot[members] = np.arange(members.size)
            width = int(counts[members].max()) if members.size else 1
            chosen = slot[row] >= 0
            a = np.zeros((members.size, max(width, 1), k))
            f = np.zeros((members.size, max(width, 1), len(values)))
            a[slot[row[chosen]], position[chosen]] = design[chosen]
            f[slot[row[chosen]], position[chosen]] = rhs[chosen]
            x, fitted = _solve(a, f)
            points = members + start
            if frames is not None:
                x = np.einsum("ndk,nkm->ndm", frames[points], x)
            ok[points] = fitted
            for m in range(len(values)):
                for axis in range(d):
                    out[m][axis][points] = x[:, axis, m]
    return out, ok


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

    Positions are relative to a node of each cell, its reference node.

    Attributes:
        measure: Length, area or volume of each cell.
        ref: The reference node of each cell.
        local: ``(n, 3)`` centroid of each cell from its reference node.
        normal: ``(n, 3)`` unit normal of each surface cell, else ``None``.
        cell: The cell of each side, for faces.
        area: ``(s, 3)`` outward area vector of each side.
        centre: ``(s, 3)`` centroid of each side's face from its cell's reference.
        other: The side across the face, ``-1`` at a face with no cell behind it.
        edge: ``(s, 3)`` the vector along each side's edge, for surface cells.
        spread: ``(s, 3, 3)`` the first moment ``Σ_t A_t ⊗ (x_t − x_f)`` of the
            triangles of each side's face about its centroid, for volume cells
            when asked: zero for a planar face.
    """

    measure: Array
    ref: IntArray
    local: Array
    normal: Array | None = None
    cell: IntArray | None = None
    area: Array | None = None
    centre: Array | None = None
    other: IntArray | None = None
    edge: Array | None = None
    spread: Array | None = None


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


def _corner_sides(first: int, corners: list[Array]) -> _Sides:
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


def _geometry(
    zone: Zone, space: _Space, *, faces: bool = False, moments: bool = False
) -> Geometry:
    """Return the measure and centroid of each cell, and with *faces* its sides.

    With *moments* too, the first moments of the faces of volume cells.
    """
    p = space.p
    ref, mean = _means(zone, p)
    listed = _sides(zone)
    geometry = _assemble(
        listed, p, ref, mean, zone.num_elements, faces=faces, moments=moments
    )
    if faces:
        geometry.other = _match(listed)
    return geometry


def _means(zone: Zone, p: Array) -> tuple[IntArray, Array]:
    """Return a reference node of each cell, and the mean of its distinct nodes.

    The mean is from the reference node, ``(n, 3)``.
    """
    count = zone.num_elements
    ref = np.zeros(count, dtype=np.int64)
    mean = np.zeros((count, 3))
    if _blocks(zone) is None:
        cells, nodes = _distinct_pairs(zone)
        cells_first, at = np.unique(cells, return_index=True)
        ref[cells_first] = nodes[at]
        used = np.maximum(np.bincount(cells, minlength=count), 1)[:, None]
        offset = p[nodes] - p[ref[cells]]
        mean[:] = (
            np.column_stack([
                np.bincount(cells, weights=offset[:, d], minlength=count)
                for d in range(3)
            ])
            / used
        )
        return ref, mean
    for first, loop, keep in _cell_loops(zone):
        rows = slice(first, first + len(loop))
        ref[rows] = loop[:, 0]
        weight = keep.astype(np.float64)
        q = p[loop] - p[loop[:, :1]]
        mean[rows] = np.einsum("nw,nwd->nd", weight, q) / weight.sum(axis=1)[:, None]
    return ref, mean


def _add(total: Array, cells: IntArray, weights: Array) -> None:
    """Add *weights* into *total* at *cells*.

    Over the range of cells touched when it is short, as for cells in order; else
    over the distinct cells touched, as for the faces of a poly zone in any order,
    so a chunk costs its own size, not the zone's.
    """
    if not cells.size:
        return
    lo, hi = int(cells.min()), int(cells.max()) + 1
    if hi - lo <= 4 * cells.size:
        total[lo:hi] += np.bincount(cells - lo, weights=weights, minlength=hi - lo)
        return
    touched, at = np.unique(cells, return_inverse=True)
    total[touched] += np.bincount(at, weights=weights, minlength=touched.size)


def _assemble(
    listed: list[_Sides],
    p: Array,
    ref: IntArray,
    mean: Array,
    count: int,
    *,
    faces: bool = False,
    moments: bool = False,
) -> Geometry:
    """Return the measure and centroid of *count* cells from their sides."""
    measure = np.zeros(count)
    moment = np.zeros((count, 3))
    normal: Array | None = None
    sided: list[tuple[_Sides, Array, Array, Array | None, Array | None]] = []
    for sides in listed:
        unit = None
        if sides.dimension == 2:
            unit = _cell_normals(sides, p, ref, mean, count)
            # Sections are disjoint: each fills the normals of its own cells
            normal = unit if normal is None else normal + unit
        total = len(sides.cell)
        step = max(1, _CHUNK // 4)
        # Kept for the faces, else one chunk's worth reused
        kept = total if faces else min(total, step)
        area = np.empty((kept, 3))
        centre = np.empty((kept, 3))
        edge = np.empty((kept, 3)) if faces and sides.dimension == 2 else None
        spread = (
            np.empty((kept, 3, 3))
            if faces and moments and sides.dimension == 3
            else None
        )
        # Sides at a time, which bounds the temporary memory
        for start in range(0, total, step):
            part = slice(start, min(start + step, total))
            held = sides.cell[part]
            into = part if faces else slice(0, part.stop - part.start)
            size, first = _side_pieces(
                p[sides.loop[part]] - p[ref[held]][:, None],
                sides.loop[part],
                sides.sign[part],
                sides.dimension,
                mean[held],
                None if unit is None else unit[held],
                area[into],
                centre[into],
                None if edge is None else edge[into],
                None if spread is None else spread[into],
            )
            _add(measure, held, size)
            for d in range(3):
                _add(moment[:, d], held, first[:, d])
        sided.append((sides, area, centre, edge, spread))
    flipped = measure < 0
    measure = np.abs(measure)
    local = np.divide(
        moment,
        np.where(flipped, -measure, measure)[:, None],
        out=mean.copy(),
        where=measure[:, None] > 0,
    )
    if not faces:
        return Geometry(measure, ref, local, normal)
    cell = (
        np.concatenate([s[0].cell for s in sided]) if sided else np.zeros(0, np.int64)
    )
    area = np.concatenate([s[1] for s in sided]) if sided else np.zeros((0, 3))
    centre = np.concatenate([s[2] for s in sided]) if sided else np.zeros((0, 3))
    edges = [s[3] for s in sided if s[3] is not None]
    spreads = [s[4] for s in sided if s[4] is not None]
    edge = np.concatenate(edges) if sided and len(edges) == len(sided) else None
    spread = np.concatenate(spreads) if sided and len(spreads) == len(sided) else None
    turn = flipped[cell]
    area[turn] *= -1
    if spread is not None:
        spread[turn] *= -1
    return Geometry(
        measure, ref, local, normal, cell, area, centre, edge=edge, spread=spread
    )


def _cell_normals(
    sides: _Sides, p: Array, ref: IntArray, mean: Array, count: int
) -> Array:
    """Return the unit normal of each surface cell, from the triangles of its edges."""
    normal = np.zeros((count, 3))
    total = len(sides.cell)
    step = max(1, _CHUNK // 4)
    for start in range(0, total, step):
        part = slice(start, min(start + step, total))
        held = sides.cell[part]
        loop = sides.loop[part]
        origin = p[ref[held]] + mean[held]
        a, b = p[loop[:, 0]] - origin, p[loop[:, 1]] - origin
        twice = np.cross(a, b) * sides.sign[part, None]
        for d in range(3):
            _add(normal[:, d], held, twice[:, d])
    size = np.linalg.norm(normal, axis=1, keepdims=True)
    return np.divide(normal, size, out=np.zeros_like(normal), where=size > 0)


def _side_pieces(
    q: Array,
    loop: IntArray,
    sign: Array,
    dimension: int,
    base: Array,
    unit: Array | None,
    area: Array,
    centre: Array,
    edge: Array | None = None,
    spread: Array | None = None,
) -> tuple[Array, Array]:
    """Fill the outward *area* vector and *centre* of each side's face.

    Args:
        q: ``(n, w, 3)`` the nodes of each side's face, from its cell's reference.
        loop: ``(n, w)`` the numbers of those nodes.
        sign: ``+1`` where the loop runs around the outward normal, else ``-1``.
        dimension: The dimension of the cells.
        base: The mean of the nodes of each side's cell, from its reference.
        unit: The unit normal of each side's surface cell, for 2-D cells.
        area: Filled with the area vectors.
        centre: Filled with the centroids of the faces, from the reference.
        edge: Filled, for 2-D cells, with the vector along each edge.
        spread: Filled, for 3-D cells, with the first moment of the triangles of
            each face about its centroid, ``Σ_t A_t ⊗ (x_t − x_f)``.

    Returns:
        The signed measure and the signed first moment of the piece of the cell
        from *base* through each side: half a segment, a triangle, or tetrahedra.
        The moment is not the measure times one centroid: the tetrahedra of a
        warped face can cancel in volume and not in moment.
    """
    if dimension == 1:
        centre[:] = q[:, 0]
        out = centre - base
        length = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, length, out=area, where=length > 0)
        area[(length == 0)[:, 0]] = 0.0
        size = np.einsum("ij,ij->i", area, out)
        return size, size[:, None] * (base + 0.5 * out)
    if dimension == 2:
        assert unit is not None
        a, b = q[:, 0], q[:, 1]
        area[:] = np.cross(b - a, unit) * sign[:, None]
        centre[:] = 0.5 * (a + b)
        if edge is not None:
            edge[:] = b - a
        # area · (centre - base) / 2 is the triangle's area, with the outward edge
        size = 0.5 * np.einsum("ij,ij->i", area, centre - base)
        return size, size[:, None] * (base + a + b) / 3
    # A face: triangles from the mean of its distinct nodes to each edge, and the
    # tetrahedra from them to the cell's mean
    width = q.shape[1]
    keep = ~_repeated(loop)
    middle = np.einsum("ik,ikd->id", keep.astype(np.float64), q)
    middle /= keep.sum(axis=1)[:, None]
    area[:] = 0.0
    size = np.zeros(len(q))
    moment = np.zeros_like(middle)
    triangles: list[tuple[Array, Array]] = []
    for k in range(width):
        a, b = q[:, k], q[:, (k + 1) % width]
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
    shares = np.zeros(len(q))
    for t, c in triangles:
        share = np.einsum("ij,ij->i", t, face_unit)
        weighted += share[:, None] * c
        shares += share
    np.divide(weighted, shares[:, None], out=centre, where=shares[:, None] != 0)
    centre[shares == 0] = middle[shares == 0]
    if spread is not None:
        spread[:] = 0.0
        for t, c in triangles:
            spread += t[:, :, None] * (c - centre)[:, None, :]
    return size, moment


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


@dataclass
class _Faces:
    """How the face value of each side is reconstructed from its two cells.

    Attributes:
        inner: Whether there is a cell across the side.
        across: The cell across, the side's own cell where there is none.
        t: The fraction of the way to the cell across at which the line between
            their centroids meets the face.
        to_face: ``(s, d)`` from the cell's centroid to the face's.
        skew: ``(s, d)`` from the point at *t* to the face's centroid.
        skew_across: ``(s, d)`` that offset in the frame of the cell across: the
            same for volume cells, for surface cells turned with the edge's
            normal into the other cell's plane, so each cell's gradient meets it
            in its own plane.
        unknown: The cells with a face that needs a fit that is not resolved.
    """

    inner: npt.NDArray[np.bool_]
    across: IntArray
    t: Array
    to_face: Array
    skew: Array
    skew_across: Array
    unknown: npt.NDArray[np.bool_]


def _faces(
    geometry: Geometry,
    space: _Space,
    resolved: npt.NDArray[np.bool_],
    corrected: bool,
) -> _Faces:
    """Return the interpolation of each side's face between its two cells.

    The fraction *t* comes from the two cells' distances from the face, each along
    its own outward normal, so both sides of a face give it one value, also on a
    curved surface. The skewness offset is from the point at *t* on the line
    between the centroids to the face's centroid: in space for volume cells; for
    surface cells with the cell across unfolded about the shared edge into this
    cell's plane, so it is alike from both sides however the surface bends.
    """
    assert geometry.cell is not None and geometry.area is not None
    assert geometry.centre is not None and geometry.other is not None
    cell, area, other = geometry.cell, geometry.area, geometry.other
    local, ref, p = geometry.local, geometry.ref, space.p
    inner = other >= 0
    behind = np.where(inner, other, 0)
    across = cell[behind]
    to_face = geometry.centre - local[cell]  # from the cell's centroid to the face's
    # From the cell's centroid to the one across, node difference plus offsets
    to_next = p[ref[across]] - p[ref[cell]] + (local[across] - local[cell])
    size = np.linalg.norm(area, axis=1)
    unit = np.divide(
        area, size[:, None], out=np.zeros_like(area), where=size[:, None] > 0
    )
    # Signed distance of each centroid from its face, inside positive
    mine = np.einsum("ij,ij->i", to_face, unit)
    theirs = np.where(inner, mine[behind], 0.0)
    near, far = np.abs(mine), np.abs(theirs)
    t = np.divide(near, near + far, out=np.full(near.size, 0.5), where=near + far > 0)
    skew_across: Array | None = None
    if space.intrinsic == 1:
        # Faces are points: the line between the centroids, unfolded, meets them
        skew = np.zeros_like(to_face)
    elif space.intrinsic == 2 and geometry.edge is not None:
        # In this cell's plane, edge e and outward normal m from the face's
        # centroid: this centroid at (a, -s), the one across unfolded to its
        # own (a', +s'); coplanar cells are where they are, folded ones turned
        # about the edge, and both sides find the same point
        length = np.linalg.norm(geometry.edge, axis=1, keepdims=True)
        edge = np.divide(
            geometry.edge, length, out=np.zeros_like(geometry.edge), where=length > 0
        )
        along = np.einsum("ij,ij->i", -to_face, edge)
        along_next = np.einsum("ij,ij->i", to_next - to_face, edge)
        point = ((1 - t) * along + t * along_next)[:, None] * edge + (
            (t * theirs - (1 - t) * mine)[:, None] * unit
        )
        skew = -point
        # Turned into the plane of the cell across: along the edge it stays, and
        # this cell's outward normal becomes the inward normal of the other
        lengthwise = np.einsum("ij,ij->i", skew, edge)
        crosswise = np.einsum("ij,ij->i", skew, unit)
        skew_across = lengthwise[:, None] * edge - crosswise[:, None] * unit[behind]
    else:
        skew = to_face - t[:, None] * to_next
    d = space.space
    # A face needs the fit of its cell at a boundary, and of both its cells to
    # correct for skewness
    missing = ~inner & ~resolved[cell]
    if corrected:
        missing |= inner & ~(resolved[cell] & resolved[across])
    unknown = np.zeros(geometry.measure.size, dtype=bool)
    unknown[cell[missing]] = True
    if skew_across is None:
        skew_across = skew
    return _Faces(
        inner, across, t, to_face[:, :d], skew[:, :d], skew_across[:, :d], unknown
    )


def _face_terms(
    geometry: Geometry,
    faces: _Faces,
    values: Array,
    gradient: Array,
    corrected: bool,
) -> tuple[Array, Array | None]:
    """Return each side's face value less its cell's, and its warped-face term.

    Args:
        geometry: The geometry with its faces.
        faces: How the faces are interpolated.
        values: The cell-centered values.
        gradient: ``(n, d)`` their least-squares gradients, 0 where unresolved.
        corrected: Whether to correct for skewness and warped faces.

    Returns:
        The jump from the cell's value to the face's, and with *corrected* on
        volume cells ``Σ_t [∇φ_f · (x_t − x_f)] A_t``, ``(s, d)``, the face's
        triangles' values beyond the value at its centroid: zero for a planar
        face, alike with the sign turned from both sides.
    """
    assert geometry.cell is not None
    cell, inner, across, t = geometry.cell, faces.inner, faces.across, faces.t
    outer = np.einsum("ij,ij->i", gradient[cell], faces.to_face)
    jump = t * (values[across] - values[cell])
    face_gradient = gradient[cell]
    if corrected:
        mixed = (1 - t)[:, None] * gradient[cell] + t[:, None] * gradient[across]
        # Each cell's gradient against the offset in its own frame
        jump += (1 - t) * np.einsum("ij,ij->i", gradient[cell], faces.skew)
        jump += t * np.einsum("ij,ij->i", gradient[across], faces.skew_across)
        face_gradient = np.where(inner[:, None], mixed, face_gradient)
    # Face values as differences from the cell's value: the area vectors of a
    # cell close only to rounding, which would leak a large constant
    jump = np.where(inner, jump, outer)
    warped = None
    if corrected and geometry.spread is not None:
        d = gradient.shape[1]
        warped = np.einsum("sij,sj->si", geometry.spread[:, :d, :d], face_gradient)
    return jump, warped


def _green_gauss(
    geometry: Geometry,
    space: _Space,
    values: list[Array],
    fitted: list[list[Array]],
    resolved: npt.NDArray[np.bool_],
    corrected: bool,
) -> tuple[list[list[Array]], npt.NDArray[np.bool_]]:
    """Return the Green-Gauss gradient of the cell-centered *values*.

    *fitted* are the least-squares gradients, which extrapolate the values to the
    faces with no cell behind them and, *corrected*, move the interpolated value of
    a face to its centroid and spread it over the triangles of a warped face. A
    cell with a face that needs a fit that is not *resolved* has a NaN gradient.

    Returns:
        The gradients, and the cells whose faces need a fit that is missing.
    """
    assert geometry.cell is not None and geometry.area is not None
    cell, area = geometry.cell, geometry.area
    d = space.space
    count = geometry.measure.size
    faces = _faces(geometry, space, resolved, corrected)
    out: list[list[Array]] = []
    for v, row in zip(values, fitted, strict=True):
        g = np.where(resolved[:, None], np.stack(row, -1), 0.0)
        jump, warped = _face_terms(geometry, faces, v, g, corrected)
        result = []
        for axis in range(d):
            flux = jump * area[:, axis]
            if warped is not None:
                flux = flux + warped[:, axis]
            total = np.bincount(cell, weights=flux, minlength=count)
            result.append(
                np.divide(
                    total,
                    geometry.measure,
                    out=np.full(count, np.nan),
                    where=geometry.measure > 0,
                )
            )
            result[-1][faces.unknown] = np.nan
        out.append(result)
    return out, faces.unknown
