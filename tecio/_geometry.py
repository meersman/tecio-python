"""Gradients and surface normals of the data of one zone.

Used by ``Zone._gradient`` (not public yet) and :meth:`Zone.normals
<tecio.Zone.normals>`. Arrays are the stored arrays of one zone, flattened in C order,
and a cell is a list of the nodes at its corners, see :mod:`tecio._convert`.

Gradients
    Nodal values of an ORDERED zone are differentiated along the grid lines, second
    order inside and at the ends, and turned into derivatives in space with the grid
    metrics at each node: with ``J`` the derivatives of the coordinates along the grid
    lines, the gradient is ``J (JᵀJ)⁻¹`` times the derivatives of the values. Every
    other case fits a linear function to the corners of each cell (least squares
    about the corner mean, exact for a linear field) and, for nodal values of an
    unstructured zone, averages the gradients of the cells around each node.
    Cell-centered values of an ORDERED zone are differentiated in the same way on the
    grid of cell centers when every grid direction has at least two cells; otherwise,
    and in unstructured zones, they are averaged to the nodes first, which is first
    order at the boundary. A zone of lower dimension
    than its grid, a surface in 3-D, gives the gradient in its tangent plane (the
    least-norm solution), with no component along the normal.

Normals
    The area vector of a triangle is ``(p1 - p0) x (p2 - p0) / 2``, of a quadrilateral
    ``(p2 - p0) x (p3 - p1) / 2`` (its diagonals, exact for a planar quadrilateral and
    for a triangle given as a quadrilateral with a repeated corner). A segment of a
    curve in a grid of two coordinates has the tangent ``p1 - p0`` turned by 90
    degrees, ``(t1, -t0)`` in the grid's coordinates: the tangent crossed with the
    normal of the grid's plane, as long as the segment. The normal of a node sums
    the vectors of the cells around it, each shared out over its corners.

    Turned toward a volume, each cell's vector takes the sign that points into the
    volume cell holding all of its nodes, found by matching the nodes by their
    coordinates, before it is shared out to the nodes.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from ._constants import FeCellShape, ValueLocation, ZoneType
from ._convert import _blocks, _poly_pairs, cell_to_nodal, nodal_to_cell

if TYPE_CHECKING:
    from ._dataset import Dataset
    from ._zone import Zone

Array = npt.NDArray[Any]

# Cells or nodes solved at once, bounds the temporary memory
_CHUNK = 1 << 20

# Corner order of the cells of a 2-D ORDERED zone as _ordered_block lists them, (0, 0),
# (0, 1), (1, 0), (1, 1) along the two axes, taken around the cell
_ORDERED_LOOP = (0, 2, 3, 1)


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------


def grid_names(zone: Zone) -> tuple[str, ...]:
    """Return the grid variables of the dataset of *zone*.

    Raises:
        ValueError: If the zone has no dataset or the dataset no grid.
    """
    dataset = zone.dataset
    if dataset is None or not dataset.grid:
        raise ValueError(
            "This needs the grid variables, set them with Dataset.set_grid() or "
            "Dataset.guess_grid()."
        )
    return dataset.grid


def positions(zone: Zone, dimension: int) -> list[Array]:
    """Return the nodal coordinates of *zone*, flat ``float64``, padded with zeros.

    With as many as the grid has, they are the grid variables in order: ``x`` and
    ``z`` for a grid of the x-z plane. In 3-D each is on its own axis, zero for the
    axes the grid lacks: ``(x, 0, z)``.

    Args:
        zone: The zone.
        dimension: Number of coordinates to return, at least that of the grid.

    Raises:
        ValueError: If there is no grid, or a grid variable is passive or not nodal.
    """
    coords: list[Array] = []
    for name in grid_names(zone):
        var = zone.variables[name]
        if var._values is None or var._location is not ValueLocation.NODAL:
            raise ValueError(
                f"The grid variable {name!r} has no nodal data in zone {zone.title!r}."
            )
        coords.append(var._values.reshape(-1).astype(np.float64, copy=False))
    zeros = np.zeros(zone.num_nodes)
    if dimension == 3 and len(coords) < 3:
        dataset = cast("Dataset", zone.dataset)
        placed = [zeros] * 3
        for axis, coord in zip(dataset._grid_axes(), coords, strict=True):
            placed[axis] = coord
        return placed
    return coords + [zeros] * (dimension - len(coords))


def _pinv_symmetric(m: Array) -> Array:
    """Return the pseudo-inverse of each symmetric matrix of ``(n, d, d)`` *m*.

    Directions with an eigenvalue below ``1e-10`` of the largest are left out, the
    normal of a surface cell, the lost axes of a collapsed one.
    """
    w, v = np.linalg.eigh(m)
    top = np.max(np.abs(w), axis=-1, keepdims=True)
    keep = np.abs(w) > 1e-10 * top
    inv = np.divide(1.0, w, out=np.zeros_like(w), where=keep)
    return (v * inv[..., None, :]) @ np.swapaxes(v, -1, -2)


# --------------------------------------------------------------------------------------
# Gradients
# --------------------------------------------------------------------------------------


def gradient(
    zone: Zone, values: list[Array], location: ValueLocation, dimension: int
) -> list[list[Array]]:
    """Return the gradient of each array of *values*, at *location*.

    Args:
        zone: The zone that holds the values.
        values: The stored arrays, all at *location*.
        location: Where the values are, and the gradient is given.
        dimension: Number of space directions, at least that of the grid.

    Returns:
        ``out[m][d]``, the derivative of value *m* along axis *d*, flat ``float64``.

    Raises:
        ValueError: If there is no grid, or a zone without connectivity.
    """
    zone._require_connectivity()
    coords = positions(zone, dimension)
    flat = [v.reshape(-1).astype(np.float64, copy=False) for v in values]
    ordered = zone.zone_type is ZoneType.ORDERED
    if location is ValueLocation.CELL_CENTERED:
        dims = zone.dimensions if ordered else ()
        if ordered and all(n == 1 or n > 2 for n in dims):
            # Differences on the grid of cell centers
            cells = tuple(max(n - 1, 1) for n in dims)
            centers = [nodal_to_cell(zone, c).reshape(-1) for c in coords]
            return _ordered_gradient(cells, centers, flat)
        flat = [cell_to_nodal(zone, v, "average").reshape(-1) for v in flat]
        return _cell_gradient(zone, coords, flat)
    if ordered:
        return _ordered_gradient(zone.dimensions, coords, flat)
    per_cell = _cell_gradient(zone, coords, flat)
    return [
        [cell_to_nodal(zone, g, "average").reshape(-1) for g in row] for row in per_cell
    ]


def _ordered_gradient(
    dims: tuple[int, ...], coords: list[Array], values: list[Array]
) -> list[list[Array]]:
    """Return the gradients of *values* on the IJK grid *dims* of points *coords*."""
    axes = [axis for axis, n in enumerate(dims) if n > 1]
    if not axes:
        zeros = np.zeros(math.prod(dims))
        return [[zeros.copy() for _ in coords] for _ in values]

    def along(array: Array) -> list[Array]:
        block = array.reshape(dims)
        return [
            np.asarray(
                np.gradient(block, axis=a, edge_order=2 if dims[a] > 2 else 1)
            ).reshape(-1)
            for a in axes
        ]

    jac = [along(c) for c in coords]  # jac[d][a]
    dvals = [along(v) for v in values]  # dvals[m][a]
    count = math.prod(dims)
    out = [[np.empty(count) for _ in coords] for _ in values]
    for start in range(0, count, _CHUNK):
        part = slice(start, min(start + _CHUNK, count))
        j = np.stack(
            [np.stack([row[a][part] for a in range(len(axes))], -1) for row in jac], 1
        )
        # j: (n, d, a); the gradient of f is J (JᵀJ)⁺ df
        coef = j @ _pinv_symmetric(np.swapaxes(j, 1, 2) @ j)
        for m, row in enumerate(dvals):
            df = np.stack([row[a][part] for a in range(len(axes))], -1)
            g = np.einsum("nda,na->nd", coef, df)
            for d in range(len(coords)):
                out[m][d][part] = g[:, d]
    return out


def _cell_gradient(
    zone: Zone, coords: list[Array], values: list[Array]
) -> list[list[Array]]:
    """Return the gradient in each cell of the linear fit to the nodal *values*."""
    count = zone.num_elements
    dim = len(coords)
    out = [[np.empty(count) for _ in range(dim)] for _ in values]
    blocks = _blocks(zone)
    if blocks is None:
        cells, nodes = _poly_pairs(zone)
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
# Normals
# --------------------------------------------------------------------------------------


def _surface_blocks(zone: Zone) -> list[tuple[int, list[Array]]]:
    """Return the cells of a surface zone as corner loops of 3 or 4 nodes.

    Raises:
        ValueError: If the zone has cells that are not triangles or quadrilaterals.
    """
    zone_type = zone.zone_type
    surface = (ZoneType.FETRIANGLE, ZoneType.FEQUADRILATERAL)
    if zone_type is ZoneType.ORDERED:
        if sum(n > 1 for n in zone.dimensions) != 2:
            raise ValueError(
                f"Normals need a surface; ORDERED zone {zone.title!r} has dimensions "
                f"{zone.dimensions}, two of them must be more than 1."
            )
    elif zone_type is ZoneType.FEMIXED:
        shapes = set(zone.section_shapes or ())
        if not shapes <= {FeCellShape.TRIANGLE, FeCellShape.QUADRILATERAL}:
            raise ValueError(
                f"Normals need triangles and quadrilaterals; zone {zone.title!r} has "
                f"{sorted(s.name for s in shapes)}."
            )
    elif zone_type not in surface:
        raise ValueError(
            f"Normals need a surface of triangles or quadrilaterals, zone "
            f"{zone.title!r} is {zone_type.name}."
        )
    zone._require_connectivity()
    blocks = _blocks(zone)
    assert blocks is not None  # narrowed: poly zones were refused above
    if zone_type is ZoneType.ORDERED:
        first, corners = blocks[0]
        return [(first, [corners[i] for i in _ORDERED_LOOP])]
    return blocks


def _curve_blocks(zone: Zone) -> list[tuple[int, list[Array]]] | None:
    """Return the segments of a zone of lines, ``None`` if its cells are not lines."""
    zone_type = zone.zone_type
    if zone_type is ZoneType.ORDERED:
        if sum(n > 1 for n in zone.dimensions) != 1:
            return None
    elif zone_type is ZoneType.FEMIXED:
        if set(zone.section_shapes or ()) != {FeCellShape.BAR}:
            return None
    elif zone_type is not ZoneType.FELINESEG:
        return None
    zone._require_connectivity()
    blocks = _blocks(zone)
    assert blocks is not None  # narrowed: lines are not poly zones
    return blocks


def _boundary_blocks(zone: Zone) -> list[tuple[int, list[Array]]]:
    """Return the cells of a curve or a surface as corner loops.

    Raises:
        ValueError: If the zone is neither, or a curve in a grid of other than two
            coordinates.
    """
    curve = _curve_blocks(zone)
    if curve is None:
        return _surface_blocks(zone)
    if len(grid_names(zone)) != 2:
        raise ValueError(
            f"Normals of the curve {zone.title!r} need a grid of two coordinates, the "
            f"plane they turn in; the grid is {grid_names(zone)}. Set a 2-D grid "
            "with Dataset.set_grid()."
        )
    return curve


def area_vectors(zone: Zone) -> list[Array]:
    """Return the area vector of each cell of a surface or curve zone, 3 flat arrays.

    The direction follows the right-hand rule around the corners, for an ORDERED zone
    the first grid direction crossed with the second. A curve has its tangent turned
    by 90 degrees, in its grid's plane, as long as the segment.
    """
    if _curve_blocks(zone) is not None:
        return _curve_vectors(zone)
    p = positions(zone, 3)
    out = [np.empty(zone.num_elements) for _ in range(3)]
    for first, corners in _surface_blocks(zone):
        if len(corners) == 3:
            a = [c[corners[1]] - c[corners[0]] for c in p]
            b = [c[corners[2]] - c[corners[0]] for c in p]
        else:
            a = [c[corners[2]] - c[corners[0]] for c in p]
            b = [c[corners[3]] - c[corners[1]] for c in p]
        part = slice(first, first + corners[0].size)
        out[0][part] = 0.5 * (a[1] * b[2] - a[2] * b[1])
        out[1][part] = 0.5 * (a[2] * b[0] - a[0] * b[2])
        out[2][part] = 0.5 * (a[0] * b[1] - a[1] * b[0])
    return out


def _curve_vectors(zone: Zone) -> list[Array]:
    """Return each segment's tangent turned by 90 degrees in the grid plane, 3 arrays.

    Raises:
        ValueError: If the grid is not of two coordinates.
    """
    blocks = _boundary_blocks(zone)
    g0, g1 = positions(zone, 2)
    turned = [np.empty(zone.num_elements) for _ in range(2)]
    for first, (a, b) in blocks:
        part = slice(first, first + a.size)
        turned[0][part] = g1[b] - g1[a]
        turned[1][part] = g0[a] - g0[b]
    out = [np.zeros(zone.num_elements) for _ in range(3)]
    dataset = cast("Dataset", zone.dataset)
    for axis, values in zip(dataset._grid_axes(), turned, strict=True):
        out[axis] = values
    return out


def nodal_area_vectors(zone: Zone, cell: list[Array]) -> list[Array]:
    """Return the share of the cell area vectors *cell* of each node."""
    count = zone.num_nodes
    out = [np.zeros(count) for _ in range(3)]
    for first, corners in _boundary_blocks(zone):
        part = slice(first, first + corners[0].size)
        share = 1.0 / len(corners)
        for corner in corners:
            for axis in range(3):
                out[axis] += np.bincount(
                    corner, weights=cell[axis][part] * share, minlength=count
                )
    return out


def _rounding(zone: Zone) -> float:
    """Return the machine epsilon of the zone's grid as stored, 0 if integer."""
    eps = 0.0
    for name in grid_names(zone):
        values = zone.variables[name]._values
        if values is not None and np.issubdtype(values.dtype, np.floating):
            eps = max(eps, float(np.finfo(values.dtype).eps))
    return eps


def toward(
    zone: Zone, cell: list[Array], volumes: list[Zone]
) -> tuple[list[Array], npt.NDArray[np.bool_]]:
    """Return the cell vectors *cell* turned into the cells of *volumes* at them.

    The nodes of each cell of *zone* are matched to nodes of a volume at the same
    place, within a millionth of the zone's shortest edge or, on each axis, the
    rounding of the coordinates as stored. The volume cell that holds them all, the
    nearest if several do in any of *volumes*, decides the sign, the vector
    pointing from the cell's center toward that cell's, the mean of its distinct
    nodes. Of equally near cells, the first decides: a cell inside a volume,
    between two of its cells at it, turns toward the first.

    Returns:
        The vectors, and a mask of the cells no volume cell was found at, which are
        left as they were.
    """
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import KDTree

    from ._convert import _pairs

    blocks = _boundary_blocks(zone)
    p = np.column_stack(positions(zone, 3))
    corner_lists = [np.column_stack(corners) for _, corners in blocks]
    width = max(c.shape[1] for c in corner_lists)
    cells_nodes = np.concatenate([
        np.pad(c, ((0, 0), (0, width - c.shape[1])), mode="edge") for c in corner_lists
    ])
    edges = np.linalg.norm(p[cells_nodes] - p[np.roll(cells_nodes, 1, axis=1)], axis=2)
    shortest = edges[edges > 0].min() if (edges > 0).any() else 1.0
    eps = max([_rounding(zone), *(_rounding(v) for v in volumes)])
    # A tolerance for each axis, so that coordinates far from 0 on one axis do not
    # widen it on the others; distances are measured in it, within 1 matching
    extent = np.abs(p).max(axis=0)
    for volume in volumes:
        extent = np.maximum(
            extent, np.abs(np.column_stack(positions(volume, 3))).max(axis=0)
        )
    tol = np.maximum(1e-6 * shortest, 8 * eps * extent)
    count = zone.num_elements
    centre = p[cells_nodes].mean(axis=1)
    sign = np.zeros(count)
    # How far the cell deciding each face is from it: a volume later in *volumes*
    # decides only with a nearer cell
    nearest = np.full(count, np.inf)
    # A place for each node of the zone: nodes at one place share it
    tree = KDTree(p / tol)
    same = tree.query_pairs(1.0, output_type="ndarray")
    places, place = connected_components(
        sparse.coo_array(
            (np.ones(len(same)), (same[:, 0], same[:, 1])), shape=(len(p), len(p))
        ),
        directed=False,
    )
    for volume in volumes:
        q = np.column_stack(positions(volume, 3))
        vol_cells, vol_nodes = _pairs(volume)
        # A node repeated in a cell (a triangle stored as a quadrilateral, a prism
        # as a brick) counts once, in the match and in the cell's center
        pair = np.unique(vol_cells.astype(np.int64) * volume.num_nodes + vol_nodes)
        vol_cells, vol_nodes = np.divmod(pair, volume.num_nodes)
        # Every volume node at a place of the zone, not only the nearest: a volume
        # of meshes joined without merging their nodes has several at one place
        near = tree.sparse_distance_matrix(KDTree(q / tol), 1.0, output_type="ndarray")
        found = np.zeros(len(p), dtype=bool)
        found[near["i"]] = True
        vol_place = np.full(volume.num_nodes, -1, dtype=np.int64)
        vol_place[near["j"]] = place[near["i"]]
        # How far each volume node is from its place
        apart = np.full(volume.num_nodes, np.inf)
        np.minimum.at(apart, near["j"], near["v"])
        at = vol_place[vol_nodes] >= 0
        held, held_at = np.unique(
            vol_cells[at] * places + vol_place[vol_nodes[at]], return_inverse=True
        )
        # How far a cell is from a place: its nearest node there
        error = np.full(len(held), np.inf)
        np.minimum.at(error, held_at, apart[vol_nodes[at]])
        incidence = sparse.csr_array(
            (np.ones(len(held)), (held % places, held // places)),
            shape=(places, volume.num_elements),
        )
        open_ = (nearest > 0) & found[cells_nodes].all(axis=1)
        rows = np.flatnonzero(open_)
        if not len(rows):
            continue
        # The distinct places of each open cell
        mapped = place[cells_nodes[rows]]
        mapped.sort(axis=1)
        distinct = np.ones(mapped.shape, dtype=bool)
        distinct[:, 1:] = mapped[:, 1:] != mapped[:, :-1]
        faces = sparse.csr_array(
            (
                np.ones(int(distinct.sum())),
                (np.nonzero(distinct)[0], mapped[distinct]),
            ),
            shape=(len(rows), places),
        )
        shared = (faces @ incidence).tocoo()
        need = distinct.sum(axis=1)
        holds = shared.data == need[shared.row]
        # int64: SciPy may keep sparse indices as int32, and the keys need more
        face_of = shared.row[holds].astype(np.int64)
        cell_of = shared.col[holds].astype(np.int64)
        # Of the cells holding all of a face's places, the nearest decides: a cell
        # within the tolerance but apart from the face does not win over one at it
        keys = cell_of[:, None] * places + mapped[face_of]
        off = np.where(distinct[face_of], error[np.searchsorted(held, keys)], 0.0)
        gap = off.sum(axis=1)
        order = np.lexsort((cell_of, gap, face_of))
        face_of, cell_of, gap = face_of[order], cell_of[order], gap[order]
        face_of, first = np.unique(face_of, return_index=True)
        cell_of, gap = cell_of[first], gap[first]
        nearer = gap < nearest[rows[face_of]]
        face_of, cell_of = face_of[nearer], cell_of[nearer]
        nearest[rows[face_of]] = gap[nearer]
        weights = np.bincount(vol_cells, minlength=volume.num_elements)
        vol_centre = (
            np.column_stack([
                np.bincount(
                    vol_cells, weights=q[vol_nodes, k], minlength=volume.num_elements
                )
                for k in range(3)
            ])
            / np.maximum(weights, 1)[:, None]
        )
        into = vol_centre[cell_of] - centre[rows[face_of]]
        vectors = np.column_stack([c[rows[face_of]] for c in cell])
        dot = np.einsum("ij,ij->i", vectors, into)
        sign[rows[face_of]] = np.where(dot < 0, -1.0, 1.0)
    missing = sign == 0
    flip = np.where(missing, 1.0, sign)
    return [c * flip for c in cell], missing
