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
    for a triangle given as a quadrilateral with a repeated corner). The normal of a
    node sums the area vectors of the cells around it, each shared out over its
    corners.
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


def area_vectors(zone: Zone) -> list[Array]:
    """Return the area vector of each cell of a surface zone, 3 flat arrays.

    The direction follows the right-hand rule around the corners, for an ORDERED zone
    the first grid direction crossed with the second.
    """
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


def nodal_area_vectors(zone: Zone, cell: list[Array]) -> list[Array]:
    """Return the share of the cell area vectors *cell* of each node."""
    count = zone.num_nodes
    out = [np.zeros(count) for _ in range(3)]
    for first, corners in _surface_blocks(zone):
        part = slice(first, first + corners[0].size)
        share = 1.0 / len(corners)
        for corner in corners:
            for axis in range(3):
                out[axis] += np.bincount(
                    corner, weights=cell[axis][part] * share, minlength=count
                )
    return out
