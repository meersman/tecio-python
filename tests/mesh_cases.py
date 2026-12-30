"""Meshes for the numerical tests, built without calling tecio's geometry.

A *grid* is an array of points ``(ni, nj, nk, 3)``: uniform, stretched toward a wall,
jittered, sheared, or curved (an annular sector). :func:`build` makes a dataset of
one volume zone of a given kind on it and returns, beside it, everything a test needs
to compute expected values independently: the points in the zone's node order and
the cells split into tetrahedra in the zone's cell order.

Every builder makes new arrays, so a test may change what it gets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from numerical_reference import (
    HEX_TETS,
    PRISM_TETS,
    Field,
    mean_split_geometry,
    split_cells,
)

from tecio import Dataset, Zone

Array = npt.NDArray[np.float64]

# ======================================================================================
# Grids: points (ni, nj, nk, 3)
# ======================================================================================


def box(
    n: int | Sequence[int] = 9,
    lo: Sequence[float] = (0.0, 0.0, 0.0),
    hi: Sequence[float] = (1.0, 1.0, 1.0),
) -> Array:
    """A uniform grid of the box ``lo ≤ p ≤ hi``, *n* nodes a side or per axis."""
    counts = (n, n, n) if isinstance(n, int) else tuple(n)
    lines = [np.linspace(a, b, m) for a, b, m in zip(lo, hi, counts, strict=True)]
    return np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1)


def wall_layers(first: float, ratio: float, count: int) -> Array:
    """Distances of *count* nodes from a wall, the first spacing *first*, growing."""
    steps = first * ratio ** np.arange(count - 1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def stretched(n: int = 9, layers: Array | None = None) -> Array:
    """A unit square in x and y over the wall-normal distances *layers* in z."""
    z = wall_layers(1e-3, 1.5, 12) if layers is None else layers
    lines = [np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n), z]
    return np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1)


def jittered(p: Array, amount: float = 0.25, seed: int = 0) -> Array:
    """Move the interior nodes of *p* by up to *amount* of the local spacing."""
    p = p.copy()
    rng = np.random.default_rng(seed)
    inner = (slice(1, -1),) * 3
    h = np.array([
        np.diff(p[..., d], axis=d).min() if p.shape[d] > 1 else 0.0 for d in range(3)
    ])
    shape = p[inner].shape
    p[inner] += amount * h * rng.uniform(-0.5, 0.5, shape)
    return p


def sheared(p: Array, matrix: npt.ArrayLike | None = None) -> Array:
    """Apply a linear map to every point: parallelepiped cells from cubes."""
    m = (
        np.array([[1.0, 0.3, 0.0], [0.0, 1.2, 0.4], [0.1, 0.0, 0.8]])
        if matrix is None
        else np.asarray(matrix, dtype=float)
    )
    return np.einsum("...j,kj->...k", p, m)


def annulus(
    n: Sequence[int] = (5, 7, 4),
    radii: tuple[float, float] = (1.0, 2.0),
    angle: float = np.pi / 2,
    height: float = 1.0,
    warp: float = 0.0,
) -> Array:
    """A sector of an annulus extruded in z: curved grid lines, planar faces.

    The faces stay planar, but no cell is a parallelepiped, so the line between two
    neighboring centroids misses their face's centroid. With *warp* the heights vary
    with the angle and radius, which warps the faces of constant z.
    """
    r = np.linspace(*radii, n[0])
    t = np.linspace(0.0, angle, n[1])
    z = np.linspace(0.0, height, n[2])
    rr, tt, zz = np.meshgrid(r, t, z, indexing="ij")
    zz = zz + warp * np.sin(2 * tt) * (rr - radii[0]) * (1 + zz)
    return np.stack([rr * np.cos(tt), rr * np.sin(tt), zz], axis=-1)


# ======================================================================================
# Connectivity of a grid
# ======================================================================================

#: Faces of a Tecplot brick, each counterclockwise seen from outside.
BRICK_FACES = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


def hexes(shape: Sequence[int]) -> npt.NDArray[np.int64]:
    """Bricks of a grid of *shape* nodes, numbered in C order, cells in C order."""
    ni, nj, nk = shape
    idx = np.arange(ni * nj * nk).reshape(ni, nj, nk)
    c = idx[:-1, :-1, :-1].ravel()
    di, dj = nj * nk, nk
    return np.column_stack([
        c,
        c + di,
        c + di + dj,
        c + dj,
        c + 1,
        c + di + 1,
        c + di + dj + 1,
        c + dj + 1,
    ])


def polyhedra(bricks: npt.NDArray[np.int64]) -> dict[str, npt.NDArray[np.int64]]:
    """The faces of *bricks* as a polyhedral zone, each face once."""
    loops = np.concatenate([bricks[:, list(f)] for f in BRICK_FACES])
    cell = np.tile(np.arange(len(bricks)), len(BRICK_FACES))
    _, first, inverse = np.unique(
        np.sort(loops, axis=1), axis=0, return_index=True, return_inverse=True
    )
    inverse = inverse.ravel()
    right = np.full(len(first), -1)
    second = np.flatnonzero(first[inverse] != np.arange(len(inverse)))
    right[inverse[second]] = cell[second]
    return {
        "face_nodes": loops[first].ravel(),
        "face_node_counts": np.full(len(first), 4),
        "face_left_elements": cell[first],
        "face_right_elements": right,
    }


# ======================================================================================
# Zones
# ======================================================================================

#: The kinds :func:`build` makes, all of 3-D cells.
KINDS = (
    "ORDERED",
    "FEBRICK",
    "FETETRAHEDRON",
    "prisms",
    "FEPOLYHEDRON",
    "FEMIXED",
    "FEMIXED-hex",
)


@dataclass
class Case:
    """A zone on a grid, with what the expected values are computed from.

    Attributes:
        ds: The dataset, grid ``x``, ``y``, ``z``.
        zone: Its one zone.
        kind: One of :data:`KINDS`.
        points: The nodes ``(n, 3)`` in the order of the zone's flat nodal arrays.
        tets: Each cell split into tetrahedra, ``(cells, m, 4)``, in the zone's cell
            order; for planar faces they fill it exactly.
        volumes: The cells' volumes, split about the means of their corners, as
            tecio documents (:func:`numerical_reference.mean_split_geometry`).
        centroids: The cells' centroids, alike.
    """

    ds: Dataset
    zone: Zone
    kind: str
    points: Array
    tets: npt.NDArray[np.int64]
    volumes: Array
    centroids: Array
    #: The node map of each section, or the faces of a polyhedral zone.
    sections: list[tuple[str, npt.NDArray[np.int64]]] | None = None
    faces: dict[str, npt.NDArray[np.int64]] | None = None

    @property
    def node_shape(self) -> tuple[int, ...]:
        return tuple(np.asarray(self.zone["x"]).shape)

    @property
    def cell_shape(self) -> tuple[int, ...]:
        if self.kind == "ORDERED":
            return tuple(max(n - 1, 1) for n in self.node_shape)
        return (len(self.tets),)

    def sample(self, field: Field, location: str = "nodal") -> Array:
        """*field* at the nodes, or at the exact centroids, shaped for the zone."""
        if location == "nodal":
            return field(self.points).reshape(self.node_shape)
        return field(self.centroids).reshape(self.cell_shape)

    def where(self, location: str) -> Array:
        """The points the values at *location* are at, ``(n, 3)``."""
        return self.points if location == "nodal" else self.centroids

    def set(self, name: str, values: Array, location: str = "nodal") -> None:
        """Store *values* as variable *name* at *location*, replacing any."""
        loc = "nodal" if location == "nodal" else "cell_centered"
        if name in self.ds.variable_names:
            self.zone.variables[name].set_values(values, value_location=loc)
        else:
            self.zone.add_variable(name, values, location=loc)


def _padded(tets: npt.NDArray[np.int64], m: int) -> npt.NDArray[np.int64]:
    """Pad rows of tetrahedra to *m* with tetrahedra of no volume (one node 4 times)."""
    flat = np.repeat(tets[:, :1, :1], 4, axis=2)
    return np.concatenate([tets, np.repeat(flat, m - tets.shape[1], axis=1)], axis=1)


_NODAL = {"x": "nodal", "y": "nodal", "z": "nodal"}


def _xyz(p: Array) -> dict[str, Array]:
    return {"x": p[..., 0].copy(), "y": p[..., 1].copy(), "z": p[..., 2].copy()}


def build(kind: str, grid: Array) -> Case:
    """Return a dataset of one zone of *kind* on the points *grid*."""
    ds = Dataset()
    shape = grid.shape[:3]
    flat = grid.reshape(-1, 3).copy()
    bricks = hexes(shape)
    brick_tets = split_cells(bricks, HEX_TETS)
    sections: list[tuple[str, npt.NDArray[np.int64]]] | None = None
    faces: dict[str, npt.NDArray[np.int64]] | None = None
    if kind == "ORDERED":
        zone = ds.create_ordered_zone(title=kind, data=_xyz(grid))
        tets = brick_tets
    elif kind == "FEBRICK":
        zone = ds.create_fe_zone(
            title=kind,
            zone_type="FEBRICK",
            node_map=bricks,
            data=_xyz(flat),
            locations=_NODAL,
        )
        tets = brick_tets
        sections = [("HEXAHEDRON", bricks)]
    elif kind == "FETETRAHEDRON":
        cells = brick_tets.reshape(-1, 4)
        zone = ds.create_fe_zone(
            title=kind,
            zone_type="FETETRAHEDRON",
            node_map=cells,
            data=_xyz(flat),
            locations=_NODAL,
        )
        tets = cells[:, None, :]
        sections = [("TETRAHEDRON", cells)]
    elif kind == "prisms":
        cells = np.concatenate([
            bricks[:, [0, 1, 2, 4, 5, 6]],
            bricks[:, [0, 2, 3, 4, 6, 7]],
        ])
        zone = ds.create_femixed_zone(
            title=kind,
            cell_shapes=["PRISM"],
            node_maps=[cells],
            data=_xyz(flat),
            locations=_NODAL,
        )
        tets = split_cells(cells, PRISM_TETS)
        sections = [("PRISM", cells)]
    elif kind == "FEPOLYHEDRON":
        faces = polyhedra(bricks)
        zone = ds.create_poly_zone(
            title=kind,
            zone_type="FEPOLYHEDRON",
            data=_xyz(flat),
            locations=_NODAL,
            **faces,
        )
        tets = brick_tets
    elif kind in ("FEMIXED", "FEMIXED-hex"):
        # Conforming: tetrahedra below prisms meet on the same triangles, prisms
        # beside bricks on the same quadrilaterals
        index = np.indices(tuple(n - 1 for n in shape)).reshape(3, -1)
        if kind == "FEMIXED":
            first = index[2] < (shape[2] - 1) // 2
            first_cells = brick_tets[first].reshape(-1, 4)
            first_shape, first_tets = "TETRAHEDRON", first_cells[:, None, :]
        else:
            first = index[0] >= (shape[0] - 1) // 2
            first_cells = bricks[first]
            first_shape, first_tets = "HEXAHEDRON", brick_tets[first]
        rest = bricks[~first]
        prism_cells = np.concatenate([
            rest[:, [0, 1, 2, 4, 5, 6]],
            rest[:, [0, 2, 3, 4, 6, 7]],
        ])
        sections = [(first_shape, first_cells), ("PRISM", prism_cells)]
        zone = ds.create_femixed_zone(
            title=kind,
            cell_shapes=[first_shape, "PRISM"],
            node_maps=[first_cells, prism_cells],
            data=_xyz(flat),
            locations=_NODAL,
        )
        # Rows of six tetrahedra per cell, padded with tetrahedra of no volume
        tets = np.concatenate([
            _padded(first_tets, 6),
            _padded(split_cells(prism_cells, PRISM_TETS), 6),
        ])
    else:
        raise AssertionError(kind)
    ds.set_grid(x="x", y="y", z="z")
    # Volumes and centroids as tecio documents them: split about corner means
    shapes = sections if sections is not None else [("HEXAHEDRON", bricks)]
    parts = [mean_split_geometry(flat, shape, node_map) for shape, node_map in shapes]
    volumes = np.concatenate([v for v, _ in parts])
    centroids = np.concatenate([c for _, c in parts])
    return Case(ds, zone, kind, flat, tets, volumes, centroids, sections, faces)


def renumbered(
    case: Case, seed: int
) -> tuple[Case, npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """The zone of *case* with its nodes renumbered and its cells shuffled.

    The cells keep their corners in the same order, so each is the same cell; only
    the numbering changes, as a file may renumber them.

    Returns:
        The new case, the node order and the cell order: new node ``i`` is old node
        ``nodes[i]``, new cell ``i`` old cell ``cells[i]``.
    """
    rng = np.random.default_rng(seed)
    nodes = rng.permutation(len(case.points))
    new_of_node = np.argsort(nodes)
    points = case.points[nodes]
    ds = Dataset()
    if case.faces is not None:
        cells = rng.permutation(len(case.tets))
        new_of_cell = np.argsort(cells)
        order = rng.permutation(len(case.faces["face_left_elements"]))
        loops = case.faces["face_nodes"].reshape(-1, 4)
        right = case.faces["face_right_elements"]
        faces = {
            "face_nodes": new_of_node[loops[order]].ravel(),
            "face_node_counts": case.faces["face_node_counts"][order],
            "face_left_elements": new_of_cell[case.faces["face_left_elements"]][order],
            "face_right_elements": np.where(right < 0, -1, new_of_cell[right])[order],
        }
        zone = ds.create_poly_zone(
            title=case.kind,
            zone_type="FEPOLYHEDRON",
            data=_xyz(points),
            locations=_NODAL,
            **faces,
        )
        sections = None
    else:
        assert case.sections is not None, "an ordered zone has no numbering to change"
        sections, parts, offset = [], [], 0
        for shape, node_map in case.sections:
            order = rng.permutation(len(node_map))
            sections.append((shape, new_of_node[node_map][order]))
            parts.append(order + offset)
            offset += len(node_map)
        cells = np.concatenate(parts)
        if case.kind in ("FEBRICK", "FETETRAHEDRON"):
            zone = ds.create_fe_zone(
                title=case.kind,
                zone_type=case.kind,
                node_map=sections[0][1],
                data=_xyz(points),
                locations=_NODAL,
            )
        else:
            zone = ds.create_femixed_zone(
                title=case.kind,
                cell_shapes=[shape for shape, _ in sections],
                node_maps=[m for _, m in sections],
                data=_xyz(points),
                locations=_NODAL,
            )
        faces = None
    ds.set_grid(x="x", y="y", z="z")
    tets = new_of_node[case.tets][cells]
    volumes, centroids = case.volumes[cells], case.centroids[cells]
    new = Case(ds, zone, case.kind, points, tets, volumes, centroids, sections, faces)
    return new, nodes, cells


def components(vector: Any) -> Array:
    """A gradient as ``(n, 3)`` rows in the zone's flat order."""
    return np.asarray(vector.stack(), dtype=float).reshape(-1, 3)


def on_boundary(
    points: Array, grid: Array, tol: float = 1e-12
) -> npt.NDArray[np.bool_]:
    """Which *points* lie on the outer faces of the box spanned by *grid*."""
    lo = grid.reshape(-1, 3).min(axis=0)
    hi = grid.reshape(-1, 3).max(axis=0)
    return ((points <= lo + tol) | (points >= hi - tol)).any(axis=1)
