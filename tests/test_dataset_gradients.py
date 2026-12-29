"""Gradients of scalars and vectors: Zone.gradient and Dataset.gradient."""

from __future__ import annotations

import gc
import weakref
from typing import Any

import numpy as np
import pytest
from helpers import assert_same_snapshot, snapshot_dataset

from tecio import Dataset, Tensor, ValueLocation, Vector, Zone

G = np.array([1.5, -2.0, 0.75])
A = np.array([[1.0, 2.0, -1.0], [0.5, -3.0, 2.0], [4.0, 1.0, 0.25]])
AFFINE = np.array([[1.0, 0.3, 0.0], [0.0, 1.2, 0.4], [0.1, 0.0, 0.8]])

# Six tetrahedra of a brick about its diagonal 0-6, conforming between bricks
KUHN = (
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 3, 7, 6),
    (0, 7, 4, 6),
    (0, 4, 5, 6),
    (0, 5, 1, 6),
)
BRICK_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6))
BRICK_FACES += ((3, 0, 4, 7),)


def _dot(x: Any, v: Any) -> np.ndarray:
    """``x @ v`` by einsum: NumPy 2.0's matmul with Accelerate flags false errors."""
    return np.einsum(
        "...j,j->...", np.asarray(x, dtype=float), np.asarray(v, dtype=float)
    )


def _apply(x: Any, m: Any) -> np.ndarray:
    """``x @ m.T``, the matrix *m* applied to each row of *x*, by einsum."""
    return np.einsum(
        "...j,kj->...k", np.asarray(x, dtype=float), np.asarray(m, dtype=float)
    )


# --------------------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------------------


def _grid(
    n: int = 5,
    *,
    jitter: float = 0.0,
    affine: Any = None,
    seed: int = 0,
    dims: int = 3,
    axes: list[Any] | None = None,
) -> np.ndarray:
    """Return the points of a grid of *n* nodes a side, ``(n, ..., 3)``."""
    rng = np.random.default_rng(seed)
    lines = axes if axes is not None else [np.linspace(0.0, 1.0, n)] * dims
    p = np.stack(np.meshgrid(*lines, indexing="ij"), -1)
    if dims == 2:
        p = np.concatenate([p, np.zeros((*p.shape[:-1], 1))], -1)
    inner = tuple(slice(1, -1) for _ in range(dims))
    h = 1.0 / (n - 1)
    shape = p[(*inner, slice(0, dims))].shape
    p[(*inner, slice(0, dims))] += jitter * h * rng.uniform(-0.5, 0.5, shape)
    if affine is not None:
        p = _apply(p, np.asarray(affine))
    return p


def _hexes(shape: tuple[int, int, int]) -> np.ndarray:
    ni, nj, nk = shape
    idx = np.arange(ni * nj * nk).reshape(shape)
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


def _quads(shape: tuple[int, int]) -> np.ndarray:
    ni, nj = shape
    idx = np.arange(ni * nj).reshape(shape)
    c = idx[:-1, :-1].ravel()
    return np.column_stack([c, c + nj, c + nj + 1, c + 1])


def _tets(hexes: np.ndarray) -> np.ndarray:
    return np.concatenate([hexes[:, list(t)] for t in KUHN])


def _prisms(hexes: np.ndarray) -> np.ndarray:
    return np.concatenate([hexes[:, [0, 1, 2, 4, 5, 6]], hexes[:, [0, 2, 3, 4, 6, 7]]])


def _polyhedra(hexes: np.ndarray) -> dict[str, np.ndarray]:
    """Return the faces of *hexes* as polyhedra, each face once."""
    loops = np.concatenate([hexes[:, list(f)] for f in BRICK_FACES])
    cell = np.tile(np.arange(len(hexes)), len(BRICK_FACES))
    _, first, inverse = np.unique(
        np.sort(loops, axis=1), axis=0, return_index=True, return_inverse=True
    )
    inverse = inverse.ravel()
    left = cell[first]
    right = np.full(len(first), -1)
    second = np.flatnonzero(first[inverse] != np.arange(len(inverse)))
    right[inverse[second]] = cell[second]
    return {
        "face_nodes": loops[first].ravel(),
        "face_node_counts": np.full(len(first), 4),
        "face_left_elements": left,
        "face_right_elements": right,
    }


def _polygons(quads: np.ndarray) -> dict[str, np.ndarray]:
    """Return the edges of counterclockwise *quads* as polygons, each edge once."""
    edges = np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)])
    cell = np.tile(np.arange(len(quads)), 4)
    _, first, inverse = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_inverse=True
    )
    inverse = inverse.ravel()
    right = np.full(len(first), -1)
    second = np.flatnonzero(first[inverse] != np.arange(len(inverse)))
    right[inverse[second]] = cell[second]
    return {
        "face_nodes": edges[first].ravel(),
        "face_left_elements": cell[first],
        "face_right_elements": right,
    }


def _xyz(p: np.ndarray) -> dict[str, np.ndarray]:
    return {"x": p[..., 0], "y": p[..., 1], "z": p[..., 2]}


def _volume(kind: str, p: np.ndarray) -> tuple[Dataset, Zone]:
    """Return a dataset of one volume zone of *kind* on the grid points *p*."""
    ds = Dataset()
    shape = p.shape[:3]
    flat = p.reshape(-1, 3)
    hexes = _hexes(shape)
    if kind == "ORDERED":
        zone = ds.create_ordered_zone(title=kind, data=_xyz(p))
    elif kind == "FEBRICK":
        zone = ds.create_fe_zone(
            title=kind, zone_type="FEBRICK", node_map=hexes, data=_xyz(flat)
        )
    elif kind == "FETETRAHEDRON":
        zone = ds.create_fe_zone(
            title=kind,
            zone_type="FETETRAHEDRON",
            node_map=_tets(hexes),
            data=_xyz(flat),
        )
    elif kind == "degenerate":
        zone = ds.create_fe_zone(
            title=kind,
            zone_type="FEBRICK",
            node_map=_tets(hexes)[:, [0, 1, 2, 2, 3, 3, 3, 3]],
            data=_xyz(flat),
        )
    elif kind == "prisms":
        zone = ds.create_femixed_zone(
            title=kind,
            cell_shapes=["PRISM"],
            node_maps=[_prisms(hexes)],
            data=_xyz(flat),
        )
    elif kind == "FEMIXED":
        third = len(hexes) // 3
        zone = ds.create_femixed_zone(
            title=kind,
            cell_shapes=["TETRAHEDRON", "PRISM", "HEXAHEDRON"],
            node_maps=[
                _tets(hexes[:third]),
                _prisms(hexes[third : 2 * third]),
                hexes[2 * third :],
            ],
            data=_xyz(flat),
        )
    elif kind == "pyramids":
        # Six pyramids about a node added at the middle of each brick, the base
        # counterclockwise seen from the apex
        apex = np.arange(len(hexes)) + len(flat)
        flat = np.concatenate([flat, flat[hexes].mean(axis=1)])
        bases = [hexes[:, list(f[::-1])] for f in BRICK_FACES]
        pyramids = np.concatenate([np.column_stack([b, apex]) for b in bases])
        zone = ds.create_femixed_zone(
            title=kind, cell_shapes=["PYRAMID"], node_maps=[pyramids], data=_xyz(flat)
        )
    elif kind == "FEPOLYHEDRON":
        zone = ds.create_poly_zone(
            title=kind, zone_type="FEPOLYHEDRON", data=_xyz(flat), **_polyhedra(hexes)
        )
    else:
        raise AssertionError(kind)
    ds.set_grid(x="x", y="y", z="z")
    return ds, zone


def _surface(kind: str, p: np.ndarray) -> tuple[Dataset, Zone]:
    """Return a dataset of one surface zone of *kind* on the grid points *p*."""
    ds = Dataset()
    flat = p.reshape(-1, 3)
    quads = _quads(p.shape[:2])
    if kind == "ORDERED":
        zone = ds.create_ordered_zone(title=kind, data=_xyz(p))
    elif kind == "FEQUADRILATERAL":
        zone = ds.create_fe_zone(
            title=kind, zone_type=kind, node_map=quads, data=_xyz(flat)
        )
    elif kind == "FETRIANGLE":
        tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        zone = ds.create_fe_zone(
            title=kind, zone_type=kind, node_map=tris, data=_xyz(flat)
        )
    elif kind == "FEPOLYGON":
        zone = ds.create_poly_zone(
            title=kind, zone_type=kind, data=_xyz(flat), **_polygons(quads)
        )
    elif kind == "FEMIXED":
        half = len(quads) // 2
        tris = np.concatenate([quads[:half, [0, 1, 2]], quads[:half, [0, 2, 3]]])
        zone = ds.create_femixed_zone(
            title=kind,
            cell_shapes=["TRIANGLE", "QUADRILATERAL"],
            node_maps=[tris, quads[half:]],
            data=_xyz(flat),
        )
    else:
        raise AssertionError(kind)
    ds.set_grid(x="x", y="y", z="z")
    return ds, zone


def _points(zone: Zone) -> np.ndarray:
    return np.column_stack([np.asarray(zone[n]).reshape(-1) for n in "xyz"])


def _centroids(zone: Zone) -> np.ndarray:
    from tecio._gradients import centroids

    return centroids(zone)[0]


def _flat(vector: Vector | Tensor) -> np.ndarray:
    stacked = vector.stack()
    rank = 1 if isinstance(vector, Vector) else 2
    return stacked.reshape(-1, *stacked.shape[-rank:])


VOLUMES = ["ORDERED", "FEBRICK", "FETETRAHEDRON", "degenerate", "prisms", "pyramids"]
VOLUMES += ["FEMIXED", "FEPOLYHEDRON"]
SURFACES = ["ORDERED", "FEQUADRILATERAL", "FETRIANGLE", "FEPOLYGON", "FEMIXED"]


# --------------------------------------------------------------------------------------
# Cell geometry
# --------------------------------------------------------------------------------------


class TestGeometry:
    @pytest.mark.parametrize("kind", VOLUMES)
    def test_measures_match_cell_measures(self, kind: str) -> None:
        """Volumes from the faces agree with the integrals' own cell measures."""
        from tecio._gradients import centroids

        _, zone = _volume(kind, _grid(jitter=0.4) + 50.0)
        measure = centroids(zone)[1].measure
        np.testing.assert_allclose(
            measure, np.asarray(zone.cell_measures()).reshape(-1), rtol=1e-12
        )

    @pytest.mark.parametrize("kind", [k for k in VOLUMES if k != "pyramids"])
    def test_affine_centroids_are_corner_means(self, kind: str) -> None:
        _, zone = _volume(kind, _grid(affine=AFFINE))
        cells, nodes = (
            np.asarray(a)
            for a in __import__("tecio._convert", fromlist=["_pairs"])._pairs(zone)
        )
        key = np.unique(cells * zone.num_nodes + nodes)
        cells, nodes = np.divmod(key, zone.num_nodes)
        p = _points(zone)
        mean = np.column_stack([
            np.bincount(cells, weights=p[nodes, d]) / np.bincount(cells)
            for d in range(3)
        ])
        np.testing.assert_allclose(_centroids(zone), mean, atol=1e-14)

    def test_pyramid_centroids(self) -> None:
        """A quarter of the way from the base's centroid to the apex."""
        _, zone = _volume("pyramids", _grid(affine=AFFINE))
        pyramids = zone.node_maps[0]
        p = _points(zone)
        base = p[pyramids[:, :4]].mean(axis=1)
        expected = base + (p[pyramids[:, 4]] - base) / 4
        np.testing.assert_allclose(_centroids(zone), expected, atol=1e-14)

    @pytest.mark.parametrize("kind", ["FEBRICK", "FETETRAHEDRON", "FEPOLYHEDRON"])
    @pytest.mark.parametrize("warped", [False, True])
    def test_faces_close_and_divergence(self, kind: str, warped: bool) -> None:
        """Per cell the area vectors sum to 0 and ``sum x ⊗ S`` is ``V I``."""
        from tecio._gradients import centroids

        _, zone = _volume(kind, _grid(affine=AFFINE, jitter=0.4 if warped else 0.0))
        geometry = centroids(zone, faces=True)[1]
        assert geometry.cell is not None and geometry.area is not None
        assert geometry.centre is not None
        count = zone.num_elements
        total = np.zeros((count, 3))
        moment = np.zeros((count, 3, 3))
        np.add.at(total, geometry.cell, geometry.area)
        np.add.at(
            moment,
            geometry.cell,
            geometry.centre[:, :, None] * geometry.area[:, None, :],
        )
        np.testing.assert_allclose(total, 0.0, atol=1e-15)
        if warped:
            # Warped faces close, but one centroid per face is no longer exact
            return
        np.testing.assert_allclose(
            moment, geometry.measure[:, None, None] * np.eye(3), atol=1e-15
        )


# --------------------------------------------------------------------------------------
# Linear fields
# --------------------------------------------------------------------------------------


class TestLinear:
    """Every method claimed exact for a linear field is, on every zone type."""

    @pytest.mark.parametrize("kind", VOLUMES)
    @pytest.mark.parametrize("method", ["auto", "element", "least-squares"])
    def test_nodal(self, kind: str, method: str) -> None:
        _, zone = _volume(kind, _grid(jitter=0.4))
        zone["f"] = (_dot(_points(zone), G) + 3.0).reshape(zone.shape)
        grad = zone.gradient("f", method=method)
        assert grad["X"].location is ValueLocation.NODAL
        np.testing.assert_allclose(
            _flat(grad), np.broadcast_to(G, (zone.num_nodes, 3)), atol=1e-12
        )

    @pytest.mark.parametrize("kind", VOLUMES)
    @pytest.mark.parametrize("method", ["auto", "least-squares"])
    def test_cell(self, kind: str, method: str) -> None:
        """Cell values at the centroids of jittered cells, warped faces and all."""
        _, zone = _volume(kind, _grid(jitter=0.4))
        zone["f"] = (_dot(_centroids(zone), G) + 3.0).reshape(zone.cell_shape)
        grad = zone.gradient("f", method=method)
        assert grad["X"].location is ValueLocation.CELL_CENTERED
        np.testing.assert_allclose(
            _flat(grad), np.broadcast_to(G, (zone.num_elements, 3)), atol=1e-12
        )

    def test_ordered_differences_nodal_and_cell(self) -> None:
        _, zone = _volume("ORDERED", _grid(jitter=0.4))
        zone["f"] = (_dot(_points(zone), G)).reshape(zone.shape)
        zone["c"] = (_dot(_centroids(zone), G)).reshape(zone.cell_shape)
        for name, count in (("f", zone.num_nodes), ("c", zone.num_elements)):
            grad = zone.gradient(name, method="differences")
            np.testing.assert_allclose(
                _flat(grad), np.broadcast_to(G, (count, 3)), atol=1e-12
            )

    @pytest.mark.parametrize("kind", VOLUMES)
    def test_vector_gives_tensor(self, kind: str) -> None:
        ds, zone = _volume(kind, _grid(jitter=0.3))
        u = _apply(_points(zone), A)
        for d, name in enumerate("uvw"):
            zone[name] = u[:, d].reshape(zone.shape)
        ds.set_vector("V", ["u", "v", "w"])
        grad = zone.gradient("V", method="least-squares")
        assert isinstance(grad, Tensor)
        np.testing.assert_allclose(
            _flat(grad), np.broadcast_to(A, (zone.num_nodes, 3, 3)), atol=1e-12
        )

    @pytest.mark.parametrize("kind", SURFACES)
    @pytest.mark.parametrize(
        ("method", "cell"),
        [("element", False), ("least-squares", False), ("least-squares", True)]
        + [("green-gauss", True), ("green-gauss-corrected", True)],
    )
    def test_tilted_surface_is_tangential(
        self, kind: str, method: str, cell: bool
    ) -> None:
        """A plane in 3-D: the gradient is the part of G along it."""
        normal = np.array([1.0, 2.0, 2.0]) / 3
        e1 = np.array([2.0, -1.0, 0.0]) / np.sqrt(5)
        e2 = np.cross(normal, e1)
        flat = _grid(dims=2, jitter=0.0 if method.startswith("green") else 0.4)
        p = flat[..., :1] * e1 + flat[..., 1:2] * e2 + 5.0
        _, zone = _surface(kind, p)
        if cell:
            zone["f"] = (_dot(_centroids(zone), G)).reshape(zone.cell_shape)
            count = zone.num_elements
        else:
            zone["f"] = (_dot(_points(zone), G)).reshape(zone.shape)
            count = zone.num_nodes
        tangential = G - (G @ normal) * normal
        grad = _flat(zone.gradient("f", method=method))
        if kind in ("FETRIANGLE", "FEMIXED") and method == "green-gauss":
            # Triangles are not rectilinear: inexact, but in the plane
            np.testing.assert_allclose(_dot(grad, normal), 0.0, atol=1e-12)
            return
        np.testing.assert_allclose(
            grad, np.broadcast_to(tangential, (count, 3)), atol=1e-12
        )

    @pytest.mark.parametrize(
        "method", ["auto", "element", "least-squares", "green-gauss"]
    )
    def test_curve_is_along_tangent(self, method: str) -> None:
        """A straight line in 3-D, as an ORDERED zone and as segments."""
        t = np.array([2.0, 1.0, -2.0]) / 3
        s = np.cumsum(np.r_[0.0, np.random.default_rng(1).uniform(0.5, 1.5, 8)])
        p = 7.0 + s[:, None] * t
        along = (G @ t) * t
        ds = Dataset()
        ordered = ds.create_ordered_zone(title="o", data=_xyz(p))
        segs = np.column_stack([np.arange(8), np.arange(1, 9)])
        fe = ds.create_fe_zone(
            title="s", zone_type="FELINESEG", node_map=segs, data=_xyz(p)
        )
        ds.set_grid(x="x", y="y", z="z")
        for zone in (ordered, fe):
            cell = method == "green-gauss"
            if cell:
                zone["f"] = _dot(_centroids(zone), G)
            else:
                zone["f"] = _dot(_points(zone), G)
            grad = _flat(zone.gradient("f", method=method))
            np.testing.assert_allclose(
                grad, np.broadcast_to(along, grad.shape), atol=1e-12
            )

    @pytest.mark.parametrize(
        ("name", "method", "jitter"),
        [("f", "least-squares", 0.3), ("c", "least-squares", 0.3)]
        + [("c", "green-gauss", 0.0)],
    )
    def test_two_coordinate_grid(self, name: str, method: str, jitter: float) -> None:
        """A grid of x and z gives 2-D gradients along them."""
        p = _grid(dims=2, jitter=jitter)
        ds = Dataset()
        quads = _quads(p.shape[:2])
        zone = ds.create_fe_zone(
            title="q",
            zone_type="FEQUADRILATERAL",
            node_map=quads,
            data={"x": p[..., 0].ravel(), "z": p[..., 1].ravel()},
        )
        ds.set_grid(x="x", z="z")
        zone["f"] = 2.0 * np.asarray(zone["x"]) - 5.0 * np.asarray(zone["z"])
        zone["c"] = _dot(_centroids(zone)[:, [0, 2]], [2.0, -5.0])
        grad = zone.gradient(name, method=method)
        assert grad.dimension == 2
        np.testing.assert_allclose(
            _flat(grad), np.broadcast_to([2.0, -5.0], _flat(grad).shape), atol=1e-12
        )


# --------------------------------------------------------------------------------------
# Green-Gauss
# --------------------------------------------------------------------------------------


def _direct_green_gauss(
    points: np.ndarray, cells: np.ndarray, values: np.ndarray, fitted: np.ndarray
) -> np.ndarray:
    """Green-Gauss of tetrahedra, face by face in Python: an independent oracle."""
    faces = ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))
    centroid = points[cells].mean(axis=1)
    volume = (
        np.abs(
            np.einsum(
                "ij,ij->i",
                np.cross(
                    points[cells[:, 1]] - points[cells[:, 0]],
                    points[cells[:, 2]] - points[cells[:, 0]],
                ),
                points[cells[:, 3]] - points[cells[:, 0]],
            )
        )
        / 6
    )
    owners: dict[tuple[int, ...], list[int]] = {}
    for c, cell in enumerate(cells):
        for face in faces:
            owners.setdefault(tuple(sorted(cell[list(face)])), []).append(c)
    out = np.zeros((len(cells), 3))
    for c, cell in enumerate(cells):
        for face in faces:
            key = tuple(sorted(cell[list(face)]))
            a, b, d = points[list(key)]
            area = 0.5 * np.cross(b - a, d - a)
            centre = (a + b + d) / 3
            if area @ (centre - centroid[c]) < 0:
                area = -area
            unit = area / np.linalg.norm(area)
            other = [o for o in owners[key] if o != c]
            if other:
                n = other[0]
                near = abs((centre - centroid[c]) @ unit)
                far = abs((centroid[n] - centre) @ unit)
                w = far / (near + far)
                value = w * values[c] + (1 - w) * values[n]
            else:
                value = values[c] + fitted[c] @ (centre - centroid[c])
            out[c] += value * area
    return out / volume[:, None]


class TestGreenGauss:
    @pytest.mark.parametrize("kind", ["ORDERED", "FEBRICK", "FEPOLYHEDRON"])
    def test_rectilinear_exact(self, kind: str) -> None:
        """Stretched but rectilinear: centroid lines meet faces at their centroids."""
        axes = [
            np.r_[0.0, np.cumsum(np.geomspace(0.1, 0.4, 5))] + 100.0 * i
            for i in range(3)
        ]
        _, zone = _volume(kind, _grid(axes=axes))
        zone["f"] = (_dot(_centroids(zone), G) + 1.0).reshape(zone.cell_shape)
        grad = zone.gradient("f", method="green-gauss")
        np.testing.assert_allclose(
            _flat(grad), np.broadcast_to(G, (zone.num_elements, 3)), atol=1e-11
        )

    @pytest.mark.parametrize("kind", ["ORDERED", "FEBRICK", "FEPOLYHEDRON"])
    def test_large_constant_on_fine_cells(self, kind: str) -> None:
        """A constant of 1e5 does not leak into the gradient of fine cells far from
        the zone's first node: face values enter as differences from the cell's."""
        fine = 1.0 + np.r_[0.0, np.cumsum(np.geomspace(1e-5, 1e-1, 12))]
        axes = [np.r_[0.0, 0.5, fine], np.linspace(0.0, 1.0, 4), np.linspace(0, 1, 4)]
        _, zone = _volume(kind, _grid(axes=axes))
        zone["f"] = (1e5 + _dot(_centroids(zone), G)).reshape(zone.cell_shape)
        grad = zone.gradient("f", method="green-gauss")
        np.testing.assert_allclose(
            _flat(grad), np.broadcast_to(G, (zone.num_elements, 3)), atol=1e-9
        )

    def test_tetrahedra_match_direct_computation(self) -> None:
        """Inexact on tetrahedra, as the method is: compare with an oracle."""
        _, zone = _volume("FETETRAHEDRON", _grid(n=4, jitter=0.4, seed=3))
        values = _dot(np.sin(3 * _centroids(zone)), G)
        zone["f"] = values
        fitted = _flat(zone.gradient("f", method="least-squares"))
        expected = _direct_green_gauss(_points(zone), zone.node_map, values, fitted)
        got = _flat(zone.gradient("f", method="green-gauss"))
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)

    def test_tetrahedra_inexact_for_linear(self) -> None:
        """The documented limitation: on tetrahedra the error of a linear field is
        not small and does not shrink with the cells."""
        errors = []
        for n in (5, 9):
            _, zone = _volume("FETETRAHEDRON", _grid(n=n))
            zone["f"] = _dot(_centroids(zone), G)
            grad = _flat(zone.gradient("f", method="green-gauss"))
            errors.append(np.abs(grad - G).max())
        assert errors[0] > 0.1
        assert errors[1] == pytest.approx(errors[0], rel=1e-6)

    def test_mirrored_cells(self) -> None:
        """Cells given in the mirrored node order are turned around."""
        p = _grid(jitter=0.3)
        _, zone = _volume("FEBRICK", p)
        zone["f"] = _dot(np.sin(_centroids(zone)), G)
        expected = _flat(zone.gradient("f", method="green-gauss"))
        ds = Dataset()
        hexes = zone.node_map[:, [4, 5, 6, 7, 0, 1, 2, 3]]
        mirrored = ds.create_fe_zone(
            title="m", zone_type="FEBRICK", node_map=hexes, data=_xyz(p.reshape(-1, 3))
        )
        ds.set_grid(x="x", y="y", z="z")
        mirrored["f"] = np.asarray(zone["f"])
        np.testing.assert_allclose(
            _flat(mirrored.gradient("f", method="green-gauss")), expected, atol=1e-12
        )

    def test_polyhedra_either_face_convention(self) -> None:
        """Faces whose normals point to the right cell, not the left, give the same."""
        p = _grid(jitter=0.3)
        _, zone = _volume("FEPOLYHEDRON", p)
        zone["f"] = _dot(np.cos(_centroids(zone)), G)
        expected = _flat(zone.gradient("f", method="green-gauss"))
        faces = _polyhedra(_hexes(p.shape[:3]))
        faces["face_nodes"] = faces["face_nodes"].reshape(-1, 4)[:, ::-1].ravel()
        ds = Dataset()
        swapped = ds.create_poly_zone(
            title="s", zone_type="FEPOLYHEDRON", data=_xyz(p.reshape(-1, 3)), **faces
        )
        ds.set_grid(x="x", y="y", z="z")
        swapped["f"] = np.asarray(zone["f"])
        np.testing.assert_allclose(
            _flat(swapped.gradient("f", method="green-gauss")), expected, atol=1e-12
        )

    def test_same_on_every_form_of_one_grid(self) -> None:
        """An ORDERED grid, its bricks and its polyhedra give one gradient."""
        p = _grid(jitter=0.3)
        results = []
        for kind in ("ORDERED", "FEBRICK", "FEPOLYHEDRON"):
            _, zone = _volume(kind, p)
            zone["f"] = (_dot(np.sin(2 * _centroids(zone)), G)).reshape(zone.cell_shape)
            results.append(_flat(zone.gradient("f", method="green-gauss")))
        np.testing.assert_allclose(results[1], results[0], atol=1e-12)
        np.testing.assert_allclose(results[2], results[0], atol=1e-12)


# --------------------------------------------------------------------------------------
# Properties
# --------------------------------------------------------------------------------------

ALL = [
    ("element", False),
    ("least-squares", False),
    ("element", True),
    ("least-squares", True),
    ("green-gauss", True),
]


class TestProperties:
    @pytest.mark.parametrize("kind", VOLUMES)
    @pytest.mark.parametrize(("method", "cell"), ALL)
    def test_constant_is_zero(self, kind: str, method: str, cell: bool) -> None:
        _, zone = _volume(kind, _grid(jitter=0.4))
        count = zone.num_elements if cell else zone.num_nodes
        grad = zone.gradient(np.full(count, 1e5), method=method)
        np.testing.assert_allclose(_flat(grad), 0.0, atol=1e-11)

    @pytest.mark.parametrize(("method", "cell"), ALL)
    def test_rotation(self, method: str, cell: bool) -> None:
        """Rotating the grid and the field rotates the gradient."""
        from tecio import rotation_matrix

        rot = rotation_matrix(30, "z") @ rotation_matrix(50, "x")
        p = _grid(jitter=0.4)
        grads = []
        for q in (p, _apply(p, rot)):
            _, zone = _volume("FETETRAHEDRON", q)
            where = _centroids(zone) if cell else _points(zone)
            local = _apply(where, rot.T) if q is not p else where
            zone["f"] = _dot(np.sin(local), G)
            grads.append(_flat(zone.gradient("f", method=method)))
        np.testing.assert_allclose(grads[1], _apply(grads[0], rot), atol=1e-10)

    @pytest.mark.parametrize(
        ("method", "cell", "order"),
        [
            ("element", False, 0.9),
            ("least-squares", False, 0.9),
            ("least-squares", True, 0.9),
        ]
        + [("differences", False, 1.8)],
    )
    def test_convergence(self, method: str, cell: bool, order: float) -> None:
        """Errors of a smooth field fall with the spacing, at least at this order."""
        errors = []
        for n in (9, 17):
            kind = "ORDERED" if method == "differences" else "FETETRAHEDRON"
            # Differences need smooth grid lines, the others take any cells
            jitter = 0.0 if method == "differences" else 0.3
            _, zone = _volume(kind, _grid(n=n, jitter=jitter, affine=AFFINE, seed=2))
            where = _centroids(zone) if cell else _points(zone)
            zone["f"] = np.sin(_dot(where, G)).reshape(
                zone.cell_shape if cell else zone.shape
            )
            exact = np.cos(_dot(where, G))[:, None] * G
            errors.append(
                np.abs(_flat(zone.gradient("f", method=method)) - exact).max()
            )
        assert np.log2(errors[0] / errors[1]) > order

    @pytest.mark.parametrize(("method", "cell"), ALL)
    def test_float32_far_from_origin(self, method: str, cell: bool) -> None:
        """Float32 coordinates near 8192 keep the differences between them."""
        p = (_grid(n=5) * 0.25 + 8192.0).astype(np.float32)
        _, zone = _volume("FEBRICK", p)
        where = _centroids(zone) if cell else _points(zone)
        zone["f"] = _dot((where - 8192.0), G)
        grad = _flat(zone.gradient("f", method=method))
        if method == "element" and cell:
            assert np.isfinite(grad).all()
            return
        np.testing.assert_allclose(grad, np.broadcast_to(G, grad.shape), atol=1e-9)

    @pytest.mark.parametrize(("method", "cell"), ALL)
    def test_nan_spreads_to_its_neighbors_only(self, method: str, cell: bool) -> None:
        _, zone = _volume("FEBRICK", _grid(n=7))
        where = _centroids(zone) if cell else _points(zone)
        values = _dot(where, G)
        values[0] = np.nan
        grad = _flat(zone.gradient(values, method=method))
        assert np.isnan(grad[0]).all()
        far = np.linalg.norm(where - where[0], axis=1) > 0.6
        assert np.isfinite(grad[far]).all()
        assert np.isnan(grad).any(axis=1).sum() < len(grad) // 2

    @pytest.mark.parametrize("shape", [(7, 6, 5), (1, 7, 5), (2, 6, 5), (3, 1, 6)])
    def test_ordered_slabs_change_nothing(
        self, shape: tuple[int, int, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Differences and centroids in slabs of a row equal those of one slab."""
        import tecio._gradients as gradients

        rng = np.random.default_rng(4)
        axes = [np.cumsum(rng.uniform(0.5, 1.5, n)) for n in shape]
        p = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
        p += 0.05 * rng.uniform(-1, 1, p.shape)
        ds = Dataset()
        zone = ds.create_ordered_zone(title="o", data=_xyz(p))
        ds.set_grid(x="x", y="y", z="z")
        nodal = rng.random(zone.shape)
        cell = rng.random(zone.cell_shape)
        cell_ok = all(n == 1 or n > 2 for n in shape)
        whole = [_flat(zone.gradient(nodal)), _centroids(zone)]
        if cell_ok:
            whole.append(_flat(zone.gradient(cell)))
        monkeypatch.setattr(gradients, "_CHUNK", 1)
        sliced = [_flat(zone.gradient(nodal))]
        ref, local = gradients._ordered_centroids(
            zone.dimensions,
            [np.asarray(zone[n], dtype=float).reshape(-1) for n in "xyz"],
        )
        sliced.append(_points(zone)[ref] + local)
        if cell_ok:
            sliced.append(_flat(zone.gradient(cell)))
        np.testing.assert_array_equal(sliced[0], whole[0])
        np.testing.assert_allclose(sliced[1], whole[1], rtol=1e-14, atol=1e-13)
        if cell_ok:
            np.testing.assert_allclose(sliced[2], whole[2], rtol=1e-12, atol=1e-12)

    def test_single_cell_has_no_cell_gradient(self) -> None:
        """A cell with no neighbor has no least-squares gradient: NaN."""
        ds = Dataset()
        zone = ds.create_fe_zone(
            title="one",
            zone_type="FETETRAHEDRON",
            node_map=[[0, 1, 2, 3]],
            data=_xyz(np.r_[np.zeros((1, 3)), np.eye(3)]),
        )
        ds.set_grid(x="x", y="y", z="z")
        for method in ("least-squares", "green-gauss", "green-gauss-corrected"):
            with pytest.warns(UserWarning, match="fewer directions"):
                grad = zone.gradient(np.array([1.0]), method=method)
            assert np.isnan(_flat(grad)).all()
        nodal = _flat(zone.gradient(np.array([0.0, 1.0, 2.0, 3.0])))
        np.testing.assert_allclose(nodal, np.broadcast_to([1.0, 2.0, 3.0], (4, 3)))


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------


class TestErrors:
    def test_unknown_method(self) -> None:
        _, zone = _volume("FEBRICK", _grid(n=3))
        with pytest.raises(ValueError, match="method must be one of"):
            zone.gradient(np.zeros(zone.num_nodes), method="spline")

    def test_differences_need_ordered(self) -> None:
        _, zone = _volume("FEBRICK", _grid(n=3))
        with pytest.raises(ValueError, match="needs an ORDERED zone"):
            zone.gradient(np.zeros(zone.num_nodes), method="differences")

    def test_green_gauss_needs_cells(self) -> None:
        _, zone = _volume("FEBRICK", _grid(n=3))
        with pytest.raises(ValueError, match="cell-centered"):
            zone.gradient(np.zeros(zone.num_nodes), method="green-gauss")

    def test_thin_ordered_cells(self) -> None:
        """Two cells along no direction: no differences, least squares instead."""
        ds = Dataset()
        p = _grid(n=3)[:, :, :2]
        zone = ds.create_ordered_zone(title="thin", data=_xyz(p))
        ds.set_grid(x="x", y="y", z="z")
        values = np.arange(zone.num_elements, dtype=float)
        with pytest.raises(ValueError, match="least-squares"):
            zone.gradient(values, method="differences")
        # One layer of cells: no neighbor across it, NaN rather than a zero there
        for method in ("auto", "green-gauss", "green-gauss-corrected"):
            with pytest.warns(UserWarning, match="4 cells"):
                grad = zone.gradient(values, method=method)
            assert grad["X"].shape == zone.cell_shape
            assert np.isnan(_flat(grad)).all()


# --------------------------------------------------------------------------------------
# Dataset.gradient
# --------------------------------------------------------------------------------------


class TestDatasetGradient:
    def _two_zones(self) -> Dataset:
        ds, zone = _volume("ORDERED", _grid(jitter=0.2))
        flat = _grid(jitter=0.2).reshape(-1, 3)
        ds.create_fe_zone(
            title="tets",
            zone_type="FETETRAHEDRON",
            node_map=_tets(_hexes((5, 5, 5))),
            data=_xyz(flat),
        )
        for z in ds.zones:
            p = _points(z)
            z["p"] = (_dot(p, G)).reshape(z.shape)
            u = _apply(p, A)
            for d, name in enumerate("uvw"):
                z[name] = u[:, d].reshape(z.shape)
        ds.set_vector("Velocity", ["u", "v", "w"])
        return ds

    def test_scalar_adds_vector(self) -> None:
        ds = self._two_zones()
        assert ds.gradient("p") == "grad_p"
        assert ds.vectors["grad_p"] == ("grad_p_X", "grad_p_Y", "grad_p_Z")
        for zone in ds.zones:
            np.testing.assert_allclose(
                _flat(zone.vector("grad_p")),
                np.broadcast_to(G, (zone.num_nodes, 3)),
                atol=1e-12,
            )

    def test_vector_adds_tensor(self) -> None:
        ds = self._two_zones()
        assert ds.gradient("Velocity", name="dU", method="least-squares") == "dU"
        assert "dU" in ds.tensors
        for zone in ds.zones:
            grad = zone.tensor("dU")
            np.testing.assert_allclose(grad.trace(), np.trace(A), atol=1e-11)
            np.testing.assert_allclose(grad["XY"], A[0, 1], atol=1e-12)

    def test_by_index_and_zones(self) -> None:
        ds = self._two_zones()
        name = ds.gradient(ds.variable_names.index("p"), zones=[1])
        assert ds.zones[0].variables[f"{name}_X"].is_passive()
        assert not ds.zones[1].variables[f"{name}_X"].is_passive()

    def test_passive_zones_skipped(self) -> None:
        ds = self._two_zones()
        ds.set_passive("p", zones=[0])
        ds.gradient("p")
        assert ds.zones[0].variables["grad_p_X"].is_passive()
        with pytest.raises(ValueError, match="passive in every zone"):
            ds.gradient("p", zones=[0], name="again")

    def test_cell_centered(self) -> None:
        ds = self._two_zones()
        for zone in ds.zones:
            zone["pc"] = (_dot(_centroids(zone), G)).reshape(zone.cell_shape)
        ds.gradient("pc", method="least-squares", zones=[0])
        zone = ds.zones[0]
        assert zone.variables["grad_pc_X"].value_location is ValueLocation.CELL_CENTERED
        np.testing.assert_allclose(
            _flat(zone.vector("grad_pc")),
            np.broadcast_to(G, (zone.num_elements, 3)),
            atol=1e-12,
        )

    def test_method_error_changes_nothing(self) -> None:
        ds = self._two_zones()
        names = list(ds.variable_names)
        with pytest.raises(ValueError, match="needs an ORDERED zone"):
            ds.gradient("p", method="differences")
        assert list(ds.variable_names) == names

    def test_directional_derivative(self) -> None:
        ds = self._two_zones()
        ds.gradient("p")
        zone = ds.zones[1]
        direction = np.array([1.0, 2.0, 2.0]) / 3
        np.testing.assert_allclose(
            zone.vector("grad_p").dot(direction), G @ direction, atol=1e-12
        )

    def test_flow_quantities(self) -> None:
        """Divergence, vorticity and Q from the tensor of a linear velocity."""
        ds = self._two_zones()
        ds.gradient("Velocity")
        grad = ds.zones[0].tensor("grad_Velocity")
        np.testing.assert_allclose(grad.trace(), np.trace(A), atol=1e-11)
        np.testing.assert_allclose(
            grad["ZY"] - grad["YZ"], A[2, 1] - A[1, 2], atol=1e-11
        )
        strain, spin = grad.symmetric_part(), grad.antisymmetric_part()
        q = 0.5 * (spin.double_dot(spin) - strain.double_dot(strain))
        s, w = (A + A.T) / 2, (A - A.T) / 2
        np.testing.assert_allclose(q, 0.5 * (np.sum(w * w) - np.sum(s * s)), atol=1e-10)


# --------------------------------------------------------------------------------------
# Review: stretched, curved, clustered, degenerate, offset, names, missing values
# --------------------------------------------------------------------------------------


def _stretched(shear: float, power: int = 20) -> np.ndarray:
    """A 4 x 4 x 4 grid ``2**power`` times thinner along y, ``x = i + shear * j``."""
    i, j, k = np.meshgrid(*[np.arange(4.0)] * 3, indexing="ij")
    return np.stack([i + shear * j, j * 2.0**-power, k], -1)


class TestStretched:
    """Cells of aspect ratio 2**20 keep the derivative across them."""

    # 2**25: an ordered grid's metrics too ill-conditioned to invert, solved by SVD
    @pytest.mark.parametrize("power", [20, 25])
    @pytest.mark.parametrize("shear", [0.0, 0.25])
    @pytest.mark.parametrize(
        ("kind", "method"),
        [("ORDERED", "differences"), ("FEBRICK", "element")]
        + [("FEPOLYHEDRON", "element"), ("FETETRAHEDRON", "least-squares")],
    )
    def test_nodal(self, shear: float, power: int, kind: str, method: str) -> None:
        _, zone = _volume(kind, _stretched(shear, power))
        zone["f"] = _points(zone)[:, 1].reshape(zone.shape)
        grad = _flat(zone.gradient("f", method=method))
        np.testing.assert_allclose(
            grad, np.broadcast_to([0, 1, 0], grad.shape), atol=1e-6
        )

    @pytest.mark.parametrize("shear", [0.0, 0.25])
    @pytest.mark.parametrize("kind", ["ORDERED", "FEBRICK", "FEPOLYHEDRON"])
    @pytest.mark.parametrize(
        "method", ["least-squares", "green-gauss", "green-gauss-corrected"]
    )
    def test_cell(self, shear: float, kind: str, method: str) -> None:
        _, zone = _volume(kind, _stretched(shear))
        zone["f"] = _centroids(zone)[:, 1].reshape(zone.cell_shape)
        grad = _flat(zone.gradient("f", method=method))
        np.testing.assert_allclose(
            grad, np.broadcast_to([0, 1, 0], grad.shape), atol=1e-6
        )

    @pytest.mark.parametrize(
        ("kind", "method"), [("ORDERED", "differences"), ("FEBRICK", "element")]
    )
    def test_beyond_resolution(self, kind: str, method: str) -> None:
        """Thinner than 1e-9 of their length: NaN and a warning, never a zero."""
        _, zone = _volume(kind, _stretched(0.25, 31))
        zone["f"] = _points(zone)[:, 1].reshape(zone.shape)
        with pytest.warns(UserWarning, match="64 nodes"):
            grad = _flat(zone.gradient("f", method=method))
        assert np.isnan(grad).all()

    def test_coincident_planes(self) -> None:
        """Grid planes on top of each other: singular metrics, NaN and a warning."""
        p = _grid(n=4)
        p[..., 2] = 0.0
        _, zone = _volume("ORDERED", p)
        zone["f"] = _points(zone)[:, 0].reshape(zone.shape)
        with pytest.warns(UserWarning, match="64 nodes"):
            grad = _flat(zone.gradient("f"))
        assert np.isnan(grad).all()


def _cylinder(kind: str, count: int = 7) -> tuple[Dataset, Zone]:
    """Part of a cylinder of radius 1 about z, symmetric about theta = 0."""
    theta = np.linspace(-0.6, 0.6, count)
    t, z = np.meshgrid(theta, np.linspace(0.0, 1.0, 5), indexing="ij")
    p = np.stack([np.cos(t), np.sin(t), z], -1)
    return _surface(kind, p)


def _radial(where: np.ndarray) -> np.ndarray:
    radial = where * [1.0, 1.0, 0.0]
    return radial / np.linalg.norm(radial, axis=1, keepdims=True)


class TestCurved:
    """Curved surfaces and curves give gradients in their tangent planes or lines."""

    @pytest.mark.parametrize("kind", ["ORDERED", "FEQUADRILATERAL", "FEPOLYGON"])
    @pytest.mark.parametrize("method", ["auto", "element", "least-squares"])
    def test_cylinder_nodes(self, kind: str, method: str) -> None:
        """Inside the edges a node's tangent plane is the cylinder's, by symmetry."""
        _, zone = _cylinder(kind)
        p = _points(zone)
        zone["f"] = p[:, 0].reshape(zone.shape)
        grad = _flat(zone.gradient("f", method=method))
        inside = np.abs(np.arctan2(p[:, 1], p[:, 0])) < 0.5
        normal = np.einsum("ij,ij->i", grad, _radial(p))
        np.testing.assert_allclose(normal[inside], 0.0, atol=1e-12)
        # The reviewer's case: x has no tangential derivative at theta = 0, away
        # from the edges in z where a one-sided stencil sees the curvature
        middle = (np.abs(p[:, 1]) < 1e-12) & (p[:, 2] > 0.1) & (p[:, 2] < 0.9)
        np.testing.assert_allclose(grad[middle], 0.0, atol=1e-12)

    @pytest.mark.parametrize("kind", SURFACES)
    @pytest.mark.parametrize(
        "method", ["element", "least-squares", "green-gauss", "green-gauss-corrected"]
    )
    def test_cylinder_cells(self, kind: str, method: str) -> None:
        """Every cell's gradient lies in the cell's plane."""
        from tecio._gradients import centroids

        _, zone = _cylinder(kind)
        c, geometry = centroids(zone)
        zone["f"] = c[:, 0].reshape(zone.cell_shape)
        grad = _flat(zone.gradient("f", method=method))
        assert geometry.normal is not None
        normal = np.einsum("ij,ij->i", grad, geometry.normal)
        np.testing.assert_allclose(normal, 0.0, atol=1e-12)

    @pytest.mark.parametrize("kind", ["ORDERED", "FEQUADRILATERAL", "FEPOLYGON"])
    @pytest.mark.parametrize("method", ["auto", "least-squares", "green-gauss"])
    def test_cylinder_middle_cell(self, kind: str, method: str) -> None:
        """At the cells centered on theta = 0 the tangential gradient of x is 0."""
        _, zone = _cylinder(kind, count=8)
        c = _centroids(zone)
        zone["f"] = c[:, 0].reshape(zone.cell_shape)
        grad = _flat(zone.gradient("f", method=method))
        middle = (np.abs(c[:, 1]) < 1e-12) & (c[:, 2] > 0.3) & (c[:, 2] < 0.7)
        assert middle.any()
        np.testing.assert_allclose(grad[middle], 0.0, atol=1e-12)

    @pytest.mark.parametrize(
        "method", ["auto", "element", "least-squares", "green-gauss"]
    )
    def test_arc_tangential(self, method: str) -> None:
        """Inside its ends an arc's gradient runs along it."""
        theta = np.linspace(0.0, 1.6, 9)
        p = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(9)])
        ds = Dataset()
        ordered = ds.create_ordered_zone(title="o", data=_xyz(p))
        segs = np.column_stack([np.arange(8), np.arange(1, 9)])
        fe = ds.create_fe_zone(
            title="s", zone_type="FELINESEG", node_map=segs, data=_xyz(p)
        )
        ds.set_grid(x="x", y="y", z="z")
        for zone in (ordered, fe):
            cell = method == "green-gauss"
            where = _centroids(zone) if cell else _points(zone)
            zone["f"] = where[:, 0]
            grad = _flat(zone.gradient("f", method=method))
            normal = np.einsum("ij,ij->i", grad, _radial(where))
            angle = np.arctan2(where[:, 1], where[:, 0])
            inside = (angle > 0.1) & (angle < 1.5) if not cell else slice(None)
            np.testing.assert_allclose(normal[inside], 0.0, atol=1e-12)


class TestClustered:
    def test_quadratic_spacing_line(self) -> None:
        """``x = i²`` stalls the second-order metric at the first point."""
        x = np.arange(5.0) ** 2
        ds = Dataset()
        zone = ds.create_ordered_zone(title="l", data={"x": x, "f": x})
        ds.set_grid(x="x")
        np.testing.assert_allclose(zone.gradient("f")["X"], 1.0, atol=1e-14)

    @pytest.mark.parametrize("power", [2.0, 3.0])
    def test_clustered_volume(self, power: float) -> None:
        """Clustered toward both ends of every direction: linear fields exact."""
        s = np.linspace(-1.0, 1.0, 6)
        line = np.sign(s) * np.abs(s) ** power
        p = np.stack(np.meshgrid(line, 2 * line, 3 * line, indexing="ij"), -1)
        p = p @ AFFINE.T
        _, zone = _volume("ORDERED", p)
        zone["f"] = _dot(_points(zone), G).reshape(zone.shape)
        grad = _flat(zone.gradient("f"))
        np.testing.assert_allclose(grad, np.broadcast_to(G, grad.shape), atol=1e-12)


class TestDistinctCorners:
    def test_tetrahedra_as_bricks(self) -> None:
        """Repeated corners count once in each cell's fit and nodal average."""
        points = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            + [[0.0, 0.0, -1.0]]
        )
        tets = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
        results = []
        for zone_type, cells in (
            ("FETETRAHEDRON", tets),
            ("FEBRICK", tets[:, [0, 1, 2, 2, 3, 3, 3, 3]]),
        ):
            ds = Dataset()
            zone = ds.create_fe_zone(
                title="t", zone_type=zone_type, node_map=cells, data=_xyz(points)
            )
            ds.set_grid(x="x", y="y", z="z")
            zone["f"] = points[:, 2] ** 2
            results.append(_flat(zone.gradient("f", method="element")))
        # Each tetrahedron interpolates z², which is z on the first and -z on the
        # second: the shared nodes average to 0, the apexes keep their own
        expected = np.zeros((5, 3))
        expected[3, 2], expected[4, 2] = 1.0, -1.0
        for result in results:
            np.testing.assert_allclose(result, expected, atol=1e-13)
        np.testing.assert_allclose(results[1], results[0], atol=1e-13)


class TestOffsets:
    def test_line_far_from_origin(self) -> None:
        """Cells of 65 * 2**-32 at 2**20: the centroids keep their spacing."""
        d = 65 * 2.0**-32
        x = 2.0**20 + np.arange(5) * d
        ds = Dataset()
        zone = ds.create_ordered_zone(title="l", data={"x": x})
        ds.set_grid(x="x")
        values = (np.arange(4) + 0.5) * d
        for method in ("auto", "least-squares", "green-gauss"):
            grad = zone.gradient(values, method=method)
            np.testing.assert_allclose(grad["X"], 1.0, rtol=1e-9)

    @pytest.mark.parametrize("method", ["least-squares", "green-gauss"])
    def test_node_numbering(self, method: str) -> None:
        """Renumbering the nodes of a zone far from the origin changes nothing."""
        p = _grid(n=5, jitter=0.3) * 1e-3 + 2.0**20
        _, zone = _volume("FEBRICK", p)
        values = np.sin(1e3 * (_centroids(zone) - 2.0**20)) @ G
        zone["f"] = values
        expected = _flat(zone.gradient("f", method=method))
        order = np.random.default_rng(7).permutation(zone.num_nodes)
        new = np.empty_like(order)
        new[order] = np.arange(order.size)
        ds = Dataset()
        renumbered = ds.create_fe_zone(
            title="r",
            zone_type="FEBRICK",
            node_map=new[zone.node_map],
            data=_xyz(_points(zone)[order]),
        )
        ds.set_grid(x="x", y="y", z="z")
        renumbered["f"] = values
        np.testing.assert_allclose(
            _flat(renumbered.gradient("f", method=method)),
            expected,
            rtol=1e-8,
            atol=1e-6,
        )


class TestNonFinite:
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("method", ["auto", "element", "least-squares"])
    def test_ordered_line(self, bad: float, method: str) -> None:
        x = np.arange(7.0)
        ds = Dataset()
        zone = ds.create_ordered_zone(title="l", data={"x": x})
        ds.set_grid(x="x")
        values = x.copy()
        values[3] = bad
        grad = np.asarray(zone.gradient(values, method=method)["X"])
        assert np.isnan(grad[2:5]).all()
        np.testing.assert_allclose(grad[[0, 1, 5, 6]], 1.0)


class TestCorrectedGreenGauss:
    @pytest.mark.parametrize("kind", VOLUMES)
    def test_skewed_and_warped_exact(self, kind: str) -> None:
        """Jittered cells: skewed, and with warped faces but for tetrahedra."""
        _, zone = _volume(kind, _grid(jitter=0.4))
        zone["f"] = (_dot(_centroids(zone), G) + 3.0).reshape(zone.cell_shape)
        grad = _flat(zone.gradient("f", method="green-gauss-corrected"))
        np.testing.assert_allclose(grad, np.broadcast_to(G, grad.shape), atol=1e-11)

    def test_planar_faces_have_no_spread(self) -> None:
        """The warped-face term vanishes on planar faces."""
        from tecio._geometry import positions
        from tecio._gradients import _geometry, _space

        _, zone = _volume("FEBRICK", _grid(affine=AFFINE))
        geometry = _geometry(
            zone, _space(zone, positions(zone, 3)), faces=True, moments=True
        )
        assert geometry.spread is not None
        np.testing.assert_allclose(geometry.spread, 0.0, atol=1e-15)

    @pytest.mark.parametrize("kind", VOLUMES)
    def test_affine_exact(self, kind: str) -> None:
        _, zone = _volume(kind, _grid(affine=AFFINE))
        zone["f"] = _dot(_centroids(zone), G).reshape(zone.cell_shape)
        grad = _flat(zone.gradient("f", method="green-gauss-corrected"))
        np.testing.assert_allclose(grad, np.broadcast_to(G, grad.shape), atol=1e-11)

    def test_plain_unchanged_on_rectilinear(self) -> None:
        axes = [np.r_[0.0, np.cumsum(np.geomspace(0.1, 0.4, 5))]] * 3
        _, zone = _volume("FEBRICK", _grid(axes=axes))
        zone["f"] = np.sin(_centroids(zone)) @ G
        plain = _flat(zone.gradient("f", method="green-gauss"))
        corrected = _flat(zone.gradient("f", method="green-gauss-corrected"))
        # The centroid line meets each face at its centroid: no correction inside
        assert np.abs(corrected - plain).max() < 0.5 * np.abs(plain).max()


def _box(zones: int = 1) -> Dataset:
    """The box 0≤x≤4, 0≤y≤3, 0≤z≤2 with q = x + 2y + 3z and velocity (x, y, z)."""
    x, y, z = np.indices((5, 4, 3), dtype=float)
    ds = Dataset()
    for i in range(zones):
        ds.create_ordered_zone(
            title=f"b{i}",
            data={
                "x": x.copy(),
                "y": y.copy(),
                "z": z.copy(),
                "q": x + 2 * y + 3 * z,
                "u": x.copy(),
                "v": y.copy(),
                "w": z.copy(),
            },
        )
    ds.set_grid("x", "y", "z")
    ds.set_vector("vel", ["u", "v", "w"])
    return ds


class TestWallStencil:
    """The one-sided stencils at a wall, on q = x − c·x² with unit spacing (NV-34).

    The structured differences give the exact wall slope 1 for a quadratic; the
    element and least-squares estimates at a wall node give 1 − c, the slope halfway
    to the first interior node. At the first interior node all give 1 − 2c. These
    check the stencils as specified; they do not oblige a future scheme to keep the
    error. q = x (c = 0) is the control where all agree.
    """

    @pytest.mark.parametrize("kind", ["ORDERED", "FEBRICK", "FETETRAHEDRON"])
    @pytest.mark.parametrize("curvature", [0.0, 0.15])
    def test_wall_and_first_interior_slopes(self, kind: str, curvature: float) -> None:
        ds = _box()
        zone = ds.zones[0]
        x = np.asarray(zone["x"])
        zone["q"] = x - curvature * x * x
        if kind != "ORDERED":
            ds = ds.to_fe()
            if kind == "FETETRAHEDRON":
                brick = ds.zones[0]
                cells = np.asarray(brick.node_map)[:, KUHN].reshape(-1, 4)
                ds = Dataset()
                ds.create_fe_zone(
                    zone_type=kind,
                    node_map=cells,
                    data={k: np.asarray(brick[k]) for k in "xyzq"},
                )
                ds.set_grid("x", "y", "z")
        methods = ["differences"] if kind == "ORDERED" else ["element", "least-squares"]
        zone = ds.zones[0]
        for method in methods:
            slope = np.asarray(zone.gradient("q", method=method).dot([1.0, 0.0, 0.0]))
            for i in (0, 1):
                mask = (zone["x"] == i) & (zone["y"] == 2) & (zone["z"] == 1)
                assert mask.sum() == 1
                expected = 1 - 2 * curvature * i
                if i == 0 and kind != "ORDERED":
                    expected = 1 - curvature
                np.testing.assert_allclose(slope[mask], expected, atol=1e-12, rtol=0.0)


class TestDatasetNames:
    def _dataset(self) -> Dataset:
        ds, zone = _volume("FEBRICK", _grid(n=4))
        zone["p"] = _dot(_points(zone), G)
        return ds

    def test_unrelated_variable_kept(self) -> None:
        ds = self._dataset()
        ds.zones[0]["grad_p_X"] = np.full(ds.zones[0].num_nodes, 5.0)
        with pytest.raises(ValueError, match="overwrite=True"):
            ds.gradient("p")
        np.testing.assert_array_equal(ds.zones[0]["grad_p_X"], 5.0)
        ds.gradient("p", overwrite=True)
        np.testing.assert_allclose(ds.zones[0]["grad_p_X"], G[0])

    def test_grid_never_replaced(self) -> None:
        ds = Dataset()
        p = _grid(n=4)
        zone = ds.create_ordered_zone(
            title="g",
            data={"CoordX": p[..., 0], "CoordY": p[..., 1], "CoordZ": p[..., 2]},
        )
        ds.set_grid(x="CoordX", y="CoordY", z="CoordZ")
        zone["p"] = _dot(p, G)
        ds.set_vector("grad_p", ["CoordX", "CoordY", "CoordZ"])
        x = np.asarray(zone["CoordX"]).copy()
        for overwrite in (False, True):
            with pytest.raises(ValueError, match="the grid"):
                ds.gradient("p", overwrite=overwrite)
        np.testing.assert_array_equal(zone["CoordX"], x)

    def test_component_of_another_group(self) -> None:
        ds = self._dataset()
        zone = ds.zones[0]
        for name in ("a", "b", "grad_p_Z"):
            zone[name] = np.zeros(zone.num_nodes)
        ds.set_vector("other", ["a", "b", "grad_p_Z"])
        with pytest.raises(ValueError, match="'other'"):
            ds.gradient("p", overwrite=True)

    def test_new_result_passive_where_the_variable_is(self) -> None:
        """Components replaced with overwrite are passive where p is."""
        ds = Dataset()
        x = np.arange(5.0)
        ds.create_ordered_zone(title="a", data={"x": x, "p": x})
        b = ds.create_ordered_zone(
            title="b",
            data={"x": x, "grad_p_X": np.full(5, 43.0), "grad_p_Y": np.full(5, 44.0)},
        )
        ds.set_grid(x="x")
        ds.gradient("p", overwrite=True)
        assert all(b.variables[n].is_passive() for n in ("grad_p_X", "grad_p_Y"))
        np.testing.assert_array_equal(ds.zones[0]["grad_p_X"], 1.0)

    def test_recompute_clears_passive_zones(self) -> None:
        ds = self._dataset()
        ds.add_zone(ds.zones[0].copy())
        ds.gradient("p")
        ds.set_passive("p", zones=[1])
        with pytest.raises(ValueError, match="overwrite"):
            ds.gradient("p")
        ds.gradient("p", overwrite=True)
        assert ds.zones[1].variables["grad_p_X"].is_passive()
        assert not ds.zones[0].variables["grad_p_X"].is_passive()

    def test_overwrite_on_live_dataset(self) -> None:
        """Updating a result changes its values, not the schema, and frees old arrays.

        Demonstrates (NV-26):
        - q is changed and the named result overwritten, again and again
        - A replaced array may be reused in place or dropped, never kept elsewhere
        """
        ds = _box()
        name = ds.gradient("q")
        components = ds.vectors[name]
        zone = ds.zones[0]
        schema = tuple(ds.variable_names)
        groups = (dict(ds.vectors), dict(ds.tensors))
        x, y, z = (np.asarray(zone[n]) for n in "xyz")
        for factor in (2.0, -3.0, 1.0):
            old = [weakref.ref(zone.variables[c]._values) for c in components]
            zone["q"] = factor * (x + 2 * y + 3 * z)
            assert ds.gradient("q", overwrite=True) == name
            gc.collect()
            assert tuple(ds.variable_names) == schema
            assert (dict(ds.vectors), dict(ds.tensors)) == groups
            for ref, component in zip(old, components, strict=True):
                assert ref() is None or ref() is zone.variables[component]._values
            for component, scale in zip(components, (1, 2, 3), strict=True):
                np.testing.assert_allclose(zone[component], factor * scale)

    def test_overwrite_tensor_on_live_dataset(self) -> None:
        """The gradient of a vector is overwritten the same way, as a tensor."""
        ds = _box()
        name = ds.gradient("vel")
        zone = ds.zones[0]
        schema = tuple(ds.variable_names)
        components = ds.tensors[name]
        for factor in (2.0, -0.5):
            for n, c in zip("uvw", "xyz", strict=True):
                zone[n] = factor * np.asarray(zone[c])
            assert ds.gradient("vel", overwrite=True) == name
            assert tuple(ds.variable_names) == schema
            got = np.array([np.asarray(zone[c]) for c in components]).reshape(3, 3, -1)
            np.testing.assert_allclose(
                got, factor * np.eye(3)[..., None] * np.ones(got.shape[-1]), atol=1e-12
            )

    def test_gradient_conflict_is_atomic(self) -> None:
        """A refused gradient changes nothing in the dataset."""
        ds = _box()
        name = ds.gradient("q")
        ds.zones[0]["q"] = 2.0 * np.asarray(ds.zones[0]["q"])
        before = snapshot_dataset(ds)
        with pytest.raises(ValueError, match="overwrite"):
            ds.gradient("q", name=name)
        assert_same_snapshot(before, snapshot_dataset(ds))
        ds.validate()

    def test_collision_in_a_later_zone_is_atomic(self) -> None:
        """A result name taken only in a later zone is refused before any zone changes.

        Demonstrates:
        - The first zone gets no components, the second keeps its own array
        - With overwrite the name is replaced in both
        """
        ds = _box(zones=2)
        ds.zones[1]["grad_q_Y"] = np.full((5, 4, 3), 7.0)
        before = snapshot_dataset(ds)
        with pytest.raises(ValueError, match="overwrite"):
            ds.gradient("q")
        assert_same_snapshot(before, snapshot_dataset(ds))
        ds.gradient("q", overwrite=True)
        for zone in ds.zones:
            np.testing.assert_allclose(zone["grad_q_Y"], 2.0)

    def test_unselected_zones_unchanged(self) -> None:
        """Overwriting in some zones leaves the others, values and all, as they were."""
        ds = _box(zones=2)
        ds.gradient("q")
        for zone, factor in zip(ds.zones, (2.0, 3.0), strict=True):
            zone["q"] = factor * np.asarray(zone["q"])
        other = snapshot_dataset(ds.select(zones=[1]))
        ds.gradient("q", zones=[0], overwrite=True)
        assert_same_snapshot(other, snapshot_dataset(ds.select(zones=[1])))
        np.testing.assert_allclose(ds.zones[0]["grad_q_X"], 2.0)
        np.testing.assert_allclose(ds.zones[1]["grad_q_X"], 1.0)

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    @pytest.mark.parametrize("kind", ["ORDERED", "FEBRICK"])
    def test_nonfinite_value_stays_local(self, kind: str, bad: float) -> None:
        """A NaN or inf spoils the gradient only near it.

        Points more than three index steps from the bad node keep the exact gradient
        of the linear field. The bad node itself gives a non-finite gradient.
        """
        ds = _box()
        zone = ds.zones[0]
        x, y, z = (np.asarray(zone[n]) for n in "xyz")
        bad_node = (x == 2) & (y == 1) & (z == 1)
        zone["q"] = np.where(bad_node, bad, x + 2 * y + 3 * z)
        if kind == "FEBRICK":
            ds = ds.to_fe()
            zone = ds.zones[0]
            x, y, z = (np.asarray(zone[n]) for n in "xyz")
            bad_node = (x == 2) & (y == 1) & (z == 1)
        name = ds.gradient("q")
        far = np.abs(x - 2) + np.abs(y - 1) + np.abs(z - 1) > 3
        assert far.sum() > 0
        for component, slope in zip(ds.vectors[name], (1.0, 2.0, 3.0), strict=True):
            values = np.asarray(zone[component])
            np.testing.assert_allclose(values[far], slope, rtol=0, atol=1e-12)
            assert not np.isfinite(values[bad_node]).all()

    def test_index_means_the_scalar(self) -> None:
        """A vector of the variable's name is not taken for the variable."""
        ds = self._dataset()
        zone = ds.zones[0]
        for name in "uvw":
            zone[name] = np.zeros(zone.num_nodes)
        ds.set_vector("p", ["u", "v", "w"])
        name = ds.gradient(ds.variable_names.index("p"), name="dp")
        assert name in ds.vectors
        np.testing.assert_allclose(
            _flat(zone.vector("dp")),
            np.broadcast_to(G, (zone.num_nodes, 3)),
            atol=1e-12,
        )


# --------------------------------------------------------------------------------------
# Review, round 2
# --------------------------------------------------------------------------------------


def _fold(kind: str) -> tuple[Dataset, Zone, np.ndarray, np.ndarray]:
    """Unit quadrilaterals folded 60° along x = 0, the field the unfolded distance.

    Returns:
        The dataset, the zone, its cell centroids, and the exact tangential
        gradient of each cell.
    """
    s, y = np.meshgrid(np.arange(-2.0, 3), np.arange(4.0), indexing="ij")
    x = np.where(s <= 0, s, s / 2)
    z = np.maximum(s, 0) * np.sqrt(3) / 2
    ds, zone = _surface(kind, np.stack([x, y, z], -1))
    c = _centroids(zone)
    zone["f"] = (c[:, 0] + c[:, 2] / np.sqrt(3)).reshape(zone.cell_shape)
    exact = np.where(c[:, [2]] > 0, [0.5, 0.0, np.sqrt(3) / 2], [1.0, 0.0, 0.0])
    return ds, zone, c, exact


class TestFold:
    """Green-Gauss on a surface folded along a shared edge."""

    @pytest.mark.parametrize("kind", ["ORDERED", "FEQUADRILATERAL", "FEPOLYGON"])
    @pytest.mark.parametrize("method", ["green-gauss", "green-gauss-corrected"])
    def test_one_value_at_the_fold(self, kind: str, method: str) -> None:
        """Both cells of the fold reconstruct the exact 0 there, inside exact."""
        _ds, zone, c, exact = _fold(kind)
        f = np.asarray(zone["f"]).reshape(-1)
        grad = _flat(zone.gradient("f", method=method))
        fold = np.column_stack([np.zeros(len(c)), c[:, 1], np.zeros(len(c))])
        beside = np.abs(np.abs(c[:, 0]) - np.r_[0.5, 0.25][(c[:, 2] > 0) * 1]) < 1e-9
        value = f + np.einsum("ij,ij->i", grad, fold - c)
        np.testing.assert_allclose(value[beside], 0.0, atol=1e-14)
        # Away from the boundary rows, where the least-squares extrapolation of a
        # field not linear across the fold enters, the gradient is exact
        middle = np.abs(c[:, 1] - 1.5) < 1e-9
        np.testing.assert_allclose(grad[middle], exact[middle], atol=1e-14)


class TestOrderedOffsets:
    """Structured differences of large coordinates and values lose no precision."""

    @staticmethod
    def _line(x: np.ndarray, f: np.ndarray) -> np.ndarray:
        ds = Dataset()
        zone = ds.create_ordered_zone(title="l", data={"x": x})
        ds.set_grid(x="x")
        return np.asarray(zone.gradient(f)["X"])

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("steps", [65, 1])
    def test_offset_coordinates(self, steps: int, reverse: bool) -> None:
        d = 2.0**-32
        f = steps * d * np.arange(5)
        x = 2.0**20 + d + f
        if reverse:
            x, f = x[::-1], f[::-1]
        np.testing.assert_array_equal(self._line(x, f), 1.0)

    def test_offset_values(self) -> None:
        x = np.arange(5.0) * 2.0**-20
        np.testing.assert_array_equal(self._line(x, 2.0**20 + x), 1.0)

    def test_cell_centroids_far_apart(self) -> None:
        """A huge first cell: the small ones keep their local resolution."""
        d = 65 * 2.0**-32
        x = np.r_[-(2.0**20), 0, np.arange(1, 6) * d]
        np.testing.assert_allclose(self._line(x, (x[1:] + x[:-1]) / 2), 1.0, rtol=1e-12)


class TestCoincidentPoints:
    def test_line(self) -> None:
        """Two nodes on top of each other with different values: no derivative."""
        ds = Dataset()
        zone = ds.create_ordered_zone(title="l", data={"x": np.array([0.0, 1, 1, 2])})
        ds.set_grid(x="x")
        with pytest.warns(UserWarning, match="2 nodes"):
            grad = np.asarray(zone.gradient(np.arange(4.0))["X"])
        np.testing.assert_array_equal(np.isnan(grad), [False, True, True, False])
        np.testing.assert_array_equal(grad[[0, 3]], 1.0)

    def test_volume(self) -> None:
        """Two coincident planes inside a grid: NaN on them, exact elsewhere."""
        axis = np.array([0.0, 1.0, 2.0, 2.0, 3.0, 4.0])
        p = np.stack(
            np.meshgrid(axis, np.arange(4.0), np.arange(4.0), indexing="ij"), -1
        )
        _, zone = _volume("ORDERED", p)
        zone["f"] = _dot(_points(zone), G).reshape(zone.shape)
        with pytest.warns(UserWarning, match="32 nodes"):
            grad = _flat(zone.gradient("f"))
        on = np.isin(_points(zone)[:, 0], [2.0])
        assert np.isnan(grad[on]).all()
        np.testing.assert_allclose(grad[~on], np.broadcast_to(G, grad[~on].shape))


class TestCylinderConvergence:
    def test_edges_converge(self) -> None:
        """With the axial edge rows, the error falls about fourfold per doubling."""
        errors = []
        for count in (8, 16, 32, 64):
            _, zone = _cylinder("FEQUADRILATERAL", count)
            p = _points(zone)
            zone["f"] = p[:, 0]
            grad = _flat(zone.gradient("f", method="least-squares"))
            # x has no derivative along the axis: what there is, is truncation
            radial = np.einsum("ij,ij->i", grad, _radial(p))
            inside = np.abs(np.arctan2(p[:, 1], p[:, 0])) < 0.5
            np.testing.assert_allclose(radial[inside], 0.0, atol=1e-12)
            errors.append(np.abs(grad[:, 2]).max())
        ratios = np.array(errors[:-1]) / np.array(errors[1:])
        assert (ratios > 3.5).all(), errors


class TestScatteredFaces:
    def test_shuffled_poly_faces(self) -> None:
        """Faces of a poly zone in any order give the same geometry."""
        from tecio._gradients import centroids

        ds, zone = _volume("FEPOLYHEDRON", _grid(n=5, jitter=0.3))
        conn = zone._conn
        order = np.random.default_rng(3).permutation(len(conn.face_left_elements))
        counts = np.asarray(conn.face_node_counts)
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        nodes = np.asarray(conn.face_nodes)
        shuffled = Dataset()
        other = shuffled.create_poly_zone(
            title="s",
            zone_type="FEPOLYHEDRON",
            data=_xyz(_points(zone)),
            face_node_counts=counts[order],
            face_nodes=np.concatenate([
                nodes[starts[k] : starts[k] + counts[k]] for k in order
            ]),
            face_left_elements=np.asarray(conn.face_left_elements)[order],
            face_right_elements=np.asarray(conn.face_right_elements)[order],
        )
        shuffled.set_grid(x="x", y="y", z="z")
        a, b = centroids(zone)[1], centroids(other)[1]
        np.testing.assert_allclose(b.measure, a.measure, rtol=1e-13)
        np.testing.assert_allclose(centroids(other)[0], centroids(zone)[0], atol=1e-13)


# --------------------------------------------------------------------------------------
# Review, round 3
# --------------------------------------------------------------------------------------


def _face_values(zone: Zone, f: np.ndarray, corrected: bool) -> tuple:
    """Return each side's reconstructed face value, warped term and side across."""
    from tecio._geometry import positions
    from tecio._gradients import (
        _cell_frames,
        _face_terms,
        _faces,
        _geometry,
        _incidence,
        _least_squares,
        _space,
    )

    space = _space(zone, positions(zone, 3))
    geometry = _geometry(zone, space, faces=True, moments=corrected)
    frames = _cell_frames(zone, space, geometry)
    fitted, ok = _least_squares(
        _incidence(zone), space, geometry.ref, geometry.local, frames, [f]
    )
    faces = _faces(geometry, space, ok, corrected)
    gradient = np.where(ok[:, None], np.stack(fitted[0], -1), 0.0)
    jump, warped = _face_terms(geometry, faces, f, gradient, corrected)
    assert geometry.cell is not None and geometry.other is not None
    return f[geometry.cell] + jump, warped, geometry.other


def _warped_sheet(kind: str) -> tuple[Dataset, Zone]:
    """A flat 4 x 4 node sheet with one inner node lifted: warped quadrilaterals."""
    i, j = np.indices((4, 4), dtype=float)
    z = np.zeros_like(i)
    z[1, 1] = 0.25
    return _surface(kind, np.stack([i, j, z], -1))


class TestOneFaceValue:
    """Both cells of every face reconstruct one value there, before summing."""

    @pytest.mark.parametrize("corrected", [False, True])
    @pytest.mark.parametrize(
        "make",
        [
            *[lambda k=k: _warped_sheet(k) for k in ("ORDERED", "FEQUADRILATERAL")],
            lambda: _warped_sheet("FEPOLYGON"),
            lambda: _cylinder("FETRIANGLE"),
            lambda: _cylinder("FEMIXED"),
            lambda: _fold("FEQUADRILATERAL")[:2],
            *[lambda k=k: _volume(k, _grid(jitter=0.4)) for k in VOLUMES],
        ],
    )
    def test_both_sides_agree(self, make: Any, corrected: bool) -> None:
        ds, zone = make()
        c = _centroids(zone)
        f = _dot(np.sin(c), G) + c[:, 0] * c[:, 1]
        value, warped, other = _face_values(zone, f, corrected)
        inner = other >= 0
        np.testing.assert_allclose(value[inner], value[other[inner]], atol=1e-13)
        if warped is not None:
            np.testing.assert_allclose(warped[inner], -warped[other[inner]], atol=1e-13)
        del ds


def _l_shape(lift: float = 0.0) -> tuple[Dataset, Zone]:
    """An L-shaped polygon, centroid outside it, and two triangles in its notch.

    *lift* raises the notch's far corner (4, 4) out of the plane: every cell stays
    planar, and the two edges the triangles share with the L fold.
    """
    points = np.array(
        [
            [0, 0, 0],
            [4, 0, 0],
            [4, 1, 0],
            [1, 1, 0],
            [1, 4, 0],
            [0, 4, 0],
            [4, 4, lift],
        ],
        dtype=float,
    )
    # (first node, second node, left cell, right cell), counterclockwise
    edges = np.array([
        [0, 1, 0, -1],
        [1, 2, 0, -1],
        [2, 3, 0, 1],
        [3, 4, 0, 2],
        [4, 5, 0, -1],
        [5, 0, 0, -1],
        [2, 6, 1, -1],
        [6, 3, 1, 2],
        [6, 4, 2, -1],
    ])
    ds = Dataset()
    data = _xyz(points) if lift else {"x": points[:, 0], "y": points[:, 1]}
    zone = ds.create_poly_zone(
        title="L",
        zone_type="FEPOLYGON",
        data=data,
        face_nodes=edges[:, :2].ravel(),
        face_left_elements=edges[:, 2],
        face_right_elements=edges[:, 3],
    )
    if lift:
        ds.set_grid(x="x", y="y", z="z")
    else:
        ds.set_grid(x="x", y="y")
    return ds, zone


class TestConcavePolygon:
    def test_l_shape(self) -> None:
        _ds, zone = _l_shape()
        c = _centroids(zone)
        np.testing.assert_allclose(c[:, 0], [19 / 14, 3, 2])
        for method in ("least-squares", "green-gauss-corrected"):
            grad = _flat(zone.gradient(c[:, 0], method=method))
            np.testing.assert_allclose(grad, [[1.0, 0.0]] * 3, atol=1e-13)

    @pytest.mark.parametrize("lift", [1.0, 3.0])
    @pytest.mark.parametrize("corrected", [False, True])
    def test_folded_l_shape_one_face_value(self, lift: float, corrected: bool) -> None:
        """Folded concave edges: the L and a triangle agree on their shared edge."""
        _ds, zone = _l_shape(lift)
        value, _, other = _face_values(zone, _centroids(zone)[:, 0], corrected)
        inner = other >= 0
        np.testing.assert_allclose(value[inner], value[other[inner]], atol=1e-13)


def _fanned(p: np.ndarray, faces: list) -> tuple[float, np.ndarray]:
    """Volume and centroid of a cell from its faces, fanned about their node means.

    An independent reference: signed tetrahedra from a point far from the cell.
    """
    o = np.array([10.0, -7.0, 3.0])
    volume, moment = 0.0, np.zeros(3)
    for face in faces:
        q = p[face]
        m = q.mean(axis=0)
        for k in range(len(face)):
            a, b = q[k], q[(k + 1) % len(face)]
            v = np.dot(m - o, np.cross(a - o, b - o)) / 6
            volume += v
            moment += v * (o + m + a + b) / 4
    return volume, moment / volume


class TestIndependentCentroids:
    """Centroids against a reference computed apart from the implementation."""

    @pytest.mark.parametrize("twist", [0.375, 0.75])
    @pytest.mark.parametrize("height", [1.0, 3.0])
    def test_twisted_l_prism(self, twist: float, height: float) -> None:
        """A warped face whose pieces cancel in volume, not in first moment."""
        from tecio._gradients import centroids

        base = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], dtype=float)
        p = np.r_[
            np.column_stack([base, np.zeros(6)]),
            np.column_stack([base, np.full(6, height)]),
        ]
        # The re-entrant face x = 1 twisted about the cell's node mean, which
        # lies on it
        p[4, 0] += twist
        p[10, 0] -= twist
        faces = [[5, 4, 3, 2, 1, 0], [6, 7, 8, 9, 10, 11]]
        faces += [[k, (k + 1) % 6, (k + 1) % 6 + 6, k + 6] for k in range(6)]
        ds = Dataset()
        zone = ds.create_poly_zone(
            title="L",
            zone_type="FEPOLYHEDRON",
            data=_xyz(p),
            face_node_counts=np.array([len(f) for f in faces]),
            face_nodes=np.concatenate(faces),
            face_left_elements=np.zeros(len(faces), dtype=int),
            face_right_elements=np.full(len(faces), -1),
        )
        ds.set_grid(x="x", y="y", z="z")
        volume, centroid = _fanned(p, faces)
        found, geometry = centroids(zone)
        np.testing.assert_allclose(geometry.measure, [volume], rtol=1e-14)
        np.testing.assert_allclose(found[0], centroid, atol=1e-14)

    @pytest.mark.parametrize("kind", ["ORDERED", "FEBRICK", "FEPOLYHEDRON"])
    def test_jittered_bricks(self, kind: str) -> None:
        """Warped bricks: every centroid as the fans of its faces give it."""
        p = _grid(jitter=0.4)
        _ds, zone = _volume(kind, p)
        flat = p.reshape(-1, 3)
        expected = np.array([
            _fanned(flat, [list(cell[list(f)]) for f in BRICK_FACES])[1]
            for cell in _hexes(p.shape[:3])
        ])
        np.testing.assert_allclose(_centroids(zone), expected, atol=1e-13)


class TestCurvedBoundaryLayer:
    """Mavriplis (NASA/CR-2003-212683): cells 1e-6 thick on a wall of radius 1.

    Below a normal spacing of ``s²/2R``, about 2e-3 here, least squares that
    weights its neighbors alike loses the wall-normal derivative; weighted by
    inverse distance it keeps it.
    """

    @staticmethod
    def _layer() -> np.ndarray:
        s = 2 * np.pi / 100
        t = np.arange(0, np.pi / 2 + 1e-12, s)
        y = np.r_[0, np.cumsum(1e-6 * 1.25 ** np.arange(30))]
        z = np.arange(4) * s
        tt, yy, zz = np.meshgrid(t, y, z, indexing="ij")
        r = 1 + yy
        return np.stack([r * np.cos(tt), r * np.sin(tt), zz], -1)

    @staticmethod
    def _ratio(g: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Computed over exact wall-normal derivative of ``(1 + 200 D)²``."""
        r = np.linalg.norm(p[:, :2], axis=1)
        normal = np.einsum("ij,ij->i", g[:, :2], p[:, :2] / r[:, None])
        return normal / (400 * (1 + 200 * (r - 1)))

    @pytest.mark.parametrize("kind", ["FEBRICK", "prisms", "FETETRAHEDRON"])
    def test_least_squares_keeps_the_normal_derivative(self, kind: str) -> None:
        p = self._layer()
        _ds, zone = _volume(kind, p)
        flat = p.reshape(-1, 3)
        field = (1 + 200 * (np.linalg.norm(flat[:, :2], axis=1) - 1)) ** 2
        # The first nodes off the wall, away from the ends of the sector and z
        first = np.zeros(p.shape[:3], dtype=bool)
        first[6:-6, 1, 1:-1] = True
        first = first.ravel()
        grad = _flat(zone.gradient(field, method="least-squares"))
        np.testing.assert_allclose(
            self._ratio(grad[first], flat[first]), 1.0, atol=0.02
        )
        c = _centroids(zone)
        d = np.linalg.norm(c[:, :2], axis=1) - 1
        values = (1 + 200 * d) ** 2
        theta = np.arctan2(c[:, 1], c[:, 0])
        inner = (d < 1e-6) & (theta > 0.4) & (theta < 1.2)
        inner &= (c[:, 2] > 0.06) & (c[:, 2] < 0.13)
        assert inner.any()
        grad = _flat(zone.gradient(values, method="least-squares"))
        # Cells near the analytical wall, by distance: chords put the first
        # layers' centroids inside it, so this is the first twenty or so layers
        np.testing.assert_allclose(self._ratio(grad[inner], c[inner]), 1.0, atol=0.02)
        # The first layer itself, from the connectivity: cells whose nodes are
        # all on the wall or the first nodes off it
        layer = np.unravel_index(np.arange(flat.shape[0]), p.shape[:3])[1]
        if kind == "prisms":
            sections = zone.node_maps
            assert sections is not None
            top = np.concatenate([layer[np.asarray(m)].max(axis=1) for m in sections])
        else:
            top = layer[np.asarray(zone.node_map)].max(axis=1)
        first_cells = top == 1
        first_cells &= (theta > 0.4) & (theta < 1.2)
        first_cells &= (c[:, 2] > 0.06) & (c[:, 2] < 0.13)
        assert first_cells.any()
        np.testing.assert_allclose(
            self._ratio(grad[first_cells], c[first_cells]), 1.0, atol=0.02
        )
