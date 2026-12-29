"""Gradients of scalars and vectors: Zone.gradient and Dataset.gradient."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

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
    else:
        raise AssertionError(kind)
    ds.set_grid(x="x", y="y", z="z")
    return ds, zone


def _points(zone: Zone) -> np.ndarray:
    return np.column_stack([np.asarray(zone[n]).reshape(-1) for n in "xyz"])


def _centroids(zone: Zone) -> np.ndarray:
    from tecio._geometry import positions
    from tecio._gradients import _geometry

    return _geometry(zone, positions(zone, 3)).centroid


def _flat(vector: Vector | Tensor) -> np.ndarray:
    stacked = vector.stack()
    rank = 1 if isinstance(vector, Vector) else 2
    return stacked.reshape(-1, *stacked.shape[-rank:])


VOLUMES = ["ORDERED", "FEBRICK", "FETETRAHEDRON", "degenerate", "prisms", "pyramids"]
VOLUMES += ["FEMIXED", "FEPOLYHEDRON"]
SURFACES = ["ORDERED", "FEQUADRILATERAL", "FETRIANGLE", "FEPOLYGON"]


# --------------------------------------------------------------------------------------
# Cell geometry
# --------------------------------------------------------------------------------------


class TestGeometry:
    @pytest.mark.parametrize("kind", VOLUMES)
    def test_measures_match_cell_measures(self, kind: str) -> None:
        """Volumes from the faces agree with the integrals' own cell measures."""
        from tecio._geometry import positions
        from tecio._gradients import _geometry

        _, zone = _volume(kind, _grid(jitter=0.4) + 50.0)
        measure = _geometry(zone, positions(zone, 3)).measure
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
        from tecio._geometry import positions
        from tecio._gradients import _geometry

        _, zone = _volume(kind, _grid(affine=AFFINE, jitter=0.4 if warped else 0.0))
        geometry = _geometry(zone, positions(zone, 3), faces=True)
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
        + [("green-gauss", True)],
    )
    def test_tilted_surface_is_tangential(
        self, kind: str, method: str, cell: bool
    ) -> None:
        """A plane in 3-D: the gradient is the part of G along it."""
        normal = np.array([1.0, 2.0, 2.0]) / 3
        e1 = np.array([2.0, -1.0, 0.0]) / np.sqrt(5)
        e2 = np.cross(normal, e1)
        flat = _grid(dims=2, jitter=0.0 if method == "green-gauss" else 0.4)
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
        if kind == "FETRIANGLE" and method == "green-gauss":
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
        sliced.append(
            gradients._ordered_centroids(
                zone.dimensions,
                [np.asarray(zone[n], dtype=float).reshape(-1) for n in "xyz"],
            )
        )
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
        assert np.isnan(
            _flat(zone.gradient(np.array([1.0]), method="least-squares"))
        ).all()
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
        assert zone.gradient(values)["X"].shape == zone.cell_shape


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
