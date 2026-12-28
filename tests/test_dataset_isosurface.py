#!/usr/bin/env python3
"""pytest tests for isosurfaces of a dataset: ``Dataset.isosurface``.

An isosurface of a field linear in the grid is a plane, so it is checked against
the slice by that plane: the same surface, the same values. A sphere and a random
field check what a plane cannot: the surface is closed where the zone has no
boundary, each triangle faces the way the field grows, and blocks joined give the
surface of one block. The tests double as a reference:

* Every zone type, ordered output where the zone allows it, triangles otherwise.
* Nodes exactly at the value, values that are not finite, cell-centered values.
* Contour lines of surfaces, many values, transient zones, writing to every format.

Run directly:

    $ python tests/test_dataset_isosurface.py -v
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from create_test_data import (
    create_femixed_block,
    create_femixed_volume,
    create_polyhedron_cube_pair,
    create_polyhedron_mixed_faces,
)

import tecio
from tecio import Dataset, ZoneType, _cut

FORMATS: list[str] = ["szplt", "plt", "dat"]


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, away from an alias file of the machine."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


def _linear(x, y, z):
    """Return ``1 + 2 x - 3 y + 0.5 z``: its isosurfaces are planes."""
    return 1.0 + 2.0 * x - 3.0 * y + 0.5 * z


def _plane(level: float) -> tuple[float, float, float, float]:
    """Return the plane where :func:`_linear` is *level*."""
    return (2.0, -3.0, 0.5, 1.0 - level)


def _grid(n: int, lo: float = 0.0, hi: float = 1.0, warp: bool = True):
    """Return the coordinates of an ``n``-cube of nodes, warped unless told not."""
    g = np.linspace(lo, hi, n)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    if warp:
        x = x + 0.05 * np.sin(3.0 * y)
        y = y + 0.03 * z
    return x, y, z


def _block(n: int = 6, warp: bool = True, **fields: Callable) -> Dataset:
    """Return one ordered block with ``f``, linear, and *fields* of x, y, z."""
    x, y, z = _grid(n, warp=warp)
    data = {"x": x, "y": y, "z": z, "f": _linear(x, y, z)}
    data.update({name: fn(x, y, z) for name, fn in fields.items()})
    ds = Dataset()
    ds.create_ordered_zone(title="block", data=data)
    ds.set_grid("x", "y", "z")
    return ds


def _ball(n: int = 21) -> Dataset:
    """Return a block of [-1, 1]^3 with ``r``, the distance from the origin."""
    x, y, z = _grid(n, -1.0, 1.0)
    ds = Dataset()
    ds.create_ordered_zone(
        title="ball", data={"x": x, "y": y, "z": z, "r": np.sqrt(x**2 + y**2 + z**2)}
    )
    ds.set_grid("x", "y", "z")
    return ds


def _random(n: int = 10, seed: int = 0, values=None, jitter: float = 0.0) -> Dataset:
    """Return a unit block of a random field ``v``: saddles in many cells.

    Its nodes moved at random by up to *jitter* of the spacing: its faces warped.
    """
    x, y, z = _grid(n, warp=False)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, n, n)) if values is None else values(rng, n)
    if jitter:
        moved = np.random.default_rng(seed + 1)
        x, y, z = (
            a + jitter / (n - 1) * moved.uniform(-1, 1, a.shape) for a in (x, y, z)
        )
    ds = Dataset()
    ds.create_ordered_zone(title="random", data={"x": x, "y": y, "z": z, "v": v})
    ds.set_grid("x", "y", "z")
    return ds


def _xyz(zone, names: str = "xyz") -> npt.NDArray[np.float64]:
    return np.column_stack([np.ravel(zone[n]).astype(np.float64) for n in names])


def _triangle_area(zone) -> float:
    xyz = _xyz(zone)
    t = np.asarray(zone.node_map)
    a, b, c = (xyz[t[:, k]] for k in range(3))
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def _quad_area(zone) -> float:
    """Return the area of an FE surface of quadrilaterals, or of an ordered one."""
    xyz = _xyz(zone)
    if zone.zone_type is ZoneType.ORDERED:
        dims = [d for d in zone.dimensions if d > 1]
        grid = xyz.reshape((*dims, 3), order="F")
        a, b = grid[:-1, :-1], grid[1:, :-1]
        c, d = grid[1:, 1:], grid[:-1, 1:]
        return float(0.5 * np.linalg.norm(np.cross(c - a, d - b), axis=-1).sum())
    cells = np.asarray(zone.node_map)
    a, b, c, d = (xyz[cells[:, n]] for n in range(4))
    return float(0.5 * np.linalg.norm(np.cross(c - a, d - b), axis=1).sum())


def _edges(zone) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return each edge of the triangles once, and how many triangles have it."""
    t = np.asarray(zone.node_map)
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)


def _on_box(xyz: npt.NDArray[np.float64], lo: float, hi: float) -> npt.NDArray:
    return (np.isclose(xyz, lo) | np.isclose(xyz, hi)).any(axis=1)


def _assert_closed(zone, lo: float = 0.0, hi: float = 1.0) -> None:
    """Check every edge is two triangles', but on the box, run both ways."""
    xyz = _xyz(zone)
    edges, counts = _edges(zone)
    assert counts.max() <= 2
    single = edges[counts == 1]
    assert _on_box(xyz[single[:, 0]], lo, hi).all()
    assert _on_box(xyz[single[:, 1]], lo, hi).all()
    t = np.asarray(zone.node_map)
    directed = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    _, twice = np.unique(directed, axis=0, return_counts=True)
    assert (twice == 1).all()  # neighbors run a shared edge opposite ways


def _assert_plane(zone, level: float) -> None:
    """Check the points are on the plane of *level*, and ``f`` is *level*."""
    xyz = _xyz(zone)
    np.testing.assert_allclose(_linear(*xyz.T), level, atol=1e-12)
    np.testing.assert_allclose(np.ravel(zone["f"]), level, atol=1e-12)


def _facets(zone) -> list[tuple[tuple[float, ...], ...]]:
    """Return the triangles by their points, each from its least, turn kept."""
    xyz = _xyz(zone).round(12)
    out = []
    for triangle in np.asarray(zone.node_map):
        rows = [tuple(xyz[k].tolist()) for k in triangle]
        start = rows.index(min(rows))
        out.append(tuple(rows[start:] + rows[:start]))
    return sorted(out)


def _normals(zone) -> npt.NDArray[np.float64]:
    xyz = _xyz(zone)
    t = np.asarray(zone.node_map)
    a, b, c = (xyz[t[:, k]] for k in range(3))
    return np.cross(b - a, c - a)


U_X = np.array([0.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0, 0.0])
U_Y = np.array([0.0, 0.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0])

# Values at the U's nodes that a segment between two crossings would take
# across the notch: the bottom below, or the inner corners above
U_VALUES = {
    "bottom": [-3.0, -3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    "corners": [-1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0],
    "across": [-3.0, -1.0, -3.0, -3.0, 1.0, 3.0, 3.0, 3.0],
}


def _in_notch(points: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    """Return which points ``(x, y)`` are inside the U's notch, off its edges."""
    x, y = points[..., 0], points[..., 1]
    return (x > 1.0 + 1e-9) & (x < 2.0 - 1e-9) & (y > 1.0 + 1e-9)


def _prism(x, y, v=None, copies: int = 1) -> Dataset:
    """Return a polygon of points ``x``, ``y`` raised to a unit-high polyhedron.

    Its ``f`` is ``z``, ``g`` is ``y``, ``v`` is *v* at each node of the
    polygon, on both its faces. *copies* side by side along ``x`` are as many
    cells of one zone.
    """
    m = len(x)
    v = np.zeros(m) if v is None else np.asarray(v, dtype=float)
    lx, ly = x - x[0], y - y[0]  # from its first point: far ones would cancel
    if 0.5 * (lx * np.roll(ly, -1) - np.roll(lx, -1) * ly).sum() < 0.0:
        x, y, v = x[::-1], y[::-1], v[::-1]  # counterclockwise
    z = np.r_[np.zeros(m), np.ones(m)]
    faces = [list(range(m))[::-1], [m + k for k in range(m)]]
    faces += [[k, (k + 1) % m, m + (k + 1) % m, m + k] for k in range(m)]
    step = float(np.ptp(x)) + 1.0
    nodes = [[2 * m * c + n for n in face] for c in range(copies) for face in faces]
    ds = Dataset()
    ds.create_poly_zone(
        zone_type="FEPOLYHEDRON",
        data={
            "x": np.concatenate([np.r_[x, x] + c * step for c in range(copies)]),
            "y": np.tile(np.r_[y, y], copies),
            "z": np.tile(z, copies),
            "f": np.tile(z, copies),
            "g": np.tile(np.r_[y, y], copies),
            "v": np.tile(np.r_[v, v], copies),
        },
        face_nodes=np.concatenate(nodes),
        face_node_counts=[len(f) for f in nodes],
        face_left_elements=np.repeat(np.arange(copies), len(faces)),
        face_right_elements=np.full(len(nodes), -1),
    )
    ds.set_grid("x", "y", "z")
    assert not ds.validate(raise_errors=False)
    return ds


def _as_polyhedra(ds: Dataset) -> Dataset:
    """Return the bricks of the first zone of *ds* as a FEPOLYHEDRON zone."""
    fe = ds.to_fe()
    zone = fe.zones[0]
    cells = np.asarray(zone.node_map)
    outward = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [3, 7, 6, 2], [0, 4, 7, 3]]
    outward.append([1, 2, 6, 5])
    faces = cells[:, outward].reshape(-1, 4)
    owner = np.repeat(np.arange(len(cells)), len(outward))
    _, first, inverse = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_inverse=True
    )
    inverse = np.ravel(inverse)
    right = np.full(len(first), -1)
    second = np.ones(len(faces), dtype=bool)
    second[first] = False
    right[inverse[second]] = owner[second]
    out = Dataset()
    out.create_poly_zone(
        zone_type="FEPOLYHEDRON",
        data={name: np.ravel(zone[name]) for name in fe.variable_names},
        face_nodes=faces[first].ravel(),
        face_node_counts=np.full(len(first), 4),
        face_left_elements=owner[first],
        face_right_elements=right,
    )
    out.set_grid("x", "y", "z")
    return out


# ======================================================================================
# Surfaces
# ======================================================================================


class TestSurfaces:
    """Isosurfaces of volumes: where, which way, and what they are made of."""

    @pytest.mark.parametrize("warp", [False, True])
    def test_plane_of_linear_field(self, warp: bool) -> None:
        """A linear field's isosurface is the slice by its plane: points and area.

        Demonstrates:
        - FE zones give FETRIANGLE zones, rings of five or six points fanned
        - The area is that of the slice of quadrilaterals
        """
        ds = _block(warp=warp).to_fe()
        (iso,) = ds.isosurface("f", 0.4).zones
        assert iso.zone_type is ZoneType.FETRIANGLE
        _assert_plane(iso, 0.4)
        (cut,) = ds.slice(plane=_plane(0.4)).zones
        assert _triangle_area(iso) == pytest.approx(_quad_area(cut), rel=1e-12)

    def test_ordered(self) -> None:
        """An ordered block each of whose I lines crosses the value once stays ordered.

        Demonstrates:
        - The surface is an ordered zone of J and K, as the slice by the plane
        """
        ds = _block()
        (iso,) = ds.isosurface("f", 0.7).zones
        (cut,) = ds.slice(plane=_plane(0.7)).zones
        assert iso.zone_type is ZoneType.ORDERED
        assert iso.dimensions == cut.dimensions
        np.testing.assert_allclose(_xyz(iso), _xyz(cut), atol=1e-12)

    @pytest.mark.parametrize("dimension", [2, 3])
    def test_ordered_saddle(self, dimension: int) -> None:
        """Lines crossing the value from either side give the FE zone's surface.

        Demonstrates:
        - A block is cut ordered only when its lines all cross the same way;
          otherwise a face between them, its nodes above and below in turn,
          is cut as the cells cut one by one cut it
        """
        g = np.array([0.0, 1.0])
        grids = np.meshgrid(*[g] * dimension, indexing="ij")
        ds = Dataset()
        data = dict(zip("xyz", grids, strict=False))
        data["f"] = (2.0 * grids[0] - 1.0) * (2.0 * grids[1] - 1.0)
        ds.create_ordered_zone(data=data)
        ds.set_grid(*"xyz"[:dimension])
        (iso,) = ds.isosurface("f", -0.25).zones
        (fe,) = ds.to_fe().isosurface("f", -0.25).zones
        assert iso.zone_type is fe.zone_type
        assert iso.num_elements == fe.num_elements == 2 ** (dimension - 1)
        names = "xyz"[:dimension]
        np.testing.assert_array_equal(_xyz(iso, names), _xyz(fe, names))
        np.testing.assert_array_equal(np.asarray(iso.node_map), fe.node_map)

    @pytest.mark.parametrize("level", [-0.4, -0.5])
    @pytest.mark.parametrize("fe", [False, True])
    def test_facing_at_nodes(self, level: float, fe: bool) -> None:
        """Joined ordered blocks face the way the field grows, at nodes too.

        Demonstrates:
        - A point at a node keeps the way of the edge it was cut on: at -0.5,
          a layer of nodes, the triangles face -x as at -0.4
        """
        ds = Dataset()
        g = np.array([0.0, 1.0])
        for y0 in (0.0, 1.0):
            x, y, z = np.meshgrid([0.0, 0.5, 1.0], g + y0, g, indexing="ij")
            ds.create_ordered_zone(data={"x": x, "y": y, "z": z, "f": -x})
        ds.set_grid("x", "y", "z")
        ds = ds.to_fe() if fe else ds
        (iso,) = ds.isosurface("f", level, group="all").zones
        normals = _normals(iso)
        assert (normals[:, 0] < 0.0).all()
        np.testing.assert_allclose(normals[:, 1:], 0.0, atol=1e-15)

    def test_sphere(self) -> None:
        """A sphere is closed, faces outward, and holds the value exactly.

        Demonstrates:
        - Each triangle runs counterclockwise about the way ``r`` grows
        - Interpolated ``r`` is the value to roundoff
        """
        (iso,) = _ball(21).isosurface("r", 0.6).zones
        edges, counts = _edges(iso)
        assert (counts == 2).all()
        assert iso.num_nodes - len(edges) + iso.num_elements == 2  # a sphere
        xyz = _xyz(iso)
        t = np.asarray(iso.node_map)
        a, b, c = (xyz[t[:, k]] for k in range(3))
        outward = np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c)
        assert (outward > 0.0).all()
        np.testing.assert_allclose(iso["r"], 0.6, rtol=1e-14)
        assert _triangle_area(iso) == pytest.approx(4.0 * np.pi * 0.36, rel=0.01)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_saddles_closed(self, seed: int) -> None:
        """A random field, saddles on faces and in cells, gives a closed surface.

        Demonstrates:
        - A face crossed four times is cut the same from both its cells
        - Ordered and FE zones give the same surface
        """
        ds = _random(seed=seed)
        (iso,) = ds.isosurface("v", 0.1).zones
        _assert_closed(iso)
        (fe,) = ds.to_fe().isosurface("v", 0.1).zones
        np.testing.assert_array_equal(np.asarray(iso.node_map), fe.node_map)
        np.testing.assert_allclose(_xyz(iso), _xyz(fe))

    @pytest.mark.parametrize("level", [0.0, 1.0])
    def test_nodes_at_value(self, level: float) -> None:
        """Nodes exactly at the value close the surface: no holes, no repeats.

        Demonstrates:
        - A node at the value counts as above it, the surface just below it
        - Triangles never repeat a point, and only the box leaves edges open
        """

        def integers(rng, n):
            return np.round(rng.uniform(-1.5, 1.5, (n, n, n)))

        (iso,) = _random(12, values=integers).isosurface("v", level).zones
        t = np.asarray(iso.node_map)
        assert (np.diff(np.sort(t, axis=1), axis=1) > 0).all()
        xyz = _xyz(iso)
        edges, counts = _edges(iso)
        single = edges[counts == 1]
        assert _on_box(xyz[single.ravel()], 0.0, 1.0).all()
        np.testing.assert_allclose(iso["v"], level, atol=1e-15)

    def test_plane_through_nodes(self) -> None:
        """A value at a layer of nodes gives that layer once, the cells below it cut.

        Demonstrates:
        - The cells above, their nodes all at or above the value, are not cut
        """
        ds = _block(6, warp=False, g=lambda x, y, z: x).to_fe()
        (iso,) = ds.isosurface("g", 0.6).zones
        np.testing.assert_allclose(_xyz(iso)[:, 0], 0.6, atol=1e-15)
        assert _triangle_area(iso) == pytest.approx(1.0)
        _, counts = _edges(iso)
        assert counts.max() == 2

    @pytest.mark.parametrize("fe", [False, True])
    def test_ridge_at_value(self, fe: bool) -> None:
        """A layer at the value between cells below it is two sheets, facing apart.

        Demonstrates:
        - Each sheet is cut from the cells on its side and faces away from them,
          though all its points are at nodes
        """
        g = np.linspace(0.0, 1.0, 3)
        x, y, z = np.meshgrid(g, g[:2], g[:2], indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            data={
                "x": x,
                "y": y,
                "z": z,
                "v": -2.0 * abs(x - 0.5),
                "side": np.array([-1.0, 1.0]).reshape(2, 1, 1),  # of the cells
            },
            locations={"side": "cell_centered"},
        )
        ds.set_grid("x", "y", "z")
        ds = ds.to_fe() if fe else ds
        (iso,) = ds.isosurface("v", 0.0).zones
        xyz = _xyz(iso)
        np.testing.assert_array_equal(xyz[:, 0], 0.5)
        t = np.asarray(iso.node_map)
        a, b, c = (xyz[t[:, k]] for k in range(3))
        normal = np.sign(np.cross(b - a, c - a)[:, 0])
        np.testing.assert_array_equal(normal, -np.asarray(iso["side"]))
        assert sorted(normal.tolist()) == [-1.0, -1.0, 1.0, 1.0]

    @pytest.mark.parametrize("group", ["zone", "all", "region"])
    def test_ridge_grouped(self, group: str) -> None:
        """A zone far away changes neither sheet of a ridge, nor its values.

        Demonstrates:
        - Joining zones drops only a cell repeating one of another zone and
          facing the same way: the two sheets of one zone are not repeats
        """
        g = np.linspace(0.0, 1.0, 3)
        ds = Dataset()
        for shift in (0.0, 5.0):
            x, y, z = np.meshgrid(g + shift, g[:2], g[:2], indexing="ij")
            ds.create_ordered_zone(
                data={
                    "x": x,
                    "y": y,
                    "z": z,
                    "v": -2.0 * abs(x - shift - 0.5),
                    "side": np.array([-1.0, 1.0]).reshape(2, 1, 1),
                },
                locations={"side": "cell_centered"},
            )
        ds.set_grid("x", "y", "z")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = ds.isosurface("v", 0.0, group=group)
        assert sum(z.num_elements for z in out.zones) == 8
        for zone in out.zones:
            normal = np.sign(_normals(zone)[:, 0])
            np.testing.assert_array_equal(normal, -np.asarray(zone["side"]))
        sides = np.concatenate([np.asarray(z["side"]) for z in out.zones])
        assert sorted(sides.tolist()) == [-1.0] * 4 + [1.0] * 4

    @pytest.mark.parametrize("level", [0.0, 1.0])
    @pytest.mark.parametrize("fe", [False, True])
    def test_nodes_at_value_joined(self, level: float, fe: bool) -> None:
        """Blocks meeting at a face of nodes at the value give one block's surface.

        Demonstrates:
        - Every triangle, and the way it faces, is the whole block's: sheets
          along the face between the blocks are neither lost nor repeated
        """

        def integers(rng, n):
            return np.round(rng.uniform(-1.5, 1.5, (n, n, n)))

        n = 12
        whole = _random(n, seed=3, values=integers)
        x, y, z, v = (np.asarray(whole.zones[0][k]) for k in "xyzv")
        split = Dataset()
        for lo, hi in ((0, 7), (6, n)):
            split.create_ordered_zone(
                data={"x": x[lo:hi], "y": y[lo:hi], "z": z[lo:hi], "v": v[lo:hi]}
            )
        split.set_grid("x", "y", "z")
        if fe:
            whole, split = whole.to_fe(), split.to_fe()
        assert (v[6] == level).any()
        (one,) = whole.isosurface("v", level).zones
        (two,) = split.isosurface("v", level, group="all").zones
        assert _facets(one) == _facets(two)

    def test_value_outside(self) -> None:
        """A value no node reaches, or only the lowest nodes, gives no zone."""
        ds = _block()
        f = np.asarray(ds.zones[0]["f"])
        assert not ds.isosurface("f", f.max() + 1.0).zones
        assert not ds.isosurface("f", float(f.min())).zones

    def test_not_finite(self) -> None:
        """Cells with a node not finite are not cut, the rest are.

        Demonstrates:
        - NaN blanks: no surface within the blanked cells, every value finite
        """
        x, y, z = _grid(11, -1.0, 1.0, warp=False)
        r = np.sqrt(x**2 + y**2 + z**2)
        r[x > 0.5] = np.nan
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z, "r": r})
        ds.set_grid("x", "y", "z")
        (iso,) = ds.isosurface("r", 0.7).zones
        assert np.isfinite(_xyz(iso)).all()
        assert _xyz(iso)[:, 0].max() <= 0.4 + 1e-12  # cells reaching x 0.6 not cut
        np.testing.assert_allclose(iso["r"], 0.7, rtol=1e-14)

    def test_cell_centered(self) -> None:
        """A cell-centered variable is cut as its average at the nodes.

        Demonstrates:
        - The surface is that of ``as_nodal()``; cells keep their own values
        """
        ds = _block(warp=False).to_fe()
        zone = ds.zones[0]
        cells = np.asarray(zone["f"].as_cell_centered()) ** 2
        zone["c"] = cells
        nodal = np.asarray(zone["c"].as_nodal())
        zone["n"] = nodal
        level = float(np.median(nodal)) + 1e-3
        (by_cell,) = ds.isosurface("c", level).zones
        (by_node,) = ds.isosurface("n", level).zones
        np.testing.assert_allclose(_xyz(by_cell), _xyz(by_node))
        assert (
            by_cell.variables["c"].value_location is tecio.ValueLocation.CELL_CENTERED
        )
        assert set(np.unique(by_cell["c"])) <= set(cells.ravel())


# ======================================================================================
# Zone types
# ======================================================================================


def _femixed(builder: Callable, *args) -> Dataset:
    *coords, shapes, maps = builder(*args)
    ds = Dataset()
    ds.create_femixed_zone(
        data={**dict(zip("xyz", coords, strict=True)), "f": _linear(*coords)},
        cell_shapes=shapes,
        node_maps=maps,
    )
    ds.set_grid("x", "y", "z")
    return ds


def _polyhedra(builder: Callable) -> Dataset:
    x, y, z, nodes, counts, left, right = builder()
    ds = Dataset()
    ds.create_poly_zone(
        zone_type="FEPOLYHEDRON",
        data={"x": x, "y": y, "z": z, "f": _linear(x, y, z)},
        face_nodes=nodes,
        face_node_counts=counts,
        face_left_elements=left,
        face_right_elements=right,
    )
    ds.set_grid("x", "y", "z")
    return ds


class TestZoneTypes:
    """Every kind of volume gives the plane of a linear field, as triangles."""

    @pytest.mark.parametrize(
        ("make", "level"),
        [
            (lambda: _femixed(create_femixed_volume), 0.55),
            (lambda: _femixed(create_femixed_block, 4), 1.3),
            (lambda: _polyhedra(create_polyhedron_cube_pair), 0.3),
            (lambda: _polyhedra(create_polyhedron_mixed_faces), 6.0),
            (lambda: _block(5).to_fe().to_fe(), 0.25),
        ],
        ids=["femixed", "femixed-block", "polyhedra", "polyhedra-mixed", "brick"],
    )
    def test_linear(self, make: Callable, level: float) -> None:
        """The triangles hold the value, and cover the slice by the plane.

        The values are off the nodes: at a node the two differ, a node on a
        plane being on it and a node at a value above it.
        """
        ds = make()
        assert not np.isin(level, np.asarray(ds.zones[0]["f"]))
        (iso,) = ds.isosurface("f", level).zones
        assert iso.zone_type is ZoneType.FETRIANGLE
        _assert_plane(iso, level)
        (cut,) = ds.slice(plane=_plane(level)).zones
        if cut.zone_type is ZoneType.FEQUADRILATERAL:
            assert _triangle_area(iso) == pytest.approx(_quad_area(cut))

    @pytest.mark.parametrize(
        ("x", "y", "area"),
        [
            ([0.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0, 0.0], [0, 0, 2, 2, 1, 1, 2, 2], 5.0),
            ([-1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 3.5], 2.5),
        ],
        ids=["u", "arrowhead"],
    )
    @pytest.mark.parametrize("shift", [0.0, 3e8])
    def test_concave_polyhedra(self, x, y, area: float, shift: float) -> None:
        """A concave cell's surface covers its section, and only it.

        Demonstrates:
        - A ring not winding once about its middle is cut into triangles of
          its own points, a quadrilateral across the diagonal inside it
        - The same far from the origin: a ring's normal is taken from its own
          first point
        """
        ds = _prism(
            np.asarray(x, dtype=float) + shift, np.asarray(y, dtype=float) + shift
        )
        (iso,) = ds.isosurface("f", 0.5).zones
        assert _triangle_area(iso) == pytest.approx(area, rel=1e-6)
        assert (_normals(iso)[:, 2] > 0.0).all()

    @pytest.mark.parametrize("shift", [0.0, 3e8])
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_concave_faces(self, sign: float, shift: float) -> None:
        """A U cut across both arms is two pieces of one cell, the arms' sections.

        Demonstrates:
        - A concave face crossed four times is cut through triangles of its
          nodes, so its contour stays inside it, the arms above the value or
          below it, and as far from the origin
        """
        ds = _prism(U_X + shift, U_Y + shift)
        ds.zones[0]["g"] = sign * (np.asarray(ds.zones[0]["g"]) - shift)
        (iso,) = ds.isosurface("g", sign * 1.5).zones
        assert _triangle_area(iso) == pytest.approx(2.0, rel=1e-6)
        x = _xyz(iso)[:, 0] - shift
        arm = (x >= 2.0)[np.asarray(iso.node_map)]
        assert (arm.all(axis=1) | ~arm.any(axis=1)).all()  # each in one arm
        assert (x <= 1.0).any() and (x >= 2.0).any()
        np.testing.assert_allclose(iso["g"], sign * 1.5, atol=1e-6)

    @pytest.mark.parametrize("shift", [0.0, 3e8])
    @pytest.mark.parametrize("values", list(U_VALUES), ids=list(U_VALUES))
    def test_concave_faces_curved(self, values: str, shift: float) -> None:
        """A concave face whose contour must bend round its notch stays inside it.

        Demonstrates:
        - The face is cut into triangles of its nodes, and the contour runs
          through points on their diagonals: no triangle reaches the notch
        - The cell is concave: its ring, bent round the notch, is cut into
          triangles of its points inside the cell, not fanned about its middle
        """
        ds = _prism(U_X + shift, U_Y + shift, U_VALUES[values])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (iso,) = ds.isosurface("v", 0.0).zones
        xyz = _xyz(iso) - [shift, shift, 0.0]
        corners = xyz[np.asarray(iso.node_map)]
        weights = np.array([(p, q, 4 - p - q) for p in range(5) for q in range(5 - p)])
        spread = np.einsum("sk,tkd->tsd", weights / 4.0, corners)  # over each
        assert not _in_notch(spread).any()
        np.testing.assert_allclose(iso["v"], 0.0, atol=1e-15)
        _, counts = _edges(iso)
        assert counts.max() <= 2

    @pytest.mark.parametrize("values", ["section", *U_VALUES])
    def test_concave_warped(self, values: str) -> None:
        """A concave cell with warped faces is cut inside it, none left out.

        Demonstrates:
        - How far its faces' nodes are off their planes is how far a triangle
          may be off its faces: they have no one surface, and a side of a
          triangle along a warped face runs off its triangles
        """
        field, level = ("f", 0.5) if values == "section" else ("v", 0.0)
        ds = _prism(U_X, U_Y, U_VALUES.get(values))
        moved = np.random.default_rng(0)
        for name in "xyz":
            coord = np.asarray(ds.zones[0][name])
            ds.zones[0][name] = coord + moved.uniform(-1e-4, 1e-4, coord.shape)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (iso,) = ds.isosurface(field, level).zones
        assert iso.num_elements >= 4
        corners = _xyz(iso)[np.asarray(iso.node_map)]
        weights = np.array([(p, q, 4 - p - q) for p in range(5) for q in range(5 - p)])
        spread = np.einsum("sk,tkd->tsd", weights / 4.0, corners)
        x, y = spread[..., 0], spread[..., 1]  # in the notch by more than moved
        assert not ((np.abs(x - 1.5) < 0.5 - 2e-4) & (y > 1.0 + 2e-4)).any()

    @pytest.mark.parametrize("shift", [0.0, 3e8])
    @pytest.mark.parametrize("off", [-1, 0, 1], ids=["below", "at", "above"])
    def test_concave_level_near_nodes(self, off: int, shift: float) -> None:
        """A value a rounding off nodes cuts the cell as the value at them does.

        At the notch's floor or a rounding below it the U is cut whole, a
        rounding above it across its two arms.

        Demonstrates:
        - Points next to each other in a ring, apart by a rounding of their
          own coordinates, are one: no sliver left to triangulate, so the
          ring is not left out
        """
        level = {-1: np.nextafter(1.0, 0.0), 0: 1.0, 1: np.nextafter(1.0, 2.0)}[off]
        ds = _prism(U_X + shift, U_Y + shift)
        ds.zones[0]["g"] = np.asarray(ds.zones[0]["g"]) - shift
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (iso,) = ds.isosurface("g", level).zones
        area = 2.0 if off > 0 else 3.0
        assert _triangle_area(iso) == pytest.approx(area, rel=1e-6)

    def test_concave_subdivided(self) -> None:
        """A U whose sides are cut in three is cut across its arms as the U is.

        Demonstrates:
        - Points a rounding apart merge, and a ring whose ears are all too
          small to be triangles is searched, not an error
        """

        def subdivide(x):
            return np.linspace(x, np.roll(x, -1), 3, endpoint=False).T.ravel()

        ds = _prism(subdivide(U_X), subdivide(U_Y))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (iso,) = ds.isosurface("g", 4.0 / 3.0).zones
        assert _triangle_area(iso) == pytest.approx(2.0, rel=1e-6)
        surface = _cut._surface(np.eye(3)[None], np.full((1, 3), 1e-9))
        assert not _cut._contained(np.zeros((0, 3, 3)), surface).size

    @pytest.mark.parametrize("offset", [0.0, 1e6])
    def test_layers_far_in_another_coordinate(self, offset: float) -> None:
        """Thin layers stay apart, however far off the origin in another coordinate.

        Demonstrates:
        - Points merge only within a rounding of each coordinate on its own,
          and only on edges with a node in common
        """
        x, y, z = np.meshgrid(
            [offset, offset + 1.0],
            np.linspace(0.0, 1e-6, 101),
            [0.0, 1.0],
            indexing="ij",
        )
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z})
        ds.set_grid("x", "y", "z")
        (iso,) = ds.to_fe().isosurface("z", 0.5).zones
        assert iso.num_elements == 200
        assert _triangle_area(iso) == pytest.approx(1e-6, rel=1e-6)

    @pytest.mark.parametrize("thin", ["y", "yz"])
    @pytest.mark.parametrize("base", [0.0, 2.0**20])
    def test_tetrahedron_points_apart(self, base: float, thin: str) -> None:
        """Points close to each other but not to a node they share stay apart.

        Demonstrates:
        - Halfway along two edges with a node in common, 64 roundings apart,
          is two points: a point merges into another only if both are within
          a rounding of their common node, and near it along both edges
        - So also with the node a rounding from both points in every
          coordinate, the tetrahedron thin in two of them
        """
        d = 2.0**-25
        z = base + np.array([0.0, 0.0, 0.0, d]) if thin == "yz" else np.eye(4)[3]
        ds = Dataset()
        ds.create_fe_zone(
            zone_type="FETETRAHEDRON",
            node_map=np.array([[0, 1, 2, 3]]),
            data={
                "x": np.array([0.0, 1.0, 0.0, 0.0]),
                "y": base + np.array([0.0, 0.0, d, 0.0]),
                "z": z,
                "f": np.array([0.0, 0.0, 0.0, 1.0]),
            },
        )
        ds.set_grid("x", "y", "z")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (iso,) = ds.isosurface("f", 0.5).zones
        assert iso.num_elements == 1
        assert _triangle_area(iso) == pytest.approx(d / 8.0, rel=1e-9)

    @pytest.mark.parametrize("thin", ["y", "yz"])
    @pytest.mark.parametrize("roundings", [16, 64])
    @pytest.mark.parametrize("base", [2.0**20, 3e8])
    def test_layers_as_tetrahedra(self, base: float, roundings: int, thin: str) -> None:
        """Thin layers of tetrahedra are cut whole, as the bricks they split.

        Demonstrates:
        - Each brick in six tetrahedra about its diagonal: their points on
          the cut, halfway along edges a few roundings apart, stay apart,
          also with the layers thin across the cut too
        """
        step = roundings * float(np.spacing(base))
        heights = base + np.array([0.0, step]) if thin == "yz" else [0.0, 1.0]
        x, y, z = np.meshgrid(
            [base, base + 1.0], base + step * np.arange(11), heights, indexing="ij"
        )
        f = np.broadcast_to([0.0, 1.0], x.shape).copy()
        bricks = Dataset()
        bricks.create_ordered_zone(data={"x": x, "y": y, "z": z, "f": f})
        bricks.set_grid("x", "y", "z")
        zone = bricks.to_fe().zones[0]
        cells = np.asarray(zone.node_map)
        kuhn = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6)]
        kuhn.append((0, 5, 1, 6))
        ds = Dataset()
        ds.create_fe_zone(
            zone_type="FETETRAHEDRON",
            node_map=np.concatenate([cells[:, list(k)] for k in kuhn]),
            data={name: np.asarray(zone[name]) for name in ("x", "y", "z", "f")},
        )
        ds.set_grid("x", "y", "z")
        for cut in (bricks.to_fe(), ds):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                (iso,) = cut.isosurface("f", 0.5).zones
            xyz = _xyz(iso) - [base, base, base if thin == "yz" else 0.0]
            corners = xyz[np.asarray(iso.node_map)]
            twice = np.cross(
                corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
            )
            area = 0.5 * np.linalg.norm(twice, axis=1).sum()
            assert area == pytest.approx(10 * step, rel=1e-9)

    @pytest.mark.parametrize("node", [9, 12])
    def test_concave_other_cell_moved(self, node: int) -> None:
        """Moving a cell away changes nothing of another cell's surface.

        Two U prisms, the field cutting the first alone, its node raised so
        its faces are warped: the second moved or stretched along any
        coordinate leaves the first's triangles exactly as they were.

        Demonstrates:
        - A concave face is cut in the frame of its own cells, not of the
          zone: the cut of a face is of it and its cells alone
        """
        ds = _prism(U_X, U_Y, U_VALUES["corners"], copies=2)
        zone = ds.zones[0]
        zone["v"][16:] = 1.0
        zone["z"][node] += 0.05

        def surface() -> tuple[int, float]:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                (iso,) = ds.isosurface("v", 0.0).zones
            return iso.num_elements, _triangle_area(iso)

        def triangles() -> npt.NDArray[np.float64]:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                (iso,) = ds.isosurface("v", 0.0).zones
            return np.sort(_xyz(iso)[np.asarray(iso.node_map)].reshape(-1, 9), axis=0)

        count, area = surface()
        first = triangles()
        assert count == 10
        original = {name: np.asarray(zone[name]).copy() for name in "xyz"}
        for name in "xyz":
            for change in ("+100", "+1e8", "*1e-6", "*1e4"):
                values = original[name].copy()
                amount = float(change[1:])
                if change[0] == "+":
                    values[16:] += amount
                else:
                    values[16:] *= amount
                zone[name] = values
                np.testing.assert_array_equal(triangles(), first)
                zone[name] = original[name]
        zone["x"][16:] += 100.0
        assert surface() == (count, pytest.approx(area, rel=1e-12))

    @pytest.mark.parametrize("change", ["raised", "far"])
    def test_concave_unsure_one_way(self, change: str) -> None:
        """A coordinate unsure for a face's warp, or its rounding, loosens no other.

        One node of the U raised, or the U far from the origin in its height,
        is unsure in height alone: the walls of its notch are not, and no
        triangle enters it.

        Demonstrates:
        - How far a triangle may be off a face, for the face's warp or for
          rounding, is taken along the direction measured, from the tolerance
          of each coordinate, and of that face alone
        """
        ds = _prism(U_X, U_Y, U_VALUES["corners"])
        z = np.asarray(ds.zones[0]["z"], dtype=np.float64).copy()
        if change == "raised":
            z[12] += 0.05
        else:
            z = 2.0**20 + z * 2.0**-23
        ds.zones[0]["z"] = z
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (iso,) = ds.isosurface("v", 0.0).zones
        corners = _xyz(iso)[np.asarray(iso.node_map)]
        weights = np.array([(p, q, 4 - p - q) for p in range(5) for q in range(5 - p)])
        spread = np.einsum("sk,tkd->tsd", weights / 4.0, corners)
        assert not _in_notch(spread[..., :2]).any()

    @pytest.mark.parametrize("scale", [1e-4, 2.0**-23])
    @pytest.mark.parametrize("axis", [0, 1])
    def test_concave_warped_scaled(self, axis: int, scale: float) -> None:
        """A warped concave cell squeezed along one coordinate is cut as before.

        Demonstrates:
        - Its faces are cut, and how far they are warped found, in the zone's
          and the cell's frames, each coordinate by its extent: a face thin
          one way does not lean that way, nor fold over the notch
        """
        name = "xy"[axis]

        def cut(squeeze: float) -> tuple[int, list]:
            ds = _prism(U_X, U_Y, U_VALUES["bottom"])
            z = np.asarray(ds.zones[0]["z"], dtype=np.float64).copy()
            z[4] += 0.05
            ds.zones[0]["z"] = z
            ds.zones[0][name] = np.asarray(ds.zones[0][name]) * squeeze
            faces = []
            real = _cut._inside_triangles

            def spy(corners, boundary, warp=None):
                faces.append(boundary)
                return real(corners, boundary, warp)

            with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
                patch.setattr(_cut, "_inside_triangles", spy)
                warnings.simplefilter("error")
                (iso,) = ds.isosurface("v", 0.0).zones
            return iso.num_elements, faces

        count, faces = cut(scale)
        assert count == cut(1.0)[0]
        assert faces
        for boundary in faces:
            middles = boundary.mean(axis=1)
            middles[:, axis] /= scale
            assert not _in_notch(middles[:, :2]).any()

    def test_concave_section_far_and_thin(self) -> None:
        """A section through a warped U, far off and thin along its height, is whole.

        Demonstrates:
        - Where a face's side crosses a triangle's plane is as unsure as the
          plane, along the side: a face's edge through a triangle's corner
          touches it there, not crosses it
        """
        ds = _prism(U_X, U_Y)
        x, y, z = (np.asarray(ds.zones[0][n], dtype=np.float64).copy() for n in "xyz")
        x[4] += 0.05  # an inner corner of the notch, below
        m = len(U_X)
        across = (x[:m] + x[m:]) / 2.0, (y[:m] + y[m:]) / 2.0  # the cut, flat
        whole = 0.5 * abs(
            np.dot(across[0], np.roll(across[1], -1))
            - np.dot(np.roll(across[0], -1), across[1])
        )
        ds.zones[0]["x"] = 2.0**20 + 1e-4 * z
        ds.zones[0]["y"] = 1e-4 * x
        ds.zones[0]["z"] = y
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (iso,) = ds.isosurface("f", 0.5).zones
        xyz = _xyz(iso)[:, 1:] * [1e4, 1.0]
        a, b, c = (xyz[np.asarray(iso.node_map)[:, k]] for k in range(3))
        twice = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
        assert 0.5 * np.abs(twice).sum() == pytest.approx(whole, rel=1e-6)

    @pytest.mark.parametrize("off", [1e-8, 1e-6])
    @pytest.mark.parametrize("shift", [0.0, 3e8])
    @pytest.mark.parametrize("thin", [1e-4, 1e-10])
    def test_concave_thin(self, thin: float, shift: float, off: float) -> None:
        """A thin concave cell is cut whole, its small triangles kept.

        Demonstrates:
        - A triangle is flat only if its height is within a rounding of its
          points along its normal, not small beside the cell
        - Far off, points a level *off* a node's value puts within a rounding
          of it, on edges many roundings long, merge whatever their weights
        """
        ds = _prism(U_X + shift, U_Y + shift)
        ds.zones[0]["z"] = np.asarray(ds.zones[0]["z"]) * thin
        ds.zones[0]["g"] = np.asarray(ds.zones[0]["g"]) - shift
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (iso,) = ds.isosurface("g", 1.0 - off).zones
        assert _triangle_area(iso) == pytest.approx(3.0 * thin, rel=1e-6)

    def test_concave_thin_warped(self) -> None:
        """A thin concave cell with warped walls is still cut inside it.

        Demonstrates:
        - How far its faces are off their planes counts along each coordinate,
          against the cell's extent in it: walls warped across x do not loosen
          the test across the thin y, nor so let a triangle into the notch
        """
        ds = _prism(U_X, U_Y, U_VALUES["across"])
        ds.zones[0]["y"] = np.asarray(ds.zones[0]["y"]) * 1e-3
        x = np.asarray(ds.zones[0]["x"])
        ds.zones[0]["x"] = x + np.random.default_rng(0).uniform(-3e-4, 3e-4, x.shape)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (iso,) = ds.isosurface("v", 0.0).zones
        corners = _xyz(iso)[np.asarray(iso.node_map)]
        weights = np.array([(p, q, 4 - p - q) for p in range(5) for q in range(5 - p)])
        spread = np.einsum("sk,tkd->tsd", weights / 4.0, corners)
        x, y = spread[..., 0], spread[..., 1] / 1e-3
        depth = np.minimum(np.minimum(x - 1.0, 2.0 - x), y - 1.0)  # into the notch
        assert depth.max() <= 1e-3

    @pytest.mark.parametrize("node", [9, 12])
    @pytest.mark.parametrize("side", ["right", "left"])
    @pytest.mark.parametrize("refs", [(-2, -3), (-5, -9)], ids=["alias", "beyond"])
    def test_boundary_connections_ignored(
        self, side: str, refs: tuple, node: int
    ) -> None:
        """Faces joined to other zones are cut as if on the boundary.

        Two U prisms in one zone, the second cut, its *node* raised, the
        first far off: two faces of the first are joined to cells of another
        zone through boundary connections, the cell on either side of them.
        The second's surface is as it was.

        Demonstrates:
        - A face's cell of -2 or below, a boundary connection, is no cell of
          the zone: not -2 read as the last cell, nor an index past the end
        """

        def cut(joined: bool) -> tuple[int, float]:
            ds = _prism(U_X, U_Y, U_VALUES["corners"], copies=2)
            zone = ds.zones[0]
            zone["v"][:16] = 1.0  # the first prism above the level, far off
            zone["x"][:16] -= 100.0
            zone["z"][16 + node] += 0.05  # the second's faces warped
            if joined:
                counts = np.asarray(zone.face_node_counts)
                offsets = np.concatenate([[0], np.cumsum(counts)])
                nodes = np.asarray(zone.face_nodes).copy()
                left = np.asarray(zone.face_left_elements).copy()
                right = np.asarray(zone.face_right_elements).copy()
                for face, ref in zip((0, 1), refs, strict=True):
                    if side == "right":
                        right[face] = ref
                    else:  # the cell on the right: the face runs the other way
                        span = slice(offsets[face], offsets[face + 1])
                        nodes[span] = nodes[span][::-1]
                        left[face], right[face] = ref, left[face]
                links = -min(refs) - 1
                ds.zones[0].set_faces(
                    face_nodes=nodes,
                    face_node_counts=counts,
                    face_left_elements=left,
                    face_right_elements=right,
                    boundary_connection_counts=np.ones(links, dtype=np.int64),
                    boundary_connection_elements=np.zeros(links, dtype=np.int64),
                    boundary_connection_zones=np.zeros(links, dtype=np.int64),
                )
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                (iso,) = ds.isosurface("v", 0.0).zones
            return iso.num_elements, _triangle_area(iso)

        count, area = cut(False)
        assert count == 10
        assert cut(True) == (count, pytest.approx(area, rel=1e-12))

    @pytest.mark.parametrize("saved", [None, ".plt", ".dat"])
    def test_boundary_connections_between_zones(
        self, saved: str | None, tmp_path: Path
    ) -> None:
        """A cube joined to the cubes on either side by boundary connections.

        Three unit cubes in a row, each its own zone, the middle one last
        (a connection names a zone written before it), its faces toward the
        others joined to them: cut across, as written and read back, the
        middle cube gives its two triangles.

        Demonstrates:
        - Boundary connections, -2 and -3 on the right of faces of a zone of
          one cell, are no cells of it
        """
        one = _as_polyhedra(_random(2)).zones[0]
        counts = np.asarray(one.face_node_counts)
        nodes = np.asarray(one.face_nodes)
        right = np.asarray(one.face_right_elements).copy()
        x = np.asarray(one["x"])
        middle = x[nodes].reshape(len(counts), 4).mean(axis=1)
        right[np.argmin(middle)], right[np.argmax(middle)] = -2, -3
        ds = Dataset()
        for shift in (-1.0, 1.0, 0.0):
            joined = shift == 0.0
            ds.create_poly_zone(
                zone_type="FEPOLYHEDRON",
                data={
                    "x": x + shift,
                    "y": np.asarray(one["y"]),
                    "z": np.asarray(one["z"]),
                },
                face_nodes=nodes,
                face_node_counts=counts,
                face_left_elements=np.asarray(one.face_left_elements),
                face_right_elements=right if joined else one.face_right_elements,
                boundary_connection_counts=[1, 1] if joined else None,
                boundary_connection_elements=[0, 0] if joined else None,
                boundary_connection_zones=[0, 1] if joined else None,
            )
        ds.set_grid("x", "y", "z")
        if saved is not None:
            path = tmp_path / f"cubes{saved}"
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                ds.write(path)
            ds = Dataset(path)
            assert ds.zones[2].num_boundary_faces == 2
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (iso,) = ds.isosurface("z", 0.5, zones=[2]).zones
        assert iso.num_elements == 2
        assert _triangle_area(iso) == pytest.approx(1.0, rel=1e-12)

    def test_face_frames_of_some_faces(self) -> None:
        """The frame of a face is the box of its cells, from those cells alone.

        Demonstrates:
        - Frames are found for the faces asked for only, each from the faces
          of its own cells, the same as from the whole zone; none asked, none
          found
        """
        zone = _as_polyhedra(_random(6, jitter=0.4)).zones[0]
        nodes = np.asarray(zone.face_nodes, dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(zone.face_node_counts)])
        left = np.asarray(zone.face_left_elements, dtype=np.int64)
        right = np.asarray(zone.face_right_elements, dtype=np.int64)
        grid = [np.asarray(zone[name]) for name in "xyz"]
        points = np.column_stack(grid)
        rng = np.random.default_rng(0)
        for faces in (np.zeros(0, dtype=np.int64), rng.choice(len(left), 40)):
            origin, extent = _cut._face_frames(offsets, nodes, left, right, grid, faces)
            assert origin.shape == extent.shape == (len(faces), 3)
            for face, low, wide in zip(faces, origin, extent, strict=True):
                cells = {c for c in (left[face], right[face]) if c >= 0}
                mine = np.flatnonzero(
                    np.isin(left, list(cells)) | np.isin(right, list(cells))
                )
                corners = points[
                    np.concatenate([nodes[offsets[f] : offsets[f + 1]] for f in mine])
                ]
                expected = _cut._box_frame(corners.min(axis=0), corners.max(axis=0))
                np.testing.assert_array_equal(low, expected[0])
                np.testing.assert_array_equal(wide, expected[1])

    def test_concave_cells_many(self) -> None:
        """Many concave cells of one zone are each cut inside them, alike.

        Demonstrates:
        - Each cell's faces are found once, from a lookup of the zone's faces
        """
        values = U_VALUES["across"]
        (one,) = _prism(U_X, U_Y, values).isosurface("v", 0.0).zones
        (iso,) = _prism(U_X, U_Y, values, copies=40).isosurface("v", 0.0).zones
        assert iso.num_elements == 40 * one.num_elements
        corners = _xyz(iso)[np.asarray(iso.node_map)]
        weights = np.array([(p, q, 4 - p - q) for p in range(5) for q in range(5 - p)])
        spread = np.einsum("sk,tkd->tsd", weights / 4.0, corners)
        spread[..., 0] %= 4.0  # each copy back onto the first
        assert not _in_notch(spread).any()

    @staticmethod
    def _ring_and_boundary(count: int, monkeypatch) -> tuple:
        """Return the ring of a concave cell of *count* sides and the cell's faces.

        A regular polygon with one point pushed in, raised to a prism, cut
        half way up: one flat ring of *count* points.
        """
        angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
        x, y = np.cos(angle), np.sin(angle)
        x[0] = 0.3
        seen = []
        real = _cut._inside_triangles

        def spy(corners, boundary, warp=None):
            seen.append((corners, boundary))
            return real(corners, boundary, warp)

        with monkeypatch.context() as patch:
            patch.setattr(_cut, "_inside_triangles", spy)
            _prism(x, y).isosurface("f", 0.5)
        ((corners, boundary),) = seen
        assert len(corners) == count
        return corners, boundary, x, y

    @staticmethod
    def _inside_polygon(points, x, y) -> npt.NDArray[np.bool_]:
        """Return which points ``(n, 2)`` wind once about the polygon."""
        dx = x[None] - points[:, :1]
        dy = y[None] - points[:, 1:2]
        turn = np.arctan2(
            dx * np.roll(dy, -1, axis=1) - dy * np.roll(dx, -1, axis=1),
            dx * np.roll(dx, -1, axis=1) + dy * np.roll(dy, -1, axis=1),
        ).sum(axis=1)
        return np.abs(turn) > np.pi

    @pytest.mark.parametrize(
        ("count", "off"),
        [(100, ["projected"]), (12, ["projected", "clipped"])],
        ids=["clipped", "searched"],
    )
    def test_concave_ring_long(self, count: int, off: list[str], monkeypatch) -> None:
        """A long ring of a concave cell is cut inside it, with work bounded.

        Demonstrates:
        - Ears clipped inside the cell, one at a time, each looked at once,
          when the ring's projection cannot be clipped
        - Else the least area in all, for a small enough ring
        """
        corners, boundary, x, y = self._ring_and_boundary(count, monkeypatch)
        if "projected" in off:
            monkeypatch.setattr(_cut, "_ear_clip", lambda *_: None)
        if "clipped" in off:
            monkeypatch.setattr(_cut, "_clip_inside", lambda *_: None)
        triangles = _cut._inside_triangles(corners, boundary)
        assert triangles is not None and len(triangles) == count - 2
        weights = np.array([(p, q, 4 - p - q) for p in range(5) for q in range(5 - p)])
        spread = np.einsum("sk,tkd->tsd", weights / 4.0, corners[triangles])
        middle = corners[triangles].mean(axis=1, keepdims=True)
        spread += 1e-6 * (middle - spread)  # off the polygon's sides
        assert self._inside_polygon(spread.reshape(-1, 3), x, y).all()

    def test_concave_ring_too_long(self, monkeypatch) -> None:
        """A ring too long to search, with no ears clipped, is left out."""
        corners, boundary, _, _ = self._ring_and_boundary(100, monkeypatch)
        monkeypatch.setattr(_cut, "_ear_clip", lambda *_: None)
        monkeypatch.setattr(_cut, "_clip_inside", lambda *_: None)
        assert _cut._inside_triangles(corners, boundary) is None

    def test_concave_ring_left_out(self, monkeypatch) -> None:
        """A ring with no triangles inside its cell is left out, with a warning.

        Demonstrates:
        - Four points on the ends of the U's arms: every triangle of them has
          a side across the notch
        - The isosurface is left with a hole, said so, not with triangles
          outside the cell
        """
        _, boundary, _, _ = self._ring_and_boundary(8, monkeypatch)
        ds = _prism(U_X, U_Y)
        seen = []
        real = _cut._inside_triangles

        def spy(corners, boundary, warp=None):
            seen.append(boundary)
            return real(corners, boundary, warp)

        monkeypatch.setattr(_cut, "_inside_triangles", spy)
        ds.zones[0]["v"] = np.asarray(ds.zones[0]["x"]) - 1.5  # across the notch
        ds.isosurface("v", 0.0)
        across = np.array([
            [0.5, 2.0, 0.2],
            [2.5, 2.0, 0.2],
            [2.5, 2.0, 0.8],
            [0.5, 2.0, 0.8],
        ])
        assert real(across, seen[0]) is None
        monkeypatch.setattr(_cut, "_inside_triangles", lambda *_: None)
        with pytest.warns(UserWarning, match="could not be cut into triangles inside"):
            ds.isosurface("v", 0.0)

    @pytest.mark.parametrize("jitter", [0.0, 1e-6, 0.1])
    @pytest.mark.parametrize("seed", [0, 1])
    def test_polyhedra_as_bricks(self, seed: int, jitter: float) -> None:
        """Bricks given as polyhedra give the bricks' surface, saddles and all.

        Demonstrates:
        - A convex face crossed four times joins its nodes above the value, as
          a brick's face does, whatever its nodes are numbered
        - Warped faces do not make a cell concave: its own nodes off a face's
          plane are not beyond it, and none of the surface is left out
        """
        ds = _random(6, seed=seed, jitter=jitter)
        (bricks,) = ds.to_fe().isosurface("v", 0.1).zones
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (poly,) = _as_polyhedra(ds).isosurface("v", 0.1).zones
        assert _facets(poly) == _facets(bricks)

    def test_tetrahedra(self) -> None:
        """Tetrahedra give a triangle or a quadrilateral split in two per cell."""
        ds = _ball(9).to_fe()
        cells = np.asarray(ds.zones[0].node_map)
        # Six about the diagonal 0-6 of each brick: neighbors split a face alike
        tets = np.concatenate([
            cells[:, [0, a, b, 6]]
            for a, b in ((1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1))
        ])
        zone = ds.zones[0]
        tet = Dataset()
        tet.create_fe_zone(
            zone_type="FETETRAHEDRON",
            node_map=tets,
            data={n: np.asarray(zone[n]) for n in ("x", "y", "z", "r")},
        )
        tet.set_grid("x", "y", "z")
        (iso,) = tet.isosurface("r", 0.6).zones
        assert iso.num_elements <= 2 * len(tets)
        np.testing.assert_allclose(iso["r"], 0.6, rtol=1e-14)
        edges, counts = _edges(iso)
        assert (counts == 2).all()


# ======================================================================================
# Lines, groups and time
# ======================================================================================


def _disk(n: int = 30, fe: bool = False) -> Dataset:
    g = np.linspace(0.0, 1.0, n)
    x, y = np.meshgrid(g, g, indexing="ij")
    ds = Dataset()
    ds.create_ordered_zone(
        title="disk", data={"x": x, "y": y, "r": np.hypot(x - 0.5, y - 0.5)}
    )
    ds.set_grid("x", "y")
    return ds.to_fe() if fe else ds


class TestLines:
    """Surfaces give contour lines, lines give points."""

    @pytest.mark.parametrize("fe", [False, True])
    def test_circle(self, fe: bool) -> None:
        """A circle on a 2-D grid is one closed I-ordered line, its ends one point."""
        (line,) = _disk(fe=fe).isosurface("r", 0.3).zones
        assert line.zone_type is ZoneType.ORDERED
        xy = np.column_stack([np.ravel(line["x"]), np.ravel(line["y"])])
        np.testing.assert_array_equal(xy[0], xy[-1])
        np.testing.assert_allclose(line["r"], 0.3, rtol=1e-14)

    def test_surface_in_3d(self) -> None:
        """A surface named in a 3-D grid gives the line of the slice by the plane."""
        i, k = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 9), indexing="ij")
        x = (i + 0.1 * np.sin(3.0 * k))[:, None, :]
        z = (k**2 + 0.05 * i)[:, None, :]
        y = (0.02 * i * k)[:, None, :]
        ds = _block(4)
        ds.create_ordered_zone(
            title="wall", data={"x": x, "y": y, "z": z, "f": _linear(x, y, z)}
        )
        (line,) = ds.isosurface("f", 1.7, zones=["wall"]).zones
        (cut,) = ds.slice(plane=_plane(1.7), zones=["wall"]).zones
        assert line.zone_type is ZoneType.ORDERED
        np.testing.assert_allclose(_xyz(line), _xyz(cut), atol=1e-12)
        _assert_plane(line, 1.7)

    @pytest.mark.parametrize("other", [False, True])
    @pytest.mark.parametrize("bump", [4e-14, 1e-12, 1e-8, 1e-2])
    def test_concave_polygon_bumped(self, bump: float, other: bool) -> None:
        """A U-shaped polygon a little off its plane is cut as a plane one.

        Two nodes raised by *bump*, alone or with another polygon far off
        in z: the contour across both arms stays in them, of length 2.

        Demonstrates:
        - A polygon's frame keeps no coordinate thinner than the lesser of
          the other two, so a bump off its plane stays as small beside it,
          not blown up to the polygon's size, whatever its other cells
        """
        ring = np.arange(8)
        z = np.zeros(8)
        z[[1, 3]] = bump
        x, y, nodes, left = U_X, U_Y, np.column_stack([ring, np.roll(ring, -1)]), 8
        if other:
            x, y = np.concatenate([x, U_X + 10.0]), np.concatenate([y, U_Y])
            z = np.concatenate([z, 5.0 + np.arange(8.0)])
            nodes, left = np.concatenate([nodes, nodes + 8]), 16
        ds = Dataset()
        ds.create_poly_zone(
            zone_type="FEPOLYGON",
            data={"x": x, "y": y, "z": z},
            face_nodes=nodes.ravel(),
            face_left_elements=np.repeat([0, 1], 8)[:left],
            face_right_elements=np.full(left, -1),
        )
        ds.set_grid("x", "y", "z")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (zone,) = ds.isosurface("y", 1.5).zones
        xy = _xyz(zone, "xy")
        segments = xy[np.asarray(zone.node_map)]
        segments = segments[segments[:, :, 0].max(axis=1) < 5.0]  # the U's
        along = np.linspace(0.0, 1.0, 21)[:, None, None]
        samples = segments[:, 0] + along * (segments[:, 1] - segments[:, 0])
        assert not _in_notch(samples).any()
        length = np.abs(segments[:, 1, 0] - segments[:, 0, 0]).sum()
        assert length == pytest.approx(2.0, rel=1e-9)

    @pytest.mark.parametrize(
        ("values", "level"),
        [(U_Y, 1.5), (-U_Y, -1.5), *((v, 0.0) for v in U_VALUES.values())],
        ids=["arms-above", "arms-below", *U_VALUES],
    )
    def test_concave_polygon(self, values, level: float) -> None:
        """A U-shaped polygon's contour lines stay inside it.

        Demonstrates:
        - The polygon is cut into triangles of its nodes first, so a line
          bends round the notch, through points on their diagonals
        - Cut across both arms, the lines are the arms' sections, of length 2
        """
        ring = np.arange(8)
        ds = Dataset()
        ds.create_poly_zone(
            zone_type="FEPOLYGON",
            data={"x": U_X, "y": U_Y, "h": np.asarray(values, dtype=float)},
            face_nodes=np.column_stack([ring, np.roll(ring, -1)]).ravel(),
            face_left_elements=np.zeros(8, dtype=int),
            face_right_elements=np.full(8, -1),
        )
        ds.set_grid("x", "y")
        (zone,) = ds.isosurface("h", level).zones
        xy = _xyz(zone, "xy")
        if zone.zone_type is ZoneType.ORDERED:  # chained into one line
            k = np.arange(len(xy) - 1)
            segments = xy[np.column_stack([k, k + 1])]
        else:
            segments = xy[np.asarray(zone.node_map)]
        along = np.linspace(0.0, 1.0, 21)[:, None, None]
        samples = segments[:, 0] + along * (segments[:, 1] - segments[:, 0])
        assert not _in_notch(samples).any()
        np.testing.assert_allclose(zone["h"], level, atol=1e-15)
        if level != 0.0:
            np.testing.assert_allclose(xy[:, 1], 1.5)
            length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).sum()
            assert length == pytest.approx(2.0)

    def test_polygon_numbering(self) -> None:
        """A polygon's saddle is cut by its nodes, not by how they are numbered.

        Demonstrates:
        - Every numbering, either way round, cuts as the quadrilateral does:
          the nodes above the value joined across it
        """
        x = np.array([0.0, 2.0, 2.0, 0.0])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        v = np.array([1.0, -2.0, 3.0, -1.0])

        def lines(zone) -> list:
            xy = _xyz(zone, "xy").round(12)
            return sorted(sorted(tuple(xy[k]) for k in cell) for cell in zone.node_map)

        quad = Dataset()
        quad.create_fe_zone(
            zone_type="FEQUADRILATERAL",
            node_map=[[0, 1, 2, 3]],
            data={"x": x, "y": y, "v": v},
        )
        quad.set_grid("x", "y")
        expected = lines(quad.isosurface("v", 0.0).zones[0])
        ring = np.arange(4)
        for turn in range(4):
            for way in (1, -1):
                order = np.roll(np.arange(4), turn)[::way]
                ds = Dataset()
                ds.create_poly_zone(
                    zone_type="FEPOLYGON",
                    data={"x": x[order], "y": y[order], "v": v[order]},
                    face_nodes=np.column_stack([ring, np.roll(ring, -1)]).ravel(),
                    face_left_elements=np.full(4, 0 if way == 1 else -1),
                    face_right_elements=np.full(4, -1 if way == 1 else 0),
                )
                ds.set_grid("x", "y")
                assert lines(ds.isosurface("v", 0.0).zones[0]) == expected

    def test_points(self) -> None:
        """A line zone gives the points where its variable takes the value."""
        x = np.linspace(0.0, 1.0, 11)
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "s": np.sin(6.0 * x)})
        ds.set_grid("x")
        (points,) = ds.isosurface("s", 0.5).zones
        np.testing.assert_allclose(points["s"], 0.5, atol=1e-12)
        assert points.dimensions[0] == 2


class TestGroups:
    """Many values, many zones, and the zones and times they come from."""

    def test_values(self) -> None:
        """Each value is a zone, titled and described by it."""
        out = _ball().isosurface("r", [0.3, 0.6])
        assert [z.title for z in out.zones] == ["ball: r = 0.3", "ball: r = 0.6"]
        assert out.zones[1].auxdata["Isosurface"] == "r = 0.6"

    @pytest.mark.parametrize("group", ["all", "region"])
    def test_blocks_join(self, group: str) -> None:
        """Two blocks meeting at a face give the surface of one block."""
        n = 12
        whole = _random(n)
        x, y, z, v = (np.asarray(whole.zones[0][k]) for k in "xyzv")
        split = Dataset()
        for lo, hi in ((0, 7), (6, n)):
            split.create_ordered_zone(
                title=f"b{lo}",
                data={"x": x[lo:hi], "y": y[lo:hi], "z": z[lo:hi], "v": v[lo:hi]},
            )
        split.set_grid("x", "y", "z")
        (one,) = whole.isosurface("v", 0.2).zones
        out = split.isosurface("v", 0.2, group=group)
        assert sum(z.num_nodes for z in out.zones) == one.num_nodes
        assert sum(z.num_elements for z in out.zones) == one.num_elements
        for zone in out.zones:
            _assert_closed(zone)
            assert zone.title.startswith("Isosurface: v = 0.2")

    def test_many_regions(self) -> None:
        """Each closed piece is a region of its own, with its own values.

        Demonstrates:
        - Regions take their points and values from the whole surface, cut once
        """
        n = 17
        g = np.arange(n, dtype=float)
        x, y, z = np.meshgrid(g, g, g[:5], indexing="ij")
        v = np.zeros_like(x)
        v[2::4, 2::4, 2] = np.arange(1.0, 17.0).reshape(4, 4)
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z, "v": v, "w": v + x})
        ds.set_grid("x", "y", "z")
        out = ds.isosurface("v", 0.5, group="region")
        assert len(out.zones) == 16
        for zone in out.zones:
            np.testing.assert_allclose(zone["v"], 0.5, atol=1e-14)
            np.testing.assert_allclose(
                np.asarray(zone["w"]) - np.asarray(zone["x"]), 0.5, atol=1e-13
            )
            _assert_closed(zone, -1.0, -1.0)

    def test_passive(self) -> None:
        """A zone where the variable is passive is not cut."""
        ds = _ball(9)
        x, y, z = (np.asarray(ds.zones[0][k]) for k in "xyz")
        ds.create_ordered_zone(title="other", data={"x": x + 3.0, "y": y, "z": z})
        out = ds.isosurface("r", 0.5)
        assert [z.title for z in out.zones] == ["ball: r = 0.5"]

    def test_transient(self) -> None:
        """Each time is cut on its own, a strand per value, the grid not shared."""
        ds = Dataset()
        x, y, z = _grid(9, -1.0, 1.0)
        r = np.sqrt(x**2 + y**2 + z**2)
        for t in (0.0, 1.0):
            ds.create_ordered_zone(
                title=f"t{t:g}",
                data={"x": x, "y": y, "z": z, "r": r * (1.0 + 0.5 * t)},
                solution_time=t,
                strand_id=1,
            )
            if t:
                ds.zones[-1].share_variables(["x", "y", "z"], ds.zones[0])
        ds.set_grid("x", "y", "z")
        out = ds.isosurface("r", 0.6)
        assert [(z.solution_time, z.strand_id) for z in out.zones] == [
            (0.0, 1),
            (1.0, 1),
        ]
        first, second = out.zones
        assert first.num_nodes != second.num_nodes
        np.testing.assert_allclose(second["r"], 0.6, rtol=1e-14)

    def test_errors(self) -> None:
        """An unknown variable, no value or a value not finite is refused."""
        ds = _ball(5)
        with pytest.raises(KeyError, match="No variable"):
            ds.isosurface("nope", 0.5)
        with pytest.raises(ValueError, match="Give a value"):
            ds.isosurface("r", [])
        with pytest.raises(ValueError, match="finite"):
            ds.isosurface("r", np.nan)


@pytest.mark.parametrize("fmt", FORMATS)
def test_write(fmt: str) -> None:
    """Isosurfaces write to every format and read back as FETRIANGLE zones."""
    out = _ball(9).isosurface("r", 0.6)
    out.write(f"iso.{fmt}")
    back = tecio.load_tecplot(f"iso.{fmt}")
    (zone,) = back.zones
    assert zone.zone_type is ZoneType.FETRIANGLE
    np.testing.assert_allclose(zone["r"], 0.6, rtol=1e-6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
