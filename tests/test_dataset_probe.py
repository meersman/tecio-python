#!/usr/bin/env python3
"""pytest tests for values at points: ``Dataset.probe``, and scaling by a point.

The zones hold a linear function of the grid, so a probe is right when it returns
that function at the point. The tests double as a reference:

* Points given as rows or as ``x=, y=, z=``, inside, on a boundary or node, and
  outside the zones.
* Every kind of cell: ordered, FE, FEMIXED, polygons and polyhedra.
* Several zones holding a point, cell-centered values and passive variables.
* Transient zones: a probe per time, stacked to a time history.
* ``normalize(by=...)`` with a probe of one point or a mapping.

Run directly:

    $ python tests/test_dataset_probe.py -v
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from create_test_data import (
    create_femixed_block,
    create_femixed_volume,
    create_poly_bconn_fine,
    create_polyhedron_cube_pair,
    create_polyhedron_mixed_faces,
)

from tecio import Dataset, ValueLocation, ZoneType


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, away from an alias file of the machine."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


def _linear(*coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return ``1 + 2 x - 3 y + 0.5 z``, of as many coordinates as given."""
    out = 1.0 + 2.0 * np.asarray(coords[0]) - 3.0 * np.asarray(coords[1])
    if len(coords) > 2:
        out = out + 0.5 * np.asarray(coords[2])
    return out


def _block(ds: Dataset, title: str = "block", shift: float = 0.0, **kwargs) -> None:
    """Add a warped, stretched ordered block of ``6 x 5 x 4`` nodes, with ``f``."""
    i, j, k = np.meshgrid(
        np.linspace(0, 1, 6),
        np.linspace(0, 1, 5) ** 2,
        np.linspace(0, 1, 4),
        indexing="ij",
    )
    x = i + shift + 0.1 * np.sin(3.0 * j)
    y, z = j + 0.05 * k, k
    ds.create_ordered_zone(
        title=title, data={"x": x, "y": y, "z": z, "f": _linear(x, y, z)}, **kwargs
    )


def _cube() -> Dataset:
    """Return one ordered block, grid ``x``, ``y``, ``z``."""
    ds = Dataset()
    _block(ds)
    ds.set_grid("x", "y", "z")
    return ds


def _inside(count: int, seed: int = 0) -> npt.NDArray[np.float64]:
    """Return random points inside the block of :func:`_block`."""
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(0.2, 0.8, count),
        rng.uniform(0.1, 0.9, count),
        rng.uniform(0.05, 0.95, count),
    ])


def _values(probe: Dataset, name: str = "f") -> npt.NDArray[np.float64]:
    """Return the values of *name* of a static probe."""
    (zone,) = probe.zones
    return np.asarray(zone[name], dtype=np.float64)


# ======================================================================================
# Points
# ======================================================================================


class TestPoints:
    """Where the points are, and how they are given."""

    def test_inside(self) -> None:
        """Points inside take the interpolated values, the grid the points.

        Demonstrates:
        - One I-ordered zone ``Probe`` of the points
        - The values are exact for a linear field, in any cell
        """
        points = _inside(50)
        probe = _cube().probe(points)
        (zone,) = probe.zones
        assert zone.title == "Probe"
        assert zone.zone_type is ZoneType.ORDERED
        assert zone.dimensions == (50, 1, 1)
        np.testing.assert_array_equal(zone["x"], points[:, 0])
        np.testing.assert_allclose(zone["f"], _linear(*points.T))

    def test_keywords(self) -> None:
        """``x=, y=, z=`` give the points, broadcast against each other."""
        probe = _cube().probe(x=[0.3, 0.5], y=0.4, z=0.5)
        np.testing.assert_allclose(_values(probe), _linear([0.3, 0.5], 0.4, 0.5))

    def test_one_point(self) -> None:
        """One point is a zone of one node."""
        probe = _cube().probe((0.4, 0.3, 0.5))
        assert probe.zones[0].num_nodes == 1
        np.testing.assert_allclose(_values(probe), _linear(0.4, 0.3, 0.5))

    def test_nodes_and_boundary(self) -> None:
        """Points on nodes and on the boundary are inside."""
        ds = _cube()
        zone = ds.zones[0]
        corners = np.array([
            [zone[n][a, b, c] for n in "xyz"]
            for a, b, c in [
                (0, 0, 0),
                (5, 4, 3),
                (2, 3, 1),
            ]
        ])
        np.testing.assert_allclose(_values(ds.probe(corners)), _linear(*corners.T))

    def test_outside(self) -> None:
        """A point in no cell has NaN, the others their values."""
        probe = _cube().probe([(0.5, 0.5, 0.5), (5.0, 0.0, 0.0), (0.5, -0.5, 0.5)])
        f = _values(probe)
        assert np.isfinite(f[0])
        assert np.isnan(f[1:]).all()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"x": 0.5}, "for every grid variable"),
            ({"points": (0.5, 0.5, 0.5), "x": 0.5}, "not both"),
            ({"points": (0.5, 0.5)}, "3 coordinates"),
        ],
    )
    def test_errors(self, kwargs: dict, match: str) -> None:
        """Points that do not fit the grid raise ``ValueError``."""
        with pytest.raises(ValueError, match=match):
            _cube().probe(**kwargs)


# ======================================================================================
# Zones
# ======================================================================================


def _femixed(builder: Callable, *args) -> Dataset:
    """Return a dataset of one FEMIXED zone built by *builder*, with ``f``."""
    *coords, shapes, maps = builder(*args)
    names = ("x", "y", "z")[: len(coords)]
    ds = Dataset()
    ds.create_femixed_zone(
        data={**dict(zip(names, coords, strict=True)), "f": _linear(*coords)},
        cell_shapes=shapes,
        node_maps=maps,
    )
    ds.set_grid(*names)
    return ds


def _polyhedra(builder: Callable) -> Dataset:
    """Return a dataset of one FEPOLYHEDRON zone built by *builder*, with ``f``."""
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


def _cell_centres(ds: Dataset) -> npt.NDArray[np.float64]:
    """Return the mean of the nodes of each cell of a polyhedron zone."""
    zone = ds.zones[0]
    nodes = np.asarray(zone.face_nodes)
    offsets = np.r_[0, np.cumsum(zone.face_node_counts)]
    left, right = (
        np.asarray(zone.face_left_elements),
        np.asarray(zone.face_right_elements),
    )
    xyz = np.column_stack([np.asarray(zone[n]) for n in "xyz"])
    centres = []
    for cell in range(zone.num_elements):
        faces = np.flatnonzero((left == cell) | (right == cell))
        ids = np.unique(
            np.concatenate([nodes[offsets[f] : offsets[f + 1]] for f in faces])
        )
        centres.append(xyz[ids].mean(axis=0))
    return np.array(centres)


class TestZones:
    """Every kind of cell holds points, and zones are picked as documented."""

    def test_fe_matches_ordered(self) -> None:
        """An FEBRICK zone gives the values of the ordered zone it came from."""
        ds = _cube()
        points = _inside(40, seed=1)
        np.testing.assert_allclose(
            _values(ds.to_fe().probe(points)), _values(ds.probe(points))
        )

    def test_femixed(self) -> None:
        """Hexahedra and tetrahedra, and every 3-D shape, hold points exactly."""
        rng = np.random.default_rng(2)
        block = _femixed(create_femixed_block, 4)
        points = rng.uniform(0.1, 3.9, (60, 3))
        np.testing.assert_allclose(_values(block.probe(points)), _linear(*points.T))
        shapes = _femixed(create_femixed_volume)
        points = np.column_stack([
            rng.uniform(0.0, 4.0, 200),
            rng.uniform(0, 1, 200),
            rng.uniform(0, 1, 200),
        ])
        f = _values(shapes.probe(points))
        found = np.isfinite(f)
        assert found.sum() > 50
        np.testing.assert_allclose(f[found], _linear(*points[found].T))

    @pytest.mark.parametrize(
        "builder", [create_polyhedron_cube_pair, create_polyhedron_mixed_faces]
    )
    def test_polyhedra(self, builder: Callable) -> None:
        """Points in polyhedra take values exactly."""
        ds = _polyhedra(builder)
        centres = _cell_centres(ds)
        np.testing.assert_allclose(_values(ds.probe(centres)), _linear(*centres.T))

    @pytest.mark.parametrize("kind", ["ordered", "polyhedra"])
    def test_points_in_parts(self, kind: str, monkeypatch) -> None:
        """Points located a few at a time take the weights of all at once.

        Demonstrates:
        - Each part is searched alone, so memory does not grow with the points
        - Every point keeps its cell and values, in and outside the zone
        """
        import tecio._probe

        ds = _cube() if kind == "ordered" else _polyhedra(create_polyhedron_cube_pair)
        rng = np.random.default_rng(5)
        points = rng.uniform(-0.2, 1.2, (300, 3))
        whole = _values(ds.probe(points))
        monkeypatch.setattr(tecio._probe, "_POINTS", 7)
        parts = _values(ds.probe(points))
        np.testing.assert_array_equal(parts, whole)
        assert np.isfinite(whole).sum() > 50 and np.isnan(whole).sum() > 50

    def test_memory_bounded(self) -> None:
        """The memory of a probe does not grow with the number of points.

        On a ramp clustered at its wall, as a boundary layer is, the boxes of
        blocks of cells overlap, and the pairs of points and boxes of all the
        points at once took 3 times the memory of a quarter of them.
        """
        import tracemalloc

        xi, eta = np.linspace(0, 1, 600), np.linspace(0, 1, 120) ** 3 * 0.1
        x, y = np.meshgrid(xi, eta, indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y + 0.05 * x, "u": x + 2 * y})
        ds.set_grid("x", "y")
        peaks = []
        for count in (2**15, 2**17):
            rng = np.random.default_rng(0)
            px = rng.uniform(0, 1, count)
            points = np.column_stack([px, 0.05 * px + rng.uniform(0, 0.1, count)])
            tracemalloc.start()
            ds.probe(points)
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        assert peaks[1] < 1.5 * peaks[0]  # four times the points

    def test_polygons(self) -> None:
        """Polygons hold points of a 2-D grid."""
        x, y, faces, left, right = create_poly_bconn_fine()
        ds = Dataset()
        ds.create_poly_zone(
            zone_type="FEPOLYGON",
            data={"x": x, "y": y, "f": _linear(x, y)},
            face_nodes=faces,
            face_left_elements=left,
            face_right_elements=right,
        )
        ds.set_grid("x", "y")
        rng = np.random.default_rng(3)
        points = np.column_stack([
            rng.uniform(x.min(), x.max(), 30),
            rng.uniform(y.min(), y.max(), 30),
        ])
        f = _values(ds.probe(points))
        assert np.isfinite(f).all()
        np.testing.assert_allclose(f, _linear(*points.T))

    def test_wall_surface(self) -> None:
        """An I x 1 x K surface holds points of a 2-D grid of ``x``, ``z``."""
        i, k = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 9), indexing="ij")
        x = (i + 0.1 * np.sin(3.0 * k))[:, None, :]
        z = (k**2 + 0.05 * i)[:, None, :]
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "z": z, "f": _linear(x, z)})
        ds.set_grid("x", "z")
        rng = np.random.default_rng(4)
        points = np.column_stack([
            rng.uniform(0.15, 0.85, 60),
            rng.uniform(0.1, 0.9, 60),
        ])
        f = _values(ds.probe(points))
        assert np.isfinite(f).all()
        np.testing.assert_allclose(f, _linear(*points.T))
        np.testing.assert_allclose(_values(ds.to_fe().probe(points)), f)

    def test_surfaces_need_2d_grid(self) -> None:
        """Surfaces hold no point of a 3-D grid: name them and it says so."""
        ds = Dataset()
        ds.create_fe_zone(
            title="wall",
            zone_type="FEQUADRILATERAL",
            node_map=[[0, 1, 2, 3]],
            data={
                "x": np.array([0.0, 1.0, 1.0, 0.0]),
                "y": np.array([0.0, 0.0, 1.0, 1.0]),
                "z": np.zeros(4),
            },
        )
        ds.set_grid("x", "y", "z")
        with pytest.raises(ValueError, match="No zone"):
            ds.probe((0.5, 0.5, 0.0))
        with pytest.raises(ValueError, match="wall"):
            ds.probe((0.5, 0.5, 0.0), zones=["wall"])
        ds.set_grid("x", "y")
        assert ds.probe((0.5, 0.5)).zones[0].num_nodes == 1

    def test_many_points(self) -> None:
        """Thousands of points in an ordered zone match its FE copy.

        Demonstrates:
        - Ordered zones are searched through boxes of blocks of cells
        """
        rng = np.random.default_rng(5)
        i, j, k = np.meshgrid(
            np.linspace(0, 1, 70),
            np.linspace(0, 1, 40) ** 3,
            np.linspace(0, 1, 10),
            indexing="ij",
        )
        x, y, z = i + 0.05 * np.sin(5.0 * j), j + 0.01 * k, k
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z, "f": _linear(x, y, z)})
        ds.set_grid("x", "y", "z")
        points = rng.uniform(-0.05, 1.05, (3000, 3))
        f = _values(ds.probe(points))
        np.testing.assert_allclose(_values(ds.to_fe().probe(points)), f)
        found = np.isfinite(f)
        assert found.sum() > 2000
        np.testing.assert_allclose(f[found], _linear(*points[found].T))

    def test_box_search(self) -> None:
        """The search of boxes in groups finds every box holding each point."""
        from tecio._probe import box_hits

        rng = np.random.default_rng(6)
        centres = rng.uniform(0.0, 1.0, (40000, 3))
        half = rng.uniform(0.0, 0.05, (40000, 3))
        points = rng.uniform(0.0, 1.0, (200, 3))
        lo, hi = centres - half, centres + half
        found = set(zip(*box_hits(points, lo, hi), strict=True))
        inside = np.all(
            (lo[None] <= points[:, None]) & (points[:, None] <= hi[None]), axis=2
        )
        assert found == set(zip(*np.nonzero(inside), strict=True))

    def test_normalized(self) -> None:
        """Probes keep the normalized state of the values, and of the grid."""
        ds = _cube()
        ds.normalize(["f", "x"], by=2.0)
        probe = ds.probe((0.2, 0.5, 0.5))
        assert probe.reference.normalized() == {
            "f": (2.0, "value"),
            "x": (2.0, "value"),
        }

    def test_cell_values(self) -> None:
        """A cell-centered value is that of the cell, nodal at the point."""
        ds = _cube()
        ds.add_variable(
            "c", np.arange(60.0).reshape(5, 4, 3, order="F"), location="cell"
        )
        zone = ds.zones[0]
        centre = [float(np.mean(zone[n][1:3, 2:4, 0:2])) for n in "xyz"]
        probe = ds.probe(centre)
        assert probe.zones[0]["c"].location is ValueLocation.NODAL
        assert _values(probe, "c")[0] == 1 + 2 * 5

    def test_first_zone_wins(self) -> None:
        """A point in two zones takes the first, a warning says they differ."""
        ds = _cube()
        _block(ds, "copy")
        ds.zones[1]["f"] = np.asarray(ds.zones[1]["f"]) + 1.0
        with pytest.warns(UserWarning, match="more than one zone"):
            probe = ds.probe((0.5, 0.5, 0.5))
        np.testing.assert_allclose(_values(probe), _linear(0.5, 0.5, 0.5))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _cube().probe((0.5, 0.5, 0.5))

    def test_passive(self) -> None:
        """A variable passive in the zone holding a point is NaN there."""
        ds = _cube()
        _block(ds, "other", shift=2.0)
        ds.zones[1].add_variable("g", np.ones((6, 5, 4)))
        f, g = (_values(ds.probe([(0.5, 0.5, 0.5), (2.5, 0.5, 0.5)]), n) for n in "fg")
        assert np.isfinite(f).all()
        assert np.isnan(g[0])
        assert g[1] == 1.0


_U_X = [0.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0, 0.0]
_U_Y = [0.0, 0.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0]


def _polygon(
    x: Sequence[float],
    y: Sequence[float],
    f: npt.ArrayLike | None = None,
    dtype: type = np.float64,
) -> Dataset:
    """Return one polygon of the nodes given, counterclockwise, *f* linear if None.

    The coordinates are stored as *dtype*.
    """
    x, y = np.asarray(x, dtype=dtype), np.asarray(y, dtype=dtype)
    ring = np.arange(len(x))
    ds = Dataset()
    ds.create_poly_zone(
        zone_type="FEPOLYGON",
        data={
            "x": x,
            "y": y,
            "f": _linear(x, y) if f is None else np.asarray(f, dtype=np.float64),
            "p": np.array([7.0]),
        },
        locations={"p": "cell"},
        face_nodes=np.column_stack([ring, np.roll(ring, -1)]).ravel(),
        face_left_elements=np.zeros(len(x), dtype=int),
        face_right_elements=np.full(len(x), -1),
    )
    ds.set_grid("x", "y")
    return ds


def _u_polygon() -> Dataset:
    """Return one U-shaped polygon, open at the top between x 1 and 2.

    The mean of its nodes, (1.5, 1.25), lies in the opening, outside the cell.
    """
    return _polygon(_U_X, _U_Y)


def _u_prism(split: bool = False, shift: float = 0.0, second: bool = False) -> Dataset:
    """Return the U of :func:`_u_polygon` as one polyhedron, z 0 to 1.

    With *split*, a node at (0, 1, 0) splits the bottom edge x = 0 in two, the
    shape the same: the bottom face and the side face x = 0 have a node in line
    with two others, first in the bottom face's nodes, or with *second* second
    in both. *shift* moves it along every axis, its values not.
    """
    extra = 1 if split else 0
    x = np.array(_U_X + [0.0] * extra + _U_X)
    y = np.array(_U_Y + [1.0] * extra + _U_Y)
    z = np.r_[np.zeros(8 + extra), np.ones(8)]
    bottom = np.arange(8 + extra)
    top = np.arange(8) + 8 + extra
    faces = [np.roll(bottom[::-1], int(second)), top]  # normals outward
    for a in range(8):
        b = (a + 1) % 8
        side = [a, *([8] if split and a == 7 else []), b, top[b], top[a]]
        faces.append(np.array(side))
    ds = Dataset()
    ds.create_poly_zone(
        zone_type="FEPOLYHEDRON",
        data={
            "x": x + shift,
            "y": y + shift,
            "z": z + shift,
            "f": _linear(x, y, z),
        },
        face_nodes=np.concatenate(faces),
        face_node_counts=[len(f) for f in faces],
        face_left_elements=np.full(len(faces), -1),
        face_right_elements=np.zeros(len(faces), dtype=int),
    )
    ds.set_grid("x", "y", "z")
    return ds


def _box(
    dx: float,
    dy: float,
    dz: float,
    field: Callable,
    dtype: type = np.float64,
    x0: float = 0.0,
) -> Dataset:
    """Return one box polyhedron, *dx* by *dy* by *dz*, of the nodal *field*.

    The coordinates are stored as *dtype*, the box from x = *x0*; the field is
    of the coordinates as stored, less *x0*.
    """
    x = np.array([x0, x0 + dx, x0 + dx, x0] * 2).astype(dtype)
    y = np.array([0.0, 0.0, dy, dy] * 2).astype(dtype)
    z = np.repeat([0.0, dz], 4).astype(dtype)
    faces = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    ds = Dataset()
    ds.create_poly_zone(
        zone_type="FEPOLYHEDRON",
        data={
            "x": x,
            "y": y,
            "z": z,
            "f": field(
                x.astype(np.float64) - x0, y.astype(np.float64), z.astype(np.float64)
            ),
        },
        face_nodes=np.concatenate(faces),
        face_node_counts=[4] * 6,
        face_left_elements=np.full(6, -1),
        face_right_elements=np.zeros(6, dtype=int),
    )
    ds.set_grid("x", "y", "z")
    return ds


_ULP = float(np.spacing(np.float32(1.0)))  # from 1 to the next single


def _ulp_cells(starts: Sequence[float], dtype: type = np.float32) -> dict[str, Any]:
    """Return the arguments of a zone of boxes from x = 1 + k ulp, each 1 ulp long.

    Every box is 1 by 1 along y and z; its field is how many ulps past 1 the
    node is, so the nodes of a box are 0 and 1 apart across it.
    """
    xs, ys, zs, faces = [], [], [], []
    box = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    for c, k in enumerate(starts):
        x0 = 1.0 + k * _ULP
        xs += [x0, x0 + _ULP, x0 + _ULP, x0] * 2
        ys += [0.0, 0.0, 1.0, 1.0] * 2
        zs += [0.0] * 4 + [1.0] * 4
        faces += [np.add(f, 8 * c) for f in box]
    x = np.array(xs).astype(dtype)
    return {
        "zone_type": "FEPOLYHEDRON",
        "data": {
            "x": x,
            "y": np.array(ys).astype(dtype),
            "z": np.array(zs).astype(dtype),
            "f": (x.astype(np.float64) - 1.0) / _ULP,
        },
        "face_nodes": np.concatenate(faces),
        "face_node_counts": [4] * len(faces),
        "face_left_elements": np.full(len(faces), -1),
        "face_right_elements": np.repeat(np.arange(len(starts)), 6),
    }


def _ulp_zones(*zones: Sequence[float], dtype: type = np.float32) -> Dataset:
    """Return a dataset of one zone of :func:`_ulp_cells` per list of starts."""
    ds = Dataset()
    for starts in zones:
        ds.create_poly_zone(**_ulp_cells(starts, dtype))
    ds.set_grid("x", "y", "z")
    return ds


class TestCells:
    """Points are found in concave and long thin cells, and only in them."""

    def test_concave_polygon(self) -> None:
        """A point in the opening of a U is outside it, though its mean is there.

        Demonstrates:
        - Points in the arms and the base have values, of the cell's nodes
        - The point in the opening has NaN
        """
        points = [
            (0.5, 1.5),
            (2.5, 1.5),
            (1.5, 0.5),
            (1.5, 1.5),
            (1.5, 1.2),
            (1.2, 1.3),
        ]
        probe = _u_polygon().probe(points)
        p, f = _values(probe, "p"), _values(probe, "f")
        np.testing.assert_array_equal(p[:3], 7.0)
        assert np.isnan(p[3:]).all() and np.isnan(f[3:]).all()
        assert (f[:3] >= -5.0).all() and (f[:3] <= 7.0).all()

    def test_concave_polyhedron(self) -> None:
        """The same U as a polyhedron: its opening holds no point."""
        points = [
            (0.5, 1.5, 0.5),
            (2.5, 1.9, 0.2),
            (1.5, 0.5, 0.8),
            (1.5, 1.5, 0.5),
            (1.2, 1.3, 0.5),  # in a simplex of the inner wall and the mean
        ]
        f = _values(_u_prism().probe(points))
        assert np.isfinite(f[:3]).all()
        assert np.isnan(f[3:]).all()

    # Outside in the opening, on the rays from the mean of the face nodes to
    # the inner corners, where the pieces of the split overlap
    _OPENING = [(1.2, 1.1), (1.2, 1.4), (1.5, 1.25), (1.9, 1.05)]
    # On the cell's faces and corners, concave ones included
    _EDGES = [
        (1.5, 1.0),
        (1.0, 1.3),
        (1.0, 1.0),
        (2.0, 1.0),
        (2.0, 1.5),
        (0.0, 1.0),
        (3.0, 2.0),
        (1.5, 0.0),
    ]

    def test_concave_polygon_edges(self) -> None:
        """Points on the split's inner edges are outside, on the cell's are in.

        Demonstrates:
        - Points in the opening on the edges between pieces have NaN
        - Points on the cell's edges and corners, concave or not, have the
          values of the edge's nodes
        """
        probe = _u_polygon().probe(self._OPENING + self._EDGES)
        f = _values(probe)
        n = len(self._OPENING)
        assert np.isnan(f[:n]).all()
        x, y = np.array(self._EDGES).T
        np.testing.assert_allclose(f[n:], _linear(x, y), rtol=1e-12, atol=1e-12)

    def test_concave_polyhedron_edges(self) -> None:
        """The same in the U polyhedron, its faces at the bottom and top too.

        The opening in the planes of the bottom and top faces is outside: those
        faces' own triangles, fanned from one node, overlap it.
        """
        opening = [(x, y, z) for x, y in self._OPENING for z in (0.5, 0.0, 1.0)]
        faces = [(x, y, z) for x, y in self._EDGES for z in (0.5, 0.0, 1.0)]
        faces += [(0.5, 0.5, 0.0), (2.5, 1.5, 1.0)]
        f = _values(_u_prism().probe(opening + faces))
        assert np.isnan(f[: len(opening)]).all()
        x, y, z = np.array(faces).T
        np.testing.assert_allclose(
            f[len(opening) :], _linear(x, y, z), rtol=1e-12, atol=1e-12
        )

    def test_mean_on_boundary(self) -> None:
        """An L whose mean of nodes is its concave corner: edges take their nodes.

        Demonstrates:
        - Points on the edges at the corner, and the corner itself, take the
          values of the edge's nodes, not of the mean, of a field not linear
        """
        ds = _polygon([0, 2, 2, 1, 1, 0], [0, 0, 1, 1, 2, 2], [0, 0, 10, 10, 10, 0])
        points = [(1.5, 1.0), (1.0, 1.5), (1.0, 1.0), (2.0, 1.0), (0.0, 1.0)]
        np.testing.assert_allclose(
            _values(ds.probe(points)), [10.0, 10.0, 10.0, 10.0, 0.0], atol=1e-12
        )

    def test_nodes_and_edges_not_linear(self) -> None:
        """Nodes take their values and edges their nodes', for any nodal field."""
        f = np.array([5.0, -1.0, 8.0, 0.5, 3.0, 9.0, -4.0, 2.0])
        ds = _polygon(_U_X, _U_Y, f)
        points = list(zip(_U_X, _U_Y, strict=True)) + [(1.5, 1.0), (1.0, 1.25)]
        expected = [*f, (f[4] + f[5]) / 2, 0.75 * f[5] + 0.25 * f[6]]
        np.testing.assert_allclose(_values(ds.probe(points)), expected, atol=1e-12)
        prism = _u_prism()
        prism.zones[0]["f"] = np.r_[f, f + 100.0]
        points3 = [(x, y, z) for x, y, _ in [(*q, 0) for q in points] for z in (0, 1)]
        expected3 = [v + 100.0 * z for v in expected for z in (0, 1)]
        np.testing.assert_allclose(_values(prism.probe(points3)), expected3, atol=1e-12)

    @pytest.mark.parametrize(
        ("split", "shift"), [(True, 0.0), (False, 1e9), (True, 1e9)]
    )
    def test_polyhedron_variants(self, split: bool, shift: float) -> None:
        """A node splitting an edge, or a far translation, changes nothing.

        Demonstrates:
        - The opening of the U, in its middle and its end planes, holds no point
        - Points inside, and on its faces, hold the values of the shape at origin
        """
        opening = [(x, y, z) for x, y in self._OPENING for z in (0.5, 0.0, 1.0)]
        faces = [(x, y, z) for x, y in self._EDGES for z in (0.5, 0.0, 1.0)]
        faces += [(0.5, 0.5, 0.0), (2.5, 1.5, 1.0), (0.0, 1.0, 0.0), (0.5, 0.5, 0.5)]
        f = _values(_u_prism(split, shift).probe(np.array(opening + faces) + shift))
        assert np.isnan(f[: len(opening)]).all()
        x, y, z = np.array(faces).T
        np.testing.assert_allclose(
            f[len(opening) :], _linear(x, y, z), rtol=1e-9, atol=1e-6
        )

    def test_many_sided_face(self) -> None:
        """A prism of a 1024-sided polygon holds the center of its end faces."""
        n = 1024
        angle = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        x, y = np.tile(np.cos(angle), 2), np.tile(np.sin(angle), 2)
        z = np.repeat([0.0, 1.0], n)
        ring = np.arange(n)
        faces = [ring[::-1], ring + n]
        faces += [
            np.array([a, b, b + n, a + n])
            for a, b in zip(ring, np.roll(ring, -1), strict=True)
        ]
        ds = Dataset()
        ds.create_poly_zone(
            zone_type="FEPOLYHEDRON",
            data={"x": x, "y": y, "z": z, "f": _linear(x, y, z)},
            face_nodes=np.concatenate(faces),
            face_node_counts=[len(f) for f in faces],
            face_left_elements=np.full(len(faces), -1),
            face_right_elements=np.zeros(len(faces), dtype=int),
        )
        ds.set_grid("x", "y", "z")
        points = np.array([(0.0, 0.0, 0.0), (0.1, 0.2, 1.0), (0.0, 0.0, 0.5)])
        np.testing.assert_allclose(
            _values(ds.probe(points)), _linear(*points.T), atol=1e-9
        )

    @pytest.mark.parametrize("second", [False, True])
    def test_node_in_line(self, second: bool) -> None:
        """A node in line with its neighbors keeps its value on its edges.

        Demonstrates:
        - The node splitting the edge x = 0 of the U's bottom has its value,
          the points between it and its neighbors half of it
        - So whichever node the faces' lists start with
        """
        prism = _u_prism(split=True, second=second)
        f = np.zeros(17)
        f[8] = 10.0
        prism.zones[0]["f"] = f
        points = [(0.0, 1.0, 0.0), (0.0, 0.5, 0.0), (0.0, 1.5, 0.0), (0.0, 1.0, 0.5)]
        values = _values(prism.probe(points))
        np.testing.assert_allclose(values[:3], [10.0, 5.0, 5.0], atol=1e-12)
        assert 0.0 <= values[3] <= 10.0

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("second", [False, True])
    def test_node_in_line_rotated(self, second: bool, dtype: type) -> None:
        """Turned 30 degrees, the node is in line only to rounding: the same.

        Demonstrates:
        - The simplex of the mean and the nodes nearly in line does not fail
        - The node as stored and its edges keep their values, the opening holds
          no point
        - The node where it would be unrounded is found, a value of the stored
          shape there: the cell is the stored one, not one snapped to it
        """
        prism = _u_prism(split=True, second=second)
        zone = prism.zones[0]
        turn = np.radians(30.0)
        c, s = np.cos(turn), np.sin(turn)
        x, y = np.asarray(zone["x"]), np.asarray(zone["y"])
        zone["x"] = (c * x - s * y).astype(dtype)
        zone["y"] = (s * x + c * y).astype(dtype)
        zone["z"] = np.asarray(zone["z"]).astype(dtype)
        f = np.zeros(17)
        f[8] = 10.0
        zone["f"] = f
        stored = np.column_stack([zone["x"], zone["y"], zone["z"]]).astype(np.float64)
        opening = np.array([(1.2, 1.1, 0), (1.5, 1.5, 0.5)], dtype=np.float64)
        unturned = np.r_[opening, [(0.0, 1.0, 0.0)]]  # the node unrounded last
        turned = unturned.copy()
        turned[:, 0] = c * unturned[:, 0] - s * unturned[:, 1]
        turned[:, 1] = s * unturned[:, 0] + c * unturned[:, 1]
        points = np.r_[
            stored[[8]],
            (stored[[0]] + stored[[8]]) / 2,
            (stored[[8]] + stored[[7]]) / 2,
            turned,
        ]
        values = _values(prism.probe(points))
        np.testing.assert_allclose(values[:3], [10.0, 5.0, 5.0], rtol=1e-5)
        assert np.isnan(values[3:5]).all()
        assert 0.0 <= values[5] <= 10.0

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("h", [1e-4, 1e-6, 1e-7, 1e-8, 1e-10])
    def test_thin_box_face(self, h: float, dtype: type) -> None:
        """On a face 1 by h of a box polyhedron, the value is that along x."""
        ds = _box(1.0, h, 1.0, lambda x, y, z: x, dtype)
        h = float(dtype(h))
        np.testing.assert_allclose(
            _values(ds.probe([(0.75, h / 2, 0.0), (0.3, h / 4, 0.6)])),
            [0.75, 0.3],
            rtol=1e-9,
        )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("h", [1e-4, 1e-6, 1e-7, 1e-9])
    def test_thin_box_inside(self, h: float, dtype: type) -> None:
        """A box 1 by h by h holds its center, and the values across it.

        Demonstrates:
        - A face 1 long and h across is not degenerate
        - A point h / 2 from the long faces is inside, not on them
        - So in single precision too, which holds h as it holds 1
        """
        ones = _box(1.0, h, h, lambda x, y, z: np.ones_like(x), dtype)
        h = float(dtype(h))
        np.testing.assert_array_equal(_values(ones.probe([(0.5, h / 2, h / 2)])), 1.0)
        across = _box(1.0, h, h, lambda x, y, z: y / h, dtype)
        np.testing.assert_allclose(
            _values(across.probe([(0.5, h / 2, h / 2), (0.2, h / 4, h / 2)])),
            [0.5, 0.25],
            rtol=1e-6,
        )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("h", [1e-4, 1e-6, 1e-7, 1e-9])
    def test_thin_polygon(self, h: float, dtype: type) -> None:
        """A polygon 1 by h has the value across it at its middle."""
        ds = _polygon(
            [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, h, h], [0.0, 0.0, 1.0, 1.0], dtype
        )
        h = float(dtype(h))
        np.testing.assert_allclose(
            _values(ds.probe([(0.5, h / 2), (0.25, h / 4)])), [0.5, 0.25], rtol=1e-6
        )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("x0", [0.0, 1e6])
    def test_translated_box(self, x0: float, dtype: type) -> None:
        """A unit box far along x holds its points as at the origin.

        Demonstrates:
        - Single precision at x = 1e6 is coarse along x only: the center, and
          points a quarter in from the faces normal to y and z, take the
          values of the box, not of its faces
        """
        ds = _box(1.0, 1.0, 1.0, lambda x, y, z: x + 2.0 * y + 4.0 * z, dtype, x0)
        points = np.array([(0.5, 0.5, 0.5), (0.5, 0.25, 0.5), (0.5, 0.5, 0.75)])
        np.testing.assert_allclose(
            _values(ds.probe(points + [x0, 0.0, 0.0])),
            points @ [1.0, 2.0, 4.0],
            rtol=1e-9,
        )

    def test_convex_polygon_rays(self) -> None:
        """A convex polygon holds the points on the rays of its split, and its mean."""
        ds = Dataset()
        x, y = np.array([0.0, 1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0, 1.0])
        ring = np.arange(4)
        ds.create_poly_zone(
            zone_type="FEPOLYGON",
            data={"x": x, "y": y, "f": _linear(x, y)},
            face_nodes=np.column_stack([ring, np.roll(ring, -1)]).ravel(),
            face_left_elements=np.zeros(4, dtype=int),
            face_right_elements=np.full(4, -1),
        )
        ds.set_grid("x", "y")
        points = np.array([(0.25, 0.25), (0.75, 0.25), (0.5, 0.5), (0.2, 0.8), (1, 1)])
        np.testing.assert_allclose(
            _values(ds.probe(points)), _linear(*points.T), rtol=1e-12, atol=1e-12
        )

    @pytest.mark.parametrize("fe", [False, True])
    def test_on_node_beside_nan(self, fe: bool) -> None:
        """A point on a node takes its value, not the NaN of the node across."""
        x, y = np.meshgrid([0.0, 1.0], [0.0, 1.0], indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            data={"x": x, "y": y, "f": np.where(x == 0.0, np.nan, 1.0)}
        )
        ds.set_grid("x", "y")
        ds = ds.to_fe() if fe else ds
        np.testing.assert_array_equal(_values(ds.probe([(1.0, 0.0), (1.0, 0.5)])), 1.0)

    def test_long_thin_cell(self) -> None:
        """A cell 1 long and 1e-7 across holds points, in each of its tetrahedra."""
        x, y, z = np.meshgrid([0.0, 1.0], [0.0, 1e-7], [0.0, 1e-7], indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            data={"x": x, "y": y, "z": z, "f": np.full(x.shape, 5.0)}
        )
        ds.set_grid("x", "y", "z")
        rng = np.random.default_rng(5)
        points = rng.uniform(0.05, 0.95, (40, 3)) * [1.0, 1e-7, 1e-7]
        np.testing.assert_allclose(_values(ds.probe(points)), 5.0, rtol=1e-12)

    @pytest.mark.parametrize("fe", [False, True])
    def test_boundary_layer(self, fe: bool) -> None:
        """A wall-resolved mesh, first cell 1e-8 high, cells up to 1e8 long per high."""
        spacing = 1e-8 * 1.6 ** np.arange(30)
        wall = np.r_[0.0, np.cumsum(spacing)]
        i, j, k = np.meshgrid(
            np.linspace(0, 1, 5), wall, np.linspace(0, 1, 3), indexing="ij"
        )
        x, y, z = i + 0.02 * k, j, k
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z, "f": _linear(x, y, z)})
        ds.set_grid("x", "y", "z")
        ds = ds.to_fe() if fe else ds
        rng = np.random.default_rng(6)
        points = np.column_stack([
            rng.uniform(0.1, 0.9, 60),
            np.r_[
                rng.uniform(0, 1e-8, 20),
                rng.uniform(1e-8, 1e-6, 20),
                rng.uniform(0, 0.02, 20),
            ],
            rng.uniform(0.1, 0.9, 60),
        ])
        f = _values(ds.probe(points))
        assert np.isfinite(f).all()
        np.testing.assert_allclose(f, _linear(*points.T), atol=1e-12)


# ======================================================================================
# Time
# ======================================================================================


class TestStoredFirst:
    """A cell holding a point as its coordinates are stored comes first.

    Their rounding only helps find a point that no cell holds so; here every
    box is one single-precision step long, within the rounding of its faces.
    """

    _AT = [(0.0, 0.5, 0.5), (1.0, 0.5, 0.5), (0.5, 0.5, 0.5), (1.0, 0.0, 0.0)]

    @staticmethod
    def _points(steps: Sequence[tuple[float, float, float]]) -> npt.NDArray[Any]:
        """Return points *steps* ulps past x = 1, at y and z as given."""
        out = np.array(steps, dtype=np.float64)
        out[:, 0] = 1.0 + out[:, 0] * _ULP
        return out

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_one_step_box(self, dtype: type) -> None:
        """Each face's nodes keep their values, the center takes the mean."""
        ds = _ulp_zones([0], dtype=dtype)
        np.testing.assert_array_equal(
            _values(ds.probe(self._points(self._AT))), [0.0, 1.0, 0.5, 1.0]
        )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("starts", [[0, 1], [1, 0]])
    def test_one_step_cells(self, starts: list[int], dtype: type) -> None:
        """Of two boxes in a row, either listed first, each holds its own."""
        ds = _ulp_zones(starts, dtype=dtype)
        at = [*self._AT, (2.0, 0.5, 0.5), (1.5, 0.5, 0.5), (2.0, 1.0, 1.0)]
        np.testing.assert_array_equal(
            _values(ds.probe(self._points(at))), [0.0, 1.0, 0.5, 1.0, 2.0, 1.5, 2.0]
        )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_one_step_polygon(self, dtype: type) -> None:
        """So too a polygon one step wide."""
        x = [1.0, 1.0 + _ULP, 1.0 + _ULP, 1.0]
        f = (np.asarray(x, dtype=dtype).astype(np.float64) - 1.0) / _ULP
        ds = _polygon(x, [0.0, 0.0, 1.0, 1.0], f, dtype=dtype)
        at = [(1.0, 0.5), (1.0 + _ULP, 0.5), (1.0 + _ULP / 2, 0.5)]
        np.testing.assert_array_equal(_values(ds.probe(at)), [0.0, 1.0, 0.5])

    @pytest.mark.parametrize("zones", [[0, 1], [1, 0]])
    def test_zone_holding_it_first(self, zones: list[int]) -> None:
        """A later zone holding a point as stored wins over an earlier one near.

        Zone 0 has boxes 0 and 3 steps past 1, zone 1 the box 1 step past it
        between, holding x = 1 + 2 steps, one step from the first box's face.
        """
        ds = _ulp_zones([0, 3], [1])
        at = [(2.0, 0.5, 0.5), (2.0, 0.0, 0.0), (1.5, 0.5, 0.5)]
        np.testing.assert_array_equal(
            _values(ds.probe(self._points(at), zones=zones)), [2.0, 2.0, 1.5]
        )


class TestPrecedence:
    """A point in several zones takes the first, in the order of the zones given."""

    @staticmethod
    def _overlapping() -> Dataset:
        """Two transient zones over the same square: strand 2, then strand 1."""
        ds = Dataset()
        for strand, p in ((2, 200.0), (1, 100.0)):
            x, y = np.meshgrid([0.0, 1.0], [0.0, 1.0], indexing="ij")
            ds.create_ordered_zone(
                data={"x": x, "y": y, "p": np.full(x.shape, p)},
                solution_time=0.0,
                strand_id=strand,
            )
        ds.set_grid("x", "y")
        return ds

    @pytest.mark.parametrize(
        ("zones", "expected"), [(None, 200.0), ([0, 1], 200.0), ([1, 0], 100.0)]
    )
    def test_zones_order(self, zones: list[int] | None, expected: float) -> None:
        """The first zone given, or of the dataset, wins, whatever its strand."""
        with pytest.warns(UserWarning):
            probe = self._overlapping().probe((0.5, 0.5), zones=zones)
        np.testing.assert_array_equal(_values(probe, "p"), expected)

    def test_same_zone_every_time(self) -> None:
        """A strand keeps its place at every time, the zones listed in any order."""
        ds = Dataset()
        for t, order in ((0.0, (2, 1)), (1.0, (1, 2))):
            for strand in order:
                x, y = np.meshgrid([0.0, 1.0], [0.0, 1.0], indexing="ij")
                ds.create_ordered_zone(
                    data={"x": x, "y": y, "p": np.full(x.shape, 100.0 * strand + t)},
                    solution_time=t,
                    strand_id=strand,
                )
        ds.set_grid("x", "y")
        with pytest.warns(UserWarning):
            probe = ds.probe((0.5, 0.5))
        values = [float(np.asarray(z["p"])[0]) for z in probe.zones]
        assert values == [200.0, 201.0]


def _transient() -> Dataset:
    """Return one block per time on one strand, ``f`` moving with time."""
    ds = Dataset()
    for t in (0.0, 1.0, 2.0):
        _block(ds, f"t{t:g}", solution_time=t, strand_id=1)
        ds.zones[-1]["f"] = np.asarray(ds.zones[-1]["f"]) + t
        if len(ds.zones) > 1:
            ds.zones[-1].share_variables(["x", "y", "z"], ds.zones[0])
    ds.set_grid("x", "y", "z")
    return ds


class TestTime:
    """A probe per time, which stacks to a time history."""

    def test_history(self) -> None:
        """Transient zones give a probe per time, one strand, that stacks.

        Demonstrates:
        - A static zone holds points at every time
        - ``stack_time`` turns the probes into a history of each point
        """
        ds = _transient()
        _block(ds, "static", shift=2.0)
        probe = ds.probe([(0.5, 0.5, 0.5), (2.5, 0.5, 0.5)])
        assert [(z.solution_time, z.strand_id) for z in probe.zones] == [
            (0.0, 1),
            (1.0, 1),
            (2.0, 1),
        ]
        history = probe.stack_time().zones[0]
        assert history.dimensions == (2, 3, 1)
        base = _linear(0.5, 0.5, 0.5)
        np.testing.assert_allclose(history["f"][0], base + np.array([0.0, 1.0, 2.0]))
        np.testing.assert_allclose(history["f"][1], _linear(2.5, 0.5, 0.5))

    def test_strand(self) -> None:
        """``strand_id=`` sets the strand of transient probes."""
        probe = _transient().probe((0.5, 0.5, 0.5), strand_id=4)
        assert {z.strand_id for z in probe.zones} == {4}


# ======================================================================================
# Scaling by a point
# ======================================================================================


def _flow() -> Dataset:
    """Return a block of uniform flow ``U, V, p``, and a field ``q`` that is 0 there."""
    ds = Dataset()
    i, j, k = np.meshgrid(*(np.linspace(0, 1, 4),) * 3, indexing="ij")
    ds.create_ordered_zone(
        data={
            "x": i,
            "y": j,
            "z": k,
            "U": np.full(i.shape, 3.0),
            "V": np.full(i.shape, 4.0),
            "p": 1.0e5 + 10.0 * i,
            "q": i,
        }
    )
    ds.set_grid("x", "y", "z")
    ds.set_reference_variable(u="U", v="V")
    return ds


class TestNormalize:
    """``normalize(by=probe)`` divides by the values at a point."""

    def test_by_point(self) -> None:
        """Every variable with a value is divided by it, velocity by the speed.

        Demonstrates:
        - The grid is left out, a zero value is skipped with a warning
        - The method ``point`` is kept, written and undone by ``denormalize``
        """
        ds = _flow()
        ref = ds.probe((0.0, 0.5, 0.5))
        with pytest.warns(UserWarning, match=r"\['q'\]"):
            names = ds.normalize(by=ref)
        assert names == ["U", "V", "p"]
        zone = ds.zones[0]
        np.testing.assert_allclose(zone["U"], 0.6)
        np.testing.assert_allclose(zone["V"], 0.8)
        assert zone["p"][0, 0, 0] == pytest.approx(1.0)
        assert ds.reference.normalized()["U"] == (5.0, "point")
        ds.write("scaled.szplt")
        back = Dataset("scaled.szplt")
        assert back.reference.normalized() == ds.reference.normalized()
        back.denormalize()
        np.testing.assert_allclose(back.zones[0]["U"], 3.0)

    def test_named(self) -> None:
        """Variables named must have a value other than zero at the point."""
        ds = _flow()
        ref = ds.probe((0.0, 0.5, 0.5))
        assert ds.normalize(["p"], by=ref) == ["p"]
        with pytest.raises(ValueError, match="zero"):
            ds.normalize(["q"], by=ref)
        outside = ds.probe((5.0, 0.5, 0.5))
        with pytest.raises(ValueError, match="no value"):
            ds.normalize(["U"], by=outside)

    def test_mapping(self) -> None:
        """A mapping gives each variable its scale, velocity components as given."""
        ds = _flow()
        assert ds.normalize(by={"U": 3.0, "p": 1.0e5}) == ["U", "p"]
        np.testing.assert_allclose(ds.zones[0]["U"], 1.0)
        assert ds.reference.normalized()["U"] == (3.0, "value")

    def test_outside(self) -> None:
        """A probe of a point in no zone has nothing to scale by."""
        ds = _flow()
        with pytest.raises(ValueError, match="no zone"):
            ds.normalize(by=ds.probe((5.0, 0.5, 0.5)))
        assert ds.reference.normalized() == {}

    def test_mapping_grid(self) -> None:
        """A mapping that names grid variables scales them too."""
        ds = _flow()
        names = ds.normalize(by={"x": 0.5, "y": 0.5, "z": 0.5, "p": 1.0e5})
        assert names == ["x", "y", "z", "p"]
        np.testing.assert_allclose(ds.zones[0]["x"][-1, 0, 0], 2.0)

    def test_all_or_nothing(self) -> None:
        """A scale that cannot be used leaves every variable as it was."""
        ds = _flow()
        with pytest.raises(ValueError, match="'q'"):
            ds.normalize(["p", "U", "q"], by={"p": 1.0e5, "U": 3.0, "q": 0.0})
        assert ds.reference.normalized() == {}
        np.testing.assert_allclose(ds.zones[0]["U"], 3.0)

    def test_one_point_only(self) -> None:
        """A probe of more than one point gives no single scale."""
        ds = _flow()
        with pytest.raises(ValueError, match="one point"):
            ds.normalize(by=ds.probe([(0.1, 0.1, 0.1), (0.2, 0.2, 0.2)]))

    def test_last_time(self) -> None:
        """A transient probe scales by its values at the last time."""
        ds = _transient()
        ref = ds.probe((0.5, 0.5, 0.5))
        ds.normalize(["f"], by=ref)
        scale = _linear(0.5, 0.5, 0.5) + 2.0
        assert ds.reference.normalized()["f"][0] == pytest.approx(scale)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
