#!/usr/bin/env python3
"""pytest tests for values at points: ``Dataset.probe``, and scaling by a point.

The zones hold a linear function of the grid, so a probe is right when it returns
that function at the point. The tests double as a reference:

* Points given as rows or as ``x=, y=, z=``, inside, on a boundary or node, and
  outside the zones.
* Every kind of cell: ordered, FE, FEMIXED, polygons and polyhedra.
* Several zones holding a point, cell-centered values and passive variables.
* Transient zones: a probe per time, stacked to a time history.
* ``nondimensionalize(by=...)`` with a probe of one point or a mapping.

Run directly:

    $ python tests/test_dataset_probe.py -v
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

    def test_nondimensional(self) -> None:
        """Probes keep the nondimensional state of the values, and of the grid."""
        ds = _cube()
        ds.nondimensionalize(["f", "x"], by=2.0)
        probe = ds.probe((0.2, 0.5, 0.5))
        assert probe.reference.nondimensional() == {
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


# ======================================================================================
# Time
# ======================================================================================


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


class TestNondimensionalize:
    """``nondimensionalize(by=probe)`` divides by the values at a point."""

    def test_by_point(self) -> None:
        """Every variable with a value is divided by it, velocity by the speed.

        Demonstrates:
        - The grid is left out, a zero value is skipped with a warning
        - The method ``point`` is kept, written and undone by ``redimensionalize``
        """
        ds = _flow()
        ref = ds.probe((0.0, 0.5, 0.5))
        with pytest.warns(UserWarning, match=r"\['q'\]"):
            names = ds.nondimensionalize(by=ref)
        assert names == ["U", "V", "p"]
        zone = ds.zones[0]
        np.testing.assert_allclose(zone["U"], 0.6)
        np.testing.assert_allclose(zone["V"], 0.8)
        assert zone["p"][0, 0, 0] == pytest.approx(1.0)
        assert ds.reference.nondimensional()["U"] == (5.0, "point")
        ds.write("scaled.szplt")
        back = Dataset("scaled.szplt")
        assert back.reference.nondimensional() == ds.reference.nondimensional()
        back.redimensionalize()
        np.testing.assert_allclose(back.zones[0]["U"], 3.0)

    def test_named(self) -> None:
        """Variables named must have a value other than zero at the point."""
        ds = _flow()
        ref = ds.probe((0.0, 0.5, 0.5))
        assert ds.nondimensionalize(["p"], by=ref) == ["p"]
        with pytest.raises(ValueError, match="zero"):
            ds.nondimensionalize(["q"], by=ref)
        outside = ds.probe((5.0, 0.5, 0.5))
        with pytest.raises(ValueError, match="no value"):
            ds.nondimensionalize(["U"], by=outside)

    def test_mapping(self) -> None:
        """A mapping gives each variable its scale, velocity components as given."""
        ds = _flow()
        assert ds.nondimensionalize(by={"U": 3.0, "p": 1.0e5}) == ["U", "p"]
        np.testing.assert_allclose(ds.zones[0]["U"], 1.0)
        assert ds.reference.nondimensional()["U"] == (3.0, "value")

    def test_outside(self) -> None:
        """A probe of a point in no zone has nothing to scale by."""
        ds = _flow()
        with pytest.raises(ValueError, match="no zone"):
            ds.nondimensionalize(by=ds.probe((5.0, 0.5, 0.5)))
        assert ds.reference.nondimensional() == {}

    def test_mapping_grid(self) -> None:
        """A mapping that names grid variables scales them too."""
        ds = _flow()
        names = ds.nondimensionalize(by={"x": 0.5, "y": 0.5, "z": 0.5, "p": 1.0e5})
        assert names == ["x", "y", "z", "p"]
        np.testing.assert_allclose(ds.zones[0]["x"][-1, 0, 0], 2.0)

    def test_all_or_nothing(self) -> None:
        """A scale that cannot be used leaves every variable as it was."""
        ds = _flow()
        with pytest.raises(ValueError, match="'q'"):
            ds.nondimensionalize(["p", "U", "q"], by={"p": 1.0e5, "U": 3.0, "q": 0.0})
        assert ds.reference.nondimensional() == {}
        np.testing.assert_allclose(ds.zones[0]["U"], 3.0)

    def test_one_point_only(self) -> None:
        """A probe of more than one point gives no single scale."""
        ds = _flow()
        with pytest.raises(ValueError, match="one point"):
            ds.nondimensionalize(by=ds.probe([(0.1, 0.1, 0.1), (0.2, 0.2, 0.2)]))

    def test_last_time(self) -> None:
        """A transient probe scales by its values at the last time."""
        ds = _transient()
        ref = ds.probe((0.5, 0.5, 0.5))
        ds.nondimensionalize(["f"], by=ref)
        scale = _linear(0.5, 0.5, 0.5) + 2.0
        assert ds.reference.nondimensional()["f"][0] == pytest.approx(scale)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
