#!/usr/bin/env python3
"""pytest tests for geometric cuts of a dataset: ``Dataset.slice`` and ``slice_line``.

Each test cuts small zones whose values are a linear function of the grid, so a cut
is right when its values are that function of its points: linear interpolation
along the edges of the cells is exact for them. The tests double as a reference:

* Planes by a grid value, by coefficients, many parallel planes, and the line or
  point where two or three planes meet.
* Ordered output where the zone allows it, unstructured output otherwise: every
  zone type, FEMIXED and polyhedra included.
* One slice per zone, one per time, or one per connected region.
* Transient zones on a grid that does not move, cut once, slices sharing a grid.
* Straight lines through the zones, clipped and ordered from start to end.
* Writing the slices to every format.

Run directly:

    $ python tests/test_dataset_slice.py -v
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest
from create_test_data import (
    create_femixed_block,
    create_femixed_surface,
    create_femixed_volume,
    create_poly_bconn_fine,
    create_polyhedron_cube_pair,
    create_polyhedron_mixed_faces,
)

import tecio
from tecio import Dataset, ZoneType, _cut, _slicing

FORMATS: list[str] = ["szplt", "plt", "dat"]


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, away from an alias file of the machine."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


def _linear(*coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return ``1 + 2 x - 3 y + 0.5 z``, of as many coordinates as given."""
    out = 1.0 + 2.0 * coords[0] - 3.0 * coords[1]
    if len(coords) > 2:
        out = out + 0.5 * coords[2]
    return out


def _block(
    ds: Dataset,
    title: str = "block",
    shift: float = 0.0,
    n: int = 5,
    warp: bool = True,
    **kwargs,
) -> None:
    """Add an ordered ``n``-cube of a warped unit cube, shifted along x, with ``f``."""
    i, j, k = np.meshgrid(*(np.linspace(0.0, 1.0, n),) * 3, indexing="ij")
    x = i + shift + (0.1 * np.sin(3.0 * j) if warp else 0.0)
    y = j + (0.05 * k if warp else 0.0)
    z = k
    ds.create_ordered_zone(
        title=title, data={"x": x, "y": y, "z": z, "f": _linear(x, y, z)}, **kwargs
    )


def _cube(n: int = 5, warp: bool = True) -> Dataset:
    """Return one ordered block, grid ``x``, ``y``, ``z``."""
    ds = Dataset()
    _block(ds, n=n, warp=warp)
    ds.set_grid("x", "y", "z")
    return ds


def _assert_linear(ds: Dataset) -> None:
    """Check every zone of *ds* holds the linear field of its own points."""
    assert ds.zones
    for zone in ds.zones:
        coords = [np.asarray(zone[name], dtype=np.float64) for name in ds.grid]
        np.testing.assert_allclose(zone["f"], _linear(*coords), atol=1e-12)


def _area(zone) -> float:
    """Return the area of an FE surface of quadrilaterals or polygons."""
    xyz = np.column_stack([np.ravel(zone[n]) for n in ("x", "y", "z")])
    if zone.zone_type is ZoneType.FEPOLYGON:
        nodes = np.asarray(zone.face_nodes).reshape(-1, 2)
        left = np.asarray(zone.face_left_elements)
        right = np.asarray(zone.face_right_elements)
        total = 0.0
        for cell in range(zone.num_elements):
            edges = nodes[(left == cell) | (right == cell)]
            centre = xyz[np.unique(edges)].mean(axis=0)
            for a, b in edges:
                total += 0.5 * np.linalg.norm(
                    np.cross(xyz[a] - centre, xyz[b] - centre)
                )
        return total
    cells = np.asarray(zone.node_map)
    a, b, c, d = (xyz[cells[:, n]] for n in range(4))
    return float(0.5 * np.linalg.norm(np.cross(c - a, d - b), axis=1).sum())


# ======================================================================================
# Planes
# ======================================================================================


class TestPlanes:
    """Planes by a grid value or by coefficients, and where planes meet."""

    def test_axis_plane(self) -> None:
        """``x=`` cuts at a value of the first grid variable, an ordered JK zone.

        Demonstrates:
        - Each line of I crosses the plane once, so the slice is ordered
        - Every point lies on the plane, every value is interpolated exactly
        - The title adds the cut, an auxiliary item ``Slice`` describes it
        """
        ds = _cube()
        out = ds.slice(x=0.5)
        zone = out.zones[0]
        assert zone.zone_type is ZoneType.ORDERED
        assert zone.dimensions == (5, 5, 1)
        np.testing.assert_allclose(zone["x"], 0.5)
        _assert_linear(out)
        assert zone.title == "block: x = 0.5"
        assert zone.auxdata["Slice"] == "x = 0.5"
        assert out.grid == ds.grid
        assert out.variable_names == ds.variable_names

    def test_many_planes(self) -> None:
        """An array of values gives a slice per value, in order."""
        out = _cube().slice(z=[0.25, 0.5, 0.75])
        assert [z.title for z in out.zones] == [
            "block: z = 0.25",
            "block: z = 0.5",
            "block: z = 0.75",
        ]
        _assert_linear(out)

    @pytest.mark.parametrize(
        ("plane", "area"),
        [
            ((1.0, 0.0, 0.0, -0.33), 1.0),
            ((1.0, 1.0, 0.0, -0.8), 0.8 * np.sqrt(2.0)),
            ((1.0, 1.0, 1.0, -1.5), 0.75 * np.sqrt(3.0)),
        ],
    )
    def test_plane_area(self, plane: tuple[float, ...], area: float) -> None:
        """A cut of a unit cube by ``A x + B y + C z + D = 0`` has the exact area.

        Demonstrates:
        - ``plane=`` takes the coefficients, the cut crossing cells at any angle
        - The FE cut of the same cube has the same area as the exact section
        """
        fe = _cube(n=6, warp=False).to_fe()
        zone = fe.slice(plane=plane).zones[0]
        assert zone.zone_type is ZoneType.FEQUADRILATERAL
        assert _area(zone) == pytest.approx(area)
        _assert_linear(fe.slice(plane=plane))

    def test_plane_on_grid_nodes(self) -> None:
        """A plane through a layer of nodes takes those nodes, no slivers."""
        out = _cube(n=6, warp=False).to_fe().slice(x=0.4)
        zone = out.zones[0]
        assert zone.num_nodes == 36
        assert zone.num_elements == 25
        assert _area(zone) == pytest.approx(1.0)

    def test_line_and_point(self) -> None:
        """Two values cut a line, three a point.

        Demonstrates:
        - ``x=, y=`` is the line where the planes meet, I-ordered along z
        - ``x=, y=, z=`` is one point
        """
        ds = _cube(warp=False)
        line = ds.slice(x=0.3, y=0.6).zones[0]
        assert line.zone_type is ZoneType.ORDERED
        assert line.title == "block: x = 0.3, y = 0.6"
        np.testing.assert_allclose(line["z"], np.linspace(0.0, 1.0, 5))
        point = ds.slice(x=0.3, y=0.6, z=0.7)
        assert point.zones[0].num_nodes == 1
        _assert_linear(point)

    @pytest.mark.parametrize("value", [0.0, 1.0])
    @pytest.mark.parametrize("fe", [False, True])
    def test_boundary(self, value: float, fe: bool) -> None:
        """A plane on either boundary of a zone cuts its face, ordered or FE."""
        ds = _cube(warp=False)
        if fe:
            ds = ds.to_fe()
        (zone,) = ds.slice(z=value).zones
        np.testing.assert_allclose(zone["z"], value)
        if fe:
            assert _area(zone) == pytest.approx(1.0)
        else:
            assert zone.dimensions == (5, 5, 1)

    def test_miss(self) -> None:
        """A plane that misses every zone gives an empty dataset."""
        out = _cube().slice(x=5.0)
        assert len(out.zones) == 0
        assert out.variable_names == ["x", "y", "z", "f"]

    def test_index_cut(self) -> None:
        """``i=``, ``j=`` and ``k=`` cut ordered zones at a node index, as ``isel``."""
        out = _cube().slice(k=2)
        assert out.zones[0].dimensions == (5, 5, 1)
        np.testing.assert_allclose(out.zones[0]["z"], 0.5)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({}, "Give a cut"),
            ({"x": 0.5, "plane": (1, 0, 0, 0)}, "not both"),
            ({"x": 0.5, "i": 1}, "not both"),
            ({"plane": (1, 0, 0)}, "4 coefficients"),
            ({"x": [0.1, 0.2], "y": 0.5}, "single values"),
            ({"x": 0.5, "group": "every"}, "group"),
        ],
    )
    def test_errors(self, kwargs: dict, match: str) -> None:
        """Wrong arguments raise ``ValueError`` saying what is wrong."""
        with pytest.raises(ValueError, match=match):
            _cube().slice(**kwargs)

    def test_no_grid(self) -> None:
        """A dataset without a grid can not be cut by planes."""
        ds = Dataset()
        ds.create_ordered_zone(data={"a": np.zeros((2, 2))})
        with pytest.raises(ValueError, match="Set the grid"):
            ds.slice(x=0.0)


# ======================================================================================
# Zone types
# ======================================================================================


def _wall() -> Dataset:
    """Return a warped ordered surface of 12 x 1 x 9 nodes, ``f`` and ``f2`` of x, z."""
    i, k = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 9), indexing="ij")
    x = (i + 0.1 * np.sin(3.0 * k))[:, None, :]
    z = (k**2 + 0.05 * i)[:, None, :]
    y = (0.02 * i * k)[:, None, :]
    ds = Dataset()
    ds.create_ordered_zone(
        title="wall",
        data={"x": x, "y": y, "z": z, "f": _linear(x, y, z), "f2": _linear(x, z)},
    )
    return ds


def _femixed(builder: Callable, *args) -> Dataset:
    """Return a dataset of one FEMIXED zone built by *builder*, with ``f``."""
    *coords, shapes, maps = builder(*args)
    names = ("x", "y", "z")[: len(coords)]
    data = dict(zip(names, coords, strict=True))
    ds = Dataset()
    ds.create_femixed_zone(
        data={**data, "f": _linear(*coords)}, cell_shapes=shapes, node_maps=maps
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


class TestZoneTypes:
    """Every kind of zone cuts exactly, to a zone of one dimension less."""

    def test_fe_brick(self) -> None:
        """An FEBRICK zone cuts to FEQUADRILATERAL, the same values as ordered."""
        ds = _cube()
        out = ds.to_fe().slice(plane=(1.0, 1.0, 1.0, -1.4))
        assert out.zones[0].zone_type is ZoneType.FEQUADRILATERAL
        _assert_linear(out)

    def test_femixed_block(self) -> None:
        """Hexahedra and tetrahedra of one FEMIXED zone cut together, no gaps."""
        ds = _femixed(create_femixed_block, 4)
        out = ds.slice(x=2.5)
        _assert_linear(out)
        zone = out.zones[0]
        assert _area(zone) == pytest.approx(16.0)

    def test_femixed_shapes(self) -> None:
        """Tetrahedra, pyramids, prisms and hexahedra cut exactly."""
        ds = _femixed(create_femixed_volume)
        _assert_linear(ds.slice(z=0.3))
        _assert_linear(ds.slice(y=0.3))

    @pytest.mark.parametrize(
        "builder", [create_polyhedron_cube_pair, create_polyhedron_mixed_faces]
    )
    def test_polyhedra(self, builder: Callable) -> None:
        """Polyhedra cut to an FEPOLYGON zone, a polygon per cell cut."""
        ds = _polyhedra(builder)
        out = ds.slice(x=0.27)
        zone = out.zones[0]
        assert zone.zone_type is ZoneType.FEPOLYGON
        _assert_linear(out)

    def test_polyhedron_pair_area(self) -> None:
        """Two stacked unit cubes cut lengthwise give two unit squares."""
        out = _polyhedra(create_polyhedron_cube_pair).slice(x=0.5)
        zone = out.zones[0]
        assert zone.num_elements == 2
        assert _area(zone) == pytest.approx(2.0)

    def test_surfaces_to_lines(self) -> None:
        """With a 2-D grid, surfaces cut to lines.

        Demonstrates:
        - An ordered surface cuts to an I-ordered line
        - FEQUADRILATERAL, FEMIXED and FEPOLYGON surfaces cut to lines too
        """
        i, j = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 6), indexing="ij")
        x, y = i + 0.1 * j * j, j
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "f": _linear(x, y)})
        ds.set_grid("x", "y")
        ordered = ds.slice(x=0.5).zones[0]
        assert ordered.zone_type is ZoneType.ORDERED
        assert ordered.dimensions == (6, 1, 1)
        _assert_linear(ds.slice(x=0.5))
        _assert_linear(ds.to_fe().slice(plane=(1.0, 1.0, -1.1)))
        _assert_linear(_femixed(create_femixed_surface).slice(x=0.513))

        x, y, faces, left, right = create_poly_bconn_fine()
        poly = Dataset()
        poly.create_poly_zone(
            zone_type="FEPOLYGON",
            data={"x": x, "y": y, "f": _linear(x, y)},
            face_nodes=faces,
            face_left_elements=left,
            face_right_elements=right,
        )
        poly.set_grid("x", "y")
        _assert_linear(poly.slice(x=float(np.median(x)) + 0.013))

    def test_wall_surface(self) -> None:
        """An I x 1 x K surface, as a wall, cuts to a K line, in 2-D or 3-D grids.

        Demonstrates:
        - With a 2-D grid of ``x``, ``z`` the surface is cut as a plane
        - With a 3-D grid and only surfaces, the surfaces are cut to lines
        - ``slice_line`` crosses it, exact on the way
        """
        ds = _wall()
        ds.set_grid("x", "z")
        line = ds.slice(x=0.5).zones[0]
        assert line.zone_type is ZoneType.ORDERED
        assert line.dimensions == (9, 1, 1)
        np.testing.assert_allclose(line["f2"], _linear(line["x"], line["z"]))
        cross = ds.slice_line((0.1, 0.2), (0.9, 0.7))
        zone = cross.zones[0]
        np.testing.assert_allclose(zone["f2"], _linear(zone["x"], zone["z"]))
        ds.set_grid("x", "y", "z")
        line = ds.slice(x=0.5).zones[0]
        assert line.dimensions == (9, 1, 1)
        _assert_linear(ds.slice(x=0.5))

    def test_mixed_locations(self) -> None:
        """A variable nodal in one zone and cell-centered in another joins nodal.

        Demonstrates:
        - Each zone is read at its own location, cell values averaged to nodes
        - A zone where the variable is passive has NaN
        """
        ds = _three_blocks()
        ds.zones[0].add_variable("c", np.ones((4, 4, 4)), location="cell")
        ds.zones[1].add_variable("c", np.full((5, 5, 5), 2.0))
        with pytest.warns(UserWarning, match=r"values of \['c'\] differ"):
            zone = ds.slice(z=0.3, group="all").zones[0]
        assert zone["c"].location is tecio.ValueLocation.NODAL
        c, x = np.asarray(zone["c"]), np.asarray(zone["x"])
        np.testing.assert_array_equal(c[x < 1.0], 1.0)
        np.testing.assert_array_equal(c[(x > 1.0) & (x <= 2.0)], 2.0)
        assert np.isnan(c[x >= 3.0]).all()

    def test_normalized(self) -> None:
        """Slices keep the normalized state of the values they come from."""
        ds = _cube()
        ds.set_reference_variable(pressure="f")
        ds.set_reference_constant(pressure=2.0)
        ds.normalize()
        for group in ("zone", "all"):
            out = ds.slice(x=0.5, group=group)
            assert out.reference.normalized() == {"f": (2.0, "reference")}

    def test_cell_values(self) -> None:
        """A cut cell keeps the value of the cell it was cut from.

        Demonstrates:
        - Cell-centered values make the slice unstructured, one value per piece
        """
        ds = _cube(warp=False)
        ds.add_variable(
            "c", np.arange(64.0).reshape(4, 4, 4, order="F"), location="cell"
        )
        out = ds.slice(x=0.6)
        zone = out.zones[0]
        assert zone.zone_type is ZoneType.FEQUADRILATERAL
        assert zone["c"].location is tecio.ValueLocation.CELL_CENTERED
        np.testing.assert_array_equal(np.unique(np.ravel(zone["c"]) % 4), [2])
        _assert_linear(out)

    def test_default_zones(self) -> None:
        """Without ``zones=``, only zones of the grid's dimension are cut."""
        ds = _cube()
        ds.create_fe_zone(
            title="wall",
            zone_type="FEQUADRILATERAL",
            node_map=[[0, 1, 2, 3]],
            data={
                "x": np.array([0.0, 1.0, 1.0, 0.0]),
                "y": np.array([0.0, 0.0, 1.0, 1.0]),
                "z": np.zeros(4),
                "f": np.zeros(4),
            },
        )
        assert [z.title for z in ds.slice(x=0.5).zones] == ["block: x = 0.5"]
        line = ds.slice(x=0.5, zones=["wall"]).zones[0]
        assert line.title == "wall: x = 0.5"
        assert line.num_nodes == 2


# ======================================================================================
# Groups
# ======================================================================================


def _three_blocks() -> Dataset:
    """Return blocks at x 0-1 and 1-2, which touch, and 3-4, apart from them."""
    ds = Dataset()
    for title, shift in (("A", 0.0), ("B", 1.0), ("C", 3.0)):
        _block(ds, title, shift, warp=False)
    ds.set_grid("x", "y", "z")
    return ds


class TestGroups:
    """One slice per zone, per time, or per connected region."""

    def test_zone(self) -> None:
        """``group="zone"``, the default, gives a slice per zone, as titled."""
        out = _three_blocks().slice(z=0.3)
        assert [z.title for z in out.zones] == [
            "A: z = 0.3",
            "B: z = 0.3",
            "C: z = 0.3",
        ]

    def test_all(self) -> None:
        """``group="all"`` joins the slices, points that coincide merged."""
        out = _three_blocks().slice(z=0.3, group="all")
        (zone,) = out.zones
        assert zone.title == "Slice: z = 0.3"
        assert zone.num_nodes == 3 * 25 - 5
        assert _area(zone) == pytest.approx(3.0)
        _assert_linear(out)

    def test_region(self) -> None:
        """``group="region"`` gives a zone per connected piece of the cut."""
        out = _three_blocks().slice(z=0.3, group="region")
        assert [z.title for z in out.zones] == [
            "Slice: z = 0.3, region 1",
            "Slice: z = 0.3, region 2",
        ]
        assert [_area(z) for z in out.zones] == pytest.approx([2.0, 1.0])

    def test_zones_subset(self) -> None:
        """``zones=`` cuts only the zones named."""
        out = _three_blocks().slice(z=0.3, zones=["A", 2])
        assert [z.title for z in out.zones] == ["A: z = 0.3", "C: z = 0.3"]


# ======================================================================================
# Time
# ======================================================================================


def _transient(times: tuple[float, ...] = (0.0, 1.0, 2.0)) -> Dataset:
    """Return one block per time, one strand, the grid shared, ``f`` moving with t."""
    ds = Dataset()
    for t in times:
        _block(ds, f"t{t:g}", solution_time=t, strand_id=1)
        ds.zones[-1]["f"] = np.asarray(ds.zones[-1]["f"]) + t
        if len(ds.zones) > 1:
            ds.zones[-1].share_variables(["x", "y", "z"], ds.zones[0])
    ds.set_grid("x", "y", "z")
    return ds


class TestTime:
    """Slices follow the time and strand of their zones."""

    def test_strands(self) -> None:
        """A transient zone's slices take a strand per plane, and keep its times.

        Demonstrates:
        - ``strand_id=`` numbers the strands from another value
        - The slices of one plane stack to a time series
        """
        out = _transient().slice(x=[0.3, 0.7])
        assert [(z.solution_time, z.strand_id) for z in out.zones] == [
            (0.0, 1),
            (1.0, 1),
            (2.0, 1),
            (0.0, 2),
            (1.0, 2),
            (2.0, 2),
        ]
        later = _transient().slice(x=0.3, strand_id=7)
        assert {z.strand_id for z in later.zones} == {7}
        stacked = out.stack_time(zones=[0, 1, 2]).zones[0]
        assert stacked.dimensions == (5, 5, 3)

    def test_static_grid_cut_once(self) -> None:
        """Slices of a grid that does not move share their grid arrays."""
        out = _transient().slice(x=0.3)
        first, *rest = out.zones
        for zone in rest:
            assert zone._vars[1]._values is first._vars[1]._values
        means = [
            float(np.mean(z["f"] - _linear(z["x"], z["y"], z["z"]))) for z in out.zones
        ]
        assert means == pytest.approx([0.0, 1.0, 2.0])

    def test_static_strand(self) -> None:
        """Slices of static zones stay static, ``strand_id=`` or not."""
        out = _three_blocks().slice(z=0.3, strand_id=5)
        assert [z.strand_id for z in out.zones] == [0, 0, 0]

    def test_shared_face(self) -> None:
        """A plane on the face between two zones gives that face once."""
        zone = _three_blocks().slice(x=1.0, group="all").zones[0]
        assert zone.num_elements == 16
        assert _area(zone) == pytest.approx(1.0)

    def test_static_connectivity(self) -> None:
        """FE slices of a static grid share their connectivity too."""
        out = _transient().to_fe().slice(plane=(1.0, 1.0, 1.0, -1.4))
        assert [z.shared_connectivity for z in out.zones] == [None, 0, 0]

    def test_all_per_time(self) -> None:
        """``group="all"`` gives a slice per time, static zones in each."""
        ds = _transient()
        _block(ds, "static", shift=1.0)
        with pytest.warns(UserWarning, match="differ"):
            out = ds.slice(z=0.3, group="all")
        assert [z.solution_time for z in out.zones] == [0.0, 1.0, 2.0]
        assert all(z.num_nodes == 2 * 25 - 5 for z in out.zones)


def _flat_block(ds: Dataset, title: str, x0: float, p: float | None, **kwargs) -> None:
    """Add a 3 x 3 ordered square at x ``x0`` to ``x0 + 1``, constant ``p`` or none."""
    x, y = np.meshgrid(np.linspace(x0, x0 + 1, 3), np.linspace(0, 1, 3), indexing="ij")
    data = {"x": x, "y": y}
    if p is not None:  # without it, the variable is passive here
        data["p"] = np.full(x.shape, p)
    ds.create_ordered_zone(title=title, data=data, **kwargs)


class TestCorrespondence:
    """Slices over time stack only where their points are the same points."""

    def test_regions_follow_strands(self) -> None:
        """Regions keep their strands whatever order their zones come in.

        Demonstrates:
        - Two still blocks, listed A, B at one time and B, A at the next
        - Each region's history is its own block's constant value
        """
        ds = Dataset()
        for t, order in ((0.0, ("A", "B")), (1.0, ("B", "A"))):
            for title in order:
                x0, p, strand = (0.0, 100.0, 1) if title == "A" else (2.0, 200.0, 2)
                _flat_block(ds, title, x0, p, solution_time=t, strand_id=strand)
        ds.set_grid("x", "y")
        out = ds.slice(y=0.5, group="region")
        history = out.stack_time()
        values = sorted(np.unique(np.asarray(z["p"])).tolist() for z in history.zones)
        assert values == [[100.0], [200.0]]

    @pytest.mark.parametrize("group", ["zone", "all", "region"])
    def test_strand_per_sample(self, group: str) -> None:
        """Samples written each as their own strand stack with ``group="mesh"``.

        The strand numbers differ, but the cuts are the same: the slices stack.
        """
        ds = Dataset()
        for n, t in enumerate((0.0, 1.0, 2.0)):
            x, y = np.meshgrid(
                np.linspace(0, 1, 5), np.linspace(0, 1, 3), indexing="ij"
            )
            ds.create_ordered_zone(
                data={"x": x, "y": y, "p": x + t}, solution_time=t, strand_id=n + 1
            )
        ds.set_grid("x", "y")
        out = ds.to_fe().slice(x=0.6, group=group)
        history = out.stack_time(group="mesh")
        assert history.zones[0].dimensions == (3, 3, 1)
        _, p = out.time_series("p", group="mesh")
        np.testing.assert_allclose(p[0], [0.6, 1.6, 2.6])

    def test_other_block_not_stacked(self) -> None:
        """A plane cutting one block, then another, makes no time series of them.

        Demonstrates:
        - Block A is cut at time 0, block B at time 1, both of the same shape
        - With ``group="all"`` the slices take the strands of their blocks
        - The default ``stack_time`` refuses to join them into one history
        """
        ds = Dataset()
        for t in (0.0, 1.0):
            for strand, (x0, p) in enumerate(((0.0, 100.0), (5.0, 200.0)), start=1):
                cut = (t == 0.0) == (strand == 1)
                x, y = np.meshgrid(
                    [x0, x0 + 1.0], [0.0, 1.0] if cut else [2.0, 3.0], indexing="ij"
                )
                ds.create_ordered_zone(
                    data={"x": x, "y": y, "p": np.full(x.shape, p)},
                    solution_time=t,
                    strand_id=strand,
                )
        ds.set_grid("x", "y")
        out = ds.slice(y=0.5, group="all")
        assert [z.strand_id for z in out.zones] == [1, 2]
        with pytest.raises(ValueError, match="only zone of its time series"):
            out.stack_time()

    def test_moving_cut_not_stacked(self) -> None:
        """A cut through other cells at another time does not stack.

        Demonstrates:
        - An FE mesh moved by one cell: as many points and the same connectivity
        - The slices are a series, but ``stack_time`` refuses them
        - Slices through the same cells, the mesh moved within them, still stack
        """
        for shift, stacks in ((0.25, False), (0.01, True)):
            ds = Dataset()
            for n, t in enumerate((0.0, 1.0)):
                x, y = np.meshgrid(
                    np.linspace(0, 1, 5), np.linspace(0, 1, 3), indexing="ij"
                )
                ds.create_ordered_zone(
                    data={"x": x + n * shift, "y": y, "p": x * 0 + t},
                    solution_time=t,
                    strand_id=1,
                )
            ds.set_grid("x", "y")
            out = ds.to_fe().slice(x=0.6)
            assert [z.num_nodes for z in out.zones] == [3, 3]
            if stacks:
                assert out.stack_time().zones[0].dimensions == (3, 2, 1)
            else:
                with pytest.raises(ValueError, match="cut other cells"):
                    out.stack_time()
                with pytest.raises(ValueError, match="cut other cells"):
                    out.time_series("p")


def _u_polygon(reverse: bool = False) -> Dataset:
    """Return one U-shaped polygon, open at the top between x 1 and 2, ``p`` 7.

    With *reverse*, its edges run the other way and the cell is on their right.
    """
    x = np.array([0.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0, 0.0])
    y = np.array([0.0, 0.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0])
    ring = np.arange(8)
    edges = np.column_stack([ring, np.roll(ring, -1)])
    left, right = np.zeros(8, dtype=int), np.full(8, -1)
    if reverse:
        edges, left, right = edges[:, ::-1], right, left
    ds = Dataset()
    ds.create_poly_zone(
        zone_type="FEPOLYGON",
        data={"x": x, "y": y, "p": np.array([7.0])},
        locations={"p": "cell"},
        face_nodes=edges.ravel(),
        face_left_elements=left,
        face_right_elements=right,
    )
    ds.set_grid("x", "y")
    return ds


class TestPolygons:
    """Polygons cut right, concave or not, their cell on either side of a face."""

    @pytest.mark.parametrize("reverse", [False, True])
    def test_concave(self, reverse: bool) -> None:
        """A cut across both arms of a U gives the two pieces inside it.

        Demonstrates:
        - The crossings pair along the line: x 0 to 1 and 2 to 3, not 0-3 and 1-2
        - Boundary faces with the cell on the right give the same, its value kept
        """
        (zone,) = _u_polygon(reverse).slice(y=1.5).zones
        xy = np.column_stack([np.asarray(zone["x"]), np.asarray(zone["y"])])
        pieces = sorted(sorted(xy[list(cell), 0].tolist()) for cell in zone.node_map)
        assert pieces == [[0.0, 1.0], [2.0, 3.0]]
        np.testing.assert_array_equal(zone["p"], 7.0)

    def test_vertex_on_plane(self) -> None:
        """A plane through the inner corners of the U cuts along its base."""
        (zone,) = _u_polygon().slice(y=1.0).zones
        x = np.sort(np.asarray(zone["x"]))
        assert x.min() == 0.0 and x.max() == 3.0
        np.testing.assert_array_equal(zone["p"], 7.0)


class TestExactNodes:
    """A point on a node takes that node's value, whatever its neighbors hold."""

    @staticmethod
    def _nan_left() -> Dataset:
        x, y = np.meshgrid([0.0, 1.0], [0.0, 1.0], indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            data={"x": x, "y": y, "f": np.where(x == 0.0, np.nan, 1.0)}
        )
        ds.set_grid("x", "y")
        return ds

    @pytest.mark.parametrize("fe", [False, True])
    def test_slice_on_nodes(self, fe: bool) -> None:
        """A plane through the nodes at x 1 gives 1, not the NaN at x 0."""
        ds = self._nan_left()
        ds = ds.to_fe() if fe else ds
        (zone,) = ds.slice(x=1.0).zones
        np.testing.assert_array_equal(zone["f"], 1.0)

    def test_line_ending_on_node(self) -> None:
        """A line ending on a node, clipped there, keeps that node's value."""
        (zone,) = self._nan_left().slice_line((1.0, 0.0), (1.0, 1.0)).zones
        np.testing.assert_array_equal(zone["f"], 1.0)


class TestSurfaceLines:
    """A line lying on a surface is found on it."""

    def test_flat_wall(self) -> None:
        """A line on a surface in z = 0, one of its planes the surface's own."""
        x, y = np.meshgrid(np.linspace(0, 2, 9), np.linspace(0, 1, 5), indexing="ij")
        z = np.zeros_like(x)
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z, "f": _linear(x, y, z)})
        ds.set_grid("x", "y", "z")
        (zone,) = ds.slice_line((0.0, 0.5, 0.0), (2.0, 0.5, 0.0)).zones
        np.testing.assert_allclose(zone["x"], np.linspace(0, 2, 9))
        _assert_linear(ds.slice_line((0.0, 0.5, 0.0), (2.0, 0.5, 0.0)))

    def test_single_precision_wall(self) -> None:
        """A float32 wall at y 0.07, which float32 holds only to 3e-10, is found."""
        x, z = np.meshgrid(
            np.linspace(0.2, 0.47, 28), np.linspace(0, 0.003, 7), indexing="ij"
        )
        y = np.full_like(x, 0.07)
        ds = Dataset()
        ds.create_ordered_zone(
            data={
                "x": x.astype(np.float32),
                "y": y.astype(np.float32),
                "z": z.astype(np.float32),
                "f": _linear(x, y, z).astype(np.float32),
            }
        )
        ds.set_grid("x", "y", "z")
        (zone,) = ds.slice_line((0.25, 0.07, 0.001), (0.45, 0.07, 0.001)).zones
        np.testing.assert_allclose(
            np.asarray(zone["x"])[[0, -1]], [0.25, 0.45], rtol=1e-6
        )

    def test_tilted_wall(self) -> None:
        """A line on a tilted surface, its planes holding it to rounding only."""
        u, v = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 6), indexing="ij")
        x, y, z = u, 0.6 * v, 0.8 * v + 0.3 * u
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z, "f": _linear(x, y, z)})
        ds.set_grid("x", "y", "z")
        start, end = (0.0, 0.3, 0.4), (1.0, 0.3, 0.7)
        out = ds.slice_line(start, end)
        (zone,) = out.zones
        assert zone.num_nodes >= 7
        np.testing.assert_allclose(np.asarray(zone["x"])[[0, -1]], [0.0, 1.0])
        _assert_linear(out)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_translated_wall(self, dtype: type) -> None:
        """A wall far along x is no nearer the plane z = 0.1 for it.

        Demonstrates:
        - A line above a float32 surface at x 1e6 misses it, though the
          rounding of x there is 0.06
        - The line on the surface is found
        """
        x, y = np.meshgrid(1e6 + np.linspace(0, 2, 5), [0.0, 1.0], indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            data={
                "x": x.astype(dtype),
                "y": y.astype(dtype),
                "z": np.zeros(x.shape, dtype),
                "f": np.ones(x.shape),
            }
        )
        ds.set_grid("x", "y", "z")
        assert not ds.slice_line((1e6, 0.5, 0.1), (1e6 + 2, 0.5, 0.1)).zones
        (zone,) = ds.slice_line((1e6, 0.5, 0.0), (1e6 + 2, 0.5, 0.0)).zones
        np.testing.assert_allclose(zone["y"], 0.5)

    def test_warped_saddle(self) -> None:
        """A warped ordered surface whose lines cross the plane from either side.

        Demonstrates:
        - Its lines each cross the plane once, but from either side: the face
          between them is a saddle, cut as the FE zone's, in two pieces
        """
        x, y = np.meshgrid([0.0, 1.0], [0.0, 1.0], indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            data={"x": x, "y": y, "z": (2.0 * x - 1.0) * (2.0 * y - 1.0)}
        )
        ds.set_grid("x", "y", "z")
        (ordered,) = ds.slice(plane=(0.0, 0.0, 1.0, 0.25)).zones
        (fe,) = ds.to_fe().slice(plane=(0.0, 0.0, 1.0, 0.25)).zones
        assert ordered.zone_type is fe.zone_type is ZoneType.FELINESEG
        assert ordered.num_elements == 2
        for name in "xyz":
            np.testing.assert_array_equal(ordered[name], fe[name])
        np.testing.assert_array_equal(np.asarray(ordered.node_map), fe.node_map)

    def test_long_wall(self) -> None:
        """A wall 1e6 long is not in a plane 1e-4 above it."""
        x, y = np.meshgrid(np.linspace(0, 1e6, 5), [0.0, 1.0], indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            data={"x": x, "y": y, "z": np.zeros_like(x), "f": np.ones_like(x)}
        )
        ds.set_grid("x", "y", "z")
        assert not ds.slice_line((0.0, 0.5, 1e-4), (1e6, 0.5, 1e-4)).zones
        assert len(ds.slice_line((0.0, 0.5, 0.0), (1e6, 0.5, 0.0)).zones) == 1


class TestJoinedPoints:
    """Points joined from several zones: the first finite value, and a warning."""

    @staticmethod
    def _pair(a: float | None, b: float | None) -> Dataset:
        ds = Dataset()
        _flat_block(ds, "A", 0.0, a)
        _flat_block(ds, "B", 1.0, b)
        ds.set_grid("x", "y")
        return ds

    def test_values_differ(self) -> None:
        """Blocks of 100 and 200 meet at x 1: a warning, and each zone apart."""
        ds = self._pair(100.0, 200.0)
        with pytest.warns(UserWarning, match=r"values of \['p'\] differ"):
            (zone,) = ds.slice_line((0.0, 0.5), (2.0, 0.5)).zones
        np.testing.assert_array_equal(zone["p"], [100.0, 100.0, 100.0, 200.0, 200.0])
        by_zone = ds.slice_line((0.0, 0.5), (2.0, 0.5), group="zone")
        assert [np.unique(z["p"]).tolist() for z in by_zone.zones] == [[100.0], [200.0]]

    def test_passive_first(self) -> None:
        """A zone without the variable leaves the joined point to the next zone."""
        (zone,) = self._pair(None, 200.0).slice_line((0.0, 0.5), (2.0, 0.5)).zones
        p = np.asarray(zone["p"])
        assert np.isnan(p[:2]).all()
        np.testing.assert_array_equal(p[2:], 200.0)

    def test_values_agree(self) -> None:
        """Zones agreeing where they meet give no warning."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._pair(5.0, 5.0).slice_line((0.0, 0.5), (2.0, 0.5))


class TestInterfaces:
    """Points of zones join within rounding of their nodes, wherever they are.

    Blocks of a unit cube at x = 0 and 1 + *gap*, and one far away that no
    line of these tests reaches unless said.
    """

    @staticmethod
    def _blocks(gap: float, far: float = 4.0, shift: float = 0.0) -> Dataset:
        ds = Dataset()
        for title, x0 in (("A", 0.0), ("B", 1.0 + gap), ("C", far)):
            _block(ds, title, shift + x0, n=3, warp=False)
        ds.set_grid("x", "y", "z")
        return ds

    @staticmethod
    def _xs(out: Dataset, shift: float = 0.0) -> list[list[float]]:
        return [(np.asarray(z["x"]) - shift).round(7).tolist() for z in out.zones]

    @pytest.mark.parametrize("shift", [0.0, 1e8, -1e8])
    @pytest.mark.parametrize("end", [1.8, 10000.8])
    def test_gap(self, shift: float, end: float) -> None:
        """A gap of 1e-6 stays, however long the line or far the mesh is moved."""
        ds = self._blocks(1e-6, far=1e4, shift=shift)
        out = ds.slice_line((shift + 0.2, 0.5, 0.5), (shift + end, 0.5, 0.5))
        xs = self._xs(out, shift)
        assert xs[:2] == [
            [0.2, 0.5, 1.0],
            [1.000001, 1.500001, 1.8 if end < 2 else 2.000001],
        ]

    @pytest.mark.parametrize("shift", [0.0, 1e8, -1e8])
    @pytest.mark.parametrize("end", [1.8, 10000.8])
    def test_meeting(self, shift: float, end: float) -> None:
        """Blocks meeting at nodes they both have join, wherever they are."""
        ds = self._blocks(0.0, far=1e4, shift=shift)
        out = ds.slice_line((shift + 0.2, 0.5, 0.5), (shift + end, 0.5, 0.5))
        assert self._xs(out, shift)[0] == [0.2, 0.5, 1.0, 1.5, 1.8 if end < 2 else 2.0]

    @pytest.mark.parametrize("far", [4.0, 1e4])
    @pytest.mark.parametrize("shift", [0.0, 1e8])
    def test_plane(self, far: float, shift: float) -> None:
        """A plane through the blocks gives the same regions wherever they are."""
        regions = {
            gap: len(self._blocks(gap, far, shift).slice(y=0.5, group="region").zones)
            for gap in (0.0, 1e-6)
        }
        assert regions == {0.0: 2, 1e-6: 3}

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_gap_stored(self, dtype: type) -> None:
        """A gap of 1e-6 stays in a float32 grid too, 8 of its roundings at x = 1."""
        ds = self._blocks(1e-6)
        for zone in ds.zones:
            for n in "xyz":
                zone[n] = np.asarray(zone[n]).astype(dtype)
        assert len(ds.slice_line((0.2, 0.5, 0.5), (1.8, 0.5, 0.5)).zones) == 2
        assert len(ds.slice(y=0.5, group="region").zones) == 3

    def test_tolerance(self) -> None:
        """Faces meeting only approximately join within *tolerance*."""
        ds = self._blocks(1e-10)
        line = ((0.2, 0.5, 0.5), (1.8, 0.5, 0.5))
        assert len(ds.slice_line(*line).zones) == 2
        assert self._xs(ds.slice_line(*line, tolerance=1e-9)) == [
            [0.2, 0.5, 1.0, 1.5, 1.8]
        ]
        assert len(ds.slice(y=0.5, group="region", tolerance=1e-9).zones) == 2
        assert len(ds.slice_line(*line, group="zone", tolerance=1e-9).zones) == 2

    @pytest.mark.parametrize("x0", [0.0, 1e3])
    @pytest.mark.parametrize(
        ("dtype", "ulps", "pieces"),
        [
            (np.float32, 1, 1),
            (np.float32, -2, 1),
            (np.float32, 4, 1),
            (np.float32, 16, 2),
            (np.float64, 4, 1),
            (np.float64, 16, 1),
            (np.float64, 64, 2),
        ],
    )
    def test_stored_rounding(
        self, dtype: type, ulps: int, pieces: int, x0: float
    ) -> None:
        """Faces stored a few roundings apart join, in float32 and float64.

        The face of B at x = 1 is moved by *ulps* roundings of its type.
        """
        ds = Dataset()
        for b, start in enumerate((x0, x0 + 1.0)):
            i, j, k = np.meshgrid(*(np.linspace(0.0, 1.0, 3),) * 3, indexing="ij")
            x = (i + start).astype(dtype)
            if b:
                way = np.array(np.inf if ulps > 0 else -np.inf, dtype=dtype)
                for _ in range(abs(ulps)):
                    x[0] = np.nextafter(x[0], way)
            data = {"x": x, "y": j.astype(dtype), "z": k.astype(dtype)}
            ds.create_ordered_zone(data=data)
        ds.set_grid("x", "y", "z")
        line = ds.slice_line((x0 + 0.2, 0.5, 0.5), (x0 + 1.8, 0.5, 0.5))
        assert len(line.zones) == pieces
        assert len(ds.slice(y=0.5, group="region").zones) == pieces

    @pytest.mark.parametrize("tolerance", [-1.0, np.nan, np.inf])
    def test_tolerance_errors(self, tolerance: float) -> None:
        """A tolerance below 0 or not finite is refused."""
        with pytest.raises(ValueError, match="tolerance"):
            self._blocks(0.0).slice(y=0.5, group="all", tolerance=tolerance)

    @pytest.mark.parametrize("shift", [0.0, 1e6, -1e6])
    def test_fine_float32_plane(self, shift: float) -> None:
        """Conforming blocks 4 float32 roundings apart per cell keep every point.

        At 1e6 a rounding of the stored coordinates is more than a cell, yet
        exact matches win and no point is joined to its neighbour.
        """
        ds = Dataset()
        for x0 in (0.0, 1.0):
            i, j, k = np.meshgrid(
                [x0, x0 + 1.0], np.linspace(0, 1, 5), [0.0, 0.5, 1.0], indexing="ij"
            )
            data = {"x": i + shift, "y": j + shift, "z": k}
            ds.create_ordered_zone(
                data={n: v.astype(np.float32) for n, v in data.items()}
            )
        ds.set_grid("x", "y", "z")
        zone = ds.slice(z=0.5, group="all").zones[0]
        cells = np.asarray(zone.node_map)
        assert (zone.num_nodes, len(cells)) == (15, 8)
        assert all(len(set(cell)) == 4 for cell in cells.tolist())

    @pytest.mark.parametrize("shift", [0.0, 1e6])
    def test_fine_float32_line(self, shift: float) -> None:
        """A line over 2-D blocks of float32 cells of 4 roundings keeps 5 points."""
        ds = Dataset()
        for x0 in (0.0, 0.5):
            i, j = np.meshgrid(np.linspace(0, 0.5, 3), [0.0, 0.5, 1.0], indexing="ij")
            data = {"x": i + x0 + shift, "y": j}
            ds.create_ordered_zone(
                data={n: v.astype(np.float32) for n, v in data.items()}
            )
        ds.set_grid("x", "y")
        line = ds.slice_line((shift, 0.5), (shift + 1.0, 0.5))
        assert [z.num_nodes for z in line.zones] == [5]
        assert [z.num_nodes for z in ds.slice(y=0.5, group="all").zones] == [5]

    @pytest.mark.parametrize("faces", [(0.05, 0.08), (0.01, 0.04)])
    def test_tolerance_exact(self, faces: tuple[float, float]) -> None:
        """Faces exactly *tolerance* apart join: no box or search rounds it away."""
        end, start = faces
        ds = Dataset()
        for x0, x1 in ((0.0, end), (start, 1.0)):
            i, j, k = np.meshgrid([x0, x1], [0.0, 1.0], [0.0, 1.0], indexing="ij")
            ds.create_ordered_zone(data={"x": i, "y": j, "z": k})
        ds.set_grid("x", "y", "z")
        assert start - end <= 0.03
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # x differs at the join
            plane = ds.slice(y=0.5, group="region", tolerance=0.03)
            line = ds.slice_line((end / 2, 0.5, 0.5), (0.9, 0.5, 0.5), tolerance=0.03)
        assert (len(plane.zones), len(line.zones)) == (1, 1)

    @staticmethod
    def _spy_pairs(monkeypatch) -> list[int]:
        """Record how many candidate pairs each join search makes."""
        found: list[int] = []
        near_pairs = _slicing._near_pairs

        def spy(*args):
            pairs = near_pairs(*args)
            found.append(len(pairs[0]))
            return pairs

        monkeypatch.setattr(_slicing, "_near_pairs", spy)
        return found

    @staticmethod
    def _float32_blocks(blocks, n: int, names: str = "xyz") -> Dataset:
        """Blocks of ``((x0, x1), (y0, y1))`` and z = 0 to 1, *n* points along x.

        The axes are named *names*: ``"xzy"`` puts the blocks along z.
        """
        ds = Dataset()
        for (x0, x1), (y0, y1) in blocks:
            grid = np.meshgrid(
                np.linspace(x0, x1, n), [y0, y1], [0.0, 1.0], indexing="ij"
            )
            ds.create_ordered_zone(
                data={c: g.astype(np.float32) for c, g in zip(names, grid, strict=True)}
            )
        ds.set_grid("x", "y", "z")
        return ds

    @pytest.mark.parametrize(
        "blocks",
        [
            [((0.0, 1.0), (0.0, 1.0)), ((10.0, 11.0), (0.0, 1.0))],
            [((0.0, 1.0), (0.0, 1.0)), ((1e6, 1e6 + 1), (0.0, 1.0))],
            [((0.0, 1.0), (1.0, 2.0)), ((0.0, 1.0), (1e6, 1e6 + 1))],
        ],
        ids=["near", "far along x", "far along y"],
    )
    @pytest.mark.parametrize("names", ["xyz", "xzy"], ids=["along y", "along z"])
    def test_apart_search(self, blocks, names: str, monkeypatch) -> None:
        """Zones whose boxes are apart make no candidate pairs, however fine."""
        found = self._spy_pairs(monkeypatch)
        ds = self._float32_blocks(blocks, 1601, names)
        out = ds.slice(**{names[2]: 0.5}, group="all")
        assert [z.num_nodes for z in out.zones] == [2 * 2 * 1601]
        assert found == [0]

    @pytest.mark.parametrize("names", ["xyz", "xzy"], ids=["along y", "along z"])
    @pytest.mark.parametrize("offset", [0.0, 1e6])
    def test_meeting_search(self, offset: float, names: str, monkeypatch) -> None:
        """Zones meeting far along y or z search little along x, however fine.

        Blocks at y (or z) = *offset* to +1 and +1 to +2 share a face along x
        with 1601 points, where a rounding of y is far over a cell along x.
        """
        found = self._spy_pairs(monkeypatch)
        blocks = [
            ((0.0, 1.0), (offset, offset + 1)),
            ((0.0, 1.0), (offset + 1, offset + 2)),
        ]
        ds = self._float32_blocks(blocks, 1601, names)
        out = ds.slice(**{names[2]: 0.5}, group="all")
        assert [z.num_nodes for z in out.zones] == [3 * 1601]
        assert max(found) <= 3 * 2 * 1601  # each interface point, each way

    @pytest.mark.parametrize("ulps", [0, 1])
    def test_stretched_search(self, ulps: int, monkeypatch) -> None:
        """A face stretched along y, 1e-7 to 1, searches little along x.

        Two float32 blocks meet at z = 0, B's face *ulps* roundings along x,
        with 801 points along x and y at 0, 1e-7, 1e-6, 1e-5 and 1: a bound of
        y at 1 is over many cells along x.
        """
        found = self._spy_pairs(monkeypatch)
        ds = Dataset()
        for z0 in (-1.0, 0.0):
            grid = np.meshgrid(
                np.linspace(0, 1, 801),
                [0.0, 1e-7, 1e-6, 1e-5, 1.0],
                [z0, z0 + 1],
                indexing="ij",
            )
            x, y, z = (g.astype(np.float32) for g in grid)
            if z0 == 0.0 and ulps:
                x[1:, :, 0] = np.nextafter(x[1:, :, 0], np.float32(2))  # x = 0 stays
            ds.create_ordered_zone(data={"x": x, "y": y, "z": z})
        ds.set_grid("x", "y", "z")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # x differs at the joins
            out = ds.slice(z=0.0, group="all")
        assert [z.num_nodes for z in out.zones] == [801 * 5]
        assert max(found) <= 2 * 2 * 801 * 5  # each face point, each way, and one more

    def test_far_bound_search(self, monkeypatch) -> None:
        """A large bound far along an axis widens no search where cells are fine.

        Two float32 blocks share the face z = 0, with 801 points along x from 0
        to 1, then 100 more out to 1e8, where a rounding of x is about 48.
        """
        found = self._spy_pairs(monkeypatch)
        xs = np.r_[np.linspace(0, 1, 801), np.geomspace(1, 1e8, 101)[1:]]
        ds = Dataset()
        for z0 in (-1.0, 0.0):
            grid = np.meshgrid(xs, [0.0, 1.0], [z0, z0 + 1], indexing="ij")
            ds.create_ordered_zone(
                data={c: g.astype(np.float32) for c, g in zip("xyz", grid, strict=True)}
            )
        ds.set_grid("x", "y", "z")
        out = ds.slice(z=0.0, group="all")
        assert [z.num_nodes for z in out.zones] == [2 * 901]
        assert [z.num_elements for z in out.zones] == [900]
        assert max(found) <= 2 * 2 * 2 * 901  # each face point, each way, and one more

    def test_graded_two_axes_search(self, monkeypatch) -> None:
        """Bounds growing along x and along y keep the search near each point.

        As :meth:`test_far_bound_search`, with 401 points along x and y from 0,
        then 1e-7 to 1e8 in 40 steps, so groups of points by their largest
        bound are shells about the origin, and all meet.
        """
        found = self._spy_pairs(monkeypatch)
        xs = np.r_[np.linspace(0, 1, 401), np.geomspace(1, 1e8, 101)[1:]]
        ys = np.r_[0.0, np.geomspace(1e-7, 1e8, 40)]
        ds = Dataset()
        for z0 in (-1.0, 0.0):
            grid = np.meshgrid(xs, ys, [z0, z0 + 1], indexing="ij")
            ds.create_ordered_zone(
                data={c: g.astype(np.float32) for c, g in zip("xyz", grid, strict=True)}
            )
        ds.set_grid("x", "y", "z")
        out = ds.slice(z=0.0, group="all")
        assert [z.num_nodes for z in out.zones] == [501 * 41]
        assert [z.num_elements for z in out.zones] == [500 * 40]
        assert max(found) <= 2 * 2 * 4 * 501 * 41  # each face point, each way

    @pytest.mark.parametrize("group", ["all", "region"])
    def test_mixed_precision(self, group: str) -> None:
        """Blocks storing x and y in other precisions join along their face.

        A stores x in float32 and y in float64, B the other way: at their face,
        y = 1.1, x differs by a rounding of A and y by one of B.
        """
        ds = Dataset()
        for (y0, y1), (x_type, y_type) in (
            ((0.1, 1.1), (np.float32, np.float64)),
            ((1.1, 2.1), (np.float64, np.float32)),
        ):
            x, y, z = np.meshgrid([1.1, 2.1, 3.1], [y0, y1], [0.0, 1.0], indexing="ij")
            ds.create_ordered_zone(
                data={"x": x.astype(x_type), "y": y.astype(y_type), "z": z}
            )
        ds.set_grid("x", "y", "z")
        out = ds.slice(z=0.5, group=group)
        assert [z.num_nodes for z in out.zones] == [9]
        assert [z.num_elements for z in out.zones] == [4]

    @pytest.mark.parametrize("dims", [2, 3])
    @pytest.mark.parametrize("group", ["all", "region"])
    @pytest.mark.parametrize("b_end", [0.25, 0.3125])
    def test_chain_far_away(self, dims: int, group: str, b_end: float) -> None:
        """A chain of float32 points far from the origin joins without two of a zone.

        A below y = 0 from x = 0 to 0.75, B and C above from -1 to *b_end* and
        0.5 to 1.5, at x + 1e6, where a rounding of x is 0.0625: A-B, B-C and
        C-A are each within 5 roundings, so the nearest first decide, and A
        keeps its two points. With B to 0.3125, three ends join into one point:
        the lines end there, and no segment is lost.
        """
        ds = Dataset()
        for (x0, x1), (y0, y1) in (
            ((0.0, 0.75), (-1.0, 0.0)),
            ((-1.0, b_end), (0.0, 1.0)),
            ((0.5, 1.5), (0.0, 1.0)),
        ):
            axes = [np.linspace(x0, x1, 2) + 1e6, [y0, y1], [0.0, 1.0]][:dims]
            grid = np.meshgrid(*axes, indexing="ij")
            ds.create_ordered_zone(
                data={
                    c: g.astype(np.float32) for c, g in zip("xyz", grid, strict=False)
                }
            )
        ds.set_grid(*"xyz"[:dims])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # x differs at the joins
            out = ds.slice(y=0.0, group=group)
        xs = [(np.asarray(z["x"], dtype=np.float64) - 1e6).tolist() for z in out.zones]
        if dims == 3:
            assert xs == [[0.0, 0.75] * 2 + [-1.0] * 2 + [1.5] * 2]
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            line = ds.slice_line((1e6 - 2, 0.0), (1e6 + 2, 0.0))
        assert sum(z.num_nodes - 1 for z in line.zones) == 3  # every segment
        if b_end == 0.25:
            assert xs == [[-1.0, 0.0, 0.75, 1.5]]
        elif group == "all":
            assert xs == [[0.0, 0.75, -1.0, 1.5]]
            assert out.zones[0].zone_type is ZoneType.FELINESEG
        else:
            assert xs == [[0.0, 0.75], [-1.0, 0.75], [1.5, 0.75]]

    @pytest.mark.parametrize("reverse", [False, True])
    def test_two_roundings_off(self, reverse: bool) -> None:
        """A float32 face 2 roundings off joins at every node, however indexed.

        Its nodes 0.125 apart along x, 2 roundings at 1e6, so a node and its
        neighbour differ by as much in their largest coordinate.
        """
        ds = Dataset()
        for b in range(2):
            grid = np.meshgrid(
                np.linspace(0, 0.5, 5) + 1e6,
                np.array([b, b + 1.0]) + 1e6,
                [0.0, 1.0],
                indexing="ij",
            )
            x, y, z = (g.astype(np.float32) for g in grid)
            if b:
                y[:, 0] = np.nextafter(np.nextafter(y[:, 0], np.inf), np.inf)
                if reverse:
                    x, y, z = x[::-1].copy(), y[::-1].copy(), z[::-1].copy()
            ds.create_ordered_zone(data={"x": x, "y": y, "z": z})
        ds.set_grid("x", "y", "z")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # y differs at the joins
            zone = ds.slice(z=0.5, group="all").zones[0]
        assert (zone.num_nodes, len(np.asarray(zone.node_map))) == (15, 8)

    @pytest.mark.parametrize("group", ["all", "region"])
    def test_tee_walls(self, group: str) -> None:
        """Three walls meeting along an edge give three lines across it, none lost.

        Walls y = 0 from x = -1 to 0 and 0 to 1, and x = 0 from y = 0 to 1, as
        surface zones, cut at z = 0.5: three lines meet at a point.
        """
        ds = Dataset()
        for (x0, x1), (y0, y1) in (
            ((-1, 0), (0, 0)),
            ((0, 1), (0, 0)),
            ((0, 0), (0, 1)),
        ):
            s, k = np.meshgrid(np.linspace(0, 1, 3), [0.0, 1.0], indexing="ij")
            ds.create_ordered_zone(
                data={"x": x0 + (x1 - x0) * s, "y": y0 + (y1 - y0) * s, "z": k}
            )
        ds.set_grid("x", "y", "z")
        out = ds.slice(z=0.5, group=group)
        segments = sum(
            len(np.asarray(z.node_map))
            if z.zone_type is ZoneType.FELINESEG
            else z.num_nodes - 1
            for z in out.zones
        )
        assert segments == 6
        assert sum(z.num_nodes for z in out.zones) == (7 if group == "all" else 9)

    @pytest.mark.parametrize(
        "segments",
        [[[0, 1], [1, 2], [1, 3]], [[0, 1], [1, 2], [3, 1], [1, 4], [4, 5]]],
        ids=["Y", "cross"],
    )
    def test_branch_lines(self, segments: list[list[int]]) -> None:
        """Lines meeting at a point of more than two segments end there, all kept."""
        segments_ = np.array(segments)
        lines = _cut.polylines(segments_, np.arange(len(segments_)), 6)
        assert sorted(np.concatenate([ln.cells for ln in lines]).tolist()) == list(
            range(len(segments_))
        )
        for line in lines:
            steps = {
                frozenset(p)
                for p in zip(line.points[:-1], line.points[1:], strict=True)
            }
            assert steps <= {frozenset(p) for p in segments}

    def test_one_point_of_a_zone(self) -> None:
        """A joined point never holds two points of one zone, even in a chain.

        Points 0.1 apart in zones A, B, C, A within a tolerance of 0.15: A-B,
        B-C and C-A are each nearest pairs, so the nearest first decide.
        """
        coords = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0]])
        pieces = [coords[[0, 3]], coords[[1]], coords[[2]]]
        members = [
            SimpleNamespace(
                piece=SimpleNamespace(num_points=len(p), coords=p), rounding=None
            )
            for p in pieces
        ]
        rep = _slicing._join(members, np.concatenate(pieces), 0.15)
        a1, a2 = rep[0], rep[1]
        assert a1 != a2
        assert len(set(rep.tolist())) == 2

    def test_one_zone(self) -> None:
        """Within a zone, cells touching at nodes they do not share stay apart.

        The two blocks as one FE zone, each with its own nodes, give two lines,
        while as two zones they give one.
        """
        ds = self._blocks(0.0).to_fe()
        a, b = ds.zones[0], ds.zones[1]
        xyz = {n: np.r_[np.asarray(a[n]), np.asarray(b[n])] for n in "xyz"}
        one = Dataset()
        one.create_fe_zone(
            zone_type="FEBRICK",
            data=xyz,
            node_map=np.r_[a.node_map, b.node_map + a.num_nodes],
        )
        one.set_grid("x", "y", "z")
        out = one.slice_line((0.2, 0.5, 0.5), (1.8, 0.5, 0.5))
        assert self._xs(out) == [[0.2, 0.5, 1.0], [1.0, 1.5, 1.8]]


# ======================================================================================
# Lines
# ======================================================================================


class TestLines:
    """``slice_line`` cuts a straight line, clipped to its ends and ordered."""

    def test_through_cube(self) -> None:
        """A line through a cube starts where it enters and runs to its end.

        Demonstrates:
        - The points are where the line crosses cell faces
        - A start outside the zone is clipped to the boundary
        """
        ds = _cube(warp=False)
        out = ds.slice_line((-1.0, 0.3, 0.6), (0.5, 0.3, 0.6))
        (zone,) = out.zones
        assert zone.zone_type is ZoneType.ORDERED
        x = np.asarray(zone["x"])
        np.testing.assert_allclose(x, [0.0, 0.25, 0.5])
        np.testing.assert_allclose(zone["y"], 0.3)
        _assert_linear(out)

    def test_reversed(self) -> None:
        """A line from the other end has its points in the other order."""
        ds = _cube(warp=False)
        zone = ds.slice_line((0.5, 0.3, 0.6), (-1.0, 0.3, 0.6)).zones[0]
        np.testing.assert_allclose(zone["x"], [0.5, 0.25, 0.0])

    def test_oblique(self) -> None:
        """A diagonal line through warped cells is exact, in order along it."""
        ds = _cube()
        a, b = np.array([0.2, 0.1, 0.05]), np.array([0.9, 0.8, 0.95])
        zone = ds.slice_line(a, b).zones[0]
        xyz = np.column_stack([np.asarray(zone[n]) for n in "xyz"])
        along = (xyz - a) @ (b - a) / np.dot(b - a, b - a)
        assert np.all(np.diff(along) > 0)
        off = xyz - a - np.outer(along, b - a)
        np.testing.assert_allclose(off, 0.0, atol=1e-12)
        np.testing.assert_allclose(along[[0, -1]], [0.0, 1.0], atol=1e-12)
        _assert_linear(ds.slice_line(a, b))

    def test_regions(self) -> None:
        """A line through blocks apart is a zone per piece, joined where they touch."""
        out = _three_blocks().slice_line((-0.5, 0.5, 0.5), (4.5, 0.5, 0.5))
        assert [z.title for z in out.zones] == [
            "Slice: line (-0.5, 0.5, 0.5) to (4.5, 0.5, 0.5), region 1",
            "Slice: line (-0.5, 0.5, 0.5) to (4.5, 0.5, 0.5), region 2",
        ]
        np.testing.assert_allclose(out.zones[0]["x"][[0, -1]], [0.0, 2.0])
        np.testing.assert_allclose(out.zones[1]["x"][[0, -1]], [3.0, 4.0])

    def test_surfaces_in_3d(self) -> None:
        """A line crosses surfaces of a 3-D grid at points, clipped to its ends."""
        ds = _wall()
        ds.set_grid("x", "y", "z")
        (zone,) = ds.slice_line((0.5, -1.0, 0.5), (0.5, 1.0, 0.5)).zones
        assert zone.num_nodes == 1
        np.testing.assert_allclose([zone["x"][0], zone["z"][0]], [0.5, 0.5])
        assert len(ds.slice_line((0.5, 0.5, 0.5), (0.5, 1.0, 0.5)).zones) == 0

    def test_two_dimensions(self) -> None:
        """In a 2-D grid a line is cut by one plane."""
        i, j = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5), indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(data={"x": i, "y": j, "f": _linear(i, j)})
        ds.set_grid("x", "y")
        zone = ds.slice_line((0.0, 0.0), (1.0, 1.0)).zones[0]
        np.testing.assert_allclose(zone["x"], np.linspace(0, 1, 5))

    def test_same_points(self) -> None:
        """A line needs two different points."""
        with pytest.raises(ValueError, match="two different points"):
            _cube().slice_line((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


# ======================================================================================
# Writing
# ======================================================================================


class TestWrite:
    """Slices write and read back in every format."""

    @pytest.mark.parametrize("ext", FORMATS)
    def test_round_trip(self, ext: str, output_path: Callable) -> None:
        """Ordered, FE and polygon slices, and transient ones, round-trip."""
        ds = _transient()
        out = ds.slice(x=0.3)
        out.add_zone(_cube().to_fe().slice(plane=(1, 1, 1, -1.4)).zones[0])
        if ext != "szplt":  # SZPLT files hold no polygons
            out.add_zone(_polyhedra(create_polyhedron_cube_pair).slice(x=0.5).zones[0])
        path = output_path(f"slices.{ext}")
        out.write(path)
        back = Dataset(path)
        assert [z.title for z in back.zones] == [z.title for z in out.zones]
        for zone, read in zip(out.zones, back.zones, strict=True):
            assert read.zone_type is zone.zone_type
            np.testing.assert_allclose(read["f"], zone["f"], rtol=1e-6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
