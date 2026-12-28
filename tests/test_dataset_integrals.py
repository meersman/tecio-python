"""Integrals, fluxes, averages, forces and moments over zones."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from create_test_data import (
    create_femixed_block,
    create_femixed_volume,
    create_poly_golden_spiral,
    create_poly_octagon,
    create_poly_two_cells,
    create_polyhedron_cube_pair,
    create_polyhedron_mixed_faces,
)
from scipy.integrate import trapezoid
from scipy.spatial import ConvexHull, Delaunay
from test_dataset_isosurface import (
    _as_polyhedra,
    _femixed,
    _linear,
    _polyhedra,
    _random,
)

from tecio import Dataset

# ======================================================================================
# Helpers
# ======================================================================================


def _box(
    n: tuple[int, int, int] = (4, 5, 6),
    size: tuple[float, float, float] = (1.0, 2.0, 3.0),
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Dataset:
    """Return an ordered box of *size* at *shift*, with ``f`` linear in its coordinates."""
    axes = [np.linspace(0.0, s, k) for s, k in zip(size, n, strict=True)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    ds = Dataset()
    ds.create_ordered_zone(
        title="box",
        data={
            "x": x + shift[0],
            "y": y + shift[1],
            "z": z + shift[2],
            "f": _linear(x, y, z),
        },
    )
    ds.set_grid("x", "y", "z")
    return ds


def _box_linear_integral(size=(1.0, 2.0, 3.0)) -> float:
    volume = float(np.prod(size))
    return volume * _linear(*(0.5 * np.array(size)))


def _with_faces(ds: Dataset, **fields: Callable) -> Dataset:
    """Return *ds*, its first zone a block, with its six faces as zones 1 to 6.

    *fields* of x, y, z are added to the block first.
    """
    block = ds.zones[0]
    x, y, z = (np.asarray(block[a]) for a in "xyz")
    for name, fn in fields.items():
        block[name] = fn(x, y, z)
    for face in ({"i": 0}, {"i": -1}, {"j": 0}, {"j": -1}, {"k": 0}, {"k": -1}):
        zone = ds.isel(**face).zones[0].copy(deep=True)
        zone.title = str(face)
        ds.add_zone(zone)
    return ds


def _hull(points: npt.NDArray[np.float64]) -> tuple[float, npt.NDArray[np.float64]]:
    """Return the volume and centroid of the convex hull of *points*."""
    tets = points[Delaunay(points).simplices]
    volumes = np.abs(np.linalg.det(tets[:, 1:] - tets[:, :1])) / 6.0
    centroid = (tets.mean(axis=1) * volumes[:, None]).sum(axis=0) / volumes.sum()
    return ConvexHull(points).volume, centroid


def _line(x, **fields) -> Dataset:
    ds = Dataset()
    ds.create_ordered_zone(title="line", data={"x": x, **fields})
    ds.set_grid("x")
    return ds


def _polygons(builder: Callable, tilted: bool = False) -> Dataset:
    x, y, faces, left, right = builder()
    data = {"x": x, "y": y, "f": 1.0 + 2.0 * x - 3.0 * y}
    if tilted:
        data["z"] = 0.3 * x + 0.1 * y + 1e6
    ds = Dataset()
    ds.create_poly_zone(
        zone_type="FEPOLYGON",
        data=data,
        face_nodes=np.ravel(faces),
        face_left_elements=left,
        face_right_elements=right,
    )
    ds.set_grid(*(["x", "y", "z"] if tilted else ["x", "y"]))
    return ds


def _green(builder: Callable) -> tuple[npt.NDArray[np.float64], float]:
    """Return the signed area of each polygon cell, and the integral of ``f``.

    By Green's theorem over the edges, positive for the left cell.
    """
    x, y, faces, left, right = builder()
    count = int(max(np.max(left), np.max(right))) + 1
    area = np.zeros(count)
    integral = 0.0
    for (a, b), *cells in zip(np.asarray(faces), left, right, strict=True):
        for cell, sign in zip(cells, (1.0, -1.0), strict=True):
            if cell >= 0:
                cross = x[a] * y[b] - x[b] * y[a]
                area[cell] += sign * cross / 2
                integral += sign * (
                    cross / 2
                    + 2 * (x[a] + x[b]) * cross / 6
                    - 3 * (y[a] + y[b]) * cross / 6
                )
    return area, integral


def _annulus(n: int = 41, rings: int = 9) -> Dataset:
    """Return an ordered annulus, radii 1 to 2, counterclockwise along J."""
    theta = np.linspace(0.0, 2.0 * np.pi, n)
    radius = np.linspace(1.0, 2.0, rings)
    r, t = np.meshgrid(radius, theta, indexing="ij")
    x, y = r * np.cos(t), r * np.sin(t)
    ds = Dataset()
    ds.create_ordered_zone(
        title="annulus", data={"x": x, "y": y, "u": x.copy(), "v": y.copy(), "f": x**2}
    )
    ds.set_grid("x", "y")
    ds.set_vector("V", ["u", "v"])
    return ds


# ======================================================================================
# Measures
# ======================================================================================


class TestMeasures:
    """Lengths, areas and volumes of cells."""

    @pytest.mark.parametrize(
        "make",
        [
            lambda: _box(),
            lambda: _box().to_fe(),
            lambda: _as_polyhedra(_box()),
        ],
        ids=["ordered", "brick", "polyhedra"],
    )
    def test_box(self, make: Callable) -> None:
        ds = make()
        assert ds.integrate(zones=0) == pytest.approx(6.0, rel=1e-14)
        measures = ds.zones[0].cell_measures()
        assert measures.shape == ds.zones[0].cell_shape
        assert np.allclose(measures, 6.0 / 60)

    @pytest.mark.parametrize(
        ("make", "cells"),
        [
            (
                lambda: _femixed(create_femixed_volume),
                lambda: [r for m in create_femixed_volume()[4] for r in np.asarray(m)],
            ),
            (
                lambda: _femixed(create_femixed_block, 4),
                lambda: [r for m in create_femixed_block(4)[4] for r in np.asarray(m)],
            ),
            (lambda: _polyhedra(create_polyhedron_cube_pair), None),
            (lambda: _polyhedra(create_polyhedron_mixed_faces), None),
        ],
        ids=["femixed", "femixed-block", "polyhedra", "polyhedra-mixed"],
    )
    def test_convex_cells(self, make: Callable, cells: Callable | None) -> None:
        """Every cell has the volume of the hull of its nodes, ``f`` integrates exactly."""
        ds = make()
        zone = ds.zones[0]
        if cells is None:
            nodes = np.asarray(zone.face_nodes)
            counts = np.asarray(zone.face_node_counts)
            offsets = np.r_[0, np.cumsum(counts)]
            sets: list[set[int]] = [set() for _ in range(zone.num_elements)]
            for face in range(len(counts)):
                for cell in (
                    zone.face_left_elements[face],
                    zone.face_right_elements[face],
                ):
                    if cell >= 0:
                        sets[cell].update(nodes[offsets[face] : offsets[face + 1]])
            node_lists = [np.array(sorted(s)) for s in sets]
        else:
            node_lists = cells()
        xyz = np.column_stack([np.asarray(zone[a]) for a in "xyz"])
        hulls = [_hull(xyz[np.unique(n)]) for n in node_lists]
        volumes = np.array([v for v, _ in hulls])
        centroids = np.array([c for _, c in hulls])
        assert np.allclose(zone.cell_measures(), volumes, rtol=1e-14, atol=1e-15)
        exact = float((volumes * _linear(*centroids.T)).sum())
        assert ds.integrate("f", zones=0) == pytest.approx(exact, rel=1e-13)

    def test_left_handed(self) -> None:
        """Cells numbered left-handed have the same, positive volumes."""
        ds = _random(5, jitter=0.3)
        zone = ds.zones[0]
        flipped = Dataset()
        flipped.create_ordered_zone(data={a: np.asarray(zone[a])[::-1] for a in "xyz"})
        flipped.set_grid("x", "y", "z")
        assert np.allclose(
            flipped.zones[0].cell_measures(),
            np.asarray(zone.cell_measures())[::-1],
            rtol=1e-14,
        )

    def test_reversed_surface(self) -> None:
        """A quadrilateral surface has the same areas whichever way its nodes go."""
        ds = _random(5, jitter=0.3).isel(k=2).to_fe()
        zone = ds.zones[0]
        reverse = ds.copy(deep=True)
        reverse.zones[0].node_map = np.asarray(zone.node_map)[:, ::-1]
        assert np.allclose(
            reverse.zones[0].cell_measures(), zone.cell_measures(), rtol=1e-14
        )
        assert (np.asarray(zone.cell_measures()) > 0).all()

    @pytest.mark.parametrize(
        "builder",
        [create_poly_octagon, create_poly_two_cells, create_poly_golden_spiral],
    )
    @pytest.mark.parametrize("tilted", [False, True])
    def test_polygons(self, builder: Callable, tilted: bool) -> None:
        """Polygons, flat or tilted far from the origin, have their areas."""
        ds = _polygons(builder, tilted)
        area, integral = _green(builder)
        stretch = np.sqrt(1 + 0.3**2 + 0.1**2) if tilted else 1.0
        tol = 1e-9 if tilted else 1e-14  # z near 1e6 is stored to 1e-10
        assert np.allclose(
            ds.zones[0].cell_measures(), np.abs(area) * stretch, rtol=tol, atol=tol
        )
        assert ds.integrate("f", zones=0) == pytest.approx(
            abs(integral) * stretch, rel=tol
        )

    def test_curve_in_space(self) -> None:
        """A curve of a 3-D grid has the length of its segments."""
        t = np.linspace(0.0, 4.0 * np.pi, 50)
        ds = Dataset()
        ds.create_ordered_zone(data={"x": np.cos(t), "y": np.sin(t), "z": 0.1 * t})
        ds.set_grid("x", "y", "z")
        xyz = np.column_stack([np.cos(t), np.sin(t), 0.1 * t])
        segments = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        assert np.allclose(ds.zones[0].cell_measures(), segments, rtol=1e-14)

    def test_far_from_origin(self) -> None:
        near = _box()
        far = _box(shift=(1e8, -3e7, 2e8))
        assert np.allclose(
            far.zones[0].cell_measures(), near.zones[0].cell_measures(), rtol=1e-6
        )


# ======================================================================================
# Integrals
# ======================================================================================


class TestIntegrate:
    """Integrals of variables, and what they return."""

    @pytest.mark.parametrize("fe", [False, True])
    @pytest.mark.parametrize("shift", [0.0, 1e8])
    def test_linear(self, fe: bool, shift: float) -> None:
        ds = _box(shift=(shift, -shift, shift / 2))
        if fe:
            ds = ds.to_fe()
        result = ds.integrate("f", zones=0)
        assert isinstance(result, float)
        # coordinates near 1e8 are stored to 1.5e-8, of cells 0.25 wide
        tol = 1e-8 if shift else 1e-14
        assert result == pytest.approx(_box_linear_integral(), rel=tol)

    def test_warped_all_types(self) -> None:
        """Warped faces are cut the same way in ordered, brick and polyhedron zones."""
        ds = _random(5, jitter=0.3)
        zone = ds.zones[0]
        zone["f"] = _linear(*(np.asarray(zone[a]) for a in "xyz"))
        values = [
            d.integrate("f", zones=0) for d in (ds, ds.to_fe(), _as_polyhedra(ds))
        ]
        assert np.ptp(values) < 1e-14

    def test_line_is_trapezoid(self) -> None:
        x = np.sort(np.random.default_rng(0).uniform(0.0, 3.0, 40))
        f = np.sin(x)
        assert _line(x, f=f).integrate("f", zones=0) == pytest.approx(
            trapezoid(f, x), rel=1e-14
        )

    def test_cell_centered(self) -> None:
        ds = _box()
        zone = ds.zones[0]
        zone["c"] = np.arange(60.0).reshape(zone.cell_shape)
        expected = float((np.asarray(zone["c"]) * zone.cell_measures()).sum())
        assert ds.integrate("c", zones=0) == pytest.approx(expected, rel=1e-14)

    def test_weight(self) -> None:
        ds = _box()
        zone = ds.zones[0]
        zone["two"] = np.full(zone.shape, 2.0)
        assert ds.integrate("f", zones=0, weight="two") == pytest.approx(
            2 * _box_linear_integral(), rel=1e-14
        )

    def test_not_finite_left_out(self) -> None:
        q = np.ones(5)
        q[2] = np.nan
        ds = _line(np.arange(5.0), q=q)
        assert ds.integrate("q", zones=0) == 2.0
        assert ds.average("q", zones=0) == 1.0

    def test_transient(self) -> None:
        """Zones of one time are summed, two strands and the static zones with them."""
        ds = Dataset()
        for strand in (1, 2):
            for time in (0.0, 1.0, 2.0):
                ds.create_ordered_zone(
                    title=f"s{strand}t{time}",
                    data={"x": np.linspace(0.0, 1.0, 5), "q": np.full(5, time)},
                    solution_time=time,
                    strand_id=strand,
                )
        ds.create_ordered_zone(
            title="static", data={"x": np.linspace(1.0, 3.0, 5), "q": np.ones(5)}
        )
        ds.set_grid("x")
        result = ds.integrate("q", zones=range(7))
        assert isinstance(result, Dataset)
        assert result.grid == ("t",)
        zone = result.zones[0]
        assert np.array_equal(zone["t"], [0.0, 1.0, 2.0])
        assert np.allclose(zone["q"], [2.0, 4.0, 6.0])
        assert isinstance(ds.integrate("q", zones=[0, 3, 6]), float)

    def test_strands_at_other_times(self) -> None:
        ds = Dataset()
        for strand, times in ((1, (0.0, 1.0, 2.0)), (2, (0.5, 1.0))):
            for time in times:
                ds.create_ordered_zone(
                    data={"x": np.linspace(0.0, 1.0, 3), "q": np.ones(3)},
                    solution_time=time,
                    strand_id=strand,
                )
        ds.set_grid("x")
        with pytest.raises(ValueError, match=r"strand 1 has no zone at t = \[0.5\]"):
            ds.integrate("q", zones=range(5))

    def test_time_named_t(self) -> None:
        ds = Dataset()
        for time in (0.0, 1.0):
            ds.create_ordered_zone(
                data={"x": np.linspace(0.0, 1.0, 3), "t": np.full(3, time)},
                solution_time=time,
                strand_id=1,
            )
        ds.set_grid("x")
        zone = ds.integrate("t", zones=[0, 1]).zones[0]
        assert np.array_equal(zone["time"], [0.0, 1.0])
        assert np.array_equal(zone["t"], [0.0, 1.0])

    def test_measure_named(self) -> None:
        ds = _with_faces(_box())
        lines = ds.isel(j=0, k=0)
        assert ds.integrate(zones=0) == pytest.approx(6.0)
        assert ds.integrate(zones=range(1, 7)) == pytest.approx(22.0)
        assert lines.integrate(zones=0) == pytest.approx(1.0)
        along = ds.integrate(zones=0, over="jk")
        assert "area" in along.variable_names

    @pytest.mark.parametrize(
        ("call", "error", "match"),
        [
            (lambda ds: ds.integrate(zones=[0, 1]), ValueError, "dimensions"),
            (lambda ds: ds.integrate(zones=[]), ValueError, "No zones"),
            (lambda ds: ds.integrate("p", zones=0), ValueError, "passive"),
            (lambda ds: ds.integrate(zones=0, method="gauss"), ValueError, "method"),
            (lambda ds: ds.integrate(zones=0, over="ijk"), ValueError, "every axis"),
            (lambda ds: ds.integrate(zones=0, over="iq"), ValueError, "distinct"),
            (lambda ds: ds.integrate(zones=0, over=1), TypeError, "string"),
            (lambda ds: ds.to_fe().integrate(zones=0, over="j"), ValueError, "ordered"),
            (lambda ds: ds.integrate(zones=1, over="k"), ValueError, "more than one"),
        ],
    )
    def test_errors(self, call: Callable, error: type, match: str) -> None:
        ds = _with_faces(_box())
        ds.zones[0]["p"] = np.zeros(ds.zones[0].shape)
        ds.set_passive("p", zones=0)
        with pytest.raises(error, match=match):
            call(ds)

    def test_zones_required(self) -> None:
        with pytest.raises(TypeError):
            _box().integrate()  # type: ignore[call-arg]

    @pytest.mark.parametrize("fe", [False, True])
    def test_cells_beyond_grid(self, fe: bool) -> None:
        ds = _box().to_fe() if fe else _box()
        ds.set_grid("x", "y")
        with pytest.raises(ValueError, match="3-D cells in a grid of 2"):
            ds.integrate(zones=0)
        with pytest.raises(ValueError, match="3-D cells in a grid of 2"):
            ds.zones[0].cell_measures()


# ======================================================================================
# Fluxes and averages
# ======================================================================================


class TestFlux:
    """Fluxes through surfaces and curves."""

    @pytest.mark.parametrize("fe", [False, True])
    def test_divergence(self, fe: bool) -> None:
        """The flux of (x, y, z) into a warped block is -3 times its volume."""
        ds = _with_faces(
            _random(5, jitter=0.3, seed=3),
            u=lambda x, y, z: x,
            v=lambda x, y, z: y,
            w=lambda x, y, z: z,
            one=lambda x, y, z: np.ones_like(x),
        )
        ds.set_vector("V", ["u", "v", "w"])
        if fe:
            ds = ds.to_fe()
        volume = ds.integrate(zones=0)
        faces = list(range(1, 7))
        assert ds.flux("V", zones=faces, toward=0) == pytest.approx(
            -3 * volume, rel=1e-14
        )
        assert ds.flux(["one"] * 3, zones=faces, toward=0) == pytest.approx(
            0, abs=1e-14
        )
        assert ds.flux(
            ["u", "v", "w"], zones=faces, toward=[ds.zones[0]]
        ) == pytest.approx(-3 * volume, rel=1e-14)

    def test_polygons(self) -> None:
        ds = _polygons(create_poly_golden_spiral, tilted=True)
        zone = ds.zones[0]
        zone["zero"] = np.zeros(zone.num_nodes)
        zone["one"] = np.ones(zone.num_nodes)
        area, _ = _green(create_poly_golden_spiral)
        assert ds.flux(["zero", "zero", "one"], zones=0) == pytest.approx(area.sum())
        ds.create_ordered_zone(
            title="volume", data={a: np.zeros((2, 2, 2)) for a in "xyz"}
        )
        with pytest.raises(ValueError, match="polygon zones"):
            ds.flux(["zero", "zero", "one"], zones=0, toward=1)

    def test_curve(self) -> None:
        """The flux of (x, y) out through a polygon is twice its area."""
        ds = _annulus()
        outer = ds.isel(i=-1).zones[0].copy(deep=True)
        inner = ds.isel(i=0).zones[0].copy(deep=True)
        ds.add_zone(outer)
        ds.add_zone(inner)
        area = ds.integrate(zones=0)
        net = ds.flux("V", zones=1) - ds.flux("V", zones=2)
        assert net == pytest.approx(2 * area, rel=1e-13)
        assert ds.flux("V", zones=[1, 2], toward=0) == pytest.approx(
            -2 * area, rel=1e-13
        )

    def test_needs_surfaces(self) -> None:
        ds = _box()
        ds.set_vector("V", ["x", "y", "z"])
        with pytest.raises(ValueError, match="one dimension less"):
            ds.flux("V", zones=0)
        with pytest.raises(ValueError, match="not a vector"):
            ds.flux("W", zones=0)

    @pytest.mark.parametrize("reverse", [False, True])
    def test_over_faces_next_station(self, reverse: bool) -> None:
        """A flux over JK-planes is positive toward increasing I, however J runs."""
        ds = _box((5, 4, 3))
        zone = ds.zones[0]
        if reverse:
            flipped = Dataset()
            flipped.create_ordered_zone(
                data={a: np.asarray(zone[a])[:, ::-1] for a in ("x", "y", "z", "f")}
            )
            flipped.set_grid("x", "y", "z")
            ds, zone = flipped, flipped.zones[0]
        zone["u"] = np.ones(zone.shape)
        zone["zero"] = np.zeros(zone.shape)
        result = ds.flux(["u", "zero", "zero"], zones=0, over="jk")
        assert np.allclose(result.zones[0]["flux"], 6.0)
        assert np.allclose(result.zones[0]["x"], np.linspace(0, 1, 5))


class TestAverage:
    def test_area_weighted(self) -> None:
        ds = _with_faces(_box(), p=lambda x, y, z: z)
        faces = list(range(1, 7))
        expected = ds.integrate("p", zones=faces) / ds.integrate(zones=faces)
        assert ds.average("p", zones=faces) == pytest.approx(expected, rel=1e-14)

    def test_flux_weighted(self) -> None:
        """Through a plane of uniform flow, the flux weights are the areas."""
        ds = _box()
        zone = ds.zones[0]
        for name, value in (("u", 0.0), ("v", 0.0), ("w", 2.0), ("rho", 3.0)):
            zone[name] = np.full(zone.shape, value)
        ds.set_vector("V", ["u", "v", "w"])
        top = ds.isel(k=-1)
        plain = top.average("f", zones=0)
        assert top.average("f", zones=0, weight="rho", flux="V") == pytest.approx(
            plain, rel=1e-14
        )

    def test_weights_sum_to_zero(self) -> None:
        ds = _line(np.arange(3.0), q=np.ones(3), w=np.zeros(3))
        assert np.isnan(ds.average("q", zones=0, weight="w"))


# ======================================================================================
# Forces and moments
# ======================================================================================


class TestLoads:
    def _block(self, n: int = 5) -> Dataset:
        return _with_faces(
            _random(n, jitter=0.3, seed=3),
            p=lambda x, y, z: z,
            u=lambda x, y, z: x,
            v=lambda x, y, z: y,
            one=lambda x, y, z: np.ones_like(x),
        )

    def test_pressure_force(self) -> None:
        """``p = z`` pushes a closed volume up by its volume."""
        ds = self._block()
        faces = list(range(1, 7))
        volume = ds.integrate(zones=0)
        force = ds.force("p", zones=faces, toward=0)
        assert force.shape == (3,)
        assert np.allclose(force, [0, 0, volume], atol=1e-14)
        shifted = ds.force("p", zones=faces, toward=0, reference=100.0)
        assert np.allclose(shifted, force, atol=1e-12)

    def test_uniform_moment(self) -> None:
        ds = self._block()
        moment = ds.moment("one", zones=range(1, 7), toward=0, origin=(5, 5, 5))
        assert np.allclose(moment, 0.0, atol=1e-13)

    def test_moment_converges(self) -> None:
        errors = []
        for n in (9, 17):
            ds = self._block(n)
            exact = [ds.integrate("v", zones=0), -ds.integrate("u", zones=0), 0.0]
            moment = ds.moment("p", zones=range(1, 7), toward=0)
            errors.append(np.abs(moment - exact).max())
        assert errors[1] < errors[0] / 3.5

    def test_shear(self) -> None:
        """A uniform shear stress on a plate is the stress times the area."""
        ds = _box().isel(k=0)
        zone = ds.zones[0]
        zone["tx"] = np.full(zone.shape, 0.5)
        zone["zero"] = np.zeros(zone.shape)
        force = ds.force(zones=0, shear=["tx", "zero", "zero"])
        assert np.allclose(force, [1.0, 0.0, 0.0])
        moment = ds.moment(zones=0, shear=["tx", "zero", "zero"], origin=(0, 0, 1))
        # (x, y, -1) x (0.5, 0, 0) = (0, -0.5, -0.5 y) over [0, 1] x [0, 2]
        assert np.allclose(moment, [0.0, -1.0, -1.0])
        with pytest.raises(ValueError, match="pressure, the shear"):
            ds.force(zones=0)

    def test_cell_centered_pressure(self) -> None:
        ds = _with_faces(_box(), p=lambda x, y, z: np.ones_like(x))
        for zone in ds.zones[1:]:
            zone["p"] = zone["p"].as_cell_centered()
        assert np.allclose(ds.force("p", zones=range(1, 7), toward=0), 0.0, atol=1e-14)

    def test_curve_force(self) -> None:
        """Pressure on a circle of a 2-D grid, per unit depth: none if uniform."""
        ds = _annulus()
        ds.add_zone(ds.isel(i=0).zones[0].copy(deep=True))
        ds.zones[1]["p"] = np.ones(ds.zones[1].shape)
        force = ds.force("p", zones=1, toward=0)
        assert np.allclose(force, 0.0, atol=1e-13)


# ======================================================================================
# Lines and planes of ordered zones
# ======================================================================================


class TestOver:
    def test_lines(self) -> None:
        """Each J-line of an annulus integrates as trapezoid over its arc length."""
        ds = _annulus()
        result = ds.integrate("f", zones=0, over="j")
        zone = result.zones[0]
        assert zone.dimensions == (9, 1, 1)
        x, y, f = (np.asarray(ds.zones[0][a]) for a in ("x", "y", "f"))
        for i in (0, 4, 8):
            s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x[i]), np.diff(y[i])))]
            assert zone["f"][i] == pytest.approx(trapezoid(f[i], s), rel=1e-14)
        # centroids of circles are their centers
        assert np.allclose(zone["x"], 0.0, atol=1e-14)

    def test_cell_centered(self) -> None:
        ds = _annulus()
        ds.zones[0]["c"] = ds.zones[0]["f"].as_cell_centered()
        zone = ds.integrate("c", zones=0, over="j").zones[0]
        assert zone.dimensions == (9, 1, 1)
        assert zone["c"].location.name == "CELL_CENTERED"
        assert zone["c"].shape == (8,)

    def test_clashing_name(self) -> None:
        result = _box().integrate("x", zones=0, over="jk")
        zone = result.zones[0]
        assert np.allclose(zone["x"], np.linspace(0.0, 1.0, 4))
        assert np.allclose(zone["x_integral"], 6.0 * np.linspace(0.0, 1.0, 4))

    def test_keeps_time(self) -> None:
        ds = _box()
        ds.zones[0].solution_time = 2.5
        ds.zones[0].strand_id = 3
        zone = ds.average("f", zones=0, over="k").zones[0]
        assert (zone.solution_time, zone.strand_id) == (2.5, 3)
        assert zone.dimensions == (4, 5, 1)


# ======================================================================================
# Simpson's rule
# ======================================================================================


class TestSimpson:
    def test_line_fourth_order(self) -> None:
        errors = []
        for n in (9, 17):
            x = np.linspace(0.0, 1.0, n) ** 1.5 * np.pi
            ds = _line(x, f=np.sin(x))
            errors.append(abs(ds.integrate("f", zones=0, method="simpson") - 2.0))
        assert errors[1] < errors[0] / 12

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_rectilinear(self, dtype: type) -> None:
        g = np.linspace(0.0, 1.0, 9)
        x, y = np.meshgrid(g**2, np.sin(g * np.pi / 2), indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            data={"x": x.astype(dtype), "y": y.astype(dtype), "f": np.exp(x * y)}
        )
        ds.set_grid("x", "y")
        exact = 1.3179021514544038  # ∫∫ exp(xy) over the unit square
        simpson = ds.integrate("f", zones=0, method="simpson")
        trapezoidal = ds.integrate("f", zones=0)
        assert abs(simpson - exact) < abs(trapezoidal - exact) / 10

    def test_flux_over(self) -> None:
        ds = _box((5, 4, 3))
        zone = ds.zones[0]
        zone["u"] = np.ones(zone.shape)
        zone["zero"] = np.zeros(zone.shape)
        result = ds.flux(["u", "zero", "zero"], zones=0, over="jk", method="simpson")
        assert np.allclose(result.zones[0]["flux"], 6.0)

    @pytest.mark.parametrize(
        ("make", "match"),
        [
            (lambda: _annulus(), "rectilinear"),
            (lambda: _box().to_fe(), "ordered"),
        ],
    )
    def test_refused(self, make: Callable, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            make().integrate(zones=0, method="simpson")

    def test_cell_centered_refused(self) -> None:
        ds = _box()
        ds.zones[0]["c"] = ds.zones[0]["f"].as_cell_centered()
        with pytest.raises(ValueError, match="nodal"):
            ds.integrate("c", zones=0, method="simpson")


# ======================================================================================
# Edge cases
# ======================================================================================


def _unit_brick(raise_corner: float = 1.0) -> Dataset:
    """Return one ordered brick, its (1, 1, 1) corner at z = *raise_corner*, and faces."""
    g = np.array([0.0, 1.0])
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    z[1, 1, 1] = raise_corner
    ds = Dataset()
    ds.create_ordered_zone(title="brick", data={"x": x, "y": y, "z": z})
    ds.set_grid("x", "y", "z")
    return _with_faces(
        ds,
        p=lambda x, y, z: z,
        one=lambda x, y, z: np.ones_like(x),
        zero=lambda x, y, z: np.zeros_like(x),
    )


def _translating_cube() -> Dataset:
    """Return a unit cube moving down by 1 from t = 0 to 1, and its top faces."""
    ds = Dataset()
    g = np.array([0.0, 1.0])
    for time, low in ((0.0, 0.0), (1.0, -1.0)):
        x, y, z = np.meshgrid(g, g, g + low, indexing="ij")
        ds.create_ordered_zone(
            title=f"cube {time}",
            data={"x": x, "y": y, "z": z, "p": np.ones_like(x)},
            solution_time=time,
            strand_id=1,
        )
    ds.set_grid("x", "y", "z")
    for time in (0.0, 1.0):
        top = ds.isel(k=-1).zones[int(time)].copy(deep=True)
        top.title = f"top {time}"
        top.strand_id = 2
        ds.add_zone(top)
    return ds


class TestEdgeCases:
    @pytest.mark.parametrize("order", [[0, 1], [1, 0]])
    def test_transient_toward_same_time(self, order: list[int]) -> None:
        """Each time's surface turns into the volume of its own time."""
        ds = _translating_cube()
        combined = ds.force("p", zones=[2, 3], toward=order)
        assert np.allclose(combined.zones[0]["F_z"], [1.0, 1.0])
        for time in (0, 1):
            alone = ds.force("p", zones=2 + time, toward=time)
            assert alone[2] == pytest.approx(1.0)

    def test_superposition_of_locations(self) -> None:
        """A zero cell-centered shear or a unit cell-centered weight changes nothing."""
        ds = _unit_brick(2.0)
        faces = list(range(1, 7))
        for zone in ds.zones[1:]:
            zone["tau0"] = zone["zero"].as_cell_centered()
            zone["unit"] = zone["one"].as_cell_centered()
        pressure = ds.force("p", zones=faces, toward=0)
        assert pressure == pytest.approx([0.0, 0.0, ds.integrate(zones=0)], abs=1e-14)
        both = ds.force("p", zones=faces, toward=0, shear=["tau0"] * 3)
        assert np.array_equal(both, pressure)
        ds.set_vector("V", ["one", "zero", "p"])
        plain = ds.flux("V", zones=faces, toward=0)
        weighted = ds.flux("V", zones=faces, toward=0, weight="unit")
        assert weighted == pytest.approx(plain, rel=1e-14)

    @pytest.mark.parametrize("cell", [False, True])
    def test_uniform_pressure_closed_warped(self, cell: bool) -> None:
        ds = _unit_brick(2.0)
        if cell:
            for zone in ds.zones[1:]:
                zone["one"] = zone["one"].as_cell_centered()
        faces = list(range(1, 7))
        assert np.allclose(ds.force("one", zones=faces, toward=0), 0.0, atol=1e-14)
        moment = ds.moment("one", zones=faces, toward=0, origin=(0.3, -2.0, 5.0))
        assert np.allclose(moment, 0.0, atol=1e-13)

    @pytest.mark.parametrize("dimension", [2, 3])
    def test_thin_cell_far_away(self, dimension: int) -> None:
        """A cell 65 roundings thick at 2^20 averages a field across it exactly."""
        far, d = 2.0**20, 2.0**-32
        g = np.array([0.0, 1.0])
        thickness = np.array([far, far + 65 * d])
        axes = [g, thickness] + ([g] if dimension == 3 else [])
        coords = np.meshgrid(*axes, indexing="ij")
        names = "xyz"[:dimension]
        ds = Dataset()
        ds.create_ordered_zone(
            data={
                **dict(zip(names, coords, strict=True)),
                "f": (coords[1] - far) / (65 * d),
            }
        )
        ds.set_grid(*names)
        assert ds.average("f", zones=0) == pytest.approx(0.5, rel=1e-12)
        assert ds.integrate(zones=0) == pytest.approx(65 * d, rel=1e-12)

    def test_thin_polyhedron_far_away(self) -> None:
        far, d = 2.0**20, 2.0**-32
        g = np.array([0.0, 1.0])
        x, y, z = np.meshgrid(g, g, g, indexing="ij")
        z = np.where(z > 0, far + (64 + x) * d, far)
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z})
        ds.set_grid("x", "y", "z")
        for d_ in (ds, _as_polyhedra(ds)):
            assert d_.integrate(zones=0) == pytest.approx(64.5 * d, rel=1e-12)

    @pytest.mark.parametrize(("dtype", "h"), [(np.float32, 1e-6), (np.float64, 1e-10)])
    def test_simpson_thin_not_rectilinear(self, dtype: type, h: float) -> None:
        x = np.array([0.0, 0.75, 1.0])
        heights = np.array([[0, h / 2, h], [0, h / 2, h], [0, h, 2 * h]])
        ds = Dataset()
        ds.create_ordered_zone(
            data={
                "x": np.repeat(x[:, None], 3, axis=1).astype(dtype),
                "y": heights.astype(dtype),
            }
        )
        ds.set_grid("x", "y")
        assert ds.integrate(zones=0) == pytest.approx(1.125 * h, rel=1e-5)
        with pytest.raises(ValueError, match="rectilinear"):
            ds.integrate(zones=0, method="simpson")

    def test_simpson_coincident_nodes(self) -> None:
        ds = _line(np.array([0.0, 0.0, 1.0]))
        assert ds.integrate(zones=0) == 1.0
        with pytest.raises(ValueError, match="apart"):
            ds.integrate(zones=0, method="simpson")

    def test_shear_needs_surfaces(self) -> None:
        ds = _box()
        zone = ds.zones[0]
        zone["one"] = np.ones(zone.shape)
        zone["zero"] = np.zeros(zone.shape)
        for call in (ds.force, ds.moment):
            with pytest.raises(ValueError, match="one dimension less"):
                call(zones=0, shear=["one", "zero", "zero"])

    def test_station_grid_axes(self) -> None:
        """Stations of an X-Z grid stay on X and Z."""
        g = np.linspace(0.0, 1.0, 3)
        x, z = np.meshgrid(g, g, indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "z": z, "p": np.ones_like(x)})
        ds.set_grid(x="x", z="z")
        line = ds.average("p", zones=0, over="j")
        assert line.grid == ("x", "z")
        assert line._grid_axes() == (0, 2)
        assert np.allclose(line.force("p", zones=0), [0.0, 0.0, 1.0])

    @pytest.mark.parametrize("method", ["trapezoid", "simpson"])
    def test_single_node(self, method: str) -> None:
        ds = _line(np.array([2.0]), f=np.array([3.0]))
        assert ds.integrate("f", zones=0, method=method) == 0.0
        assert np.array_equal(ds.zones[0].cell_measures(), [0.0])

    def test_zones_iterator(self) -> None:
        ds = _box()
        assert ds.integrate(zones=iter([0])) == pytest.approx(6.0)
        assert ds.average("f", zones=(z for z in [0])) == pytest.approx(
            _box_linear_integral() / 6.0
        )


class TestEdgeCasesFurther:
    def _wall(self, ds: Dataset) -> Dataset:
        """Add a static unit square at z = 0 with unit pressure, and zero the tops."""
        g = np.array([0.0, 1.0])
        x, y = np.meshgrid(g, g, indexing="ij")
        ds.create_ordered_zone(
            title="wall",
            data={"x": x, "y": y, "z": np.zeros_like(x), "p": np.ones_like(x)},
        )
        for zone in ds.zones[2:4]:
            zone["p"] = np.zeros(zone.shape)
        return ds

    @pytest.mark.parametrize("order", [[0, 1], [1, 0]])
    def test_static_surface_transient_volumes(self, order: list[int]) -> None:
        """A static wall turns into the cube of each time, not of the first listed."""
        ds = self._wall(_translating_cube())
        combined = ds.force("p", zones=[2, 3, 4], toward=order)
        assert np.allclose(combined.zones[0]["F_z"], [-1.0, 1.0])
        for time in (0, 1):
            alone = ds.force("p", zones=[2 + time, 4], toward=time)
            assert alone[2] == pytest.approx([-1.0, 1.0][time])

    def test_static_surface_unrelated_static_volume(self) -> None:
        """A static volume elsewhere does not hide the transient ones."""
        ds = self._wall(_translating_cube())
        g = np.array([10.0, 11.0])
        x, y, z = np.meshgrid(g, g, g, indexing="ij")
        ds.create_ordered_zone(title="far", data={"x": x, "y": y, "z": z})
        combined = ds.force("p", zones=[2, 3, 4], toward=[0, 1, 5])
        assert np.allclose(combined.zones[0]["F_z"], [-1.0, 1.0])

    def test_static_surface_ambiguous(self) -> None:
        ds = self._wall(_translating_cube())
        with pytest.raises(ValueError, match="solution times"):
            ds.force("p", zones=4, toward=[0, 1])
        assert ds.force("p", zones=4, toward=1)[2] == pytest.approx(1.0)

    @pytest.mark.parametrize("method", ["trapezoid", "simpson"])
    def test_station_centroids_far_away(self, method: str) -> None:
        far, d = 2.0**20, 2.0**-32
        offsets = np.array([0.0, 65.0, 130.0, 195.0])
        x, y = np.meshgrid(far + offsets * d, np.linspace(0, 1, 4097), indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y})
        ds.set_grid("x", "y")
        line = ds.integrate(zones=0, over="j", method=method)
        assert np.array_equal((np.asarray(line.zones[0]["x"]) - far) / d, offsets)
        assert line.integrate(zones=0) == pytest.approx(195 * d, rel=1e-12)

    @pytest.mark.parametrize("far", [0.0, 2.0**20])
    def test_cell_stations_far_away(self, far: float) -> None:
        d = 2.0**-32
        i, j = np.meshgrid([0.0, 1.0], [0.0, 1.0], indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            data={"x": i, "y": far + (65 * j + i) * d, "one": np.ones((1, 1))},
            locations={"one": "cell_centered"},
        )
        ds.set_grid("x", "y")
        line = ds.integrate("one", zones=0, over="j")
        assert np.asarray(line.zones[0]["one"])[0] == pytest.approx(65 * d, rel=1e-12)

    def test_simpson_mixed_precision(self) -> None:
        """A float32 X does not loosen the check of a float64 Y."""
        h = 2.0**-12
        x = np.array([0.0, 0.75, 1.0])
        heights = 256 + np.array([[0, h / 2, h], [0, h / 2, h], [0, h, 2 * h]])
        for dtype in (np.float64, np.float32):
            ds = Dataset()
            ds.create_ordered_zone(
                data={"x": np.repeat(x[:, None], 3, axis=1).astype(dtype), "y": heights}
            )
            ds.set_grid("x", "y")
            assert ds.integrate(zones=0) == pytest.approx(1.125 * h, rel=1e-6)
            with pytest.raises(ValueError, match="rectilinear"):
                ds.integrate(zones=0, method="simpson")

    @pytest.mark.parametrize("method", ["trapezoid", "simpson"])
    def test_single_node_flux(self, method: str) -> None:
        ds = Dataset()
        ds.create_ordered_zone(
            data={
                "x": [1.0],
                "y": [2.0],
                "z": [3.0],
                "u": [1.0],
                "v": [0.0],
                "w": [0.0],
            }
        )
        ds.set_grid("x", "y", "z")
        with pytest.raises(ValueError, match="one dimension less"):
            ds.flux(["u", "v", "w"], zones=0, method=method)
        with pytest.raises(ValueError, match="one dimension less"):
            ds.force("u", zones=0)
        assert ds.integrate("u", zones=0, method=method) == 0.0
        assert np.isnan(ds.average("u", zones=0, method=method))


def _skewed() -> Dataset:
    """Return two quadrilaterals along I, the first steeply skewed, and a uniform
    cell-centered velocity (1, 0)."""
    x = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 5.0]])
    y = np.array([[-6.0, -5.0], [0.0, 1.0], [0.0, 1.0]])
    ds = Dataset()
    ds.create_ordered_zone(
        data={"x": x, "y": y, "u": np.ones((2, 1)), "v": np.zeros((2, 1))},
        locations={"u": "cell_centered", "v": "cell_centered"},
    )
    ds.set_grid("x", "y")
    return ds


class TestEdgeCasesThird:
    def test_cell_station_flux_skewed(self) -> None:
        """Each cell layer faces from its own lower plane to its upper one."""
        line = _skewed().flux(["u", "v"], zones=0, over="j")
        assert np.allclose(line.zones[0]["flux"], [1.0, 1.0])
        alone = _skewed().isel(i=slice(1, None))
        assert np.allclose(
            alone.flux(["u", "v"], zones=0, over="j").zones[0]["flux"], 1.0
        )

    def test_cell_station_flux_skewed_reversed(self) -> None:
        line = (
            _skewed().isel(i=slice(None, None, -1)).flux(["u", "v"], zones=0, over="j")
        )
        assert np.allclose(line.zones[0]["flux"], [-1.0, -1.0])

    def test_cell_station_flux_skewed_nodal_weight(self) -> None:
        zone = _skewed().zones[0]
        ds2 = Dataset()
        ds2.create_ordered_zone(
            data={
                "x": np.asarray(zone["x"]),
                "y": np.asarray(zone["y"]),
                "u": np.ones(zone.shape),
                "v": np.zeros(zone.shape),
                "unit": np.ones((2, 1)),
            },
            locations={"unit": "cell_centered"},
        )
        ds2.set_grid("x", "y")
        line = ds2.flux(["u", "v"], zones=0, over="j", weight="unit")
        assert np.allclose(line.zones[0]["flux"], [1.0, 1.0])

    def test_cell_station_flux_skewed_3d(self) -> None:
        x = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 5.0]])
        y = np.array([[-6.0, -5.0], [0.0, 1.0], [0.0, 1.0]])
        z = np.array([0.0, 1.0])
        ds = Dataset()
        ds.create_ordered_zone(
            data={
                "x": np.repeat(x[..., None], 2, axis=2),
                "y": np.repeat(y[..., None], 2, axis=2),
                "z": np.broadcast_to(z, (3, 2, 2)).copy(),
                "u": np.ones((2, 1, 1)),
                "v": np.zeros((2, 1, 1)),
                "w": np.zeros((2, 1, 1)),
            },
            locations=dict.fromkeys("uvw", "cell_centered"),
        )
        ds.set_grid("x", "y", "z")
        line = ds.flux(["u", "v", "w"], zones=0, over="jk")
        assert np.allclose(line.zones[0]["flux"], [1.0, 1.0])

    @pytest.mark.parametrize(
        ("dtype", "h"),
        [
            (np.float64, 2.0**-30),
            (np.float64, 2.0**-34),
            (np.float32, 2.0**-19),
            (np.float32, 2.0**-21),
        ],
    )
    def test_simpson_rotated_thin(self, dtype: type, h: float) -> None:
        t, s = np.meshgrid([0, h / 2, h], [0, 0.75, 1], indexing="ij")
        t[:, -1] *= 2
        ds = Dataset()
        ds.create_ordered_zone(
            data={"x": (s - t).astype(dtype), "y": (s + t).astype(dtype)}
        )
        ds.set_grid("x", "y")
        with pytest.raises(ValueError, match="rectilinear"):
            ds.integrate(zones=0, method="simpson")

    def test_simpson_rotated_uniform(self) -> None:
        """A rotated grid, even of constant width, is off the coordinate axes."""
        h = 2.0**-30
        t, s = np.meshgrid([0, h / 2, h], [0, 0.75, 1], indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(data={"x": s - t, "y": s + t})
        ds.set_grid("x", "y")
        assert ds.integrate(zones=0) == pytest.approx(2 * h, rel=1e-6)
        with pytest.raises(ValueError, match="coordinate axes"):
            ds.integrate(zones=0, method="simpson")

    def test_strand_message_bounded(self) -> None:
        ds = Dataset()
        for k in range(400):
            ds.create_ordered_zone(
                data={"x": [0.0, 1.0]}, solution_time=float(k), strand_id=k + 1
            )
        ds.set_grid("x")
        with pytest.raises(ValueError, match="400 strands in all") as info:
            ds.integrate(zones=range(400))
        assert len(str(info.value)) < 1000


class TestEdgeCasesFourth:
    @staticmethod
    def _bent(dtype: type, offset: float, bend: float, first: float) -> Dataset:
        x, y = np.meshgrid(
            np.array([0, first, 1], dtype=dtype),
            np.array([0, 0.5, 1], dtype=dtype),
            indexing="ij",
        )
        z = np.full_like(x, offset)
        z[0, :] += bend
        ds = Dataset()
        ds.create_ordered_zone(
            data={
                "x": x,
                "y": y,
                "z": z,
                "u": np.zeros_like(x),
                "v": np.zeros_like(x),
                "w": np.ones_like(x),
            }
        )
        ds.set_grid("x", "y", "z")
        return ds

    @pytest.mark.parametrize(
        ("dtype", "offset", "bend", "first"),
        [
            (np.float32, 1000.0, 2.0**-12, 2.0**-14),
            (np.float32, 0.0, 2.0**-12, 2.0**-14),
            (np.float64, 0.0, 2.0**-12, 2.0**-14),
            (np.float64, 0.0, 1e-9, 1e-12),
        ],
    )
    @pytest.mark.parametrize("reverse", [False, True])
    def test_simpson_bent_surface(
        self, dtype: type, offset: float, bend: float, first: float, reverse: bool
    ) -> None:
        """A sharp bend in a short first step is refused, in either index order."""
        ds = self._bent(dtype, offset, bend, first)
        if reverse:
            ds = ds.isel(i=slice(None, None, -1))
        trapezoid = ds.flux(["u", "v", "w"], zones=0)
        assert abs(trapezoid) == pytest.approx(1.0, rel=1e-6)
        with pytest.raises(ValueError, match="rectilinear"):
            ds.flux(["u", "v", "w"], zones=0, method="simpson")

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_simpson_flat_short_first_step(self, dtype: type) -> None:
        """Without the bend, both index orders give the same flux, opposite signs."""
        ds = self._bent(dtype, 0.0, 0.0, 2.0**-6)
        forward = ds.flux(["u", "v", "w"], zones=0, method="simpson")
        backward = ds.isel(i=slice(None, None, -1)).flux(
            ["u", "v", "w"], zones=0, method="simpson"
        )
        assert abs(forward) == pytest.approx(1.0, rel=1e-6)
        assert backward == pytest.approx(-forward, rel=1e-12)


class TestEdgeCasesFifth:
    @pytest.mark.parametrize("permutation", list(itertools.permutations(range(3))))
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("wide", [False, True])
    def test_simpson_offset_hides_no_bend(
        self, permutation: tuple[int, ...], reverse: bool, wide: bool
    ) -> None:
        """A large, coarsely rounded Y excuses no resolved ridge in Z."""
        x, y = np.indices((3, 3), dtype=np.float32)
        y += 8192
        z = np.zeros_like(x)
        z[1, :] = 2**-8
        coords = [x, y, z]
        if wide:  # X and Z in float64, Y still float32
            coords = [x.astype(np.float64), y, z.astype(np.float64)]
        names = ["x", "y", "z"]
        data = {names[permutation[a]]: coords[a] for a in range(3)}
        velocity = np.zeros((3, 3, 3))
        velocity[permutation[0]] = 1.0
        data |= {"u": velocity[0], "v": velocity[1], "w": velocity[2]}
        ds = Dataset()
        ds.create_ordered_zone(data=data)
        ds.set_grid("x", "y", "z")
        if reverse:
            ds = ds.isel(i=slice(None, None, -1))
        assert ds.flux(["u", "v", "w"], zones=0) == pytest.approx(0.0, abs=1e-9)
        with pytest.raises(ValueError, match="rectilinear"):
            ds.flux(["u", "v", "w"], zones=0, method="simpson")

    def test_simpson_offset_flat(self) -> None:
        """Without the ridge, the offset grid is still integrated."""
        x, y = np.indices((3, 3), dtype=np.float32)
        ds = Dataset()
        ds.create_ordered_zone(
            data={"x": x, "y": y + 8192, "z": np.zeros_like(x), "f": np.ones_like(x)}
        )
        ds.set_grid("x", "y", "z")
        assert ds.integrate("f", zones=0, method="simpson") == pytest.approx(4.0)


class TestEdgeCasesSixth:
    @pytest.mark.parametrize("permutation", list(itertools.permutations(range(3))))
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("wide", [False, True])
    def test_simpson_oblique_ridge(
        self, permutation: tuple[int, ...], reverse: bool, wide: bool
    ) -> None:
        """An oblique ridge is refused, whatever the rounding of Y."""
        i, j = np.indices((3, 3), dtype=np.float32)
        x, y, z = i + j, 8192 + i - 2 * j, i + j
        x[1, :] += 2**-10
        z[1, :] -= 2**-10
        coords = [x, y, z]
        if wide:
            coords = [x.astype(np.float64), y, z.astype(np.float64)]
        names = ["x", "y", "z"]
        data = {names[permutation[a]]: coords[a] for a in range(3)}
        data |= {k: np.ones((3, 3)) for k in "uvw"}
        ds = Dataset()
        ds.create_ordered_zone(data=data)
        ds.set_grid("x", "y", "z")
        if reverse:
            ds = ds.isel(i=slice(None, None, -1))
        assert ds.flux(["u", "v", "w"], zones=0) == pytest.approx(0.0, abs=1e-9)
        with pytest.raises(ValueError, match="rectilinear"):
            ds.flux(["u", "v", "w"], zones=0, method="simpson")

    @pytest.mark.parametrize("wide", [False, True])
    def test_simpson_oblique_flat(self, wide: bool) -> None:
        """The same oblique plane without the ridge is off the coordinate axes."""
        i, j = np.indices((3, 3), dtype=np.float32)
        x, y, z = i + j, 8192 + i - 2 * j, i + j
        if wide:
            x, z = x.astype(np.float64), z.astype(np.float64)
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z, "f": np.ones((3, 3))})
        ds.set_grid("x", "y", "z")
        area = np.linalg.norm(np.cross([1, 1, 1], [1, -2, 1])) * 4
        assert ds.integrate("f", zones=0) == pytest.approx(area)
        with pytest.raises(ValueError, match="coordinate axes"):
            ds.integrate("f", zones=0, method="simpson")


class TestSimpsonAligned:
    @pytest.mark.parametrize("reverse", [False, True])
    def test_accumulated_ridge(self, reverse: bool) -> None:
        """Steps each within rounding still add up to a ridge: refused."""
        i, j = np.indices((65, 3), dtype=np.float32)
        ds = Dataset()
        ds.create_ordered_zone(
            data={
                "x": i,
                "y": j,
                "z": 8192 + np.minimum(i, 64 - i) / 256,
                "u": np.ones_like(i),
                "v": np.zeros_like(i),
                "w": np.zeros_like(i),
            }
        )
        ds.set_grid("x", "y", "z")
        if reverse:
            ds = ds.isel(i=slice(None, None, -1))
        assert ds.flux(["u", "v", "w"], zones=0) == pytest.approx(0.0, abs=1e-9)
        with pytest.raises(ValueError, match="coordinate axes"):
            ds.flux(["u", "v", "w"], zones=0, method="simpson")

    @pytest.mark.parametrize("reverse", [False, True])
    def test_tapered_plane(self, reverse: bool) -> None:
        """Lines of different spacing are refused, not integrated by the first."""
        i, j = np.indices((65, 65), dtype=np.float32)
        ds = Dataset()
        ds.create_ordered_zone(data={"x": j, "y": 8192 + i * (1 + j / 16384)})
        ds.set_grid("x", "y")
        if reverse:
            ds = ds.isel(j=slice(None, None, -1))
        assert ds.integrate(zones=0) == pytest.approx(4104.0, rel=1e-9)
        with pytest.raises(ValueError, match="coordinate axes"):
            ds.integrate(zones=0, method="simpson")

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("permutation", list(itertools.permutations(range(3))))
    @pytest.mark.parametrize("flip", [(), (0,), (1, 2)])
    def test_volume_controls(
        self, dtype: type, permutation: tuple[int, ...], flip: tuple[int, ...]
    ) -> None:
        """Nonuniform spacing, any order of axes, either direction: integrated."""
        axes = [
            np.array([0.0, 0.5, 1.5, 3.0, 5.0]),
            np.array([1.0, 1.25, 2.0]),
            np.array([-2.0, -1.0, 0.0, 0.25, 0.5]),
        ]
        grid = np.meshgrid(*axes, indexing="ij")
        names = ["x", "y", "z"]
        data = {names[permutation[a]]: grid[a].astype(dtype) for a in range(3)}
        data["f"] = grid[0] * grid[1] * grid[2]
        ds = Dataset()
        ds.create_ordered_zone(data=data)
        ds.set_grid("x", "y", "z")
        for axis in flip:
            ds = ds.isel(**{"ijk"[axis]: slice(None, None, -1)})
        # f is linear along each axis: Simpson is exact
        expected = (5.0**2 / 2) * ((2.0**2 - 1.0) / 2) * ((0.5**2 - 4.0) / 2)
        assert ds.integrate("f", zones=0, method="simpson") == pytest.approx(
            expected, rel=1e-12
        )
        assert ds.integrate(zones=0, method="simpson") == pytest.approx(5.0 * 2.5)

    @pytest.mark.parametrize("reverse", [False, True])
    def test_station_flux_control(self, reverse: bool) -> None:
        """A flux over J and K of a box faces increasing I, either way the I runs."""
        ds = _box((5, 4, 3))
        zone = ds.zones[0]
        zone["u"] = np.ones(zone.shape)
        zone["zero"] = np.zeros(zone.shape)
        if reverse:
            ds = ds.isel(i=slice(None, None, -1))
        result = ds.flux(["u", "zero", "zero"], zones=0, over="jk", method="simpson")
        assert np.allclose(result.zones[0]["flux"], -6.0 if reverse else 6.0)
