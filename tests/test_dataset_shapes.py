#!/usr/bin/env python3
"""pytest tests for array shapes in the ordered zones of a :class:`tecio.Dataset`.

Each test builds data start to finish and checks it, so it doubles as a reference:

* An ordered zone has one shape per value location: the axes of ``dimensions`` with
  more than one node for nodal data, the cells of those axes for cell-centered data.
  Every array of a zone has it, however the data was given.
* A zone is initialized once its dimensions are known. Before that it keeps what it
  was given, cannot be read or written, and cannot share data.
* Zones share a variable only if their dimensions are identical.
* Integers are never written as other numbers.

Run directly:

    $ python tests/test_dataset_shapes.py -v
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import tecio
from tecio import Dataset, DataType, ValueLocation

FORMATS: list[str] = ["szplt", "plt", "dat"]
NODAL, CELL = ValueLocation.NODAL, ValueLocation.CELL_CENTERED

# dimensions, active axes, nodal shape, cell shape
ZONES = [
    pytest.param((5, 1, 1), (0,), (5,), (4,), id="line"),
    pytest.param((4, 3, 1), (0, 1), (4, 3), (3, 2), id="plane"),
    pytest.param((3, 4, 5), (0, 1, 2), (3, 4, 5), (2, 3, 4), id="block"),
    pytest.param((4, 1, 2), (0, 2), (4, 2), (3, 1), id="plane-in-IK"),
    pytest.param((1, 4, 1), (1,), (4,), (3,), id="line-in-J"),
    pytest.param((4, 2, 2), (0, 1, 2), (4, 2, 2), (3, 1, 1), id="thin-block"),
]


@pytest.fixture(params=FORMATS)
def ext(request) -> str:
    """Parametrize a test across every file format, by extension.

    Returns:
        The file extension.
    """
    return request.param


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, away from an alias file of the machine."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


def _coordinates(dims: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """Return nodal coordinates ``x``, ``y``, ``z`` on a grid of *dims*, 3D arrays."""
    axes = [np.arange(n, dtype=float) for n in dims]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    return {"x": x, "y": y, "z": z}


class TestOrderedShapes:
    """One shape per value location, whatever form the data is given in."""

    @pytest.mark.parametrize(("dims", "axes", "nodal", "cell"), ZONES)
    def test_properties_and_accepted_forms(
        self,
        dims: tuple[int, int, int],
        axes: tuple[int, ...],
        nodal: tuple[int, ...],
        cell: tuple[int, ...],
    ) -> None:
        """Every accepted form of an array is stored in the shape of the zone.

        Demonstrates:
        - ``shape``, ``cell_shape``, ``active_axes`` and ``cell_dimensions`` follow
          from the nodal dimensions only
        - The natural shape, the padded ``(I, J, K)`` shape and a flat array are
          accepted, a flat array is read in Fortran order
        - A constant fills either location, a wrong shape lists the valid ones
        - Arrays of one zone can be combined, and an array given in the shape of the
          zone is stored as is
        """
        ds = Dataset()
        zone = ds.create_ordered_zone(title="z", dimensions=dims)
        assert zone.is_initialized and zone.dimensions == dims
        assert zone.active_axes == axes
        assert zone.shape == nodal and zone.cell_shape == cell
        cells = tuple(max(n - 1, 1) for n in dims)
        assert zone.cell_dimensions == cells

        natural = np.arange(np.prod(nodal), dtype=float).reshape(nodal)
        zone["a"] = natural
        assert zone["a"].shape == nodal and zone["a"].location is NODAL
        assert zone.get_array("a") is natural
        zone["b"] = natural.reshape(dims)
        zone["c"] = natural.ravel(order="F")
        np.testing.assert_array_equal(zone["a"] + zone["b"], 2 * natural)
        # Flat is Fortran order, the first index runs fastest
        np.testing.assert_array_equal(
            zone["c"], natural.ravel(order="F").reshape(nodal, order="F")
        )
        assert zone["c"].shape == nodal and (zone["a"] + zone["c"]).shape == nodal

        count = np.prod(cell)
        by_cell = np.arange(count, dtype=float).reshape(cell)
        zone.add_variable("p", by_cell)
        zone.add_variable("q", by_cell.reshape(cells), location="cell")
        zone.add_variable("r", by_cell.ravel(order="F"), location=CELL)
        for name in "pqr":
            assert zone[name].shape == cell and zone[name].location is CELL
        np.testing.assert_array_equal(zone["p"] + zone["q"], 2 * by_cell)

        zone["s"] = 2.5
        zone.add_variable("t", 1, location="cell")
        assert zone["s"].shape == nodal and zone["s"].location is NODAL
        assert zone["t"].shape == cell and zone["t"].location is CELL
        assert zone["s"].dtype == np.float32

        with pytest.raises(ValueError, match="Valid shapes"):
            zone["bad"] = np.zeros((7, 7))
        with pytest.raises(ValueError, match="Valid shapes"):
            zone["bad"] = np.zeros(1001)
        assert "bad" not in zone.variables or zone.variables["bad"].is_passive()

    @pytest.mark.parametrize(("dims", "axes", "nodal", "cell"), ZONES)
    def test_conversion_and_file_round_trip(
        self,
        ext: str,
        tmp_path: Path,
        dims: tuple[int, int, int],
        axes: tuple[int, ...],
        nodal: tuple[int, ...],
        cell: tuple[int, ...],
    ) -> None:
        """Converted and re-read arrays have the shapes of the zone.

        Demonstrates:
        - ``as_nodal`` and ``as_cell_centered`` give the shape of the other location
        - Every format returns the same shapes and values that were written
        """
        ds = Dataset()
        grid = _coordinates(dims)
        needed = max(1, sum(n > 1 for n in dims))
        data = {name: grid[name].reshape(nodal) for name in "xyz"[:needed]}
        zone = ds.create_ordered_zone(title="z", dimensions=dims, data=data)
        zone["f"] = grid["x"].reshape(nodal) * 2.0
        zone.add_variable("g", np.full(cell, 3.0), location="cell")

        assert zone["f"].as_cell_centered().shape == cell
        assert zone["g"].as_nodal().shape == nodal
        np.testing.assert_allclose(zone["g"].as_nodal(), 3.0)
        np.testing.assert_allclose(
            zone["f"].as_cell_centered().mean(), zone["f"].mean()
        )
        zone["h"] = zone["g"].as_nodal()
        zone.add_variable("k", zone["f"].as_cell_centered())
        assert zone["h"].shape == nodal and zone["k"].location is CELL

        path = tmp_path / f"shapes.{ext}"
        ds.write(path)
        back = tecio.Dataset(path).zones[0]
        assert back.dimensions == dims
        assert back.shape == nodal and back.cell_shape == cell
        for name in ds.variable_names:
            assert back[name].shape == zone[name].shape
            assert back[name].location is zone[name].location
            np.testing.assert_allclose(back[name], zone[name], rtol=1e-6)

    def test_zone_of_the_report(self) -> None:
        """Arrays of a 2D zone can be combined however they were assigned.

        Demonstrates:
        - A ``(3, 2)`` and a flat array end up with one shape
        - Dimensions set by the first array, flat arrays read in Fortran order
        """
        ds = Dataset()
        zone = ds.create_ordered_zone(
            title="test", data={"x": np.arange(6.0).reshape(3, 2)}
        )
        zone["p"] = np.arange(6.0)
        assert zone["x"].shape == zone["p"].shape == (3, 2)
        assert (zone["x"] + zone["p"]).shape == (3, 2)
        # The flat array runs along I first, so it is not x
        assert zone["p"][1, 0] == 1.0 and zone["x"][1, 0] == 2.0

        # A square zone no longer broadcasts to 3D by accident
        square = Dataset({"x": np.zeros((3, 3))}).zones[0]
        square["p"] = np.ones((3, 3, 1))
        assert (square["x"] + square["p"]).shape == (3, 3)

    def test_dimensions_from_the_data(self) -> None:
        """Dimensions come from nodal arrays, padded with ones and never changed.

        Demonstrates:
        - Three spellings of a line make the same zone
        - A flat array is a line unless another array gives the dimensions
        - Arrays that disagree are rejected before anything is created
        - Dimensions do not change by assigning data
        """
        for form in (np.ones(3), np.ones((3, 1)), np.ones((3, 1, 1))):
            zone = Dataset({"x": form}).zones[0]
            assert zone.dimensions == (3, 1, 1) and zone["x"].shape == (3,)
            assert zone.active_axes == (0,)

        zone = Dataset(
            {"x": np.zeros(6), "y": np.zeros((3, 2))}  # flat first, plane second
        ).zones[0]
        assert zone.dimensions == (3, 2, 1) and zone["x"].shape == (3, 2)
        assert Dataset({"x": np.zeros(6)}).zones[0].dimensions == (6, 1, 1)

        with pytest.raises(ValueError, match="do not have the same dimensions"):
            Dataset({"x": np.zeros((3, 2)), "y": np.zeros((2, 3))})
        with pytest.raises(ValueError, match="Valid shapes"):
            zone["z"] = np.zeros((2, 3))
        with pytest.raises(ValueError, match="cannot change"):
            zone.initialize((2, 3))
        zone.initialize((3, 2))  # the same dimensions are fine
        with pytest.raises(ValueError, match="1D, 2D, or 3D"):
            Dataset({"x": np.zeros((2, 2, 2, 2))})

    def test_location_rules(self) -> None:
        """The location is the one given, then the one carried, held, or fitted.

        Demonstrates:
        - An explicit location, a located array, the location a variable has in the
          zone, the shape of an array and the nodes for a constant, in that order
        - Conflicting locations and ambiguous shapes raise
        - Tuple keys are gone, ``add_variable`` states the location
        """
        ds = Dataset()
        zone = ds.create_ordered_zone(
            title="z", dimensions=(4, 3), data={"x": np.zeros((4, 3))}
        )
        zone.add_variable("c", np.zeros((3, 2)), location="cell")
        zone["c"] = 5.0  # the location it has
        assert zone["c"].location is CELL and zone["c"][0, 0] == 5.0
        zone["c"] = np.ones((3, 2))
        with pytest.raises(ValueError, match="holds CELL_CENTERED data"):
            zone["c"] = np.ones((4, 3))
        zone["c"] = zone["x"]  # a located array brings its own location
        assert zone["c"].location is NODAL

        with pytest.raises(ValueError, match="as_nodal"):
            zone.add_variable("w", zone["c"], location="cell")
        with pytest.raises(TypeError, match="add_variable"):
            zone["w", "cell"] = np.zeros((3, 2))  # type: ignore[index]

        # One node, one cell: the shape cannot tell them apart
        point = Dataset().create_ordered_zone(title="pt", dimensions=(1,))
        with pytest.raises(ValueError, match="both the nodes and the cells"):
            point.add_variable("v", np.ones(1))
        point.add_variable("v", np.ones(1), location="cell")
        assert point["v"].location is CELL

        # FE zone with as many nodes as cells
        tri = Dataset().create_fe_zone(
            title="tri",
            zone_type="FETRIANGLE",
            node_map=[[0, 1, 2], [1, 2, 0], [2, 0, 1]],
        )
        assert tri.num_nodes == tri.num_elements == 3
        with pytest.raises(ValueError, match="both the nodes and the cells"):
            tri.add_variable("v", np.ones(3))
        tri.add_variable("v", np.ones(3), location="nodal")
        assert tri["v"].location is NODAL


class TestConversionShapes:
    """Location conversion returns the shapes of the zone, for every method."""

    @pytest.mark.parametrize(("dims", "axes", "nodal", "cell"), ZONES)
    def test_methods_keep_the_zone_shapes(
        self,
        dims: tuple[int, int, int],
        axes: tuple[int, ...],
        nodal: tuple[int, ...],
        cell: tuple[int, ...],
    ) -> None:
        # Uniform spacing: every cell around a node is equally far away, so both
        # methods agree. Stretching the longest axis separates them.
        longest = "xyz"[int(np.argmax(dims))]
        for stretch in (False, True):
            ds = Dataset()
            coords = _coordinates(dims)
            if stretch:
                coords[longest] = coords[longest] ** 2
            data = {name: arr.reshape(nodal) for name, arr in coords.items()}
            zone = ds.create_ordered_zone(title="z", data=data)
            ds.set_grid("x", "y", "z")
            rng = np.random.default_rng(0)
            zone.add_variable("c", rng.random(cell), location="cell")
            zone.add_variable("n", rng.random(nodal))

            average = zone["c"].as_nodal("average")
            weighted = zone["c"].as_nodal("inverse_distance")
            assert average.shape == weighted.shape == nodal
            assert average.location is weighted.location is NODAL
            assert zone["n"].as_cell_centered().shape == cell
            assert zone["n"].as_cell_centered().location is CELL
            # The results can be assigned back as they are
            zone["a"] = average
            zone["w"] = weighted
            assert zone["w"].shape == nodal
            same = np.allclose(average, weighted)
            assert same is not stretch


class TestSourcesCarryDimensions:
    """An array assigned from a zone brings that zone's dimensions and location."""

    def test_variable_into_the_constructor(self) -> None:
        ds = Dataset()
        source = ds.create_ordered_zone(
            title="source", dimensions=(4, 1, 2), data={"x": np.zeros((4, 2))}
        )
        target = ds.create_ordered_zone(
            title="target", data={"x": source.variables["x"]}
        )
        assert target.dimensions == source.dimensions == (4, 1, 2)
        assert target.get_array("x") is source.get_array("x")
        assert target.variables["x"].sharing.source is source

    def test_zones_without_a_dataset(self) -> None:
        source = tecio.Zone("a", dimensions=(4, 1, 2), data={"x": np.zeros((4, 2))})
        # An uninitialized zone takes the dimensions
        inherited = tecio.Zone("b", data={"x": source.variables["x"]})
        assert inherited.dimensions == (4, 1, 2)
        assert inherited.get_array("x") is source.get_array("x")
        # An initialized one must have the same ones, in the constructor or later
        with pytest.raises(ValueError, match="identical dimensions"):
            tecio.Zone("c", dimensions=(4, 2), data={"x": source.variables["x"]})
        other = tecio.Zone("d", dimensions=(4, 2), data={"y": np.zeros((4, 2))})
        with pytest.raises(ValueError, match="identical dimensions"):
            other["x"] = source.variables["x"]
        with pytest.raises(ValueError, match="identical dimensions"):
            other.add_variable("x", source["x"])
        assert "x" not in other.variables

    def test_located_array_and_location(self) -> None:
        ds = Dataset()
        source = ds.create_ordered_zone(title="source", dimensions=(4, 2))
        source.add_variable("p", np.ones((3, 1)), location="cell")
        # A whole stored located array keeps its zone and location
        target = ds.create_ordered_zone(title="target", data={"p": source["p"]})
        assert target.dimensions == (4, 2, 1)
        assert target.variables["p"].value_location is CELL
        assert target.get_array("p") is source.get_array("p")
        # A result is a new array that keeps the location, and brings no source
        other = ds.create_ordered_zone(title="other", data={"x": np.zeros((4, 2))})
        other["q"] = source["p"] * 2
        assert other.variables["q"].value_location is CELL
        assert other.get_array("q") is not source.get_array("p")
        # An explicit location may not contradict the source
        with pytest.raises(ValueError, match="CELL_CENTERED but NODAL"):
            other.add_variable("r", source["p"], location="nodal")

    def test_raw_array_from_get_array(self) -> None:
        ds = Dataset()
        source = ds.create_ordered_zone(title="source", dimensions=(4, 2))
        source.add_variable("p", np.ones((3, 1)), location="cell")
        source.add_variable("n", np.ones((4, 2)))
        target = ds.create_ordered_zone(title="target")
        target["p"] = source.get_array("p")
        assert target.dimensions == (4, 2, 1)
        assert target.variables["p"].value_location is CELL
        assert target.get_array("p") is source.get_array("p")
        # An initialized zone of other dimensions is refused, and left alone
        wrong = ds.create_ordered_zone(title="wrong", dimensions=(3, 3))
        with pytest.raises(ValueError, match="identical dimensions"):
            wrong["n"] = source.get_array("n")
        assert wrong.variables["n"].is_passive()
        # Replacing a variable with an array another zone holds takes its location
        target["n"] = np.zeros((4, 2))
        target["n"] = source.get_array("n")
        assert target.variables["n"].value_location is NODAL

    def test_uninitialized_source_cannot_be_read_through_a_variable(self) -> None:
        ds = Dataset()
        source = ds.create_ordered_zone(title="source")
        source.add_variable("p", np.ones((3, 1, 1)), location="cell")
        target = ds.create_ordered_zone(title="target", dimensions=(4, 2))
        for assign in (
            lambda: target.__setitem__("p", source.variables["p"]),
            lambda: target.add_variable("p", source.variables["p"]),
            lambda: ds.create_ordered_zone(
                title="new", data={"p": source.variables["p"]}
            ),
            lambda: ds.add_variable("p", [source.variables["p"]], zones=["target"]),
        ):
            with pytest.raises(RuntimeError, match="not initialized"):
                assign()
        assert not source.is_initialized
        assert target.variables["p"].is_passive()

    def test_dataset_add_variable_checks_each_zone(self) -> None:
        ds = Dataset()
        a = ds.create_ordered_zone(
            title="a", dimensions=(4, 1, 2), data={"x": np.zeros((4, 2))}
        )
        b = ds.create_ordered_zone(
            title="b", dimensions=(4, 2), data={"x": np.zeros((4, 2))}
        )
        with pytest.raises(ValueError, match="identical dimensions"):
            ds.add_variable("q", [a.variables["x"], a.variables["x"]])
        assert "q" not in ds.variable_names
        assert a.shape == b.shape == (4, 2)


class TestConstructionInference:
    """Locations are inferred when a zone is built from arrays of several shapes."""

    @pytest.mark.parametrize("order", [("x", "y", "p"), ("p", "x", "y")])
    def test_cell_array_among_nodal_arrays(self, order: tuple[str, ...]) -> None:
        arrays = {
            "x": np.zeros((4, 3)),
            "y": np.zeros((4, 3)),
            "p": np.arange(6.0).reshape(3, 2),
        }
        zone = Dataset().create_ordered_zone(
            title="z", data={name: arrays[name] for name in order}
        )
        assert zone.dimensions == (4, 3, 1)
        locations = {var.name: var.value_location for var in zone.variables}
        assert locations == {"x": NODAL, "y": NODAL, "p": CELL}
        assert zone.get_array("p") is arrays["p"]

    @pytest.mark.parametrize(
        ("shapes", "dims", "cells"),
        [
            pytest.param([(4, 3), (3, 2)], (4, 3, 1), ["b"], id="2d"),
            pytest.param([(4, 3, 2), (3, 2, 1)], (4, 3, 2), ["b"], id="3d"),
            pytest.param([(5,), (4,)], (5, 1, 1), ["b"], id="line"),
            pytest.param([(4, 3), (4, 3), (3, 2)], (4, 3, 1), ["c"], id="two-nodal"),
            pytest.param([(4, 3), (12,), (6,)], (4, 3, 1), ["c"], id="flat"),
            pytest.param([(2, 2), (1, 1)], (2, 2, 1), ["b"], id="smallest"),
        ],
    )
    def test_names_that_are_not_grid_variables(
        self,
        shapes: list[tuple[int, ...]],
        dims: tuple[int, int, int],
        cells: list[str],
    ) -> None:
        names = "abc"[: len(shapes)]
        data = {
            name: np.zeros(shape) for name, shape in zip(names, shapes, strict=True)
        }
        zone = Dataset().create_ordered_zone(title="z", data=data)
        assert zone.dimensions == dims
        assert {v.name for v in zone.variables if v.value_location is CELL} == set(
            cells
        )

    def test_grid_names_are_nodal_and_locations_are_honored(self) -> None:
        # x is a coordinate, so it fixes the dimensions, p does not fit them
        with pytest.raises(ValueError, match="do not fit zone"):
            Dataset().create_ordered_zone(
                title="z", data={"x": np.zeros((3, 2)), "p": np.zeros((4, 3))}
            )
        data = {"x": np.zeros((4, 3)), "p": np.zeros((3, 2))}
        zone = Dataset().create_ordered_zone(
            title="z", data=data, locations={"p": "cell"}
        )
        assert zone.variables["p"].value_location is CELL
        with pytest.raises(ValueError, match="not have the same dimensions"):
            Dataset().create_ordered_zone(
                title="z", data=data, locations={"p": "nodal"}
            )

    def test_arrays_that_cannot_belong_together(self) -> None:
        with pytest.raises(ValueError, match="do not have the same dimensions"):
            Dataset().create_ordered_zone(
                title="z", data={"a": np.zeros((4, 3)), "b": np.zeros((5, 5))}
            )
        # Nothing was created, and a failed assignment leaves a zone as it was
        zone = Dataset().create_ordered_zone(title="later")
        zone.add_variable("c", np.ones((3, 2)), location="cell")
        with pytest.raises(ValueError, match="do not fit zone"):
            zone["p"] = np.zeros((5, 5))
        assert not zone.is_initialized
        zone["p"] = np.zeros((4, 3))
        assert zone.dimensions == (4, 3, 1)
        assert zone["c"].shape == (3, 2)

    def test_single_point_zone_is_nodal(self) -> None:
        zone = tecio.Zone("point", data={"a": np.ones(1), "b": np.ones(1)})
        assert zone.dimensions == (1, 1, 1)
        assert all(var.value_location is NODAL for var in zone.variables)


class TestInitialization:
    """A zone without dimensions keeps its data as given until they are known."""

    def test_deferred_and_atomic(self, tmp_path: Path) -> None:
        """Pending data is normalized together when the dimensions are set.

        Demonstrates:
        - Constants, cell-centered and passive variables wait for the dimensions
        - A pending array cannot be read, and the zone cannot be written
        - The first nodal array sets the dimensions and shapes what was waiting
        - A pending array that does not fit stops the initialization, atomically
        - ``initialize(dimensions=...)`` sets them explicitly
        """
        ds = Dataset()
        zone = ds.create_ordered_zone(title="surface")
        assert not zone.is_initialized
        zone.add_variable("p", np.ones((3, 1, 1)), location="cell")
        zone.add_variable("k", 2.0)
        zone.add_variable("q")  # passive
        assert not zone.is_initialized
        assert zone["q"].shape == (0,)  # passive needs no dimensions
        for read in (
            lambda: zone["p"],
            lambda: zone.get_array("p"),
            lambda: zone.variables["p"].values,
            zone.to_dict,
            lambda: zone.shape,
            lambda: zone.active_axes,
        ):
            with pytest.raises(RuntimeError, match="not initialized"):
                read()
        with pytest.raises(ValueError, match="not initialized"):
            ds.write(tmp_path / "x.szplt")

        zone["x"] = np.ones((4, 2))
        assert zone.is_initialized and zone.dimensions == (4, 2, 1)
        assert zone["p"].shape == (3, 1) and zone["p"].location is CELL
        assert zone["k"].shape == (4, 2) and zone["k"].dtype == np.float32

        other = ds.create_ordered_zone(title="other")
        other.add_variable("c", np.ones(5), location="cell")
        with pytest.raises(ValueError, match="do not fit zone 'other'"):
            other["x"] = np.ones((4, 2))
        assert not other.is_initialized
        assert other.variables["x"].is_passive()
        other.initialize((6,))
        assert other.dimensions == (6, 1, 1) and other["c"].shape == (5,)

        empty = ds.create_ordered_zone(title="empty")
        with pytest.raises(TypeError, match="no dimensions"):
            Dataset().create_fe_zone(
                title="t", zone_type="FETRIANGLE", node_map=[[0, 1, 2]]
            ).initialize((3,))
        assert not empty.is_initialized

    def test_sharing_and_initialization(self) -> None:
        """Sharing needs an initialized source and identical dimensions.

        Demonstrates:
        - A zone cannot share from an uninitialized zone
        - Sharing into an uninitialized zone takes the dimensions of the source
        - Dimensions must be identical, not only the dimensionality or the size
        - An array given to zones of different dimensions is not silently shared
        """
        ds = Dataset()
        source = ds.create_ordered_zone(
            title="a", dimensions=(4, 2), data={"x": np.zeros((4, 2))}
        )
        fresh = ds.create_ordered_zone(title="fresh")
        fresh.share_variables("x", source)
        assert fresh.is_initialized and fresh.dimensions == (4, 2, 1)
        assert fresh.variables["x"].shared_zone == 0 and fresh["x"].shape == (4, 2)

        pending = ds.create_ordered_zone(title="pending")
        pending.add_variable("y", np.ones(3), location="cell")
        with pytest.raises(ValueError, match="not initialized"):
            source.share_variables("y", pending)
        with pytest.raises(ValueError, match="not initialized"):
            ds.zones[source.zone_index].variables["y"].share(pending.variables["y"])

        for dims in ((4, 1, 2), (8, 1, 1), (4, 2, 2), (2, 4, 1)):
            target = ds.create_ordered_zone(title=f"t{dims}", dimensions=dims)
            with pytest.raises(ValueError, match="identical dimensions"):
                target.share_variables("x", source)
            assert target.variables["x"].is_passive()
            with pytest.raises(ValueError, match="identical dimensions"):
                target["x"] = source.get_array("x")
        same = ds.create_ordered_zone(title="same", dimensions=(4, 2, 1))
        same.share_variables("x", source)
        assert same.variables["x"].sharing.source is source

        # One array for zones with the same canonical shape but other axes
        ds2 = Dataset()
        ds2.create_ordered_zone(title="i", dimensions=(4, 2, 1))
        ds2.create_ordered_zone(title="k", dimensions=(4, 1, 2))
        with pytest.raises(ValueError, match="identical dimensions"):
            ds2.add_variable("v", np.ones((4, 2)))
        assert "v" not in ds2.variable_names  # nothing was created

    def test_identity_survives_normalization(self, tmp_path: Path) -> None:
        """Arrays in the shape of the zone keep their identity, so sharing is kept.

        Demonstrates:
        - ``zone_b[name] = zone_a[name]`` shares, also for a thin zone
        - A file written with shared data is read back shared
        """
        ds = Dataset()
        a = ds.create_ordered_zone(title="a", dimensions=(4, 1, 3))
        x = np.arange(12.0).reshape(4, 3)
        a["x"] = x
        a["y"] = x * 2
        b = ds.create_ordered_zone(title="b", dimensions=(4, 1, 3))
        b["x"] = a["x"]
        b["y"] = x * 3
        assert b.get_array("x") is a.get_array("x") is x
        assert b.variables["x"].sharing.zones[0] is a
        ds.write(tmp_path / "s.szplt")
        back = tecio.Dataset(tmp_path / "s.szplt")
        assert back.zones[1].variables["x"].shared_zone == 0
        assert back.zones[1]["x"].shape == (4, 3)


class TestWritable:
    """A zone needs as many active nodal variables as its cells have dimensions."""

    def test_nodal_variable_count(self, tmp_path: Path) -> None:
        """Passive and cell-centered variables do not make a zone writable.

        Demonstrates:
        - A plane needs two active nodal variables, a block three, a line one
        - Shared variables count, passive and cell-centered ones do not
        """
        ds = Dataset()
        plane = ds.create_ordered_zone(
            title="plane", dimensions=(4, 3), data={"x": np.zeros((4, 3))}
        )
        plane.add_variable("c", np.zeros((3, 2)), location="cell")
        with pytest.raises(ValueError, match="needs at least 2 active nodal"):
            ds.write(tmp_path / "a.plt")
        plane["y"] = np.ones((4, 3))
        ds.write(tmp_path / "a.plt")

        shared = ds.create_ordered_zone(title="shared", dimensions=(4, 3))
        shared.share_variables(["x", "y"], plane)
        shared.add_variable("c", np.ones((3, 2)), location="cell")
        ds.write(tmp_path / "b.plt")
        # Only the shared nodal variables are left, they count
        with pytest.warns(tecio.EmptyZoneWarning):
            ds.write(tmp_path / "b2.plt", variables=["x", "y"], skip_empty_zones=True)
        with pytest.raises(ValueError, match="needs at least 2 active nodal"):
            ds.write(tmp_path / "b3.plt", variables=["x", "c"])

        line = Dataset({"x": np.arange(4.0)})
        line.write(tmp_path / "c.plt")
        block = Dataset({"x": np.zeros((2, 2, 2)), "y": np.zeros((2, 2, 2))})
        with pytest.raises(ValueError, match="needs at least 3 active nodal"):
            block.write(tmp_path / "d.plt")


class TestIntegers:
    """Integers are written as they are or not at all."""

    def test_out_of_range_integers_raise(self, ext: str, tmp_path: Path) -> None:
        """A value that would become another number is an error naming the variable.

        Demonstrates:
        - ``int64`` data that fits 32 bits is written, out of range data raises
          for DAT and SZPLT, which would wrap it, PLT stores a float64 and is exact
        - ``float64`` is the way to keep large integers, exact up to ``2**53``
        - Unsigned data and ``dtype=`` casts are checked when assigned
        """
        small = np.array([0, 2**31 - 1, -(2**31), 4], dtype=np.int64)
        ds = Dataset({"x": np.arange(4.0), "id": small})
        ds.write(tmp_path / f"ok.{ext}")
        back = tecio.load_tecplot(tmp_path / f"ok.{ext}").zones[0]["id"]
        np.testing.assert_array_equal(back, small)

        big = np.array([0, 2**40, 3, 4], dtype=np.int64)
        bad = Dataset({"x": np.arange(4.0), "id": big})
        assert bad.zones[0]["id"].dtype == np.int64  # memory keeps what it is given
        if ext == "plt":
            bad.write(tmp_path / "bad.plt")  # every integer to 2**53 is exact
            back = tecio.load_tecplot(tmp_path / "bad.plt").zones[0]["id"]
            np.testing.assert_array_equal(back, big)
        else:
            with pytest.raises(
                ValueError, match=r"Variable 'id' holds integers from 0"
            ):
                bad.write(tmp_path / f"bad.{ext}")
            assert not (tmp_path / f"bad.{ext}").exists()

        exact = Dataset({"x": np.arange(4.0), "id": big.astype(np.float64)})
        exact.write(tmp_path / f"float.{ext}")
        back = tecio.load_tecplot(tmp_path / f"float.{ext}").zones[0]["id"]
        np.testing.assert_allclose(back, big, rtol=1e-6 if ext == "dat" else 0)

        zone = ds.zones[0]
        with pytest.raises(ValueError, match="do not fit int32"):
            zone["u"] = np.array([1, 2**31, 5], dtype=np.uint32)
        with pytest.raises(ValueError, match="do not fit int32"):
            zone.add_variable("w", np.array([1, 2**40]), dtype="int32")
        with pytest.raises(ValueError, match="do not fit int16"):
            zone.add_variable("v", np.array([1, 2**20] * 2), dtype="int16")
        zone["u"] = np.array([1, 2**31 - 1, 5, 6], dtype=np.uint32)
        assert zone["u"].dtype == np.int32
        zone["s"] = np.array([1, 2, 3, 4], dtype=np.uint64)
        np.testing.assert_array_equal(zone["s"], [1, 2, 3, 4])

    def test_plt_floats_hold_integers_to_their_precision(self, tmp_path: Path) -> None:
        """PLT stores every variable as a float, so integer data is range checked.

        Demonstrates:
        - A float32 PLT file holds integers exactly up to ``2**24``
        - The default, float64, holds them up to ``2**53``
        """
        values = np.array([0, 2**24 + 1, 5, 6], dtype=np.int32)
        ds = Dataset({"x": np.arange(4.0), "id": values})
        ds.write(tmp_path / "d.plt")
        np.testing.assert_array_equal(
            tecio.load_tecplot(tmp_path / "d.plt").zones[0]["id"], values
        )
        with pytest.raises(ValueError, match="FLOAT holds exactly"):
            ds.write(tmp_path / "f.plt", precision=DataType.FLOAT)
        ds.write(tmp_path / "f.szplt", precision=DataType.FLOAT)  # kept as int32

        huge = Dataset({
            "x": np.arange(2.0),
            "id": np.array([2**53 + 1, 1], dtype=np.int64),
        })
        with pytest.raises(ValueError, match="DOUBLE holds exactly"):
            huge.write(tmp_path / "h.plt")


if __name__ == "__main__":
    warnings.simplefilter("default")
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
