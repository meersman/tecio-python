#!/usr/bin/env python3
"""pytest tests for the in-memory :class:`tecio.Dataset` and its zones and variables.

Each test builds a dataset start to finish, writes it, and verifies the file with the
plain readers, so it doubles as a reference for one capability:

* Building a dataset from nothing, sharing a grid, and round-tripping every format.
* Finite-element zones that share and branch connectivity.
* Combining files and datasets whose variables differ, by name, map, or alias.
* Sharing the grid of unstructured zones stored in another node and cell order.
* The grid, reference variables and reference constants, apart from auxiliary data.
* Editing zones and variables, with sharing and variable assignments following along.
* Loading a subset of a file.
* Poly, FEMIXED and face-neighbor data, including zones that refer to other zones.
* Finding the face neighbors of finite-element cells, and writing them on request.
* Creating a dataset from a dictionary or a data frame.
* Zones built on their own and moved between datasets.
* What is, and is not, written, and what is rejected.

Run directly:

    $ python tests/test_dataset.py -v
"""

from __future__ import annotations

import copy
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from create_test_data import (
    create_fe_two_bricks,
    create_femixed_surface,
    create_poly_bconn_coarse,
    create_poly_bconn_fine,
)
from helpers import assert_same_snapshot, snapshot_dataset

import tecio
from tecio import (
    Dataset,
    EmptyZoneWarning,
    FaceNeighborMode,
    ValueLocation,
    Zone,
    ZoneType,
)
from tecio._dataset import _GridMatcher

FORMATS: list[str] = ["szplt", "plt", "dat"]
_RTOL = 1e-6


@pytest.fixture(params=FORMATS)
def ext(request) -> str:
    """Parametrize a test across every file format, by extension.

    Returns:
        The file extension.
    """
    return request.param


@pytest.fixture(autouse=True)
def _no_alias_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, away from an alias file of the machine."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


def _plate(nx: int = 5, ny: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Return the nodal x and y of an ``nx`` by ``ny`` ordered grid."""
    return np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 2, ny), indexing="ij")


# ======================================================================================
# Building a dataset
# ======================================================================================


class TestBuild:
    """Fill an empty dataset and write it."""

    def test_transient_ordered_dataset(self, ext: str, output_path: Callable) -> None:
        """Two time steps of an ordered zone that share their grid.

        Demonstrates:
        - ``Dataset()`` and ``create_ordered_zone`` with ``{name: values}``
        - Sharing by assigning the array of another zone
        - A variable created in one zone is passive in the others
        - Value location inferred from the array shape
        - Auxiliary data at the dataset, zone and variable level
        - ``set_grid`` and a reference constant, written as ``Common.*`` items
        """
        x, y = _plate()
        ds = Dataset(title="plate")
        first = ds.create_ordered_zone(
            title="t=0", data={"x": x, "y": y, "p": x * y}, strand_id=1
        )
        second = ds.create_ordered_zone(
            title="t=1",
            data={"x": first["x"], "y": first["y"], "p": x + y},
            strand_id=1,
            solution_time=1.0,
        )
        second["q"] = np.arange(12.0).reshape(4, 3)  # one value per cell

        assert ds.variable_names == ["x", "y", "p", "q"]
        assert first.dataset is ds and first.variables["p"].zone is first
        assert first.variables["q"].is_passive()
        assert second.variables["q"].value_location is ValueLocation.CELL_CENTERED
        assert second.variables["x"].shared_zone == 0
        assert (
            first.variables["x"].shared_zone is None
            and first.variables["x"].is_shared()
        )

        ds.set_grid(x="x", y="y")
        ds.set_reference_constant(gamma=1.4)
        ds.auxdata["solver"] = "demo"
        first.auxdata["note"] = "initial"
        first.variables["p"].auxdata["units"] = "Pa"
        assert second.variables["p"].auxdata["units"] == "Pa"

        path = output_path(f"transient.{ext}")
        ds.write(path)

        with tecio.open(str(path)) as r:
            assert r.title == "plate" and r.variable_names == ["x", "y", "p", "q"]
            assert dict(r.auxdata) == {
                "solver": "demo",
                "Common.XVar": "1",
                "Common.YVar": "2",
                "Common.Gamma": "1.4",
            }
            assert dict(r.zones[0].auxdata) == {"note": "initial"}
            assert dict(r.get_var_auxdata(2)) == {"units": "Pa"}
            zone = r.zones[1]
            assert (zone.solution_time, zone.strand_id) == (1.0, 1)
            assert zone.variables["x"].shared_zone == 0
            assert zone.variables["y"].shared_zone == 0
            assert zone.variables["p"].shared_zone is None
            assert r.zones[0].variables["q"].is_passive()
            assert zone.variables["q"].value_location is ValueLocation.CELL_CENTERED
            np.testing.assert_allclose(
                zone.get_array("p").reshape(x.shape), x + y, rtol=_RTOL
            )
            np.testing.assert_allclose(
                zone.get_array("q").reshape(4, 3), second["q"], rtol=_RTOL
            )

        # Reading the file back gives the same structure
        back = Dataset(path)
        assert back.grid == ("x", "y") and back.dimension == 2
        assert back.zones[1].get_array("x") is back.zones[0].get_array("x")
        assert back.zones[0].dimensions == (5, 4, 1)
        assert back.reference.constant == {"gamma": 1.4}
        assert dict(back.auxdata) == {"solver": "demo"} and back.zones[1].auxdata == {}

    def test_reference_variables_and_constants(
        self, ext: str, output_path: Callable
    ) -> None:
        """Name the variables and constants Tecplot 360 looks for.

        Demonstrates:
        - ``set_grid``, ``set_reference_variable`` and ``set_reference_constant``
          are kept apart from ``auxdata``, by variable name and typed value
        - A file holds them as ``Common.*`` items, variables as 1-based numbers
        - ``reference=False`` skips them on read or write, ``aux=False`` leaves the
          auxiliary data out of a file
        - A ``Common.*`` item that cannot be understood stays in ``auxdata``
        """
        x = np.linspace(0, 1, 5)
        ds = Dataset({"X": x, "P": x + 1, "U": 2 * x, "V": -x})
        ds.set_grid(x="X")
        ds.set_reference_variable(pressure="P", u=2, v="V")
        ds.set_reference_constant(gamma=1.4, pressure=101325)
        ds.set_reference_property(vector_vars_are_velocity=True)
        ds.auxdata["solver"] = "demo"
        ds.zones[0].auxdata["step"] = 3

        # 0-based indices went in, names come out
        assert ds.reference.variable == {"u": "U", "v": "V", "pressure": "P"}
        assert ds.reference.constant == {"gamma": 1.4, "pressure": 101325.0}
        assert ds.reference.property == {"vector_vars_are_velocity": True}
        assert dict(ds.auxdata) == {"solver": "demo"}

        path = output_path(f"reference.{ext}")
        ds.write(path)
        common = {
            "Common.XVar": "1",
            "Common.UVar": "3",
            "Common.VVar": "4",
            "Common.PressureVar": "2",
            "Common.Gamma": "1.4",
            "Common.ReferencePressure": "101325.0",
            "Common.VectorVarsAreVelocity": "Y",
        }
        with tecio.open(str(path)) as r:
            assert dict(r.auxdata) == {"solver": "demo", **common}

        back = Dataset(path)
        assert back.grid == ("X",) and dict(back.auxdata) == {"solver": "demo"}
        assert dict(back.reference.variable) == dict(ds.reference.variable)
        assert dict(back.reference.constant) == dict(ds.reference.constant)
        assert dict(back.reference.property) == dict(ds.reference.property)

        # Without the reference values a dataset reads only the other aux data
        plain = Dataset(path, reference=False)
        assert plain.grid == () and plain.reference.variable == {}
        assert plain.reference.constant == {} and plain.reference.property == {}
        assert dict(plain.auxdata) == ds.auxdata

        # A subset keeps the references to the variables it has, renumbered
        part = Dataset(path, variables=["V", "X"])
        assert part.grid == ("X",) and part.reference.variable == {"v": "V"}
        path = output_path(f"part.{ext}")
        part.write(path, aux=False)
        with tecio.open(str(path)) as r:
            written = dict(r.auxdata)
            assert written["Common.XVar"] == "2" and written["Common.VVar"] == "1"
            assert "solver" not in written and dict(r.zones[0].auxdata) == {}
        part.write(path, reference=False)
        with tecio.open(str(path)) as r:
            assert dict(r.auxdata) == {"solver": "demo"}
            assert dict(r.zones[0].auxdata) == {"step": "3"}

        # None unsets, and a boolean is read from the strings Tecplot 360 accepts
        ds.set_reference_variable(u=None, v=None)
        ds.set_reference_constant(gamma=None)
        ds.set_reference_property(incompressible="Yes")
        assert ds.reference.variable == {"pressure": "P"}
        assert ds.reference.property["incompressible"] is True
        assert "gamma" not in ds.reference.constant

        # Items that do not parse are left in the aux data as they are
        path = output_path(f"odd.{ext}")
        with tecio.open(str(path), "w", variables=["a", "b"]) as w:
            w.add_auxdataset_dict({
                "Common.XVar": "7",
                "Common.YVar": "2",
                "Common.Gamma": "high",
            })
            w.write_ordered_zone(data=[x, x])
        odd = Dataset(path)
        assert odd.grid == ("b",) and odd.reference.constant == {}
        assert dict(odd.auxdata) == {"Common.XVar": "7", "Common.Gamma": "high"}

    def test_from_dict_and_dataframe(self, output_path: Callable) -> None:
        """One zone from a dictionary or from a data frame.

        Demonstrates:
        - ``Dataset.from_dict`` and a mapping passed to ``Dataset`` directly
        - ``Dataset.from_dataframe``, which leaves out columns that are not numeric
        - Integer and boolean columns keep an integer type
        """
        ds = Dataset.from_dict(
            {"x": np.linspace(0, 1, 6), "y": np.zeros(6)}, title="line", zone_title="l"
        )
        assert ds.zones["l"].dimensions == (6, 1, 1) and ds.title == "line"
        grid = Dataset({"a": np.zeros((3, 2)), "b": np.ones((3, 2))})
        assert grid.zones[0].dimensions == (3, 2, 1)

        pd = pytest.importorskip("pandas")
        frame = pd.DataFrame({
            "x": [0.0, 1.0, 2.0],
            "count": [1, 2, 3],
            "label": ["a", "b", "c"],
            "flag": [True, False, True],
        })
        with pytest.warns(UserWarning, match="label"):
            ds = Dataset.from_dataframe(frame, zone_title="rows")
        assert ds.variable_names == ["x", "count", "flag"]

        path = output_path("frame.szplt")
        ds.write(path)
        with tecio.open(str(path)) as r:
            zone = r.zones[0]
            assert zone.title == "rows" and zone.I == 3
            types = [var.data_type.name for var in zone.variables]
            assert types == ["DOUBLE", "INT32", "BYTE"]
            np.testing.assert_array_equal(zone.get_array("count").ravel(), [1, 2, 3])

    def test_what_is_written(self, output_path: Callable) -> None:
        """An empty dataset is not written, zones without own data raise or are skipped.

        Demonstrates:
        - ``ValueError`` for a dataset without variables or without data
        - ``ValueError`` for a zone that is all passive or all shared
        - ``skip_empty_zones=True`` skips them with an ``EmptyZoneWarning``
        - A failed write leaves an existing file as it was
        """
        path = output_path("skipped.szplt")
        ds = Dataset()
        with pytest.raises(ValueError, match="without variables"):
            ds.write(path)

        ds.create_ordered_zone(title="data", data={"a": np.arange(3.0)})
        ds.create_ordered_zone(title="passive", dimensions=(3,))
        ds.create_ordered_zone(title="shared", data={"a": ds.zones[0]["a"]})
        with pytest.raises(ValueError, match="'passive', 'shared'"):
            ds.write(path)
        with pytest.warns(EmptyZoneWarning) as caught:
            ds.write(path, skip_empty_zones=True)
        assert len(caught) == 2
        with tecio.open(str(path)) as r:
            assert [zone.title for zone in r.zones] == ["data"]

        # Without the zone it shared from, "shared" writes the data itself
        ds.delete_zones("data")
        with pytest.warns(EmptyZoneWarning):
            ds.write(path, skip_empty_zones=True)
        with tecio.open(str(path)) as r:
            assert [zone.title for zone in r.zones] == ["shared"]

        ds.delete_zones("shared")
        with (
            pytest.warns(EmptyZoneWarning),
            pytest.raises(ValueError, match="without data"),
        ):
            ds.write(path, skip_empty_zones=True)
        with tecio.open(str(path)) as r:
            assert [zone.title for zone in r.zones] == ["shared"]
        assert [p.name for p in Path(path).parent.iterdir()] == ["skipped.szplt"]

    def test_validate_for_writing(self, ext: str, output_path: Callable) -> None:
        """``validate(writable=True)`` asks what ``write`` asks, with the same input.

        Demonstrates:
        - Consistent data is not necessarily writable: an empty dataset and a zone
          with nothing of its own to write validate without ``writable``
        - The zones, variables and grid variables are chosen as in ``write``
        - Every case agrees with what ``write`` does
        """
        path = output_path(f"checked.{ext}")
        assert Dataset().validate(raise_errors=False) == []
        assert Dataset().validate(raise_errors=False, writable=True, format=ext)

        ds = Dataset()
        first = ds.create_ordered_zone(
            title="a", data={"x": np.arange(3.0), "p": np.zeros(3)}
        )
        ds.create_ordered_zone(
            title="b", data={"x": first.variables["x"], "p": first.variables["p"]}
        )
        ds.set_grid("x")
        assert ds.validate(raise_errors=False, format=ext) == []

        # Every case is checked by validate and then written, both must agree
        cases: list[dict] = [
            {},
            {"variables": ["p"]},
            {"variables": ["p"], "grid": False},
            {"zones": ["a"]},
            {"zones": ["b"]},  # alone, it holds the arrays itself
            {"skip_empty_zones": True},
        ]
        outcomes = []
        for case in cases:
            problems = ds.validate(
                raise_errors=False, writable=True, format=ext, **case
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ds.write(path, **case)
            except ValueError:
                assert problems, case
                outcomes.append(False)
            else:
                assert not problems, (case, problems)
                outcomes.append(True)
        assert outcomes == [False, False, False, True, True, True]
        with pytest.raises(ValueError, match="no data of their own"):
            ds.validate(writable=True, format=ext)

        # A variable in two normalized states is inconsistent, so not writable
        other = Dataset()
        other.create_ordered_zone(title="a", data={"x": np.arange(3.0)})
        other.create_ordered_zone(title="b", data={"x": np.arange(3.0)})
        other.normalize("x", by=2.0)
        other.zones[0]["x"] = np.arange(3.0)
        for writable in (False, True):
            found = other.validate(raise_errors=False, writable=writable)
            assert any("not in one state" in p for p in found), writable
        assert other.validate(zones=["b"], raise_errors=False) == []

    def test_validate_a_grid_and_solution_pair(self, tmp_path: Path) -> None:
        """The split into a GRID and a SOLUTION file is checked without writing.

        Demonstrates:
        - ``validate(writable=True, grid=path)`` finds what ``write(grid=path)``
          would refuse, and the extension of the path is the format
        - The problems of the pair: no grid, nothing but the grid, a zone with
          solution data and no grid data, and what the format cannot hold
        - Nothing is created
        """
        x = np.arange(3.0)
        ds = Dataset()
        ds.create_ordered_zone(title="a", data={"x": x, "p": x * 2})
        grid = tmp_path / "grid.szplt"

        def problems(data: Dataset, **kwargs: object) -> list[str]:
            return data.validate(writable=True, grid=grid, raise_errors=False, **kwargs)

        assert any("no grid" in p for p in problems(ds))
        ds.set_grid("x")
        assert problems(ds) == []
        assert any(
            "no variables besides the grid" in p for p in problems(ds, variables=["x"])
        )

        # A zone that has solution data and none for the grid
        ds.create_ordered_zone(title="b", data={"p": x})
        assert any("fewer zones" in p for p in problems(ds))

        # Both files are held to what their format can store
        mixed = Dataset()
        mixed.create_femixed_zone(
            title="mixed",
            cell_shapes=[tecio.FeCellShape.QUADRILATERAL, tecio.FeCellShape.TRIANGLE],
            node_maps=[np.array([[0, 1, 2, 3]]), np.array([[1, 4, 2]])],
            data={
                "x": np.array([0.0, 1.0, 1.0, 0.0, 2.0]),
                "y": np.array([0.0, 0.0, 1.0, 1.0, 0.5]),
                "p": np.array([1.0, 2.0]),
            },
            locations={"p": "cell_centered"},
        )
        mixed.set_grid("x", "y")
        assert mixed.validate(writable=True, grid=grid, raise_errors=False) == []
        found = mixed.validate(
            writable=True, grid=tmp_path / "grid.plt", raise_errors=False
        )
        assert found and "FEMIXED" in found[0]
        with pytest.raises(ValueError, match="no grid"):
            Dataset({"x": x, "p": x}).validate(writable=True, grid=grid)
        assert not list(tmp_path.iterdir())

    def test_format_limits_and_strict_writing(
        self, ext: str, output_path: Callable
    ) -> None:
        """What a format cannot hold, and writing with no warning allowed.

        Demonstrates:
        - ``validate(format=...)`` reports the zone types a format cannot hold, which
          ``write`` refuses with ``NotImplementedError``
        - Without a format only what holds for every format is checked
        - ``write(strict=True)`` raises the first warning instead of emitting it, and
          leaves no file, also for a grid and a solution file
        """
        mixed = Dataset()
        mixed.create_femixed_zone(
            title="mixed",
            cell_shapes=[tecio.FeCellShape.QUADRILATERAL, tecio.FeCellShape.TRIANGLE],
            node_maps=[np.array([[0, 1, 2, 3]]), np.array([[1, 4, 2]])],
            data={
                "x": np.array([0.0, 1.0, 1.0, 0.0, 2.0]),
                "y": np.array([0.0, 0.0, 1.0, 1.0, 0.5]),
            },
        )
        assert mixed.validate(raise_errors=False) == []
        problems = mixed.validate(raise_errors=False, format=ext)
        assert bool(problems) == (ext != "szplt")
        if problems:
            assert "FEMIXED" in problems[0]
            with pytest.raises(NotImplementedError, match="FEMIXED"):
                mixed.write(output_path(f"mixed.{ext}"))

        ds = Dataset()
        first = ds.create_ordered_zone(
            title="a", data={"x": np.arange(3.0), "p": np.zeros(3)}
        )
        ds.create_ordered_zone(
            title="b", data={"x": first.variables["x"], "p": np.ones(3)}
        )
        ds.set_grid("x")
        solution, grid = output_path(f"s.{ext}"), output_path(f"g.{ext}")
        with pytest.warns(tecio.SharingWarning):
            ds.write(solution, grid=grid)
        solution.unlink()
        grid.unlink()
        with pytest.raises(tecio.SharingWarning, match="share the grid"):
            ds.write(solution, grid=grid, strict=True)
        assert not solution.exists() and not grid.exists()
        assert not [p for p in solution.parent.iterdir() if p.name.startswith(".")]
        ds.write(solution, grid=False, strict=True)  # nothing to warn about

        # The filter is undone, so a later warning is a warning again
        with pytest.warns(tecio.SharingWarning):
            ds.write(solution, grid=grid)

    def test_invalid_input_is_rejected(self) -> None:
        """Mistakes raise before anything is changed.

        Demonstrates:
        - Arrays that do not fit a zone, and arguments of another zone type
        - Names that exist already or do not exist
        - Deleting needs explicit keys
        """
        x = np.linspace(0, 1, 5)
        ds = Dataset({"x": x, "y": x})
        zone = ds.zones[0]
        with pytest.raises(ValueError, match="do not fit"):
            zone["p"] = np.zeros(7)
        with pytest.raises(ValueError, match="as CELL_CENTERED"):
            zone.add_variable("p", x, location="CELL_CENTERED")
        with pytest.raises(TypeError, match="numeric"):
            zone["p"] = np.array(["a"] * 5)
        with pytest.raises(ValueError, match="already exists"):
            zone.add_variable("x")
        with pytest.raises(ValueError, match="already exists"):
            ds.rename_variable("x", "y")
        assert ds.variable_names == ["x", "y"]

        with pytest.raises(TypeError, match="node_map"):
            Zone("z", "ORDERED", node_map=[[0, 1, 2]])
        with pytest.raises(ValueError, match="node_map"):
            Zone("z", "FETRIANGLE")
        with pytest.raises(ValueError, match="past 2 nodes"):
            Zone("z", "FETRIANGLE", node_map=[[0, 1, 2]], num_nodes=2)
        with pytest.raises(AttributeError):
            _ = zone.node_map
        with pytest.raises(KeyError, match="nope"):
            ds.set_grid(x="nope")
        with pytest.raises(TypeError, match="set_grid"):
            ds.set_reference_variable(x="x")
        with pytest.raises(TypeError, match="Unknown reference constants"):
            ds.set_reference_constant(reference_pressure=1.0)
        with pytest.raises(TypeError, match="must be a float"):
            ds.set_reference_constant(gamma="high")
        with pytest.raises(ValueError, match="join"):
            ds.merge(ds, join="cross")
        with pytest.raises(TypeError):
            ds.delete_zones(None)
        with pytest.raises(KeyError, match="nope"):
            _ = ds.zones["nope"]
        with pytest.raises(IndexError):
            ds.pop_zone(3)
        with pytest.raises(TypeError, match="created from"):
            Dataset(3.5)
        assert ds.num_zones == 1 and ds.grid == ()


# ======================================================================================
# Sharing
# ======================================================================================


class TestSharing:
    """Share, branch and merge variable data and connectivity."""

    def test_fe_zones_share_and_branch_connectivity(
        self, ext: str, output_path: Callable
    ) -> None:
        """Two steps of a deforming quadrilateral mesh.

        Demonstrates:
        - A finite-element zone from a node map
        - Zones built on the same node map array share connectivity
        - ``branch_connectivity``, ``merge_connectivity`` and their explicit
          counterparts ``share_variables`` and ``share_connectivity``
        - Removing the zone that others share from
        """
        xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [2, 0], [2, 1]], dtype=float)
        quads = np.array([[0, 1, 2, 3], [1, 4, 5, 2]])
        ds = Dataset()
        first = ds.create_fe_zone(
            title="mesh",
            zone_type=ZoneType.FEQUADRILATERAL,
            data={"x": xy[:, 0], "y": xy[:, 1], "p": np.arange(6.0)},
            node_map=quads,
        )
        second = ds.create_fe_zone(
            title="mesh",
            zone_type="FEQUADRILATERAL",
            data={"x": xy[:, 0] + 0.1, "y": first["y"], "p": np.arange(6.0) * 2},
            node_map=quads,
            solution_time=1.0,
        )
        assert (first.num_nodes, first.num_elements, first.cell_dimension) == (6, 2, 2)
        assert second.shared_connectivity == 0 and first.shared_connectivity is None
        assert not hasattr(first, "dimensions")  # ordered zones only
        with pytest.raises(ValueError, match="do not fit"):
            second["bad"] = np.zeros(5)
        assert "bad" not in ds.variable_names

        path = output_path(f"quads.{ext}")
        ds.write(path)
        with tecio.open(str(path)) as r:
            zone = r.zones[1]
            assert zone.shared_connectivity == 0
            assert zone.variables["y"].shared_zone == 0
            assert zone.variables["x"].shared_zone is None
            np.testing.assert_array_equal(zone.node_map, quads)
        back = Dataset(path)
        assert back.zones[1].connectivity_sharing.source is back.zones[0]

        # Split all sharing, then find it again from the values
        ds.branch_connectivity()
        ds.branch_sharing()
        assert second.shared_connectivity is None and second.get_array(
            "y"
        ) is not first.get_array("y")
        ds.write(path)
        with tecio.open(str(path)) as r:
            assert r.zones[1].shared_connectivity is None
            assert r.zones[1].variables["y"].shared_zone is None
        assert ds.merge_connectivity() == 1 and second.shared_connectivity == 0
        ds.share_variables("y", source=0)
        assert second.get_array("y") is first.get_array("y")

        # The second zone writes what it shared once the first one is gone
        removed = ds.pop_zone(0)
        assert removed is first and removed.dataset is None
        ds.write(path)
        with tecio.open(str(path)) as r:
            assert r.num_zones == 1 and r.zones[0].shared_connectivity is None
            assert r.zones[0].variables["y"].shared_zone is None
            np.testing.assert_allclose(r.zones[0].get_array("y"), xy[:, 1])

    def test_merge_files_with_different_variables(self, output_path: Callable) -> None:
        """Combine two files that have one variable in common.

        Demonstrates:
        - ``Dataset([...])`` and ``merge`` take the union of the variables, passive
          where a file lacks one
        - ``merge_grids`` shares the grid of zones that have the same grid
        - Writing a subset of zones and variables renumbers ``Common.XVar``
        - Zones of other datasets are combined without copying their data
        """
        x = np.linspace(0, 1, 4)
        left, right = output_path("left.szplt"), output_path("right.plt")
        with tecio.open(str(left), "w", variables=["x", "u"], title="left") as w:
            w.write_ordered_zone(data=[x, np.ones(4)], title="a")
        with tecio.open(str(right), "w", variables=["x", "v"], title="right") as w:
            w.add_auxdataset_dict({"Common.XVar": 1, "origin": "right"})
            w.write_ordered_zone(data=[x, np.zeros(4)], title="b")

        ds = Dataset(left)
        ds.merge(right, merge_grids=True)
        assert ds.title == "left" and ds.variable_names == ["x", "u", "v"]
        assert ds.zones["a"].variables["v"].is_passive()
        assert ds.zones["b"].variables["u"].is_passive()
        assert ds.zones["b"].get_array("x") is ds.zones["a"].get_array("x")
        assert ds.grid == ("x",) and dict(ds.auxdata) == {"origin": "right"}
        assert Dataset([left, right]).variable_names == ["x", "u", "v"]

        subset = output_path("subset.dat")
        ds.write(subset, zones=["b"], variables=["v", "x"])
        with tecio.open(str(subset)) as r:
            assert r.variable_names == ["v", "x"] and r.auxdata["Common.XVar"] == "2"
            assert [zone.title for zone in r.zones] == ["b"]
            assert r.zones[0].variables["x"].shared_zone is None  # owner not written
            np.testing.assert_allclose(r.zones[0].get_array("x").ravel(), x, rtol=_RTOL)

        # Zones of several datasets in a new one, by reference
        other = Dataset({"x": x * 2, "w": x**2})
        picked = Dataset([ds.zones["a"], other.zones[0]])
        assert picked.variable_names == ["x", "u", "w"]
        assert picked.zones[0].get_array("u") is ds.zones["a"].get_array("u")
        assert ds.zones["a"].dataset is ds and picked.zones[0].dataset is picked
        deep = picked.copy(deep=True)
        assert deep.zones[0].get_array("u") is not picked.zones[0].get_array("u")

    def test_merge_combines_variables(
        self, tmp_path: Path, output_path: Callable
    ) -> None:
        """Combine datasets that name the same variables differently.

        Demonstrates:
        - ``variable_map`` combines a variable with one of another name
        - ``aliases`` does the same from groups of names, or from an alias file
          given by path or found in the working directory
        - ``join`` keeps the variables of both, the common ones, or those of the
          dataset
        - ``copy=True`` takes copies, by default the arrays are referenced
        """
        x = np.linspace(0, 1, 4)
        first = Dataset({"X": x, "P": x + 1, "T": x + 2})
        first.zones[0].title = "first"
        second = Dataset({"x": x, "pres": 2 * x, "M": 3 * x})
        second.zones[0].title = "second"

        # By name alone nothing matches
        ds = first.copy()
        ds.merge(second)
        assert ds.variable_names == ["X", "P", "T", "x", "pres", "M"]

        ds = first.copy()
        ds.merge(second, variable_map={"x": "X", "pres": "P"})
        assert ds.variable_names == ["X", "P", "T", "M"]
        assert ds.zones["second"].get_array("P") is second.zones[0].get_array("pres")
        assert ds.zones["second"].variables["T"].is_passive()
        assert ds.zones["first"].variables["M"].is_passive()
        assert second.variable_names == ["x", "pres", "M"]  # the source is left alone

        groups = [("X", "x"), ("P", "pres", "Pressure")]
        ds = first.copy()
        ds.merge(second, aliases=groups, join="inner")
        assert ds.variable_names == ["X", "P"] and ds.num_zones == 2
        ds = first.copy()
        ds.merge(second, aliases=groups, join="left", copy=True)
        assert ds.variable_names == ["X", "P", "T"]
        assert ds.zones["second"].get_array("P") is not second.zones[0].get_array(
            "pres"
        )
        np.testing.assert_array_equal(ds.zones["second"]["P"], 2 * x)
        with pytest.raises(ValueError, match="same name"):
            first.copy().merge(second, variable_map={"x": "X", "pres": "X"})

        # An alias file: one group of names per line
        alias_file = output_path("names.alias")
        alias_file.write_text('# coordinates\n"X";x\nP;pres;Pressure\n')
        ds = first.copy()
        ds.merge(second, aliases=alias_file)
        assert ds.variable_names == ["X", "P", "T", "M"]

        # The file named tecplot.alias is found in the working directory
        (tmp_path / tecio.ALIAS_FILE_NAME).write_text(alias_file.read_text())
        ds = first.copy()
        ds.merge(second)
        assert ds.variable_names == ["X", "P", "T", "M"]
        ds = first.copy()
        ds.merge(second, aliases=False)
        assert ds.num_vars == 6

        # Files are combined the same way, and a variable is found by any alias
        paths = [output_path("first.plt"), output_path("second.szplt")]
        first.write(paths[0])
        second.write(paths[1])
        ds = Dataset(paths, variables=["Pressure", "x"])
        assert ds.variable_names == ["P", "X"] and ds.num_zones == 2
        np.testing.assert_allclose(ds.zones["second"]["P"].ravel(), 2 * x)

    def test_merge_grids_of_reordered_zones(
        self, ext: str, output_path: Callable
    ) -> None:
        """Share the grid of zones that store the same grid in another order.

        Demonstrates:
        - ``merge_grids`` matches the nodes and cells of unstructured zones, and
          puts the data of a matched zone in the order of the zone it shares from
        - Data shared between zones stays shared
        - A grid that only spans the same range is left alone
        """
        # A 4 by 3 node grid of quadrilaterals
        xg, yg = _plate(4, 3)
        x, y = xg.ravel(), yg.ravel()
        node = np.arange(12).reshape(4, 3)
        cells = np.stack(
            [node[:-1, :-1], node[1:, :-1], node[1:, 1:], node[:-1, 1:]], axis=-1
        ).reshape(-1, 4)
        p = x + 10 * y
        q = p[cells].mean(axis=1)  # cell-centered

        rng = np.random.default_rng(7)

        def scrambled(title: str, time: float) -> Zone:
            """Return the same grid with its nodes and cells in another order."""
            nodes, order = rng.permutation(12), rng.permutation(6)
            position = np.argsort(nodes)  # where each node went
            return Zone(
                title,
                "FEQUADRILATERAL",
                {
                    "x": x[nodes],
                    "y": y[nodes],
                    "p": p[nodes] + time,
                    "q": q[order] + time,
                },
                locations={"q": ValueLocation.CELL_CENTERED},
                # Each cell also starts at another corner
                node_map=np.roll(position[cells][order], 1, axis=1),
                solution_time=time,
                strand_id=1,
            )

        ds = Dataset()
        ds.create_fe_zone(
            title="t0",
            zone_type="FEQUADRILATERAL",
            data={"x": x, "y": y, "p": p, "q": q},
            locations={"q": ValueLocation.CELL_CENTERED},
            node_map=cells,
            strand_id=1,
        )
        ds.add_zone(scrambled("t1", 1.0))
        twin = ds.zones["t1"].copy()  # holds the arrays of t1
        twin.title = "twin"
        twin["q"] = twin["q"] + 1
        ds.add_zone(twin)
        moved = scrambled("moved", 2.0)
        moved["x"][np.argmax(moved["x"] == x[4])] += 0.1  # an interior node
        ds.add_zone(moved)
        ds.set_grid(x="x", y="y")

        assert ds.merge_grids(reorder=False) == 1  # twin has the arrays of t1
        assert ds.merge_grids() == 2
        first, second, twin, moved = ds.zones
        assert (
            second.get_array("x") is first.get_array("x")
            and second.shared_connectivity == 0
        )
        np.testing.assert_array_equal(second["p"], p + 1)
        np.testing.assert_array_equal(second["q"], q + 1)
        assert twin.get_array("p") is second.get_array("p")
        np.testing.assert_array_equal(twin["q"], q + 2)
        assert (
            moved.get_array("x") is not first.get_array("x")
            and moved.shared_connectivity is None
        )

        path = output_path(f"reordered.{ext}")
        ds.write(path)
        with tecio.open(str(path)) as r:
            for index in (1, 2):
                zone = r.zones[index]
                assert zone.shared_connectivity == 0
                assert zone.variables["x"].shared_zone == 0
                np.testing.assert_allclose(zone.get_array("p"), p + 1, rtol=_RTOL)
                np.testing.assert_allclose(zone.get_array("q"), q + index, rtol=_RTOL)
            assert r.zones[2].variables["p"].shared_zone == 1
            assert r.zones[3].shared_connectivity is None

    def test_grid_match_does_not_depend_on_the_origin(self) -> None:
        """A displaced grid is a different grid wherever the origin is.

        Demonstrates:
        - The tolerance is a fraction of the size of the grid, not of its coordinates
        - The same grid far from the origin still matches itself
        """
        for origin in (0.0, 1e9):
            x = np.array([0.0, 1.0, 2.0]) + origin
            ds = Dataset({"x": x, "p": np.zeros(3)})
            ds.merge(Dataset({"x": x + 0.1, "p": np.ones(3)}))
            ds.merge(Dataset({"x": x.copy(), "p": np.full(3, 2.0)}))
            ds.set_grid("x")
            assert ds.merge_grids() == 1, origin
            sharing = [zone.variables["x"].is_shared() for zone in ds.zones]
            assert sharing == [True, False, True], origin

            sharing = [zone.variables["x"].is_shared() for zone in ds.zones]
            assert sharing == [True, False, True], origin

    def test_grid_tolerance_is_optional(self) -> None:
        """Grids are the same grid only when equal, unless a tolerance is given.

        Demonstrates:
        - A difference far below the data type resolution still separates grids
        - ``rtol`` is a fraction of the largest extent of the grid
        - ``merge(grid_rtol=...)`` passes it on
        """
        x = np.array([0.0, 1.0, 2.0])
        near = x + 1e-12

        def build() -> Dataset:
            ds = Dataset({"x": x, "p": np.zeros(3)})
            ds.merge(Dataset({"x": near, "p": np.ones(3)}))
            ds.set_grid("x")
            return ds

        assert build().merge_grids() == 0
        assert build().merge_grids(rtol=1e-6) == 1
        ds = build()
        ds.merge(Dataset({"x": x.copy(), "p": np.ones(3)}), merge_grids=True)
        assert [z.variables["x"].is_shared() for z in ds.zones] == [True, False, True]
        ds = build()
        ds.merge(
            Dataset({"x": near.copy(), "p": np.ones(3)}),
            merge_grids=True,
            grid_rtol=1e-6,
        )
        assert [z.variables["x"].is_shared() for z in ds.zones] == [True] * 3

    def test_failed_merge_leaves_the_dataset_as_it_was(self) -> None:
        """A merge that raises changes nothing, so it can be corrected and repeated."""
        x = np.arange(3.0)
        left = Dataset({"x": x, "p": x, "q": x * 2})
        left.set_grid("x")
        zone = left.zones[0]
        right = Dataset({"x": x, "p": x})
        right.normalize("p", by=100.0)
        before = snapshot_dataset(left)
        with pytest.raises(ValueError, match="normalized"):
            left.merge(right, join="inner")
        assert_same_snapshot(before, snapshot_dataset(left))
        left.validate()
        assert list(left.variable_names) == ["x", "p", "q"]
        assert left.zones[0] is zone and len(left.zones) == 1
        assert [v.name for v in zone.variables] == ["x", "p", "q"]
        np.testing.assert_array_equal(zone["q"], x * 2)
        assert left.grid == ("x",)

        right.denormalize("p")
        left.merge(right, join="inner")
        assert list(left.variable_names) == ["x", "p"] and len(left.zones) == 2

    def test_failed_grid_matching_leaves_the_dataset_as_it_was(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Merging and matching the grids is one step, which is done or not at all.

        Demonstrates:
        - A merge that asks for grid matching but has no grid variables adds nothing
        - A failure part way through the matching puts back the arrays and the
          connectivity that were already replaced, in this and the added zones
        - ``merge_grids`` alone is the same
        """
        ds = Dataset({"a": np.arange(3.0)})
        with pytest.raises(ValueError, match="no grid variables"):
            ds.merge(Dataset({"a": np.arange(3.0)}), merge_grids=True)
        assert ds.num_zones == 1

        ds = Dataset()
        for step in range(3):
            ds.create_ordered_zone(
                title=f"z{step}", data={"x": np.arange(3.0), "p": np.full(3, step)}
            )
        ds.set_grid("x")
        before = [zone.get_array("x") for zone in ds.zones]
        added = Dataset({"x": np.arange(3.0), "p": np.ones(3)})
        added.set_grid("x")

        original = _GridMatcher.__call__
        calls: list[int] = []
        fail_at = [3]

        def failing(self, source, zone):  # type: ignore[no-untyped-def]
            calls.append(1)
            if len(calls) == fail_at[0]:
                raise RuntimeError("matching failed")
            return original(self, source, zone)

        monkeypatch.setattr(_GridMatcher, "__call__", failing)
        snapshot = snapshot_dataset(ds)
        with pytest.raises(RuntimeError, match="matching"):
            ds.merge(added, merge_grids=True)
        assert_same_snapshot(snapshot, snapshot_dataset(ds))
        assert ds.num_zones == 3 and calls == [1, 1, 1]
        assert all(
            zone.get_array("x") is array
            for zone, array in zip(ds.zones, before, strict=True)
        )
        assert not any(zone.variables["x"].is_shared() for zone in ds.zones)

        calls.clear()
        fail_at[0] = 2
        with pytest.raises(RuntimeError, match="matching"):
            ds.merge_grids()
        assert_same_snapshot(snapshot, snapshot_dataset(ds))
        ds.validate()
        assert [zone.get_array("x") for zone in ds.zones] == before
        assert not any(zone.variables["x"].is_shared() for zone in ds.zones)
        monkeypatch.undo()
        assert ds.merge_grids() == 2
        assert all(zone.variables["x"].is_shared() for zone in ds.zones)


# ======================================================================================
# Editing
# ======================================================================================


class TestEdit:
    """Change the zones and variables of a dataset."""

    def test_solution_times(self) -> None:
        """The distinct times of the transient zones, sorted.

        Demonstrates:
        - A static zone (strand 0) is left out whatever its time
        - Loop over the times to pick the zones of each
        """
        ds = Dataset()
        assert ds.solution_times == ()
        for time, strand in ((2.0, 1), (1.0, 1), (2.0, 2), (7.0, 0)):
            ds.create_ordered_zone(
                data={"x": np.arange(3.0)}, solution_time=time, strand_id=strand
            )
        assert ds.solution_times == (1.0, 2.0)
        at = {
            t: [z.zone_index for z in ds.zones if z.solution_time == t]
            for t in ds.solution_times
        }
        assert at == {1.0: [1], 2.0: [0, 2]}

    def test_edit_zones_and_variables(self, output_path: Callable) -> None:
        """Reorder, replace and remove zones and variables.

        Demonstrates:
        - ``ds.zones`` as a list: index, title, slice, ``sort``, ``pop``, assignment
        - ``rename_variable``, ``reorder_variables``, ``del ds.variable_names[...]``
        - Variable assignments follow the variables, a removed one is forgotten
        - The grid and the reference variables follow the variables
        """
        ds = Dataset()
        for step in range(4):
            ds.create_ordered_zone(
                data={"x": np.arange(3.0), "p": np.full(3, float(step))},
                solution_time=3 - step,
            )
        assert [zone.title for zone in ds.zones] == [f"Zone {n}" for n in (1, 2, 3, 4)]
        assert ds.zones["Zone 3"] is ds.zones[2] and len(ds.zones[1:3]) == 2

        ds.zones.sort(key=lambda zone: zone.solution_time)
        last = ds.zones.pop()
        assert last.title == "Zone 1" and last.zone_index is None
        ds.zones[0] = last
        del ds.zones[2:]
        assert [zone.title for zone in ds.zones] == ["Zone 1", "Zone 3"]

        # A zone built on its own brings its variables with it
        ds.zones.append(Zone("extra", data={"x": np.zeros(2), "T": np.ones(2)}))
        assert ds.variable_names == ["x", "p", "T"]
        assert ds.zones[0].variables["T"].is_passive()
        assert ds.zones["extra"].variables["p"].is_passive()

        ds.set_grid(x="x")
        ds.set_reference_variable(pressure="p", temperature="T", c=1)
        ds.rename_variable("x", "X")
        ds.reorder_variables(["T", "p"])
        assert ds.variable_names == ["T", "p", "X"] and ds.grid == ("X",)
        assert ds.reference.variable == {"c": "p", "pressure": "p", "temperature": "T"}

        del ds.variable_names["T"]
        removed = ds.pop_variable("X")
        assert [var.name for var in removed] == ["X"] * 3 and removed[0].zone is None
        assert ds.variable_names == ["p"] and ds.grid == ()
        assert ds.reference.variable == {"c": "p", "pressure": "p"}

        path = output_path("edited.plt")
        with pytest.warns(EmptyZoneWarning):  # "extra" has no "p"
            ds.write(path, skip_empty_zones=True)
        with tecio.open(str(path)) as r:
            assert r.variable_names == ["p"] and r.num_zones == 2
            assert dict(r.auxdata) == {"Common.PressureVar": "1", "Common.CVar": "1"}
            np.testing.assert_allclose(r.zones[1].get_array("p").ravel(), 2.0)

    def test_zone_moves_between_datasets(self) -> None:
        """A zone built on its own, then moved from one dataset to another.

        Demonstrates:
        - ``Zone`` without a dataset: dimensions from the data, a flat array in
          Fortran order, a scalar that fills the zone
        - Renaming through a variable, variable auxiliary data that travels with it
        - ``copy`` references the arrays, ``copy(deep=True)`` and ``copy.deepcopy``
          copy them
        - ``Variable.share`` and ``Variable.branch``
        """
        x, y = _plate(4, 3)
        zone = Zone(
            "plate",
            data={"x": x, "y": y, "cc": np.zeros((3, 2))},
            locations={"cc": "cell"},
            aux={"n": 1},
        )
        assert zone.dataset is None and zone.zone_index is None
        assert (zone.I, zone.J, zone.K) == (4, 3, 1) and zone.num_elements == 6
        assert list(zone) == ["x", "y", "cc"] and "x" in zone
        zone["flat"] = np.arange(12.0)
        zone["one"] = 1.0
        assert zone["flat"][1, 0] == 1.0 and zone["one"].shape == (4, 3)
        zone.variables["x"].name = "X"
        zone.variables["X"].auxdata["units"] = "m"
        assert sorted(zone.to_dict()) == ["X", "cc", "flat", "one", "y"]

        first = Dataset()
        assert first.add_zone(zone) is zone and zone.dataset is first
        twin = first.add_zone(zone.copy())
        assert (
            twin.get_array("X") is zone.get_array("X")
            and twin.variables["X"].shared_zone == 0
        )
        twin.variables["X"].branch()
        assert (
            twin.get_array("X") is not zone.get_array("X")
            and not zone.variables["X"].is_shared()
        )
        twin.variables["X"].share(zone)
        assert twin.get_array("X") is zone.get_array("X")
        assert first.get_var_auxdata("X") is twin.variables["X"].auxdata

        moved = first.zones.pop(0)
        second = Dataset(title="second")
        second.zones.append(moved)
        assert moved is zone and zone.dataset is second and first.num_zones == 1
        assert second.variable_names == ["X", "y", "cc", "flat", "one"]
        assert (
            second.get_var_auxdata("X")["units"] == "m"
            and zone.auxdata.as_int("n") == 1
        )

        deep = copy.deepcopy(second)
        assert deep.zones[0].dataset is deep and deep.zones[0].get_array(
            "X"
        ) is not zone.get_array("X")
        assert second.copy().zones[0].get_array("X") is zone.get_array("X")
        assert zone.copy(deep=True).get_array("X") is not zone.get_array("X")

    def test_load_a_subset(self, onera_path: Path) -> None:
        """Read some zones and variables of a file.

        Demonstrates:
        - ``zones`` by title and ``variables`` by name or index, in the order given
        - ``grid`` at load time
        - The dataset mirrors the reader interface
        """
        ds = Dataset(
            onera_path,
            zones=["WingSurface"],
            variables=["Pressure", "x", "y", 2],
            grid=["x", "y", "z"],
        )
        assert ds.variable_names == ["Pressure", "x", "y", "z"]
        assert ds.grid == ("x", "y", "z") and "Common.ZVar" not in ds.auxdata
        assert ds.num_zones == 1 and ds.num_vars == 4

        zone = ds.zones[0]
        with tecio.open(str(onera_path)) as r:
            source = r.zones[1]
            assert (zone.title, zone.zone_type) == (source.title, source.zone_type)
            assert (zone.num_nodes, zone.num_elements) == (1453, 1408)
            # The boundary items of the file are typed zone state, not auxiliary data
            assert dict(zone.auxdata) == {}
            assert dict(source.auxdata) == {
                "Common.IsBoundaryZone": "TRUE",
                "Common.BoundaryCondition": "Wall",
            }
            assert zone.reference.property == {
                "is_boundary": True,
                "boundary_condition": "Wall",
            }
            np.testing.assert_array_equal(
                zone["Pressure"], source.get_array("Pressure")
            )
            np.testing.assert_array_equal(zone.node_map, source.node_map)
        x, y, z = zone.get_array(list(ds.grid))
        assert x is zone.get_array("x") and x.shape == y.shape == z.shape == (1453,)

        with pytest.raises(KeyError, match="nope"):
            Dataset(onera_path, variables=["nope"])


# ======================================================================================
# Zones that refer to other zones, and the other topologies
# ======================================================================================


class TestTopologies:
    """Poly, FEMIXED and face-neighbor data."""

    @pytest.mark.parametrize("ext", ["plt", "dat"])
    def test_poly_boundary_connections_follow_zones(
        self, ext: str, output_path: Callable
    ) -> None:
        """Two polygon zones joined by boundary connections.

        Demonstrates:
        - A poly zone from a face map
        - Boundary connections name another zone, they follow it when zones are
          inserted or datasets combined, and are dropped when it is not written
        - SZPLT cannot hold poly zones, the failed write leaves no file
        """
        fx, fy, ffaces, fleft, fright = create_poly_bconn_fine()
        cx, cy, cfaces, cleft, cright, counts, elems, zones = create_poly_bconn_coarse()
        ds = Dataset()
        ds.create_poly_zone(
            title="fine",
            zone_type="FEPOLYGON",
            data={"x": fx, "y": fy},
            face_nodes=ffaces,
            face_left_elements=fleft,
            face_right_elements=fright,
        )
        ds.create_poly_zone(
            title="coarse",
            zone_type="FEPOLYGON",
            data={"x": cx, "y": cy},
            face_nodes=cfaces,
            face_left_elements=cleft,
            face_right_elements=cright,
            boundary_connection_counts=counts,
            boundary_connection_elements=elems,
            boundary_connection_zones=zones,
        )
        coarse = ds.zones["coarse"]
        assert (coarse.num_faces, coarse.num_boundary_faces) == (7, 2)

        path = output_path(f"poly.{ext}")
        ds.write(path)
        with pytest.raises(NotImplementedError):
            ds.write(output_path("poly.szplt"))
        assert not Path(output_path("poly.szplt")).exists()

        # Combine with another dataset: the fine zone is now zone 1
        merged = Dataset({"x": np.arange(4.0), "y": np.arange(4.0)})
        merged.merge(path)
        assert (merged.zones["coarse"].boundary_connection_zones == 1).all()
        merged.write(path)
        with tecio.open(str(path)) as r:
            zone = r.zones[2]
            assert zone.num_boundary_faces == 2
            np.testing.assert_array_equal(zone.boundary_connection_zones, zones + 1)
            np.testing.assert_array_equal(zone.boundary_connection_elements, elems)
            np.testing.assert_array_equal(zone.face_right_elements, cright)

        with pytest.warns(UserWarning, match="dropped 4 boundary connection"):
            merged.write(path, zones=["coarse"])
        with tecio.open(str(path)) as r:
            assert r.num_zones == 1 and r.zones[0].num_boundary_faces == 0

    def test_face_neighbors(self, output_path: Callable) -> None:
        """Face-neighbor connections within a zone and between zones.

        Demonstrates:
        - Local connections round-trip through PLT and DAT, SZPLT leaves them out
        - Global connections name another zone and follow it when zones move
        """
        x, y, z, nodes, neighbors = create_fe_two_bricks()
        ds = Dataset()
        zone = ds.create_fe_zone(
            title="bricks",
            zone_type="FEBRICK",
            data={"x": x, "y": y, "z": z},
            node_map=nodes,
            face_neighbors=neighbors,
        )
        assert zone.face_neighbor_mode is FaceNeighborMode.LOCAL_ONE_TO_ONE
        assert zone.num_face_connections == len(neighbors)
        for ext in ("plt", "dat"):
            path = output_path(f"local.{ext}")
            ds.write(path)
            back = Dataset(path).zones[0]
            np.testing.assert_array_equal(
                back.get_face_connections(reshape=True), neighbors
            )
        with pytest.warns(UserWarning, match="face-neighbor"):
            ds.write(output_path("local.szplt"))

        # One brick per zone, each naming the other: (cell, face, zone, cell)
        brick = np.array([[0, 1, 2, 3, 4, 5, 6, 7]])
        data = {"x": x[:8], "y": y[:8], "z": z[:8]}
        mode = FaceNeighborMode.GLOBAL_ONE_TO_ONE
        ds = Dataset()
        ds.create_fe_zone(
            title="left",
            zone_type="FEBRICK",
            data=data,
            node_map=brick,
            face_neighbors=[[0, 1, 1, 0]],
            face_neighbor_mode=mode,
        )
        ds.create_fe_zone(
            title="right",
            zone_type="FEBRICK",
            data={**data, "x": x[:8] + 1},
            node_map=brick,
            face_neighbors=[[0, 0, 0, 0]],
            face_neighbor_mode=mode,
        )
        assert ds.zones["right"].shared_connectivity is None  # global: not shareable
        path = output_path("global.plt")
        ds.write(path)

        ds = Dataset(path)
        ds.zones.insert(0, Zone("front", data={name: np.arange(3.0) for name in "xyz"}))
        np.testing.assert_array_equal(
            ds.zones["left"].get_face_connections(), [0, 1, 2, 0]
        )
        ds.write(path)
        with tecio.open(str(path)) as r:
            np.testing.assert_array_equal(
                r.zones[1].get_face_connections(), [0, 1, 2, 0]
            )
            np.testing.assert_array_equal(
                r.zones[2].get_face_connections(), [0, 0, 1, 0]
            )
        ds.write(path, zones=["left"])
        with tecio.open(str(path)) as r:
            assert r.zones[0].face_neighbor_mode is None

    def test_resolve_face_connections(self, output_path: Callable) -> None:
        """Find the face neighbors of cells that a file does not hold.

        Demonstrates:
        - ``resolve_face_connections`` finds the cells on the other side of each
          face, once for zones that share connectivity
        - Resolved connections are written only with ``face_connections=True``
        - Connections read from a file are written again, unless turned off
        """
        x, y, z, nodes, _ = create_fe_two_bricks()
        ds = Dataset()
        first = ds.create_fe_zone(
            title="t0",
            zone_type="FEBRICK",
            data={"x": x, "y": y, "z": z, "p": x},
            node_map=nodes,
        )
        second = ds.create_fe_zone(
            title="t1",
            zone_type="FEBRICK",
            data={"x": x, "y": y, "z": z, "p": x + 1},
            node_map=nodes,
        )
        ds.create_ordered_zone(title="line", data={"x": x, "y": y, "z": z, "p": x})
        assert first.num_face_connections is None

        assert ds.resolve_face_connections() == 2  # the ordered zone has none
        assert first.face_neighbor_mode is FaceNeighborMode.LOCAL_ONE_TO_ONE
        found = first.get_face_connections(reshape=True)
        # (cell, face, neighbor cell): each brick has the other across one face
        np.testing.assert_array_equal(found[:, [0, 2]], [[0, 1], [1, 0]])
        assert second.shared_connectivity == 0
        np.testing.assert_array_equal(second.get_face_connections(reshape=True), found)

        for ext in ("plt", "dat"):
            path = output_path(f"resolved.{ext}")
            ds.write(path)
            with tecio.open(str(path)) as r:
                assert not r.zones[0].num_face_connections
                assert r.zones[1].shared_connectivity == 0

            ds.write(path, face_connections=True)
            with tecio.open(str(path)) as r:
                np.testing.assert_array_equal(
                    r.zones[0].get_face_connections(reshape=True), found
                )
                assert r.zones[1].shared_connectivity == 0

            # Read from a file they are part of the data
            back = Dataset(path)
            back.write(path)
            with tecio.open(str(path)) as r:
                assert r.zones[0].num_face_connections == 2
            back.write(path, face_connections=False)
            with tecio.open(str(path)) as r:
                assert not r.zones[0].num_face_connections

        # A branched zone keeps what was found, in arrays of its own
        second.branch_connectivity()
        assert second.shared_connectivity is None
        assert second.num_face_connections == 2

    def test_femixed_zones(self, output_path: Callable) -> None:
        """A FEMIXED zone of triangles and a quadrilateral, at two times.

        Demonstrates:
        - A FEMIXED zone from cell shapes and one node map per section
        - Sections share connectivity like any other finite-element zone
        - PLT cannot hold FEMIXED zones
        """
        x, y, shapes, node_maps = create_femixed_surface()
        ds = Dataset()
        for step in range(2):
            ds.create_femixed_zone(
                title="mixed",
                data={"x": x, "y": y, "c": np.arange(3.0) + step},
                cell_shapes=shapes,
                node_maps=node_maps,
                solution_time=step,
            )
        zone = ds.zones[1]
        assert (zone.num_sections, zone.section_num_elements) == (2, (2, 1))
        assert zone.variables["c"].value_location is ValueLocation.CELL_CENTERED
        assert zone.shared_connectivity == 0

        path = output_path("mixed.szplt")
        ds.write(path)
        with tecio.open(str(path)) as r:
            assert r.zones[1].shared_connectivity == 0
            assert r.zones[1].variables["x"].shared_zone == 0
            assert r.zones[0].section_shapes == tuple(shapes)
            np.testing.assert_allclose(r.zones[1].get_array("c"), [1.0, 2.0, 3.0])
        back = Dataset(path)
        assert back.zones[1].connectivity_sharing.source is back.zones[0]
        with pytest.raises(NotImplementedError):
            ds.write(output_path("mixed.plt"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
