#!/usr/bin/env python3
"""pytest tests for ``validate()`` on :class:`tecio.Dataset`, Zone and Variable.

Each test builds data start to finish and checks it, so it doubles as a reference:

* The three containers share one interface. By default ``validate()`` raises a single
  ``ValueError`` that lists every problem, with ``raise_errors=False`` it returns the
  problems, and an empty list means the data is consistent.
* Each container checks its own invariants and collects those of its children.
* Arrays are shared between zones and edited by the user, so a zone can end up
  holding data it cannot write. ``Dataset.write`` validates before it creates a file.

Run directly:

    $ python tests/test_dataset_validate.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

import tecio
from tecio import Dataset, ValueLocation

NODAL, CELL = ValueLocation.NODAL, ValueLocation.CELL_CENTERED


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, away from an alias file of the machine."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


def _resize(array: np.ndarray, shape: tuple[int, ...]) -> None:
    """Change the shape of *array* in place, as a user can behind the zone's back."""
    array.resize(shape, refcheck=False)


def _plane(ds: Dataset, title: str, **extra: np.ndarray) -> dict[str, np.ndarray]:
    """Create a 4 by 3 zone with its own coordinates.

    Returns:
        The arrays of the zone, by variable name.
    """
    arrays = {"x": np.zeros((4, 3)), "y": np.ones((4, 3)), **extra}
    ds.create_ordered_zone(title=title, data=arrays)
    return arrays


class TestInterface:
    """The same call at every level, one error or a list of problems."""

    def test_consistent_data_gives_an_empty_list(self) -> None:
        ds = Dataset()
        _plane(ds, "a", p=np.zeros((3, 2)))
        ds.zones[0].add_variable("q", 1.0, location="cell")
        ds.add_variable("t", 300.0)
        assert ds.validate() == []
        assert ds.zones[0].validate() == []
        assert ds.zones[0].variables["x"].validate() == []
        assert ds.validate(raise_errors=False) == []
        # A passive variable has nothing to check
        ds.create_ordered_zone(title="b", data={"x": ds.zones[0].variables["x"]})
        assert ds.zones[1].variables["t"].validate() == []

    def test_each_level_reports_its_own_problems_and_its_children(self) -> None:
        ds = Dataset()
        first = _plane(ds, "a")
        second = _plane(ds, "b")
        _resize(first["x"], (12,))
        _resize(second["x"], (2, 6))
        _resize(second["y"], (3, 4))

        var = ds.zones[0].variables["x"]
        one = var.validate(raise_errors=False)
        assert len(one) == 1
        assert "Variable 'x' of zone 'a'" in one[0]
        assert "shape (12,)" in one[0]
        assert "needs (4, 3)" in one[0]

        zone = ds.zones[1].validate(raise_errors=False)
        assert len(zone) == 2
        assert any("'x'" in text for text in zone)
        assert any("'y'" in text for text in zone)

        everything = ds.validate(raise_errors=False)
        assert len(everything) == 3
        assert one[0] in everything
        assert all(text in everything for text in zone)

        # By default one error lists them all, a count and one line each
        with pytest.raises(ValueError, match=r"3 problems were found") as caught:
            ds.validate()
        assert str(caught.value).count("\n  - ") == 3
        with pytest.raises(ValueError, match=r"1 problem was found"):
            var.validate()
        with pytest.raises(ValueError, match=r"2 problems were found"):
            ds.zones[1].validate()

    def test_subsets(self) -> None:
        ds = Dataset()
        first = _plane(ds, "a", p=np.zeros((4, 3)))
        _plane(ds, "b", p=np.zeros((4, 3)))
        _resize(first["p"], (12,))
        assert len(ds.validate(raise_errors=False)) == 1
        assert ds.validate(zones=["b"]) == []
        assert ds.validate(variables=["x", "y"]) == []
        assert ds.zones[0].validate(variables=["x", "y"]) == []
        assert len(ds.zones[0].validate(variables="p", raise_errors=False)) == 2
        assert len(ds.zones[0].variables["p"].validate(raise_errors=False)) == 1

    def test_unknown_format(self) -> None:
        ds = Dataset()
        _plane(ds, "a")
        for call in (
            ds.validate,
            ds.zones[0].validate,
            ds.zones[0].variables[0].validate,
        ):
            with pytest.raises(ValueError, match="not recognized"):
                call(format="vtk")
            call(format=".SZPLT")  # the extension of a file is accepted too


class TestChangedArrays:
    """Arrays are kept as given, so a user can change one behind the zone's back."""

    def test_write_refuses_a_changed_array_and_creates_nothing(
        self, tmp_path: Path
    ) -> None:
        ds = Dataset()
        arrays = _plane(ds, "a", p=np.arange(12.0).reshape(4, 3))
        zone = ds.zones[0]
        assert zone.shape == (4, 3)
        _resize(arrays["p"], (12,))
        assert zone.shape == (4, 3)  # the zone does not know

        for ext in ("szplt", "plt", "dat"):
            with pytest.raises(ValueError, match=r"Variable 'p' of zone 'a'"):
                ds.write(tmp_path / f"out.{ext}")
        assert list(tmp_path.iterdir()) == []  # not even a temporary file

        # Assigning the array again repairs it, and the data is what it was
        zone["p"] = arrays["p"].reshape(4, 3)
        assert ds.validate() == []
        ds.write(tmp_path / "out.szplt")
        back = tecio.load_tecplot(tmp_path / "out.szplt")
        np.testing.assert_array_equal(back.zones[0]["p"], np.arange(12.0).reshape(4, 3))

    def test_cell_data_and_other_zone_types(self) -> None:
        ds = Dataset()
        arrays = _plane(ds, "plane")
        cells = np.ones((3, 2))
        ds.zones[0].add_variable("c", cells, location="cell")
        nodes = np.array([[0, 1, 2], [1, 2, 3]])
        xs = np.arange(4.0)
        fe = ds.create_fe_zone(
            title="tris",
            zone_type="FETRIANGLE",
            data={"x": xs, "y": xs, "c": np.zeros(2)},
            node_map=nodes,
            locations={"c": "cell"},
        )
        assert ds.validate() == []
        _resize(cells, (2, 3))
        _resize(fe.get_array("c"), (3,))
        _resize(arrays["x"], (4, 3, 1))
        found = ds.validate(raise_errors=False)
        assert len(found) == 3
        assert any("CELL_CENTERED data of shape (2, 3)" in text for text in found)
        assert any("zone 'tris'" in text and "needs (2,)" in text for text in found)
        assert any("shape (4, 3, 1)" in text for text in found)

    def test_a_dtype_that_is_not_numeric(self) -> None:
        ds = Dataset()
        _plane(ds, "a")
        assert ds.validate() == []
        ds.zones[0].variables["y"]._values = np.array([["a"] * 3] * 4)
        (problem,) = ds.validate(raise_errors=False)
        assert "not numeric" in problem


class TestSharing:
    """Zones that hold one array must agree on dimensions and value location."""

    def test_arrays_shared_behind_the_datasets_back(self, tmp_path: Path) -> None:
        # The same raw array given to two zones before they join a dataset: neither
        # zone can see the other, the dataset can
        x = np.zeros((4, 2))
        a = tecio.Zone("a", dimensions=(4, 1, 2), data={"x": x, "y": np.zeros((4, 2))})
        b = tecio.Zone("b", dimensions=(4, 2, 1), data={"x": x, "y": np.zeros((4, 2))})
        assert a.validate() == b.validate() == []
        ds = Dataset()
        ds.zones.append(a)
        ds.zones.append(b)
        (problem,) = ds.validate(raise_errors=False)
        assert "'x' is shared by zones 'a' and 'b'" in problem
        assert "(4, 1, 2) and (4, 2, 1)" in problem
        with pytest.raises(ValueError, match="identical dimensions"):
            ds.write(tmp_path / "out.plt")
        assert list(tmp_path.iterdir()) == []
        # Giving b its own array ends the sharing
        with pytest.warns(tecio.SharingWarning):
            b["x"] = x.copy()
        assert ds.validate() == []

    def test_value_location_of_a_shared_array(self) -> None:
        one = np.ones(1)
        a = tecio.Zone("a", data={"p": one, "q": np.ones(1)}, locations={"p": "nodal"})
        b = tecio.Zone("b", data={"p": one, "q": np.ones(1)}, locations={"p": "cell"})
        ds = Dataset()
        ds.zones.append(a)
        ds.zones.append(b)
        (problem,) = ds.validate(raise_errors=False)
        assert "different value locations" in problem

    def test_grid_variables_are_nodal(self) -> None:
        ds = Dataset()
        _plane(ds, "a")
        ds.set_grid("x", "y")
        cell = tecio.Zone(
            "b",
            data={"x": np.zeros((3, 2)), "y": np.zeros((4, 3)), "w": np.ones((4, 3))},
            locations={"x": "cell"},
        )
        ds.zones.append(cell)
        (problem,) = ds.validate(raise_errors=False)
        assert "Grid variable 'x' is cell centered in zone 'b'" in problem


class TestWritable:
    """What a zone needs before it can be written."""

    def test_initialization_and_coordinates(self, tmp_path: Path) -> None:
        ds = Dataset()
        _plane(ds, "plane")
        later = ds.create_ordered_zone(title="later")
        later.add_variable("t", 300.0)
        (problem,) = ds.validate(raise_errors=False)
        assert "Zone 'later' is not initialized" in problem
        with pytest.raises(ValueError, match="not initialized"):
            ds.write(tmp_path / "out.plt")
        # Only passive variables: nothing to check, write() decides about the zone
        ds2 = Dataset()
        _plane(ds2, "plane")
        ds2.create_ordered_zone(title="empty")
        assert ds2.validate() == []

        later.initialize((4, 3))
        later["x"] = np.zeros((4, 3))
        later["y"] = np.zeros((4, 3))
        assert ds.validate() == []
        # A 2D zone needs two nodal variables among those checked
        found = ds.validate(variables=["x"], raise_errors=False)
        assert len(found) == 2
        assert all("needs at least 2 active nodal" in text for text in found)
        assert ds.validate(variables=["x", "y"]) == []

    def test_a_zone_with_nothing_of_its_own_is_the_writers_business(
        self, tmp_path: Path
    ) -> None:
        ds = Dataset()
        _plane(ds, "a")
        ds.create_ordered_zone(title="b", data={"x": ds.zones[0].variables["x"]})
        ds.zones[1].add_variable("c", np.ones((3, 2)), location="cell")
        # b shares x and has a cell variable: one nodal variable is not enough
        found = ds.validate(zones=["b"], variables=["x", "c"], raise_errors=False)
        assert len(found) == 1
        # With the coordinates only, b has nothing of its own and is skipped
        with pytest.warns(tecio.EmptyZoneWarning):
            ds.write(tmp_path / "ok.plt", variables=["x", "y"], skip_empty_zones=True)


class TestFormatChecks:
    """``format`` adds what the file format cannot store exactly."""

    @pytest.mark.parametrize("ext", ["szplt", "dat"])
    def test_integers_that_would_wrap(self, ext: str, tmp_path: Path) -> None:
        ds = Dataset()
        ds.create_ordered_zone(
            title="a",
            dimensions=(3,),
            data={"x": np.zeros(3), "id": np.array([0, 1, 2**40])},
        )
        assert ds.validate() == []  # no format, no check
        (problem,) = ds.validate(raise_errors=False, format=ext)
        assert "Variable 'id' holds integers from 0 to 1099511627776" in problem
        assert ds.zones[0].variables["id"].validate(raise_errors=False, format=ext)
        assert ds.validate(format=ext, variables=["x"]) == []
        with pytest.raises(ValueError, match="holds integers"):
            ds.write(tmp_path / f"out.{ext}")
        assert list(tmp_path.iterdir()) == []

    def test_plt_stores_floats(self, tmp_path: Path) -> None:
        ds = Dataset()
        ds.create_ordered_zone(
            title="a",
            dimensions=(3,),
            data={"x": np.zeros(3), "id": np.array([0, 1, 2**30])},
        )
        assert ds.validate(format="plt") == []  # exact in float64
        (problem,) = ds.validate(raise_errors=False, format="plt", precision="single")
        assert "FLOAT holds exactly" in problem
        ds.write(tmp_path / "ok.plt")
        with pytest.raises(ValueError, match="FLOAT holds exactly"):
            ds.write(tmp_path / "single.plt", precision="single")
        assert [path.name for path in tmp_path.iterdir()] == ["ok.plt"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
