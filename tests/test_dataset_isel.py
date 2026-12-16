#!/usr/bin/env python3
"""pytest tests for slicing ordered zones with ``isel``.

Each test cuts a structured block start to finish and checks the result, so it
doubles as a reference:

* Node indices, integers and slices, on ``i``, ``j`` and ``k``, and the dimensions
  they leave: an integer removes the axis, a slice of one node keeps it.
* Cell-centered data: the cells between the selected nodes, strides, single nodes.
* Views and copies, sharing between zones, state and metadata that come along.
* Writing a strided slice to every format.

Run directly:

    $ python tests/test_dataset_isel.py -v
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import tecio
from tecio import Dataset, ValueLocation, Zone

NI, NJ, NK = 6, 5, 4
FORMATS: list[str] = ["szplt", "plt", "dat"]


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


def _block() -> tuple[Dataset, Zone, np.ndarray, np.ndarray]:
    """Return a dataset of one 6 x 5 x 4 block with a nodal and a cell variable.

    ``n`` is the node number ``100 i + 10 j + k`` and ``c`` the same of the lowest
    node of each cell, so every value says where it came from.

    Returns:
        The dataset, its zone, and the arrays of ``n`` and ``c``.
    """
    i, j, k = np.meshgrid(np.arange(NI), np.arange(NJ), np.arange(NK), indexing="ij")
    nodes = (100 * i + 10 * j + k).astype(float)
    cells = nodes[:-1, :-1, :-1].copy()
    ds = Dataset()
    zone = ds.create_ordered_zone(
        title="block",
        data={
            "x": i.astype(float),
            "y": j.astype(float),
            "z": k.astype(float),
            "n": nodes,
            "c": cells,
        },
        locations={"c": ValueLocation.CELL_CENTERED},
    )
    ds.set_grid("x", "y", "z")
    return ds, zone, nodes, cells


def _triangle(ds: Dataset) -> Zone:
    """Add a finite-element zone of one triangle to *ds*.

    Returns:
        The zone.
    """
    return ds.create_fe_zone(
        zone_type="FETRIANGLE",
        title="fe",
        node_map=np.array([[0, 1, 2]]),
        data={"x": np.array([0.0, 1, 1]), "y": np.array([0.0, 0, 1])},
    )


class TestSlicing:
    """Which nodes and cells are kept, and the dimensions that result."""

    def test_nodes_cells_and_dimensions(self) -> None:
        """Cut planes, lines, windows and strided blocks out of a block.

        Demonstrates:
        - An integer removes the axis, the axes left are renumbered I, J, K
        - A slice of one node, or ``squeeze=False``, keeps the axis with one node
        - Nodal data is cut at the nodes, cell data keeps the cells between them
        - A single node keeps the cell above it, the last node the one below it
        - A stride keeps the cell above each selected node, a negative one reverses
        """
        _, zone, nodes, cells = _block()

        plane = zone.isel(k=-1)
        assert plane.dimensions == (NI, NJ, 1)
        np.testing.assert_array_equal(plane["n"], nodes[:, :, -1])
        np.testing.assert_array_equal(plane["c"], cells[:, :, -1])
        assert plane.variables["c"].value_location is ValueLocation.CELL_CENTERED

        side = zone.isel(i=2)
        assert side.dimensions == (NJ, NK, 1)  # the old J and K
        np.testing.assert_array_equal(side["n"], nodes[2])
        np.testing.assert_array_equal(side["c"], cells[2])

        line = zone.isel(i=0, j=1)
        assert line.dimensions == (NK, 1, 1)
        np.testing.assert_array_equal(line["n"], nodes[0, 1])
        np.testing.assert_array_equal(line["c"], cells[0, 1])

        point = zone.isel(i=0, j=0, k=0)
        assert point.dimensions == (1, 1, 1)
        assert point["n"].shape == (1,) and point["c"].shape == (1,)

        # An axis of one node stays where it was
        kept = zone.isel(j=3, squeeze=False)
        assert kept.dimensions == (NI, 1, NK)
        np.testing.assert_array_equal(kept["n"], nodes[:, 3])
        thin = zone.isel(j=slice(3, 4))
        assert thin.dimensions == (NI, 1, NK)

        # Nodes 1 to 4 of I are cells 1 to 3
        window = zone.isel(i=slice(1, 5), k=slice(2, None))
        assert window.dimensions == (4, NJ, 2)
        np.testing.assert_array_equal(window["n"], nodes[1:5, :, 2:])
        np.testing.assert_array_equal(window["c"], cells[1:4, :, 2:])

        # The last node has no cell above it
        top = zone.isel(i=NI - 1)
        np.testing.assert_array_equal(top["c"], cells[NI - 2])

        coarse = zone.isel(i=slice(None, None, 2), j=slice(1, 4))
        assert coarse.dimensions == (3, 3, NK)
        np.testing.assert_array_equal(coarse["n"], nodes[::2, 1:4])
        np.testing.assert_array_equal(coarse["c"], cells[0:4:2, 1:3])

        backward = zone.isel(i=slice(None, None, -2))
        np.testing.assert_array_equal(backward["n"], nodes[::-2])
        np.testing.assert_array_equal(backward["c"], cells[3::-2])

    def test_other_zone_shapes(self) -> None:
        """A line and a plane are zones too, with an axis that is already one node.

        Demonstrates:
        - Axes are named by position, whatever is stored for an axis of one node
        - Integers and slices may be given in a mapping, or both ways
        """
        ds = Dataset()
        plane = ds.create_ordered_zone(
            title="plane", data={"x": np.arange(12.0).reshape(4, 3)}
        )
        assert plane.isel(j=1).dimensions == (4, 1, 1)
        assert plane.isel({"i": slice(1, 3)}, j=0).dimensions == (2, 1, 1)
        assert plane.isel(k=0).dimensions == (4, 3, 1)
        np.testing.assert_array_equal(
            plane.isel(i=slice(1, 3), j=slice(0, 2))["x"], plane["x"][1:3, 0:2]
        )
        line = ds.create_ordered_zone(title="line", data={"x": np.arange(5.0)})
        assert line.isel(i=slice(None, None, 2)).dimensions == (3, 1, 1)
        assert line.isel(i=2).dimensions == (1, 1, 1)

    def test_invalid_indices(self) -> None:
        """Mistakes raise before anything is built."""
        ds, zone, _, _ = _block()
        with pytest.raises(IndexError, match="out of range"):
            zone.isel(i=NI)
        with pytest.raises(ValueError, match="selects no nodes"):
            zone.isel(j=slice(3, 3))
        with pytest.raises(ValueError, match="Unknown axis"):
            zone.isel(w=0)
        with pytest.raises(ValueError, match="twice"):
            zone.isel({"i": 0}, I=1)
        with pytest.raises(TypeError, match="integer or a slice"):
            zone.isel(i=[0, 1])  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match="ordered"):
            _triangle(Dataset()).isel(i=0)
        with pytest.raises(ValueError, match="no dimensions"):
            ds.create_ordered_zone(title="empty").isel(i=0)


class TestWhatComesAlong:
    """Memory, sharing, state, metadata, and writing."""

    def test_views_copies_and_state(self) -> None:
        """Slices view the data unless asked to copy it.

        Demonstrates:
        - A slice is a view, so it changes the zone it was cut from
        - ``deep=True`` makes independent contiguous arrays
        - The nondimensional state, auxiliary data and boundary properties follow
        - Passive variables stay passive
        """
        ds, zone, nodes, _ = _block()
        zone.auxdata["Note"] = "kept"
        with pytest.warns(tecio.ReferenceWarning):
            zone.set_reference_property(is_boundary=True, boundary_condition="Wall")
        ds.set_passive("c")
        ds.nondimensionalize("n", by=10.0)

        copy = zone.isel(i=slice(0, 4, 2), deep=True)
        assert not np.shares_memory(copy["n"], zone["n"])
        assert copy["n"].flags.c_contiguous
        piece = Dataset()
        piece.add_zone(copy)
        assert piece.reference.nondimensional() == {"n": (10.0, "value")}
        np.testing.assert_allclose(copy["n"], nodes[0:4:2] / 10.0)

        view = zone.isel(i=slice(1, 3))
        assert np.shares_memory(view["n"], zone["n"])
        view["n"][...] = -1.0
        assert zone["n"][1, 0, 0] == -1.0 and zone["n"][0, 0, 0] == 0.0
        assert view.auxdata["Note"] == "kept"
        assert view.variables["c"].is_passive()
        assert view.reference.property == {
            "is_boundary": True,
            "boundary_condition": "Wall",
        }
        assert view.dataset is None

    def test_shared_data_stays_shared(self) -> None:
        """Zones of a dataset that share an array share the part cut from it.

        Demonstrates:
        - ``Dataset.isel`` cuts every zone and keeps the sharing, the grid and the
          reference state
        - A zone alone cannot know of the others, its slice is its own
        """
        ds = Dataset()
        first = ds.create_ordered_zone(
            title="t0",
            data={"x": np.arange(6.0).reshape(3, 2), "p": np.zeros((3, 2))},
        )
        ds.create_ordered_zone(
            title="t1", data={"x": first.variables["x"], "p": np.ones((3, 2))}
        )
        ds.set_grid("x")
        sub = ds.isel(i=slice(1, None), j=0)
        assert [zone.dimensions for zone in sub.zones] == [(2, 1, 1)] * 2
        assert sub.grid == ("x",)
        assert sub.zones[0].variables["x"].is_shared()
        assert sub.zones[1].variables["x"].is_shared()
        assert not sub.zones[1].variables["p"].is_shared()
        np.testing.assert_array_equal(sub.zones[1]["p"], [1.0, 1.0])
        only = ds.isel(zones=["t1"], j=1)
        assert only.num_zones == 1 and only.zones[0].dimensions == (3, 1, 1)
        alone = first.isel(j=0)
        assert not alone.variables["x"].is_shared()
        with pytest.raises(TypeError, match="ordered"):
            fe = Dataset()
            _triangle(fe)
            fe.isel(i=0)

    def test_write_a_strided_slice(self, ext: str, output_path: Callable) -> None:
        """A strided view is written as the values it shows, in every format.

        Demonstrates:
        - A slice that is not contiguous needs no copy before it is written
        - Both locations and the dimensions come back as they were cut
        """
        ds, _, nodes, cells = _block()
        window = ds.isel(i=slice(0, None, 2), j=slice(1, 4))
        zone = window.zones[0]
        assert not zone["n"].flags.c_contiguous
        path = output_path(f"window.{ext}")
        window.write(path)
        back = Dataset(str(path))
        assert back.zones[0].dimensions == (3, 3, NK)
        np.testing.assert_array_equal(back.zones[0]["n"], nodes[::2, 1:4])
        np.testing.assert_array_equal(back.zones[0]["c"], cells[0:4:2, 1:3])
        assert (
            back.zones[0].variables["c"].value_location is ValueLocation.CELL_CENTERED
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
