#!/usr/bin/env python3
"""pytest tests for time series of zones: ``time_series``, ``stack_time`` and
``Dataset.isel``.

Each test builds a few zones at several solution times and checks the result, so
it doubles as a reference:

* Which zones form a series: one per strand, or one when every zone has its own
  time, as in files that write each sample as its own strand.
* Ordered zones take time on their first index of one node, FE lines become
  quadrilaterals and FE surfaces bricks.
* Cell-centered values, passive variables, metadata and the normalized state.
* Probing a node of every zone with ``isel`` and stacking it to a time history.
* Writing the stacked zones to every format.

Run directly:

    $ python tests/test_dataset_timeseries.py -v
"""

from __future__ import annotations

import sys
import tracemalloc
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
from create_test_data import create_femixed_surface, create_poly_bconn_fine
from helpers import assert_same_snapshot, snapshot_dataset

import tecio
from tecio import Dataset, ValueLocation, ZoneType
from tecio._constants import FeCellShape
from tecio._elements import classify_cells

TIMES = (0.0, 0.5, 2.0)
FORMATS: list[str] = ["szplt", "plt", "dat"]


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, away from an alias file of the machine."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


def _surfaces(
    dims: Sequence[int] = (4, 1, 3),
    times: Sequence[float] = TIMES,
    strands: Sequence[int] | None = None,
) -> Dataset:
    """Return ordered zones of *dims*, one per time, with nodal ``p`` and cell ``c``.

    ``p`` is ``100 i + 10 j + k + t`` and ``c`` the time, so a value says where
    and when it came from. The zones are strand 1 unless *strands* is given.

    Returns:
        The dataset, grid ``x``, ``z``.
    """
    ds = Dataset()
    i, j, k = np.meshgrid(*(np.arange(float(n)) for n in dims), indexing="ij")
    cells = tuple(max(n - 1, 1) for n in dims)
    for n, t in enumerate(times):
        ds.create_ordered_zone(
            title=f"step {n}",
            dimensions=dims,
            data={
                "x": i,
                "z": k,
                "p": 100 * i + 10 * j + k + t,
                "c": np.full(cells, t),
            },
            locations={"x": "nodal", "z": "nodal", "p": "nodal", "c": "cell"},
            solution_time=t,
            strand_id=1 if strands is None else strands[n],
            aux={"Run": "fresh_start3"},
        )
    ds.set_grid(x="x", y="z")
    return ds


def _fe(zone_type: str, node_map: list[list[int]], times=TIMES) -> Dataset:
    """Return FE zones of one cell type at *times*, nodal ``q`` the time.

    Returns:
        The dataset, grid ``x``, ``y``.
    """
    ds = Dataset()
    nodes = max(max(cell) for cell in node_map) + 1
    for t in times:
        ds.create_fe_zone(
            zone_type=zone_type,
            node_map=node_map,
            data={
                "x": np.arange(float(nodes)),
                "y": np.arange(float(nodes)) ** 2,
                "q": np.full(nodes, t),
                "e": np.full(len(node_map), t),
            },
            locations={"e": "cell_centered"},
            solution_time=t,
            strand_id=1,
        )
    ds.set_grid(x="x", y="y")
    return ds


class TestSeries:
    """Which zones form a time series, and ``time_series`` arrays."""

    def test_one_strand(self) -> None:
        """The zones of one strand are a series, sorted by time.

        Demonstrates:
        - ``time_series`` returns the times and the values, time last, sorted
        - The values are those of the stacked zone
        """
        ds = _surfaces(times=(2.0, 0.0, 0.5))
        times, values = ds.time_series("p")
        np.testing.assert_array_equal(times, [0.0, 0.5, 2.0])
        assert values.shape == (4, 3, 3)
        np.testing.assert_array_equal(
            values[1, 2, :], [102.0, 102.5, 104.0]
        )  # i 1, k 2
        np.testing.assert_array_equal(values, ds.stack_time().zones[0]["p"])

    def test_strands(self) -> None:
        """Zones that share times form one series per strand.

        Demonstrates:
        - ``stack_time`` makes one zone per strand
        - ``time_series`` needs one series, ``zones=`` picks it
        """
        ds = _surfaces(times=(0.0, 1.0, 0.0, 1.0), strands=(1, 1, 2, 2))
        out = ds.stack_time()
        assert [z.dimensions for z in out.zones] == [(4, 3, 2), (4, 3, 2)]
        with pytest.raises(ValueError, match="2 time series"):
            ds.time_series("p")
        times, _ = ds.time_series("p", zones=[2, 3])
        np.testing.assert_array_equal(times, [0.0, 1.0])

    def test_staggered_strands(self) -> None:
        """Two strands stay two series, even when no time repeats."""
        ds = _surfaces(
            (4, 1, 1), times=(0.0, 1.0, 2.0, 0.5, 1.5), strands=(1, 1, 1, 2, 2)
        )
        out = ds.stack_time()
        assert [z.dimensions for z in out.zones] == [(4, 3, 1), (4, 2, 1)]
        np.testing.assert_array_equal(out.zones[1]["t"][0], [0.5, 1.5])

    def test_one_strand_per_sample(self) -> None:
        """Strands are never combined unless ``group=`` says so.

        Demonstrates:
        - A file of walls and planes, each sample its own strand, does not stack
          by default, the message says how to combine them
        - ``group="mesh"`` makes a series per zone type and size: two zones
        - ``group="all"`` makes the zones given one series
        """
        ds = _surfaces((4, 1, 3), times=(0.0, 1.0), strands=(1, 2))
        plane = _surfaces((4, 2, 1), times=(0.0, 1.0), strands=(3, 4))
        ds.merge(plane)
        with pytest.raises(ValueError, match="group='mesh'"):
            ds.stack_time()
        with pytest.raises(ValueError, match="group='mesh'"):
            ds.time_series("p")
        out = ds.stack_time(group="mesh")
        assert [z.dimensions for z in out.zones] == [(4, 3, 2), (4, 2, 2)]
        times, values = ds.time_series("p", zones=[0, 1], group="all")
        assert values.shape == (4, 3, 2)
        with pytest.raises(ValueError, match="group must be"):
            ds.stack_time(group="time")

    def test_same_size_other_region(self) -> None:
        """Zones of the same size in other strands are not taken for one region."""
        ds = _surfaces(times=(0.0,), strands=(1,))
        other = _surfaces(times=(1.0,), strands=(2,))
        other.zones[0]["x"] = np.asarray(other.zones[0]["x"]) + 50.0
        ds.merge(other)
        with pytest.raises(ValueError, match="only zone"):
            ds.stack_time()

    def test_static_zones_and_bad_series(self) -> None:
        """Static zones are left out, a strand with a repeated time is no series.

        Demonstrates:
        - A series of one zone, a passive variable or a taken name raise
        """
        ds = _surfaces()
        ds.create_ordered_zone(title="grid", data={"x": np.arange(3.0)})
        assert ds.stack_time().zones[0].title == "step 0 to step 2"
        with pytest.raises(ValueError, match="no transient zones"):
            Dataset().stack_time()
        with pytest.raises(ValueError, match="two times or more"):
            ds.stack_time(zones=[0])
        with pytest.raises(ValueError, match="exists"):
            ds.stack_time(name="p")
        with pytest.raises(ValueError, match="repeated solution times"):
            _surfaces(times=(0.0, 0.0, 1.0), strands=(1, 1, 1)).stack_time()
        with pytest.raises(ValueError, match="passive"):
            ds.time_series("p", zones=[3])


class TestOrdered:
    """Ordered zones take time as their last, slowest index."""

    @pytest.mark.parametrize(
        ("dims", "stacked"),
        [
            ((4, 1, 1), (4, 3, 1)),
            ((4, 3, 1), (4, 3, 3)),
            ((4, 1, 3), (4, 3, 3)),
            ((1, 4, 3), (4, 3, 3)),
            ((1, 1, 1), (3, 1, 1)),
        ],
    )
    def test_free_index(self, dims: tuple[int, ...], stacked: tuple[int, ...]) -> None:
        """Lines become surfaces and surfaces volumes, time the slowest index.

        Demonstrates:
        - Indices of one node are dropped, the others keep their order: an
          I x 1 x K wall becomes I x K x T, its K now J
        - The new variable ``t`` holds the time of each node
        - The nodal values of each time are one layer, the last index
        """
        ds = _surfaces(dims)
        out = ds.stack_time()
        zone = out.zones[0]
        assert zone.dimensions == stacked and zone.strand_id == 0
        assert out.variable_names == ["x", "z", "p", "c", "t"]
        spatial = tuple(n for n in dims if n > 1)
        p, t = np.asarray(zone["p"]), np.asarray(zone["t"])
        assert p.shape == (*spatial, len(TIMES))
        for n, time in enumerate(TIMES):
            np.testing.assert_array_equal(t[..., n], time)
            source = np.asarray(ds.zones[n]["p"]).reshape(spatial)
            np.testing.assert_array_equal(p[..., n], source)

    def test_axis(self) -> None:
        """``axis=`` keeps the indices and puts time on one of one node.

        Demonstrates:
        - A line along I can take time on K
        - An I x 1 x K wall can take time on J, I x T x K
        - A volume has no index left
        """
        out = _surfaces((4, 1, 1)).stack_time(axis="k")
        assert out.zones[0].dimensions == (4, 1, 3)
        wall = _surfaces((4, 1, 3)).stack_time(axis="j").zones[0]
        assert wall.dimensions == (4, 3, 3)
        np.testing.assert_array_equal(
            np.asarray(wall["p"])[1, :, 2], [102.0, 102.5, 104.0]
        )
        with pytest.raises(ValueError, match="one node"):
            _surfaces((4, 1, 3)).stack_time(axis="k")
        with pytest.raises(ValueError, match="Unknown axis"):
            _surfaces().stack_time(axis="t")
        with pytest.raises(ValueError, match="Slice it first"):
            _surfaces((2, 2, 2)).stack_time()

    def test_cell_values(self) -> None:
        """A cell between two times holds the cell value of the earlier one.

        Demonstrates:
        - Two layers of cells for three times
        """
        zone = _surfaces((4, 1, 3)).stack_time().zones[0]
        c = zone["c"]
        assert c.location is ValueLocation.CELL_CENTERED and c.shape == (3, 2, 2)
        np.testing.assert_array_equal(np.asarray(c)[0, 0, :], [0.0, 0.5])

    def test_metadata(self) -> None:
        """The stacked zone keeps the aux data, grid, labels and passive variables.

        Demonstrates:
        - A variable passive in every zone stays passive
        - A variable passive in some zones only raises
        - The normalized state comes along
        """
        ds = _surfaces()
        ds.labels["p"] = "pressure"
        ds.add_variable("w")
        ds.normalize("p", by=10.0)
        out = ds.stack_time()
        zone = out.zones[0]
        assert zone.auxdata["Run"] == "fresh_start3"
        assert out.grid == ("x", "z") and out.labels["p"] == "pressure"
        assert out.variable_names.index("w") < out.variable_names.index("t")
        assert type(zone["w"]).__name__ == "PassiveVariable"
        assert "p" in out.reference.normalized()
        assert out.denormalize("p") == ["p"]
        p = np.asarray(out.zones[0]["p"])  # i, k, time
        np.testing.assert_allclose(p[1, 2, :], [102.0, 102.5, 104.0])
        ds.zones[1]["w"] = np.zeros((4, 3))
        with pytest.raises(ValueError, match="passive in zone"):
            ds.stack_time()

    def test_mismatch(self) -> None:
        """A strand whose zones change dimensions is no series."""
        ds = _surfaces((4, 1, 1), times=(0.0, 1.0), strands=(1, 1))
        ds.create_ordered_zone(
            data={"x": np.arange(5.0)}, solution_time=2.0, strand_id=1
        )
        with pytest.raises(ValueError, match="other dimensions"):
            ds.stack_time()
        with pytest.raises(ValueError, match="other dimensions"):
            ds.time_series("x")


class TestFiniteElement:
    """FE lines become quadrilaterals, FE surfaces bricks."""

    def test_lines(self) -> None:
        """A FELINESEG zone becomes FEQUADRILATERAL, layer by layer.

        Demonstrates:
        - Node ``n`` at time step ``s`` is node ``n + s N``
        - Cell values of the earlier time
        """
        zone = _fe("FELINESEG", [[0, 1], [1, 2]]).stack_time().zones[0]
        assert zone.zone_type is ZoneType.FEQUADRILATERAL
        assert zone.node_map.tolist() == [
            [0, 1, 4, 3],
            [1, 2, 5, 4],
            [3, 4, 7, 6],
            [4, 5, 8, 7],
        ]
        np.testing.assert_array_equal(zone["t"], np.repeat(TIMES, 3))
        np.testing.assert_array_equal(zone["e"], [0.0, 0.0, 0.5, 0.5])

    @pytest.mark.parametrize(
        ("zone_type", "cells", "shape"),
        [
            ("FETRIANGLE", [[0, 1, 2], [1, 3, 2]], FeCellShape.PRISM),
            ("FEQUADRILATERAL", [[0, 1, 3, 2]], FeCellShape.HEXAHEDRON),
            ("FEQUADRILATERAL", [[0, 1, 2, 2]], FeCellShape.PRISM),
        ],
    )
    def test_surfaces(self, zone_type: str, cells, shape: FeCellShape) -> None:
        """Triangles become prisms and quadrilaterals hexahedra, as FEBRICK cells.

        Demonstrates:
        - A degenerate quadrilateral, a triangle, becomes a prism too
        """
        zone = _fe(zone_type, cells).stack_time().zones[0]
        assert zone.zone_type is ZoneType.FEBRICK
        assert zone.num_elements == 2 * len(cells)
        found = classify_cells(zone.node_map, ZoneType.FEBRICK)
        assert set(found.tolist()) == {shape.value}

    def test_femixed(self) -> None:
        """A FEMIXED surface of triangles and quadrilaterals becomes FEBRICK."""
        x, y, shapes, node_maps = create_femixed_surface()
        ds = Dataset()
        for t in TIMES:
            ds.create_femixed_zone(
                data={"x": x, "y": y},
                cell_shapes=shapes,
                node_maps=node_maps,
                solution_time=t,
                strand_id=1,
            )
        zone = ds.stack_time().zones[0]
        cells = sum(len(m) for m in node_maps)
        assert zone.zone_type is ZoneType.FEBRICK
        assert zone.num_elements == 2 * cells and zone.num_nodes == 3 * len(x)

    def test_not_stackable(self) -> None:
        """Other cells at another time, volumes and polygons raise."""
        ds = _fe("FETRIANGLE", [[0, 1, 2], [1, 3, 2]], times=(0.0, 1.0))
        ds.create_fe_zone(
            zone_type="FETRIANGLE",
            node_map=[[0, 2, 1], [1, 3, 2]],
            data={"x": np.zeros(4), "y": np.zeros(4)},
            solution_time=2.0,
            strand_id=1,
        )
        with pytest.raises(ValueError, match="other connectivity"):
            ds.stack_time()
        with pytest.raises(ValueError, match="Slice it first"):
            _fe("FETETRAHEDRON", [[0, 1, 2, 3]]).stack_time()
        with pytest.raises(ValueError, match="axis"):
            _fe("FELINESEG", [[0, 1]]).stack_time(axis="j")
        fx, fy, faces, left, right = create_poly_bconn_fine()
        poly = Dataset()
        for t in (0.0, 1.0):
            poly.create_poly_zone(
                zone_type="FEPOLYGON",
                data={"x": fx, "y": fy},
                face_nodes=faces,
                face_left_elements=left,
                face_right_elements=right,
                solution_time=t,
                strand_id=1,
            )
        with pytest.raises(NotImplementedError, match="FEPOLYGON"):
            poly.stack_time()


class TestCompatibility:
    """The zones of a series must hold the same nodes and cells, in any grouping."""

    def test_moving_mesh(self) -> None:
        """Coordinates may change over time, as on a moving or deforming mesh."""
        ds = _surfaces()
        for n, zone in enumerate(ds.zones):
            zone["x"] = np.asarray(zone["x"]) + 0.1 * n
        out = ds.stack_time()
        np.testing.assert_allclose(
            np.asarray(out.zones[0]["x"])[0, 0, :], [0, 0.1, 0.2]
        )
        times, x = ds.time_series("x")
        np.testing.assert_allclose(x[0, 0, :], [0.0, 0.1, 0.2])

    @pytest.mark.parametrize("fault", ["connectivity", "location"])
    def test_last_step_refused_without_change(self, fault: str) -> None:
        """Only the last step breaks the series; nothing changes until it is fixed.

        The coordinates move at every step, which a series allows. The final step
        alone gets other cells, or its cell array becomes nodal. Both methods refuse
        it, leave the dataset and the working directory as they were, and accept the
        series once the step is put right (NV-40).
        """
        ds = _fe("FEQUADRILATERAL", [[0, 1, 4, 3], [1, 2, 5, 4]], times=(0.0, 1.0, 2.0))
        for n, zone in enumerate(ds.zones):
            zone["x"] = np.asarray(zone["x"]) + 0.25 * n
        last = ds.zones[-1]
        good = {"node_map": np.array(last.node_map), "e": np.asarray(last["e"]).copy()}
        if fault == "connectivity":
            last.node_map = [[1, 2, 5, 4], [0, 1, 4, 3]]
            match = "other connectivity"
        else:
            last.variables["e"].set_values(np.full(6, 2.0), value_location="nodal")
            assert last.variables["e"].value_location is ValueLocation.NODAL
            match = "location"
        before = snapshot_dataset(ds)
        files = sorted(Path.cwd().iterdir())
        refused = [lambda: ds.stack_time(), lambda: ds.time_series("e", group="all")]
        if fault == "connectivity":
            refused.append(lambda: ds.time_series("q"))
        else:
            # The control: q keeps its location, so its series is unaffected
            np.testing.assert_array_equal(ds.time_series("q")[1][0], [0.0, 1.0, 2.0])
        for call in refused:
            with pytest.raises(ValueError, match=match):
                call()
            assert_same_snapshot(before, snapshot_dataset(ds))
            assert sorted(Path.cwd().iterdir()) == files

        if fault == "connectivity":
            last.node_map = good["node_map"]
        else:
            last.variables["e"].set_values(good["e"], value_location="cell_centered")
        out = ds.stack_time()
        # One layer of six nodes per time, each moved by 0.25 per step
        np.testing.assert_allclose(np.asarray(out.zones[0]["x"])[::6], [0, 0.25, 0.5])
        times, e = ds.time_series("e")
        np.testing.assert_array_equal(times, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(e, [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])

    def test_cells_reordered(self) -> None:
        """The same cells in another order are no series, for either method.

        Demonstrates:
        - A cell index must be the same cell at every time
        - The check runs however the zones are grouped
        """
        ds = _fe("FEQUADRILATERAL", [[0, 1, 4, 3], [1, 2, 5, 4]], times=(0.0, 1.0))
        ds.create_fe_zone(
            zone_type="FEQUADRILATERAL",
            node_map=[[1, 2, 5, 4], [0, 1, 4, 3]],
            data={
                "x": np.arange(6.0),
                "y": np.arange(6.0) ** 2,
                "q": np.full(6, 2.0),
                "e": np.full(2, 2.0),
            },
            locations={"e": "cell_centered"},
            solution_time=2.0,
            strand_id=1,
        )
        for call in (
            lambda: ds.stack_time(),
            lambda: ds.time_series("q"),
            lambda: ds.time_series("q", group="all"),
        ):
            with pytest.raises(ValueError, match="other connectivity"):
                call()

    def test_no_connectivity(self) -> None:
        """Finite-element zones without node maps are no series.

        Demonstrates:
        - Two missing node maps do not show the cells match
        - Both methods reject them
        """
        ds = Dataset()
        for t in (0.0, 1.0):
            ds.create_fe_zone(
                zone_type="FELINESEG",
                num_nodes=3,
                num_elements=2,
                data={"x": np.arange(3.0), "q": np.full(3, t)},
                solution_time=t,
                strand_id=1,
            )
        ds.set_grid(x="x")
        for call in (lambda: ds.stack_time(), lambda: ds.time_series("q")):
            with pytest.raises(ValueError, match="no connectivity"):
                call()

    def test_femixed_sections(self) -> None:
        """FEMIXED zones must have the same sections, in the same order."""
        x, y, shapes, maps = create_femixed_surface()
        ds = Dataset()
        for t, order in ((0.0, slice(None)), (1.0, slice(None, None, -1))):
            ds.create_femixed_zone(
                data={"x": x, "y": y},
                cell_shapes=list(shapes)[order],
                node_maps=list(maps)[order],
                solution_time=t,
                strand_id=1,
            )
        with pytest.raises(ValueError, match="other connectivity"):
            ds.stack_time()

    def test_location_changes(self) -> None:
        """A variable that changes value location is no series in time_series too."""
        ds = _surfaces()
        ds.zones[2]["p"] = ds.zones[2]["p"].as_cell_centered()
        with pytest.raises(ValueError, match="value location"):
            ds.time_series("p")
        with pytest.raises(ValueError, match="value location"):
            ds.stack_time()

    def test_normalized_state(self) -> None:
        """Values in other normalized states are not combined.

        Demonstrates:
        - Pressure 100 at both times, one scaled by 10, would come back as 100
          and 1000 once stacked: both methods raise instead
        """
        ds = _surfaces(times=(0.0, 1.0))
        for zone in ds.zones:
            zone["p"] = np.full((4, 3), 100.0)
        part = ds.select(zones=[1])
        part.normalize("p", by=10.0, inplace=True)
        with pytest.raises(ValueError, match="normalized"):
            ds.time_series("p")
        with pytest.raises(ValueError, match="normalized"):
            ds.stack_time()

    def test_nonfinite_times(self) -> None:
        """NaN and infinite solution times have no place in a series."""
        for bad in (np.nan, np.inf):
            ds = _surfaces(times=(0.0, 1.0))
            ds.zones[1].solution_time = bad
            with pytest.raises(ValueError, match="not finite"):
                ds.time_series("p")
            with pytest.raises(ValueError, match="not finite"):
                ds.stack_time()

    def test_all_checked_first(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A later series that does not match stops the stack before any is built.

        Demonstrates:
        - The first series is valid, the second has a passive variable in one zone
        - No stacked zone is made, and the dataset is unchanged
        """
        from tecio import _timeseries

        ds = _surfaces(times=(0.0, 1.0, 0.0, 1.0), strands=(1, 1, 2, 2))
        ds.set_passive("p", zones=[3])
        before = [np.asarray(z["x"]).copy() for z in ds.zones]
        built: list[object] = []
        original = _timeseries.stack_zones
        monkeypatch.setattr(
            _timeseries,
            "stack_zones",
            lambda *a, **k: built.append(a) or original(*a, **k),
        )
        with pytest.raises(ValueError, match="passive"):
            ds.stack_time()
        assert built == []
        assert len(ds.zones) == 4
        assert ds.variable_names == ["x", "z", "p", "c"]
        for zone, x in zip(ds.zones, before, strict=True):
            np.testing.assert_array_equal(zone["x"], x)


class TestProbe:
    """``Dataset.isel`` cuts every zone, a node over time is a time history."""

    def test_point_history(self) -> None:
        """A node of every zone, stacked, is an I-ordered line over time.

        Demonstrates:
        - ``isel`` on a dataset cuts each zone with the same indices
        - Zones sharing an array share the cut
        """
        ds = _surfaces()
        for zone in ds.zones[1:]:
            zone.share_variables(["x"], ds.zones[0])
        probe = ds.isel(i=2, k=1)
        assert [z.dimensions for z in probe.zones] == [(1, 1, 1)] * 3
        assert probe.zones[1]._vars[0]._values is probe.zones[0]._vars[0]._values
        history = probe.stack_time().zones[0]
        assert history.dimensions == (3, 1, 1)
        np.testing.assert_array_equal(history["p"], [201.0, 201.5, 203.0])
        np.testing.assert_array_equal(history["t"], TIMES)

    def test_ordered_only(self) -> None:
        """FE zones can not be cut by index, ``zones=`` leaves them out."""
        ds = _surfaces()
        ds.create_fe_zone(
            title="tri",
            zone_type="FETRIANGLE",
            node_map=[[0, 1, 2]],
            data={"x": np.zeros(3), "z": np.zeros(3)},
        )
        with pytest.raises(TypeError, match="tri"):
            ds.isel(i=0)
        assert len(ds.isel(i=0, zones=[0, 1]).zones) == 2


class TestSetStrand:
    """``set_strand`` puts zones on one strand, for the default grouping."""

    @staticmethod
    def _per_sample() -> Dataset:
        """Return walls (zones 0, 1) and planes (2, 3), each sample its own strand."""
        ds = _surfaces((4, 1, 3), times=(0.0, 1.0), strands=(1, 2))
        ds.merge(_surfaces((4, 2, 1), times=(0.0, 1.0), strands=(3, 4)))
        return ds

    def test_one_strand_per_sample(self) -> None:
        """Each sample its own strand: a strand per mesh stacks with no group=.

        Demonstrates:
        - The same zones as ``group="mesh"``, from the default grouping
        - ``time_series`` and ``solution_times`` see the strands as set
        """
        ds = self._per_sample()
        expected = ds.stack_time(group="mesh")
        assert ds.set_strand(1, zones=[0, 1]) == 1
        assert ds.set_strand(2, zones=[2, 3]) == 2
        assert [z.strand_id for z in ds.zones] == [1, 1, 2, 2]
        out = ds.stack_time()
        assert [z.dimensions for z in out.zones] == [(4, 3, 2), (4, 2, 2)]
        for got, want in zip(out.zones, expected.zones, strict=True):
            np.testing.assert_array_equal(got["p"], want["p"])
        times, values = ds.time_series("p", zones=[0, 1])
        assert times.tolist() == [0.0, 1.0] and values.shape == (4, 3, 2)
        assert ds.solution_times == (0.0, 1.0)

    def test_new_strand(self) -> None:
        """Without *strand_id*, a strand no zone is on yet, returned."""
        ds = self._per_sample()
        assert ds.set_strand(zones=[0, 1]) == 5
        assert ds.set_strand(zones=[2, 3]) == 6
        assert [z.strand_id for z in ds.zones] == [5, 5, 6, 6]

    def test_static(self) -> None:
        """Strand 0 makes zones static, at any time: no transient zone is left."""
        ds = self._per_sample()
        assert ds.set_strand(0) == 0
        assert [z.strand_id for z in ds.zones] == [0, 0, 0, 0]
        assert ds.solution_times == ()

    def test_zones_on_the_strand_stay(self) -> None:
        """Zones already on the strand, not named, stay on it and are checked.

        Demonstrates:
        - Zone 1 joins zone 0 on strand 1: one series
        - Plane zone 2, at time 0 as zone 0, cannot join strand 1: nothing changes
        """
        ds = self._per_sample()
        ds.set_strand(1, zones=1)
        assert [z.strand_id for z in ds.zones] == [1, 1, 3, 4]
        with pytest.raises(ValueError, match="both at solution time 0.0"):
            ds.set_strand(1, zones=[2, 3])
        assert [z.strand_id for z in ds.zones] == [1, 1, 3, 4]

    def test_one_zone_per_time(self) -> None:
        """The zones named must be at different times; an error changes nothing."""
        ds = self._per_sample()
        with pytest.raises(ValueError, match="'step 0' and 'step 0'"):
            ds.set_strand(1)
        assert [z.strand_id for z in ds.zones] == [1, 2, 3, 4]

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"strand_id": -1}, "must be 0 to 2147483647"),
            ({"strand_id": 2**31}, "must be 0 to 2147483647"),
            ({"strand_id": 4294967297, "zones": 1}, "must be 0 to 2147483647"),
            ({"strand_id": -0.5}, "must be an integer"),
            ({"strand_id": 1.0}, "must be an integer"),
            ({"zones": []}, "No zones are selected"),
            ({"zones": "no such zone"}, "no such zone"),
        ],
    )
    def test_errors(self, kwargs: dict, match: str) -> None:
        """Strand IDs files hold only, 32-bit, and integers only: nothing changes."""
        ds = self._per_sample()
        with pytest.raises((ValueError, KeyError, TypeError), match=match):
            ds.set_strand(**kwargs)
        assert [z.strand_id for z in ds.zones] == [1, 2, 3, 4]

    def test_zone_setter(self) -> None:
        """``Zone.strand_id`` takes the same strand IDs as ``set_strand``."""
        zone = self._per_sample().zones[0]
        zone.strand_id = np.int64(2**31 - 1)
        assert zone.strand_id == 2**31 - 1 and type(zone.strand_id) is int
        for bad, error in ((2**31, ValueError), (-1, ValueError), (0.5, TypeError)):
            with pytest.raises(error):
                zone.strand_id = bad
        assert zone.strand_id == 2**31 - 1

    def test_new_strand_at_the_top(self) -> None:
        """With a zone on the largest strand, a new strand is the least free one."""
        ds = self._per_sample()
        ds.zones[3].strand_id = 2**31 - 1
        assert ds.set_strand(zones=[0, 1]) == 4
        assert [z.strand_id for z in ds.zones] == [4, 4, 3, 2**31 - 1]

    def test_times_finite(self) -> None:
        """A zone at a time that is not finite cannot be on a strand.

        Demonstrates:
        - The zones named, or one on the strand already: nothing changes
        - Strand 0 takes them
        """
        ds = self._per_sample()
        ds.zones[0].solution_time = float("nan")
        ds.zones[1].solution_time = float("nan")
        with pytest.raises(ValueError, match="must be finite"):
            ds.set_strand(5, zones=[0, 1])
        with pytest.raises(ValueError, match="must be finite"):
            ds.set_strand(1, zones=3)
        assert [z.strand_id for z in ds.zones] == [1, 2, 3, 4]
        assert ds.set_strand(0, zones=[0, 1]) == 0

    def test_repeated_titles(self) -> None:
        """Titles shared by zones select each zone once.

        Demonstrates:
        - A title listed once for each of its zones, as from ``z.title for z in``
        - ``stack_time`` with the same list: one series of three
        """
        ds = _surfaces((4, 1, 3), times=(0.0, 1.0, 2.0), strands=(1, 2, 3))
        for zone in ds.zones:
            zone.title = "wall"
        walls = [z.title for z in ds.zones]
        assert ds._zone_indices(walls) == [0, 1, 2]
        assert ds.set_strand(7, zones=walls) == 7
        assert [z.strand_id for z in ds.zones] == [7, 7, 7]
        (zone,) = ds.stack_time(zones=walls).zones
        assert zone.dimensions == (4, 3, 3)

    def test_repeated_titles_memory(self) -> None:
        """Selecting many zones of one title takes memory for the zones, once each."""
        ds = _surfaces((2, 1, 1), times=tuple(range(2000)), strands=(1,) * 2000)
        for zone in ds.zones:
            zone.title = "wall"
        walls = [z.title for z in ds.zones]
        tracemalloc.start()
        try:
            ds.set_strand(1, zones=walls)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 2**20

    @pytest.mark.parametrize("ext", FORMATS)
    def test_written(self, ext: str, output_path: Callable) -> None:
        """The strands set are written, and read back as one series per mesh."""
        ds = self._per_sample()
        ds.set_strand(1, zones=[0, 1])
        ds.set_strand(2, zones=[2, 3])
        path = output_path(f"strands.{ext}")
        ds.write(path)
        back = tecio.Dataset(path)
        assert [z.strand_id for z in back.zones] == [1, 1, 2, 2]
        assert len(back.stack_time().zones) == 2


class TestWrite:
    """Stacked zones write to every format and read back the same."""

    @pytest.fixture(params=FORMATS)
    def ext(self, request) -> str:
        """Return each file extension in turn."""
        return request.param

    def test_round_trip(self, ext: str, output_path: Callable) -> None:
        """An ordered and a FE stack written and read back.

        Demonstrates:
        - The stacked zones are static, the time a variable
        """
        for ds in (
            _surfaces().stack_time(),
            _fe("FETRIANGLE", [[0, 1, 2]]).stack_time(),
        ):
            path = output_path(f"stacked.{ext}")
            ds.write(path)
            back = tecio.Dataset(path)
            assert back.variable_names[-1] == "t"
            zone, original = back.zones[0], ds.zones[0]
            assert zone.zone_type is original.zone_type
            np.testing.assert_allclose(zone["t"], original["t"])
            if zone.zone_type is ZoneType.ORDERED:
                assert zone.dimensions == original.dimensions
                np.testing.assert_allclose(zone["c"], original["c"])
            else:
                assert zone.node_map.tolist() == original.node_map.tolist()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
