#!/usr/bin/env python3
"""pytest tests for criteria, filtering zones with ``where``, and ``to_fe``.

Each test builds a small dataset start to finish and checks the result, so it
doubles as a reference:

* ``tecio.var`` criteria: comparisons with numbers and other variables, ``&``,
  ``|``, ``~``, NaN and passive variables, and the mistakes that raise.
* ``Zone.to_fe`` and ``Dataset.to_fe``: node order, cell orientation, sharing.
* ``Zone.where`` and ``Dataset.where`` for FE, FEMIXED and 1-D ordered zones,
  and the zones that refuse.

Run directly:

    $ python tests/test_dataset_where.py -v
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np
import pytest

import tecio
from tecio import Dataset, FeCellShape, ValueLocation, Zone, ZoneType, var

FORMATS: list[str] = ["szplt", "plt", "dat"]


@pytest.fixture(params=FORMATS)
def ext(request) -> str:
    """Parametrize a test across every file format, by extension.

    Returns:
        The file extension.
    """
    return request.param


def _block(dims: tuple[int, int, int] = (4, 3, 2)) -> Dataset:
    """Return a dataset of one ordered block of unit spacing scaled 1, 2, 3.

    ``c`` is cell-centered, the I index of the lowest node of each cell.

    Returns:
        The dataset.
    """
    i, j, k = np.meshgrid(*(np.arange(float(n)) for n in dims), indexing="ij")
    ds = Dataset()
    zone = ds.create_ordered_zone(
        title="block", data={"x": i, "y": 2 * j, "z": 3 * k}, aux={"tag": "b"}
    )
    zone["c"] = i[tuple(slice(0, max(n - 1, 1)) for n in dims)]
    ds.set_grid(x="x", y="y", z="z")
    return ds


def _hex_volumes(zone: Zone) -> np.ndarray:
    """Return the signed volume of each brick of *zone*, from five tetrahedra.

    Returns:
        One volume per cell.
    """
    xyz = np.stack([zone["x"], zone["y"], zone["z"]], axis=1)
    tets = ((0, 1, 3, 4), (1, 2, 3, 6), (1, 3, 4, 6), (3, 4, 6, 7), (1, 4, 5, 6))
    p = xyz[np.asarray(zone.node_map)]
    return sum(
        np.einsum(
            "ij,ij->i",
            p[:, b] - p[:, a],
            np.cross(p[:, c] - p[:, a], p[:, d] - p[:, a]),
        )
        / 6
        for a, b, c, d in tets
    )


# ======================================================================================
# Criteria
# ======================================================================================


class TestCriteria:
    """``tecio.var`` comparisons, combined and evaluated in a zone."""

    def test_compare_and_combine(self) -> None:
        """Compare with numbers and variables, combine with ``&``, ``|``, ``~``.

        Demonstrates:
        - ``mask`` is a boolean array that indexes the zone's arrays
        - A number on the left works, ``1 < var("x")`` is ``var("x") > 1``
        - The repr reads as the expression
        """
        zone = Zone("line", data={"x": np.arange(5.0), "y": np.full(5, 2.0)})
        crit = (var("x") > 3) | (var("y") >= var("x"))
        assert repr(crit) == "((x > 3.0) | (y >= x))"
        np.testing.assert_array_equal(crit.mask(zone), [1, 1, 1, 0, 1])
        np.testing.assert_array_equal((var("x") > 1).mask(zone), [0, 0, 1, 1, 1])
        np.testing.assert_array_equal((~(var("x") == 2)).mask(zone), [1, 1, 0, 1, 1])
        np.testing.assert_array_equal(
            ((var("x") != 0) & (var("x") <= np.float32(2))).mask(zone), [0, 1, 1, 0, 0]
        )
        assert zone["x"][(var("x") > 3).mask(zone)].tolist() == [4.0]

    def test_mistakes_raise(self) -> None:
        """Python's ``and``, chained comparisons and odd operands raise.

        Demonstrates:
        - A criterion has no truth value, so ``1 < var("x") < 2`` cannot go wrong
        - Only numbers and other variables compare
        - A variable the zone lacks names the zone
        """
        zone = Zone("z", data={"x": np.arange(3.0)})
        with pytest.raises(TypeError, match="no truth value"):
            1 < var("x") < 2  # noqa: B015
        with pytest.raises(TypeError, match="no truth value"):
            (var("x") > 1) and (var("x") < 2)  # noqa: B015
        with pytest.raises(TypeError, match="no truth value"):
            bool(var("x"))
        with pytest.raises(TypeError, match="number or another var"):
            var("x") == "a"  # noqa: B015
        with pytest.raises(TypeError):
            var("x") > "a"  # noqa: B015
        with pytest.raises(TypeError):
            var("x") > True  # noqa: B015
        with pytest.raises(TypeError, match="string"):
            var(3)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            hash(var("x") > 1)
        with pytest.raises(KeyError, match="'z' has no variable 'q'"):
            (var("q") > 1).mask(zone)
        with pytest.raises(ValueError, match="'all' or 'any'"):
            (var("x") > 1).mask(zone, cells="some")  # type: ignore[arg-type]

    def test_nan_and_passive(self) -> None:
        """NaN compares as NumPy does, a passive variable counts as NaN.

        Demonstrates:
        - Every comparison but ``!=`` is false for NaN, so ``~`` makes it true
        """
        ds = Dataset()
        ds.create_ordered_zone(data={"x": np.array([0.0, np.nan, 2.0])})
        ds.create_ordered_zone(data={"y": np.ones(3)})
        first, second = ds.zones
        np.testing.assert_array_equal((var("x") > 1).mask(first), [0, 0, 1])
        np.testing.assert_array_equal((~(var("x") > 1)).mask(first), [1, 1, 0])
        assert second.variables["x"].is_passive()
        assert not (var("x") > 1).mask(second).any()
        assert (var("x") != 1).mask(second).all()

    def test_locations(self) -> None:
        """Nodal and cell-centered results, and how a nodal one becomes a cell one.

        Demonstrates:
        - A cell is true when ``all`` (default) or ``any`` of its nodes are
        - ``&`` of a nodal and a cell result is a cell result
        - Comparing a nodal variable with a cell-centered one raises
        """
        zone = _block((3, 2, 1)).zones[0]  # 3 x 2 nodes, 2 x 1 cells
        assert zone["c"].location is ValueLocation.CELL_CENTERED
        nodal = var("x") >= 1
        assert nodal.mask(zone).shape == (3, 2)
        np.testing.assert_array_equal(nodal.mask(zone, "cell_centered"), [[0], [1]])
        np.testing.assert_array_equal(
            nodal.mask(zone, ValueLocation.CELL_CENTERED, cells="any"), [[1], [1]]
        )
        np.testing.assert_array_equal(
            ((var("c") < 1) & (var("y") > 0)).mask(zone, cells="any"), [[1], [0]]
        )
        with pytest.raises(ValueError, match="no value at the nodes"):
            (var("c") < 1).mask(zone, "nodal")

    @pytest.mark.parametrize(
        "crit",
        [(var("x") > 0) & (var("c") < 1), var("x") > 0],
        ids=["mixed", "nodal"],
    )
    def test_not_flips_the_cell_rule(self, crit: tecio.Criterion) -> None:
        """``~`` complements a criterion at the cells, as De Morgan's laws say.

        Demonstrates:
        - ``where(~c)`` with ``cells="all"`` keeps exactly what blanking ``c``
          with ``cells="any"`` shows, even when nodal and cell values mix
        """
        zone = _block((4, 3, 1)).zones[0]
        for cells, other in (("all", "any"), ("any", "all")):
            np.testing.assert_array_equal(
                (~crit).mask(zone, "cell_centered", cells=cells),
                ~crit.mask(zone, "cell_centered", cells=other),
            )
        with pytest.raises(ValueError, match="compares a nodal variable"):
            (var("x") < var("c")).mask(zone)


# ======================================================================================
# Ordered zones made finite-element zones
# ======================================================================================


class TestToFE:
    """``to_fe`` turns I, IJ and IJK zones into FELINESEG, FEQUADRILATERAL, FEBRICK."""

    def test_brick(self, ext: str, output_path: Callable) -> None:
        """An IJK block becomes FEBRICK cells of positive volume.

        Demonstrates:
        - Nodes and cells are numbered I fastest, as the ordered arrays raveled
          in Fortran order
        - Metadata comes along, the source dataset is unchanged
        - The zone writes and reads back
        """
        ds = _block()
        block = ds.zones[0]
        fe = ds.to_fe()
        zone = fe.zones[0]
        assert zone.zone_type is ZoneType.FEBRICK
        assert (zone.num_nodes, zone.num_elements) == (24, 6)
        assert zone.node_map[0].tolist() == [0, 1, 5, 4, 12, 13, 17, 16]
        np.testing.assert_allclose(_hex_volumes(zone), 6.0)
        np.testing.assert_array_equal(zone["x"], block["x"].ravel(order="F"))
        np.testing.assert_array_equal(zone["c"], block["c"].ravel(order="F"))
        assert zone.auxdata["tag"] == "b" and fe.grid == ("x", "y", "z")
        assert block.zone_type is ZoneType.ORDERED

        path = output_path(f"brick.{ext}")
        fe.write(path)
        back = Dataset(path).zones[0]
        assert back.zone_type is ZoneType.FEBRICK
        np.testing.assert_array_equal(back.node_map, zone.node_map)

    @pytest.mark.parametrize(
        ("dims", "zone_type", "first"),
        [
            ((4, 1, 1), ZoneType.FELINESEG, [0, 1]),
            ((4, 3, 1), ZoneType.FEQUADRILATERAL, [0, 1, 5, 4]),
            ((3, 1, 4), ZoneType.FEQUADRILATERAL, [0, 1, 4, 3]),
            ((1, 3, 4), ZoneType.FEQUADRILATERAL, [0, 1, 4, 3]),
        ],
    )
    def test_lines_and_surfaces(
        self, dims: tuple[int, int, int], zone_type: ZoneType, first: list[int]
    ) -> None:
        """The axes of more than one node decide the cell type.

        Demonstrates:
        - An I by 1 by K zone is a surface of quadrilaterals
        - A quadrilateral turns counterclockwise from the first axis to the second
        """
        zone = Zone("z", data={"v": np.arange(float(np.prod(dims))).reshape(dims)})
        fe = zone.to_fe()
        assert fe.zone_type is zone_type
        assert fe.node_map[0].tolist() == first
        assert fe.num_elements == int(np.prod([n - 1 for n in dims if n > 1]))

    @pytest.mark.parametrize("dims", [(4, 3, 1), (3, 1, 4), (1, 3, 4)])
    def test_surface_normals_agree(self, dims: tuple[int, int, int]) -> None:
        """A converted surface faces the way the ordered one does.

        Demonstrates:
        - ``normals`` of the FE zone are those of the ordered zone, cell by cell
        """
        ds = Dataset()
        rng = np.random.default_rng(1)
        i, j, k = np.meshgrid(*(np.arange(float(n)) for n in dims), indexing="ij")
        bump = 0.1 * rng.random(dims)
        ds.create_ordered_zone(data={"x": i + bump, "y": j - bump, "z": k + bump})
        ds.set_grid(x="x", y="y", z="z")
        fe = ds.to_fe()
        ordered = np.stack([n.ravel(order="F") for n in ds.zones[0].normals()], axis=1)
        converted = np.stack(list(fe.zones[0].normals()), axis=1)
        np.testing.assert_allclose(converted, ordered, atol=1e-12)

    def test_sharing_and_refusals(self) -> None:
        """Zones sharing an array share the converted one, FE zones stay as they are.

        Demonstrates:
        - ``Dataset.to_fe`` converts the ordered zones of the selection only
        - Only an ordered zone of more than one node converts
        """
        ds = Dataset()
        first = ds.create_ordered_zone(
            title="t0", data={"x": np.arange(6.0).reshape(3, 2)}
        )
        ds.create_ordered_zone(title="t1", data={"x": first.variables["x"]})
        ds.create_fe_zone(
            title="tri",
            zone_type="FETRIANGLE",
            data={"x": np.arange(3.0)},
            node_map=[[0, 1, 2]],
        )
        fe = ds.to_fe()
        assert [z.zone_type for z in fe.zones] == [
            ZoneType.FEQUADRILATERAL,
            ZoneType.FEQUADRILATERAL,
            ZoneType.FETRIANGLE,
        ]
        assert fe.zones[1].variables["x"].is_shared()
        assert fe.zones[1].shared_connectivity == 0
        assert ds.to_fe(zones=["t1"]).num_zones == 1
        with pytest.raises(TypeError, match="only ordered"):
            ds.zones["tri"].to_fe()
        with pytest.raises(ValueError, match="single node"):
            Zone("p", data={"x": np.zeros(1)}).to_fe()


# ======================================================================================
# Filtering
# ======================================================================================


class TestWhere:
    """``where`` keeps what meets a condition, like logical indexing."""

    def test_fe_cells(self, ext: str, output_path: Callable) -> None:
        """An FE zone keeps the cells that meet the condition and their nodes.

        Demonstrates:
        - A nodal condition counts for a cell when all its nodes meet it, or any
          with ``cells="any"``
        - Cell-centered conditions, mixed ones, arrays and functions
        - The nodes are renumbered and the arrays follow
        """
        zone = _block().zones[0].to_fe()  # cells at I = 0, 1, 2
        kept = zone.where(var("x") <= 1.5)
        assert kept.num_elements == 2 and kept.num_nodes == 12
        assert kept.node_map.max() == 11 and kept["x"].max() == 1.0
        np.testing.assert_array_equal(kept["c"], [0.0, 0.0])
        np.testing.assert_allclose(_hex_volumes(kept), 6.0)
        assert zone.where(var("x") <= 1.5, cells="any").num_elements == 4
        assert zone.where(var("c") >= 2).num_elements == 2
        assert (
            zone.where((var("c") < 2) & (var("z") > 0), cells="any").num_elements == 4
        )
        assert zone.where(np.asarray(zone["c"]) == 1).num_elements == 2
        assert zone.where(lambda z: z["x"] > 0).num_elements == 4  # nodal, all nodes

        ds = Dataset()
        ds.zones.append(kept)
        path = output_path(f"kept.{ext}")
        ds.write(path)
        assert Dataset(path).zones[0].num_elements == 2

    def test_femixed_sections(self) -> None:
        """A FEMIXED zone keeps its sections that still have cells.

        Demonstrates:
        - Cells keep their section, an empty section is dropped
        """
        zone = Zone(
            "mixed",
            "FEMIXED",
            data={"x": np.arange(6.0)},
            cell_shapes=["TRIANGLE", "QUADRILATERAL"],
            node_maps=[[[0, 1, 2], [1, 3, 2]], [[2, 3, 5, 4]]],
        )
        kept = zone.where(var("x") >= 2)
        assert kept.section_shapes == (FeCellShape.QUADRILATERAL,)
        assert [m.tolist() for m in kept.node_maps or ()] == [[[0, 1, 3, 2]]]
        np.testing.assert_array_equal(kept["x"], [2.0, 3.0, 4.0, 5.0])
        both = zone.where(var("x") >= 3, cells="any")
        assert both.section_num_elements == (1, 1) and both.num_nodes == 5

    def test_lines(self) -> None:
        """A 1-D ordered zone keeps its points in one ordered zone.

        Demonstrates:
        - Points left out in the middle leave one zone, not one per run
        - The active axis is kept, a J line stays a J line
        - Cell-centered data has no meaning once points go, it raises
        """
        ds = Dataset()
        zone = ds.create_ordered_zone(
            data={"t": np.arange(10.0), "y": np.arange(10.0) ** 2}
        )
        gaps = ~((var("t") >= 3) & (var("t") <= 4)) & (var("t") != 7)
        kept = zone.where(gaps)
        assert kept.dimensions == (7, 1, 1)
        np.testing.assert_array_equal(kept["t"], [0, 1, 2, 5, 6, 8, 9])
        np.testing.assert_array_equal(kept["y"], np.square([0, 1, 2, 5, 6, 8, 9]))
        assert zone.dimensions == (10, 1, 1)

        column = Zone("j", data={"t": np.arange(4.0).reshape(1, 4)})
        assert column.where(var("t") > 1).dimensions == (1, 2, 1)
        zone["s"] = zone["t"].as_cell_centered()
        with pytest.raises(ValueError, match="cell-centered variables"):
            zone.where(var("t") > 1)

    def test_dataset(self) -> None:
        """``Dataset.where`` filters every selected zone and leaves out empty ones.

        Demonstrates:
        - Metadata of the dataset comes with the zones
        - A zone where nothing meets the condition raises on its own
        """
        ds = Dataset()
        for n, shift in enumerate((0.0, 100.0)):
            ds.create_ordered_zone(title=f"z{n}", data={"x": np.arange(5.0) + shift})
        ds.units["x"] = "m"
        out = ds.where(var("x") < 50)
        assert [z.title for z in out.zones] == ["z0"]
        assert dict(out.units) == {"x": "m"}
        assert ds.where(var("x") > 2, zones=["z1"]).zones[0].num_nodes == 5
        with pytest.raises(ValueError, match="Nothing in zone 'z1'"):
            ds.zones["z1"].where(var("x") < 50)

    def test_refusals(self) -> None:
        """Zones with no filtered form raise, with the way out.

        Demonstrates:
        - A 2-D or 3-D ordered zone points to ``to_fe`` and ``isel``
        - Polygonal and polyhedral zones are not supported yet
        - An array of the wrong shape names the zone's shapes
        """
        block = _block().zones[0]
        with pytest.raises(TypeError, match=r"to_fe\(\)"):
            block.where(var("x") > 1)
        fe = block.to_fe()
        with pytest.raises(ValueError, match="does not fit"):
            fe.where(np.ones(3, dtype=bool))
        with pytest.raises(ValueError, match="'all' or 'any'"):
            fe.where(var("x") > 1, cells="most")  # type: ignore[arg-type]
        poly = Zone(
            "poly",
            "FEPOLYGON",
            data={"x": np.arange(3.0)},
            face_nodes=[0, 1, 1, 2, 2, 0],
            face_left_elements=[0, 0, 0],
            face_right_elements=[-1, -1, -1],
        )
        with pytest.raises(NotImplementedError, match="FEPOLYGON"):
            poly.where(var("x") > 0)
        assert tecio.Criterion.__hash__ is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
