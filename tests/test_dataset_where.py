#!/usr/bin/env python3
"""pytest tests for criteria, filtering zones with ``where``, and ``to_fe``.

Each test builds a small dataset start to finish and checks the result, so it
doubles as a reference:

* ``tecio.var`` criteria: comparisons with numbers and other variables, ``&``,
  ``|``, ``~``, NaN and passive variables, and the mistakes that raise.
* ``Zone.to_fe`` and ``Dataset.to_fe``: node order, cell orientation, sharing.
* ``Zone.to_ordered`` and ``Dataset.to_ordered``: round trips, refusals.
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


def _fe(
    zone_type: str, node_map: np.ndarray, num_nodes: int, **data: np.ndarray
) -> Zone:
    """Return a zone of *zone_type* in a dataset of its own, ``x`` its node index."""
    ds = Dataset()
    return ds.create_fe_zone(
        title="fe",
        zone_type=zone_type,
        node_map=node_map,
        num_nodes=num_nodes,
        data={"x": np.arange(float(num_nodes)), **data},
    )


class TestToOrdered:
    """``to_ordered`` turns FE zones that make one structured block into ordered ones."""

    @pytest.mark.parametrize("dims", [(4, 3, 2), (5, 3, 1), (6, 1, 1), (3, 1, 4)])
    def test_round_trip(self, dims: tuple[int, int, int]) -> None:
        """``to_fe().to_ordered()`` gives back the ordered zone.

        Demonstrates:
        - Nodal and cell-centered arrays, dimensions and metadata come back
        - An I by 1 by K zone comes back as I by K
        """
        ds = _block(dims)
        block = ds.zones[0]
        back = ds.to_fe().to_ordered().zones[0]
        assert back.zone_type is ZoneType.ORDERED
        assert back.dimensions == tuple(
            [n for n in dims if n > 1] + [1] * (3 - sum(n > 1 for n in dims))
        )
        for name in ("x", "y", "z", "c"):
            np.testing.assert_array_equal(
                np.asarray(back[name]).ravel(), np.asarray(block[name]).ravel()
            )
        assert back.auxdata["tag"] == "b"

    def test_numbering_does_not_matter(self) -> None:
        """Nodes and cells numbered anyhow give the same block.

        Demonstrates:
        - Only the connectivity counts: node and cell order are free
        """
        ds = _block((5, 4, 3))
        fe = ds.to_fe().zones[0]
        rng = np.random.default_rng(3)
        nodes = rng.permutation(fe.num_nodes)
        cells = rng.permutation(fe.num_elements)
        renumber = np.empty_like(nodes)
        renumber[nodes] = np.arange(nodes.size)
        shuffled = Dataset()
        zone = shuffled.create_fe_zone(
            zone_type="FEBRICK",
            node_map=renumber[np.asarray(fe.node_map)[cells]],
            data={
                "x": np.asarray(fe["x"])[nodes],
                "c": np.asarray(fe["c"])[cells],
            },
            locations={"c": "cell"},
        )
        back = zone.to_ordered()
        np.testing.assert_array_equal(back["x"], ds.zones[0]["x"])
        np.testing.assert_array_equal(back["c"], ds.zones[0]["c"])

    def test_axes_follow_the_cells(self) -> None:
        """I, J and K are the first, second and third axes of the cells.

        Demonstrates:
        - Corners relabeled alike in every cell, I and J swapped, give the
          block transposed
        """
        ds = _block((4, 3, 2))
        fe = ds.to_fe().zones[0]
        swapped = np.asarray(fe.node_map)[:, [0, 3, 2, 1, 4, 7, 6, 5]]
        zone = _fe("FEBRICK", swapped, fe.num_nodes)
        zone["x"] = np.asarray(fe["x"])
        back = zone.to_ordered()
        assert back.dimensions == (3, 4, 2)
        np.testing.assert_array_equal(
            back["x"], np.transpose(ds.zones[0]["x"], (1, 0, 2))
        )

    def test_sharing(self) -> None:
        """Zones sharing arrays and cells share the converted ones.

        Demonstrates:
        - ``Dataset.to_ordered`` walks a shared connectivity once and keeps
          shared arrays shared; other zones are kept
        """
        fe = _block((4, 3, 2)).to_fe()
        zone = fe.zones[0]
        fe.create_fe_zone(
            title="t1",
            zone_type="FEBRICK",
            node_map=zone.node_map,
            data={"x": zone.variables["x"]},
            strand_id=1,
        )
        fe.create_fe_zone(
            title="tri",
            zone_type="FETRIANGLE",
            data={"x": np.arange(3.0)},
            node_map=[[0, 1, 2]],
        )
        out = fe.to_ordered()
        assert [z.zone_type for z in out.zones] == [
            ZoneType.ORDERED,
            ZoneType.ORDERED,
            ZoneType.FETRIANGLE,
        ]
        assert out.zones[1].variables["x"].is_shared()
        with pytest.raises(TypeError, match="only FELINESEG"):
            fe.zones["tri"].to_ordered()

    @pytest.mark.parametrize(
        ("case", "match"),
        [
            ("collapsed", "repeats a node"),
            ("two blocks", "corner cells"),
            ("ring", "wrap around"),
            ("mirrored", "not oriented alike"),
            ("unused node", "in no cell"),
            ("twisted", "disagree"),
        ],
    )
    def test_refusals(self, case: str, match: str) -> None:
        """Cells that make no one structured block are refused, with the reason.

        Demonstrates:
        - A collapsed cell (a pole), two blocks, a block that wraps around, cells
          oriented differently, nodes in no cell and a cell whose corners
          disagree with its neighbors' each say why
        """
        # A strip of quadrilaterals two rows high, nodes (i, j) at i + 5 j
        strip = np.array([[i, i + 1, i + 6, i + 5] for i in range(4)])
        num_nodes = 10
        if case == "collapsed":
            strip[0, 3] = strip[0, 0]
        elif case == "two blocks":
            # a second strip sharing no corner orientation with the first
            strip = np.r_[strip, strip + 10]
            num_nodes = 20
        elif case == "ring":
            # the last cell closes back onto the first column of nodes
            strip = np.array([
                [i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4] for i in range(4)
            ])
            num_nodes = 8
        elif case == "mirrored":
            strip[2:] = strip[2:][:, [1, 0, 3, 2]]
        elif case == "unused node":
            num_nodes = 11
        elif case == "twisted":
            # the first cell's third corner is its neighbor's, not the one between
            strip[0, 2] = 7
        zone = _fe("FEQUADRILATERAL", strip, num_nodes)
        with pytest.raises(ValueError, match=match):
            zone.to_ordered()

    def test_errors_option(self) -> None:
        """``errors="raise"`` names every zone refused, ``"keep"`` keeps them.

        Demonstrates:
        - Face-neighbor connections are left out with a warning
        """
        ds = Dataset()
        strip = np.array([[i, i + 1, i + 6, i + 5] for i in range(4)])
        ds.create_fe_zone(
            title="good",
            zone_type="FEQUADRILATERAL",
            node_map=strip,
            data={"x": np.arange(10.0)},
            face_neighbors=[0, 1, 1],
        )
        bad = strip.copy()
        bad[0, 3] = bad[0, 0]
        for title in ("bad1", "bad2"):
            ds.create_fe_zone(
                title=title,
                zone_type="FEQUADRILATERAL",
                node_map=bad,
                data={"x": np.arange(10.0)},
            )
        with (
            pytest.raises(ValueError, match="(?s)bad1.*bad2"),
            pytest.warns(UserWarning, match="face-neighbor"),
        ):
            ds.to_ordered()
        with pytest.warns(UserWarning, match="face-neighbor"):
            kept = ds.to_ordered(errors="keep")
        assert [z.zone_type for z in kept.zones] == [
            ZoneType.ORDERED,
            ZoneType.FEQUADRILATERAL,
            ZoneType.FEQUADRILATERAL,
        ]
        with pytest.raises(ValueError, match="errors must be"):
            ds.to_ordered(errors="ignore")

    @pytest.mark.parametrize("order", [["a", "b"], ["b", "a"]])
    def test_shared_arrays_numbered_differently(self, order: list[str]) -> None:
        """Arrays shared by zones numbered differently are permuted for each.

        Demonstrates:
        - Converting zones together gives what converting each alone does, in
          either order, nodal and cell-centered arrays alike
        """
        ds = Dataset()
        first = ds.create_fe_zone(
            title="a",
            zone_type="FELINESEG",
            node_map=[[0, 1], [1, 2]],
            data={"x": np.array([0.0, 1.0, 2.0]), "p": np.array([10.0, 20.0])},
            locations={"p": "CELL_CENTERED"},
        )
        ds.create_fe_zone(
            title="b",
            zone_type="FELINESEG",
            node_map=[[2, 1], [1, 0]],
            data={"x": first.variables["x"], "p": first.variables["p"]},
            locations={"p": "CELL_CENTERED"},
        )
        alone = {z.title: z.to_ordered() for z in ds.zones}
        together = ds.to_ordered(zones=order)
        for zone in together.zones:
            for name in ("x", "p"):
                np.testing.assert_array_equal(zone[name], alone[zone.title][name])
        np.testing.assert_array_equal(alone["b"]["x"], [2.0, 1.0, 0.0])
        np.testing.assert_array_equal(alone["b"]["p"], [10.0, 20.0])

    @pytest.mark.parametrize("order", [["a", "b"], ["b", "a"]])
    def test_shared_cell_permutation(self, order: list[str]) -> None:
        """A cell array shared by zones listing the cells differently is permuted.

        Zone b lists the two cells of zone a in the other order, so the shared
        ``p = [10, 20]`` must become ``[20, 10]`` in b while x stays as it is (NV-36).
        The node-reversed case above leaves the cell order alone and cannot show this.
        """
        ds = Dataset()
        a = ds.create_fe_zone(
            title="a",
            zone_type="FELINESEG",
            node_map=[[0, 1], [1, 2]],
            data={"x": np.arange(3.0), "p": np.array([10.0, 20.0])},
            locations={"p": "cell"},
        )
        ds.create_fe_zone(
            title="b",
            zone_type="FELINESEG",
            node_map=[[1, 2], [0, 1]],
            data={"x": a.variables["x"], "p": a.variables["p"]},
        )
        assert a.variables["p"].is_shared()
        result = ds.to_ordered(zones=order)
        for name, pressure in (("a", [10.0, 20.0]), ("b", [20.0, 10.0])):
            zone = result.zones[name]
            np.testing.assert_array_equal(zone["x"], [0.0, 1.0, 2.0])
            np.testing.assert_array_equal(zone["p"], pressure)
            np.testing.assert_array_equal(zone["p"], ds.zones[name].to_ordered()["p"])
        np.testing.assert_array_equal(a["p"], [10.0, 20.0])

    @pytest.mark.parametrize("order", [["a", "b"], ["b", "a"]])
    @pytest.mark.parametrize("kind", ["FEQUADRILATERAL", "FEBRICK"])
    def test_shared_cell_permutation_by_position(
        self, kind: str, order: list[str]
    ) -> None:
        """Each converted cell keeps the value of the cell at its position.

        Two cells side by side in x. Zone a lists them left to right with the cell
        array ``p = [10, 20]``; zone b lists them right to left and shares that array,
        so in b the right cell has 10 and the left 20. Whatever corner the conversion
        starts from, every ordered cell must carry the value of the cell whose
        centroid it has, alone or converted together with the other zone.
        """
        dims = (3, 2) if kind == "FEQUADRILATERAL" else (3, 2, 2)
        coords = [c.ravel(order="F") for c in np.indices(dims, dtype=float)]
        strides = np.cumprod((1, *dims[:-1]))
        corners = (
            [(0, 0), (1, 0), (1, 1), (0, 1)]
            if len(dims) == 2
            else [
                (i, j, k) for k in (0, 1) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))
            ]
        )
        cells = np.array([
            [first + np.dot(corner, strides) for corner in corners] for first in (0, 1)
        ])
        names = "xyz"[: len(dims)]
        ds = Dataset()
        a = ds.create_fe_zone(
            title="a",
            zone_type=kind,
            node_map=cells,
            data={**dict(zip(names, coords, strict=True)), "p": np.array([10.0, 20.0])},
            locations={"p": "cell"},
        )
        ds.create_fe_zone(
            title="b",
            zone_type=kind,
            node_map=cells[::-1],
            data={n: a.variables[n] for n in (*names, "p")},
        )
        ds.set_grid(*names)
        together = ds.to_ordered(zones=order)
        # p of the cell at x index 0 and 1, by zone
        expected = {"a": (10.0, 20.0), "b": (20.0, 10.0)}
        for name in ("a", "b"):
            alone = ds.zones[name].to_ordered()
            zone = together.zones[name]
            for variable in (*names, "p"):
                np.testing.assert_array_equal(zone[variable], alone[variable])
            x = np.asarray(zone["x"])
            centroid = np.mean(
                [
                    x[
                        tuple(
                            slice(s, n - 1 + s)
                            for s, n in zip(shift, x.shape, strict=True)
                        )
                    ]
                    for shift in np.ndindex(*(2,) * x.ndim)
                ],
                axis=0,
            )
            left, right = expected[name]
            np.testing.assert_array_equal(
                zone["p"], np.where(centroid < 1.0, left, right)
            )
        np.testing.assert_array_equal(a["p"], [10.0, 20.0])

    @pytest.mark.parametrize("errors", ["raise", "keep"])
    @pytest.mark.parametrize("order", [["three", "four"], ["four", "three"]])
    def test_shared_node_map_other_node_count(
        self, order: list[str], errors: str
    ) -> None:
        """A node map shared by zones of different node counts is checked for each.

        Demonstrates:
        - A node in no cell is refused whichever zone is converted first
        """
        ds = Dataset()
        three = ds.create_fe_zone(
            title="three",
            zone_type="FELINESEG",
            node_map=[[0, 1], [1, 2]],
            data={"x": np.arange(3.0)},
        )
        ds.create_fe_zone(
            title="four",
            zone_type="FELINESEG",
            node_map=three.node_map,
            num_nodes=4,
            data={"x": np.arange(4.0)},
        )
        if errors == "raise":
            with pytest.raises(ValueError, match="'four'.*in no cell"):
                ds.to_ordered(zones=order)
        else:
            kept = ds.to_ordered(zones=order, errors="keep")
            types = {z.title: z.zone_type for z in kept.zones}
            assert types == {"three": ZoneType.ORDERED, "four": ZoneType.FELINESEG}
            assert kept.zones["four"].num_nodes == 4
            # The node in no cell keeps its own value
            np.testing.assert_array_equal(kept.zones["four"]["x"], np.arange(4.0))
            np.testing.assert_array_equal(kept.zones["three"]["x"], np.arange(3.0))

    def test_shared_map_is_walked_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Zones sharing one valid node map are ordered from one walk of it.

        Demonstrates:
        - Every zone is converted, the same way, and keeps its own values
        """
        from tecio import _subset

        calls = []
        real = _subset.structured_block

        def counted(*args: object) -> object:
            calls.append(1)
            return real(*args)

        monkeypatch.setattr(_subset, "structured_block", counted)
        ds = Dataset()
        first = ds.create_fe_zone(
            title="t0",
            zone_type="FELINESEG",
            node_map=[[2, 1], [1, 0], [3, 2]],
            data={"x": np.array([1.0, 2.0, 3.0, 4.0])},
        )
        for i in range(1, 5):
            ds.create_fe_zone(
                title=f"t{i}",
                zone_type="FELINESEG",
                node_map=first.node_map,
                data={"x": np.array([1.0, 2.0, 3.0, 4.0]) * (i + 1)},
            )
        ds.share_connectivity("t0")
        result = ds.to_ordered()
        assert len(calls) == 1
        assert all(z.zone_type is ZoneType.ORDERED for z in result.zones)
        orders = {
            tuple(np.asarray(z["x"]) / (i + 1)) for i, z in enumerate(result.zones)
        }
        assert len(orders) == 1
        assert orders.pop() in {(1.0, 2.0, 3.0, 4.0), (4.0, 3.0, 2.0, 1.0)}

    def test_refusal_is_found_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Zones sharing a node map that is refused are refused from one attempt.

        Demonstrates:
        - Each zone is named in the error
        """
        from tecio import _subset

        calls = []
        real = _subset.structured_block

        def counted(*args: object) -> object:
            calls.append(1)
            return real(*args)

        monkeypatch.setattr(_subset, "structured_block", counted)
        ds = Dataset()
        ring = [[0, 1], [1, 2], [2, 3], [3, 0]]
        first = ds.create_fe_zone(
            title="t0",
            zone_type="FELINESEG",
            node_map=ring,
            data={"x": np.arange(4.0)},
            locations={"x": "NODAL"},
        )
        for i in range(1, 5):
            ds.create_fe_zone(
                title=f"t{i}",
                zone_type="FELINESEG",
                node_map=first.node_map,
                data={"x": np.arange(4.0)},
                locations={"x": "NODAL"},
            )
        ds.share_connectivity("t0")
        assert all(z.shared_connectivity == 0 for z in list(ds.zones)[1:])
        with pytest.raises(ValueError, match="(?s)t0.*t4"):
            ds.to_ordered()
        assert len(calls) == 1


# ======================================================================================
# Filtering
# ======================================================================================


class TestWhere:
    """``where`` fills what fails a condition with NaN, or drops it."""

    def test_fill(self) -> None:
        """By default a zone keeps its shape, values that fail become NaN.

        Demonstrates:
        - Nodal values fill at the nodes, cell values at the cells by the rule
        - The grid of a surface or volume zone keeps its values, a plot needs it
        - Integers become floats for NaN, keep their type for a fitting ``other``
        - Arrays that do not change are not copied
        """
        ds = _block((4, 3, 1))
        zone = ds.zones[0]
        zone["n"] = np.arange(12, dtype=np.int16).reshape(4, 3)
        zone["q"] = np.ones((4, 3))
        out = ds.where(var("x") <= 1.5).zones[0]
        assert out.dimensions == (4, 3, 1)
        np.testing.assert_array_equal(out["x"], zone["x"])  # grid kept
        assert np.isnan(out["n"][2:]).all() and not np.isnan(out["n"][:2]).any()
        assert out["n"].dtype == np.float64
        assert np.isnan(out["c"][1:]).all() and not np.isnan(out["c"][0]).any()
        assert zone.where(var("x") <= 1.5, -1)["n"].dtype == np.int16
        assert np.shares_memory(zone.where(var("x") >= 0)["q"], zone["q"])

        # A cell condition keeps the nodes of the cells that meet it
        out = zone.where(var("c") < 1)
        assert not np.isnan(out["q"][:2]).any() and np.isnan(out["q"][2:]).all()

        # A line fills its coordinates too, so a plot of it breaks
        line = Zone("l", data={"x": np.arange(5.0), "y": np.arange(5.0)})
        out = line.where(var("y") != 2)
        np.testing.assert_array_equal(np.isnan(out["x"]), [0, 0, 1, 0, 0])

    def test_fill_any_zone(self) -> None:
        """Filling works for every zone type, polygons included.

        Demonstrates:
        - Nothing that meets the condition still gives a zone, all NaN
        """
        poly = Zone(
            "poly",
            "FEPOLYGON",
            data={"x": np.arange(3.0), "p": np.arange(3.0)},
            face_nodes=[0, 1, 1, 2, 2, 0],
            face_left_elements=[0, 0, 0],
            face_right_elements=[-1, -1, -1],
        )
        out = poly.where(var("p") > 0)
        np.testing.assert_array_equal(np.isnan(out["p"]), [1, 0, 0])
        assert np.isnan(poly.where(var("p") > 9)["p"]).all()
        # A cell-centered condition keeps the nodes of the cells kept
        assert not np.isnan(poly.where(lambda z: np.array([True]))["p"]).any()
        assert np.isnan(poly.where(lambda z: np.array([False]))["p"]).all()
        with pytest.raises(NotImplementedError, match="FEPOLYGON"):
            poly.where(var("p") > 0, drop=True)

    def test_drop_fe_cells(self, ext: str, output_path: Callable) -> None:
        """``drop=True`` keeps the cells of an FE zone that meet the condition.

        Demonstrates:
        - A nodal condition counts for a cell when all its nodes meet it, or any
          with ``cells="any"``, whose failing nodes are then filled
        - Cell-centered conditions, mixed ones, arrays and functions
        - The nodes are renumbered and the arrays follow
        """
        zone = _block().zones[0].to_fe()  # cells at I = 0, 1, 2
        zone["p"] = zone["x"] * 1.0
        kept = zone.where(var("x") <= 1.5, drop=True)
        assert kept.num_elements == 2 and kept.num_nodes == 12
        assert kept.node_map.max() == 11 and kept["x"].max() == 1.0
        np.testing.assert_array_equal(kept["c"], [0.0, 0.0])
        np.testing.assert_allclose(_hex_volumes(kept), 6.0)
        some = zone.where(var("x") <= 1.5, drop=True, cells="any")
        assert some.num_elements == 4 and np.isnan(some["p"]).sum() == 6
        assert zone.where(var("c") >= 2, drop=True).num_elements == 2
        crit = (var("c") < 2) & (var("z") > 0)
        assert zone.where(crit, drop=True, cells="any").num_elements == 4
        assert zone.where(np.asarray(zone["c"]) == 1, drop=True).num_elements == 2
        assert zone.where(lambda z: z["x"] > 0, drop=True).num_elements == 4

        ds = Dataset()
        ds.zones.append(kept)
        path = output_path(f"kept.{ext}")
        ds.write(path)
        assert Dataset(path).zones[0].num_elements == 2

    def test_drop_femixed_sections(self) -> None:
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
        kept = zone.where(var("x") >= 2, drop=True)
        assert kept.section_shapes == (FeCellShape.QUADRILATERAL,)
        assert [m.tolist() for m in kept.node_maps or ()] == [[[0, 1, 3, 2]]]
        np.testing.assert_array_equal(kept["x"], [2.0, 3.0, 4.0, 5.0])
        both = zone.where(var("x") >= 3, drop=True, cells="any")
        assert both.section_num_elements == (1, 1) and both.num_nodes == 5

    def test_drop_lines(self) -> None:
        """A 1-D ordered zone keeps its points in one ordered zone.

        Demonstrates:
        - Points left out in the middle leave one zone, not one per run
        - The active axis is kept, a J line stays a J line
        - Cell-centered data has no values once points between go, it raises
        """
        ds = Dataset()
        zone = ds.create_ordered_zone(
            data={"t": np.arange(10.0), "y": np.arange(10.0) ** 2}
        )
        gaps = ~((var("t") >= 3) & (var("t") <= 4)) & (var("t") != 7)
        kept = zone.where(gaps, drop=True)
        assert kept.dimensions == (7, 1, 1)
        np.testing.assert_array_equal(kept["t"], [0, 1, 2, 5, 6, 8, 9])
        np.testing.assert_array_equal(kept["y"], np.square([0, 1, 2, 5, 6, 8, 9]))
        assert zone.dimensions == (10, 1, 1)

        column = Zone("j", data={"t": np.arange(4.0).reshape(1, 4)})
        assert column.where(var("t") > 1, drop=True).dimensions == (1, 2, 1)
        zone["s"] = zone["t"].as_cell_centered()
        with pytest.raises(ValueError, match="cell-centered variables"):
            zone.where(gaps, drop=True)
        assert zone.where(var("t") > 5, drop=True).dimensions == (4, 1, 1)

    def test_drop_structured(self) -> None:
        """An IJ zone drops the I and J indices where nothing is kept.

        Demonstrates:
        - As xarray drops labels: the zone stays ordered, what is left is filled
        - A cell condition keeps the nodes of the kept cells
        - An axis cut to one node keeps that node
        """
        ds = _block((5, 4, 1))
        zone = ds.zones[0]
        zone["p"] = zone["x"] + zone["y"] / 2  # i + j
        band = zone.where(
            (var("x") >= 1) & (var("x") <= 2) & (var("y") <= 2), drop=True
        )
        assert band.zone_type is ZoneType.ORDERED and band.dimensions == (2, 2, 1)
        np.testing.assert_array_equal(band["x"][:, 0], [1.0, 2.0])
        np.testing.assert_array_equal(band["c"], [[1.0]])

        diagonal = zone.where(var("p") == 2, drop=True)  # (2, 0), (1, 1) and (0, 2)
        assert diagonal.dimensions == (3, 3, 1)
        assert np.isnan(diagonal["p"]).sum() == 6

        cell = zone.where(var("c") == 3, drop=True)
        assert cell.dimensions == (2, 4, 1)
        np.testing.assert_array_equal(cell["c"].ravel(), [3.0, 3.0, 3.0])
        assert zone.where(var("x") == 4, drop=True).dimensions == (1, 4, 1)
        with pytest.raises(ValueError, match="cell-centered variables"):
            zone.where((var("x") == 0) | (var("x") == 4), drop=True)

    def test_dataset(self) -> None:
        """``Dataset.where`` filters every selected zone.

        Demonstrates:
        - Filling keeps every zone, dropping leaves out empty ones
        - Metadata of the dataset comes with the zones
        - A zone where nothing meets the condition raises on its own with drop
        """
        ds = Dataset()
        for n, shift in enumerate((0.0, 100.0)):
            ds.create_ordered_zone(
                title=f"z{n}", data={"t": np.arange(5.0) + shift, "p": np.ones(5)}
            )
        ds.units["t"] = "s"
        assert ds.where(var("t") < 50).num_zones == 2
        out = ds.where(var("t") < 50, drop=True)
        assert [z.title for z in out.zones] == ["z0"]
        assert dict(out.units) == {"t": "s"}
        assert ds.where(var("t") > 2, drop=True, zones=["z1"]).zones[0].num_nodes == 5
        with pytest.raises(ValueError, match="Nothing in zone 'z1'"):
            ds.zones["z1"].where(var("t") < 50, drop=True)

    def test_refusals(self) -> None:
        """Mistakes raise with what fits.

        Demonstrates:
        - An array of the wrong shape names the zone's shapes
        """
        fe = _block().zones[0].to_fe()
        with pytest.raises(ValueError, match="does not fit"):
            fe.where(np.ones(3, dtype=bool))
        with pytest.raises(ValueError, match="'all' or 'any'"):
            fe.where(var("x") > 1, cells="most")  # type: ignore[arg-type]
        assert tecio.Criterion.__hash__ is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))


class TestConditions:
    """Passive variables, polygonal zones, zone identity and unlocated masks."""

    def test_fill_keeps_cross_zone_connections(self, output_path: Callable) -> None:
        """Filling keeps the cells, so global face neighbors still resolve.

        Demonstrates:
        - Connections read from a file survive ``where`` and a round trip
        - ``drop=True`` changes the cells, references to them no longer hold
        """
        from tecio import FaceNeighborMode

        ds = Dataset()
        for title, offset in (("a", 0.0), ("b", 1.0)):
            ds.create_fe_zone(
                title=title,
                zone_type="FEQUADRILATERAL",
                data={
                    "x": np.array([0.0, 1, 1, 0]) + offset,
                    "y": np.array([0.0, 0, 1, 1]),
                    "p": np.ones(4),
                },
                node_map=[[0, 1, 2, 3]],
            )
        ds.zones[0].set_face_neighbors(
            [0, 1, 1, 0], face_neighbor_mode=FaceNeighborMode.GLOBAL_ONE_TO_ONE
        )
        path = output_path("neighbors.plt")
        ds.write(path)
        read = Dataset(path)
        filled = read.where(var("p") > 0)
        np.testing.assert_array_equal(
            filled.zones[0].get_face_connections(), [0, 1, 1, 0]
        )
        again = output_path("again.plt")
        filled.write(again)
        # Keep the datasets: a zone alone cannot name the zones of its dataset
        written = Dataset(again)
        np.testing.assert_array_equal(
            written.zones[0].get_face_connections(), [0, 1, 1, 0]
        )
        converted = read.to_fe()
        assert len(converted.zones[0].get_face_connections()) == 4

    def test_passive_variables(self) -> None:
        """A passive variable meets no condition, whatever it is compared with.

        Demonstrates:
        - It takes the location of the other operand, so it never conflicts
        - A function that reads it keeps nothing of that zone, as a criterion
        """
        ds = Dataset()
        ds.create_ordered_zone(
            title="a",
            data={"x": np.arange(4.0), "u": np.arange(3.0), "v": np.ones(3)},
            locations={"u": "cell_centered", "v": "cell_centered"},
        )
        ds.create_ordered_zone(
            title="b",
            data={"x": np.arange(4.0), "u": np.arange(3.0)},
            locations={"u": "cell_centered"},
        )
        out = ds.where(var("u") > var("v"))
        np.testing.assert_array_equal(np.isnan(out.zones[0]["u"]), [1, 1, 0])
        assert np.isnan(out.zones[1]["u"]).all()
        crit = var("v") > 0
        assert crit.mask(ds.zones[1], "cell_centered").shape == (3,)
        assert (~crit).mask(ds.zones[1]).shape == (4,)  # nodal by default
        assert (~crit).mask(ds.zones[1], "nodal").all()
        out = ds.where(lambda z: z["v"] > 0)
        assert np.isnan(out.zones[1]["u"]).all()
        assert not np.isnan(out.zones[0]["u"]).any()

    def test_polygonal_zones(self) -> None:
        """Nodal criteria pick polygonal and polyhedral cells by their nodes.

        Demonstrates:
        - A cell meets a nodal criterion when all (or any) of its nodes do
        - Cell-centered values of a polygonal zone fill by a nodal criterion
        """
        two = Zone(
            "two",
            "FEPOLYGON",
            data={
                "x": np.array([0.0, 1, 2, 2, 1, 0]),
                "y": np.array([0.0, 0, 0, 1, 1, 1]),
                "c": np.array([1.0, 2.0]),
            },
            locations={"c": "cell_centered"},
            face_nodes=[0, 1, 1, 4, 4, 5, 5, 0, 1, 2, 2, 3, 3, 4],
            face_left_elements=[0, 0, 0, 0, 1, 1, 1],
            face_right_elements=[-1, 1, -1, -1, -1, -1, -1],
        )
        np.testing.assert_array_equal(
            (var("x") <= 1).mask(two, "cell_centered"), [True, False]
        )
        np.testing.assert_array_equal(
            (var("x") <= 1).mask(two, "cell_centered", cells="any"), [True, True]
        )
        out = two.where(var("x") >= 1)
        np.testing.assert_array_equal(np.isnan(out["c"]), [True, False])

        tet = Zone(
            "tet",
            "FEPOLYHEDRON",
            data={
                "x": np.array([0.0, 1, 0, 0]),
                "y": np.array([0.0, 0, 1, 0]),
                "z": np.array([0.0, 0, 0, 1]),
            },
            face_nodes=[0, 1, 2, 0, 1, 3, 1, 2, 3, 0, 2, 3],
            face_node_counts=[3, 3, 3, 3],
            face_left_elements=[0, 0, 0, 0],
            face_right_elements=[-1, -1, -1, -1],
        )
        assert (var("x") >= 0).mask(tet, "cell_centered").tolist() == [True]
        assert (var("x") > 0).mask(tet, "cell_centered").tolist() == [False]

    def test_ambiguous_mask(self) -> None:
        """A plain array that fits both the nodes and the cells needs a location.

        Demonstrates:
        - A closed loop of segments has as many nodes as cells
        - A mask built from ``zone[name]`` carries its location and works
        """
        n = 6
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        loop = Zone(
            "loop",
            "FELINESEG",
            data={"x": np.cos(t), "y": np.sin(t), "c": np.arange(float(n))},
            locations={"x": "nodal", "y": "nodal", "c": "cell_centered"},
            node_map=np.column_stack([np.arange(n), (np.arange(n) + 1) % n]),
        )
        with pytest.raises(ValueError, match="fits both"):
            loop.where(np.asarray(loop["c"]) >= 3)
        out = loop.where(lambda z: z["c"] >= 3)
        np.testing.assert_array_equal(np.flatnonzero(np.isnan(out["c"])), [0, 1, 2])

    def test_mask_shapes(self) -> None:
        """A mask with a location must still fit the zone at that location."""
        zone = Zone("five", data={"x": np.arange(5.0)})
        other = Zone("one", data={"x": np.zeros(1)})
        foreign = other["x"] > -1  # nodal, one node
        for drop in (False, True):
            with pytest.raises(ValueError, match="does not fit"):
                zone.where(foreign, drop=drop)

    def test_other_values(self) -> None:
        """*other* is a number: text or arrays would make invalid arrays."""
        zone = Zone("z", data={"x": np.arange(4.0), "p": np.arange(4.0)})
        from fractions import Fraction

        for other in (
            "missing",
            np.array([[1], [2]]),
            True,
            1j,
            Fraction(1, 2),
            np.array(1, dtype=object),
        ):
            with pytest.raises(TypeError, match="other"):
                zone.where(var("p") > 1, other)
        filled = zone.where(var("p") > 1, np.int64(-1))
        np.testing.assert_array_equal(filled["p"], [-1, -1, 2, 3])
