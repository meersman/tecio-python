#!/usr/bin/env python3
"""pytest tests for the data of a :class:`tecio.Dataset`: passive, located, shared.

Each test builds data start to finish and checks it, so it doubles as a reference:

* Passive variables behave like empty arrays and are made only by ``set_passive``.
* ``zone[name]`` returns an array that knows its value location, and assignment
  follows fixed rules for scalars, locations, data types and shapes.
* Shared variables and connectivity are read-only for the zones that share them.
* ``as_nodal`` and ``as_cell_centered`` convert on every zone topology.
* ``Dataset.add_variable`` computes variables from values or functions.

Run directly:

    $ python tests/test_dataset_data.py -v
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from create_test_data import (
    create_femixed_surface,
    create_poly_bconn_fine,
)

import tecio
from tecio import (
    Dataset,
    Located,
    PassiveVariable,
    SharingWarning,
    ValueLocation,
)

FORMATS: list[str] = ["szplt", "plt", "dat"]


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


def _two_zones() -> Dataset:
    """Return a dataset of two 4-node zones, ``q`` exists in the first only."""
    ds = Dataset()
    x = np.linspace(0.0, 3.0, 4)
    ds.create_ordered_zone(title="a", dimensions=(4,), data={"x": x, "q": x * 10})
    ds.create_ordered_zone(title="b", dimensions=(4,), data={"x": x + 10})
    return ds


# ======================================================================================
# Passive variables
# ======================================================================================


class TestPassive:
    """A variable without data in a zone is passive."""

    def test_passive_behaves_like_an_empty_array(self) -> None:
        """Reductions, arithmetic and assignment with a passive variable.

        Demonstrates:
        - ``zone[name]`` gives a ``PassiveVariable`` that acts as an empty array
        - Reductions give NaN, 0.0, False or True without a warning
        - Arithmetic and ufuncs propagate the passive variable
        - Comprehensions over zones work with ``np.nanmax``
        - Assigning a passive result creates a passive variable
        """
        ds = _two_zones()
        a, b = ds.zones
        passive = b["q"]
        assert isinstance(passive, PassiveVariable) and isinstance(a["q"], Located)
        assert passive.shape == (0,) and passive.size == 0 and len(passive) == 0
        assert np.asarray(passive).size == 0 and list(passive) == []
        assert "ds.zones[1]['q']" in repr(passive)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.isnan(passive.max()) and np.isnan(passive.mean())
            assert passive.sum() == 0.0 and not passive.any() and passive.all()
            assert isinstance(passive * 2 + 1, PassiveVariable)
            assert isinstance(np.sqrt(passive), PassiveVariable)
            assert isinstance(a["x"] + passive, PassiveVariable)
            assert isinstance(passive > 0, PassiveVariable)
            assert passive.copy() is passive and passive[0] is passive
            assert np.nanmax([z["q"].max() for z in ds.zones]) == 30.0

        # A new variable computed from a passive input is passive there
        b["r"] = b["x"] + passive
        assert b.variables["r"].is_passive()
        with pytest.raises(ValueError, match="set_passive"):
            b["x"] = passive

    def test_only_set_passive_drops_data(self, ext: str, output_path: Callable) -> None:
        """``None`` is rejected and ``set_passive`` works on variable, zone, dataset.

        Demonstrates:
        - ``None`` as a value raises ``TypeError`` pointing at ``set_passive``
        - ``Variable``, ``Zone`` and ``Dataset`` ``set_passive``
        - Zones that share the data keep it, a passive variable stays as it is
        - A variable passive in every zone is written and read without warning
        """
        ds = _two_zones()
        a, b = ds.zones
        b["q"] = a["q"]  # share
        for attempt in (
            lambda: a.__setitem__("q", None),
            lambda: setattr(a.variables["q"], "values", None),
            lambda: a.variables["q"].set_values(None),
            lambda: Dataset.from_dict({"p": None}),
        ):
            with pytest.raises(TypeError, match="set_passive"):
                attempt()
        assert a["q"][1] == 10.0

        a.variables["q"].set_passive()
        assert a.variables["q"].is_passive() and b["q"][1] == 10.0
        a.variables["q"].set_passive()  # already passive
        b.set_passive(["q"])
        assert b.variables["q"].is_passive()

        ds.zones[0]["w"] = 1.0
        ds.zones[1]["w"] = 2.0
        ds.set_passive(["w"], zones=[0])
        assert a.variables["w"].is_passive() and not b.variables["w"].is_passive()

        ds.set_passive(["w", "q"])
        path = output_path(f"passive.{ext}")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ds.write(path, variables=["x", "q"])
            back = Dataset(path)
        assert back.variable_names == ["x", "q"]
        assert all(z.variables["q"].is_passive() for z in back.zones)

        # A zone without data of its own is not written unless asked
        ds.zones[1]["x"].view(np.ndarray)  # still has data
        ds.set_passive("x", zones=[1])
        with pytest.raises(ValueError, match="skip_empty_zones"):
            ds.write(path, variables=["x"])
        with pytest.warns(tecio.EmptyZoneWarning):
            ds.write(path, variables=["x"], skip_empty_zones=True)
        assert Dataset(path).num_zones == 1


# ======================================================================================
# Located arrays and assignment
# ======================================================================================


class TestLocated:
    """Arrays that carry their value location, and the rules for assigning."""

    def test_located_arrays(self) -> None:
        """Arithmetic keeps the location, mixing locations raises.

        Demonstrates:
        - ``zone[name]`` is an ndarray subclass that shares memory
        - Slices, masks and reductions give plain arrays and scalars
        - Mixed locations raise with a hint to convert
        """
        ds = Dataset()
        zone = ds.create_ordered_zone(
            title="z",
            dimensions=(4, 3),
            data={"n": np.ones((4, 3)), "c": np.arange(6.0).reshape(3, 2)},
        )
        n, c = zone["n"], zone["c"]
        assert n.location is ValueLocation.NODAL
        assert c.location is ValueLocation.CELL_CENTERED
        assert np.shares_memory(n, zone.get_array("n"))
        assert (n * 2 + 1).location is ValueLocation.NODAL
        assert np.sqrt(c).location is ValueLocation.CELL_CENTERED
        assert not isinstance(n[1:], Located)
        assert (n > 0).location is ValueLocation.NODAL  # a mask keeps it
        assert not isinstance(n[n > 0], Located) and not isinstance(n.sum(), np.ndarray)
        with pytest.raises(ValueError, match="as_nodal"):
            n + c

    def test_assignment_rules(self) -> None:
        """Scalars, dtypes, locations and shapes on assignment.

        Demonstrates:
        - A scalar fills the zone: float32, nodal, or the location it already has
        - ``add_variable(location="cell")`` states the location
        - Arrays keep their dtype, ``add_variable(dtype=)`` sets one
        - A wrong shape lists the valid shapes, grid variables stay nodal
        """
        ds = Dataset()
        zone = ds.create_ordered_zone(
            title="z",
            dimensions=(4, 3),
            data={"x": np.zeros((4, 3)), "y": np.ones((4, 3))},
        )
        zone["k"] = 2.5
        assert zone["k"].dtype == np.float32 and zone["k"].shape == (4, 3)
        assert zone["k"].location is ValueLocation.NODAL
        zone.add_variable("c", 1, location="cell")
        assert zone["c"].location is ValueLocation.CELL_CENTERED
        assert zone["c"].shape == (3, 2)
        zone["c"] = 7  # keeps the location it has
        assert (
            zone["c"].location is ValueLocation.CELL_CENTERED and zone["c"][0, 0] == 7
        )
        zone["d"] = np.zeros((4, 3), dtype=np.float64)
        zone["i"] = np.arange(12, dtype=np.int16).reshape(4, 3)
        assert zone["d"].dtype == np.float64 and zone["i"].dtype == np.int16
        zone.add_variable("m", 3, dtype="int32")
        assert zone["m"].dtype == np.int32 and zone["m"][0, 0] == 3

        with pytest.raises(ValueError, match="Valid shapes"):
            zone["bad"] = np.zeros((5, 5))
        ds.set_grid("x", "y")
        with pytest.raises(ValueError, match="Grid variable"):
            zone["x"] = zone["c"]
        with pytest.raises(ValueError, match="as_nodal"):
            zone.add_variable("q", zone["c"], location="nodal")

        # A located array brings its location and replaces it in this zone only
        other = ds.create_ordered_zone(
            title="w",
            dimensions=(4, 3),
            data={"x": np.zeros((4, 3)), "y": np.ones((4, 3))},
        )
        other.add_variable("c", np.zeros((3, 2)), location="cell")
        zone["c"] = zone["c"].as_nodal()
        assert zone["c"].location is ValueLocation.NODAL
        assert other["c"].location is ValueLocation.CELL_CENTERED

    def test_conversion_on_every_topology(self) -> None:
        """``as_nodal`` and ``as_cell_centered`` keep a constant field constant.

        Demonstrates:
        - Ordered 1D and 2D zones, with the exact means of the neighbors
        - Classic FE, FEMIXED and poly zones
        - ``float32`` stays ``float32`` and integers become ``float64``
        - ``inverse_distance`` needs the grid, and agrees on constants
        """
        ds = Dataset()
        line = ds.create_ordered_zone(
            title="line", dimensions=(4,), data={"x": np.arange(4.0)}
        )
        line.add_variable("c", np.array([0.0, 3.0, 6.0]), location="cell")
        np.testing.assert_allclose(line["c"].as_nodal(), [0.0, 1.5, 4.5, 6.0])
        np.testing.assert_allclose(line["x"].as_cell_centered(), [0.5, 1.5, 2.5])

        plate = ds.create_ordered_zone(
            title="plate",
            dimensions=(3, 3),
            data={"u": np.arange(9.0).reshape(3, 3), "x": np.zeros((3, 3))},
        )
        cells = plate["u"].as_cell_centered()
        assert cells.shape == (2, 2) and cells.location is ValueLocation.CELL_CENTERED
        np.testing.assert_allclose(cells.reshape(2, 2), [[2.0, 3.0], [5.0, 6.0]])
        assert plate["u"].as_cell_centered() is not plate["u"]
        assert plate["u"].as_nodal() is plate["u"] or np.shares_memory(
            plate["u"].as_nodal(), plate["u"]
        )

        x, y, shapes, node_maps = create_femixed_surface()
        fx, fy, ffaces, fleft, fright = create_poly_bconn_fine()
        quads = np.array([[0, 1, 4, 3], [1, 2, 5, 4]])
        zones = {
            "fe": ds.create_fe_zone(
                title="fe",
                zone_type="FEQUADRILATERAL",
                data={"x": x, "y": y},
                node_map=quads,
                num_nodes=6,
            ),
            "mixed": ds.create_femixed_zone(
                title="mixed",
                data={"x": x, "y": y},
                cell_shapes=shapes,
                node_maps=node_maps,
            ),
            "poly": ds.create_poly_zone(
                title="poly",
                zone_type="FEPOLYGON",
                data={"x": fx, "y": fy},
                face_nodes=ffaces,
                face_left_elements=fleft,
                face_right_elements=fright,
            ),
        }
        ds.set_grid("x", "y")
        for name, zone in zones.items():
            one32 = np.full(zone.num_nodes, 5.0, dtype=np.float32)
            zone["k"] = one32
            as_cells = zone["k"].as_cell_centered()
            assert as_cells.location is ValueLocation.CELL_CENTERED, name
            assert (
                as_cells.shape == (zone.num_elements,) and as_cells.dtype == np.float32
            )
            np.testing.assert_allclose(as_cells, 5.0, rtol=1e-6)
            zone.add_variable(
                "m", np.full(zone.num_elements, 3, dtype=np.int64), location="cell"
            )
            for method in ("average", "inverse_distance"):
                nodal = zone["m"].as_nodal(method)
                assert nodal.dtype == np.float64 and nodal.shape == (zone.num_nodes,)
                used = np.isfinite(nodal)
                assert used.sum() > 0
                np.testing.assert_allclose(nodal[used], 3.0, rtol=1e-12)
        # Mixed section: three nodes of the first triangle, node 1 sees 3 cells
        mixed = zones["mixed"]
        mixed.add_variable("h", np.array([0.0, 3.0, 6.0]), location="cell")
        assert mixed["h"].as_nodal()[1] == pytest.approx(np.mean([0.0, 6.0]))
        with pytest.raises(ValueError, match="method"):
            mixed["h"].as_nodal("volume")


# ======================================================================================
# Sharing
# ======================================================================================


class TestSharing:
    """Shared arrays are read-only for the zones that share them."""

    def test_variable_sharing_guards(self) -> None:
        """What happens on changes to shared variable data.

        Demonstrates:
        - ``variable.sharing.source`` and ``.zones``, falsy when not shared
        - Assigning a new array to a sharer warns and branches that zone only
        - ``zone["x"] *= 2`` on a sharer is ``zone["x"] = zone["x"] * 2``
        - Slice assignment on a sharer raises, ``variable.values`` is the raw array
        - In-place changes on the source warn naming the sharers
        - ``branch_sharing`` first avoids every warning
        - Assigning an unsliced located array shares it
        """
        ds = Dataset()
        x = np.linspace(0.0, 3.0, 4)  # the zones store a copy, changes are in place
        a = ds.create_ordered_zone(title="a", dimensions=(4,), data={"x": x.copy()})
        b = ds.create_ordered_zone(title="b", dimensions=(4,), data={"x": a["x"]})
        c = ds.create_ordered_zone(title="c", dimensions=(4,), data={"x": a["x"]})
        sharing = c.variables["x"].sharing
        assert sharing.source is a and list(sharing.zones) == [a, b, c] and sharing
        assert "also zones 1, 2" in repr(a.variables["x"]) or "also" in repr(
            a.variables["x"]
        )
        assert not a.variables["y"].sharing if "y" in a else True

        with pytest.raises(ValueError, match="in place"):
            b["x"][0] = 9.0
        with pytest.raises(ValueError, match="read-only"):
            b["x"].fill(0.0)

        with pytest.warns(SharingWarning, match="no longer shares"):
            b["x"] *= 2
        np.testing.assert_allclose(b["x"], x * 2)
        np.testing.assert_allclose(a["x"], x)
        assert not b.variables["x"].sharing
        assert list(a.variables["x"].sharing.zones) == [a, c]

        with pytest.warns(SharingWarning, match="'c'"):
            a["x"] += 1.0
        np.testing.assert_allclose(c["x"], x + 1.0)

        a.variables["x"].values *= 2  # raw array, no warning
        np.testing.assert_allclose(c["x"], (x + 1.0) * 2)

        ds.branch_sharing("x")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            a["x"] += 1.0
            c["x"] *= 3.0
        assert not a.variables["x"].sharing

        b["x"] = a["x"]  # an unsliced located array stores the array itself
        assert b.variables["x"].sharing.source is a
        b["z"] = a["x"][:]  # a slice is a copy of the idea, not sharing
        assert not b.variables["z"].sharing

    def test_connectivity_sharing_guards(self) -> None:
        """Shared connectivity follows the same rules.

        Demonstrates:
        - ``zone.connectivity_sharing`` and the repr of a zone
        - A sharer's node map is read-only, the source's warns on change
        - Replacing the node map of a sharer branches it
        """
        x = np.array([0.0, 1.0, 0.0, 1.0])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        nodes = np.array([[0, 1, 3, 2]])
        ds = Dataset()
        first = ds.create_fe_zone(
            title="first",
            zone_type="FEQUADRILATERAL",
            data={"x": x, "y": y},
            node_map=nodes,
        )
        second = ds.create_fe_zone(
            title="second",
            zone_type="FEQUADRILATERAL",
            data={"x": x, "y": y},
            node_map=first.node_map,
        )
        assert second.connectivity_sharing.source is first
        assert "shared by 1" in repr(first) and "shared with" in repr(second)
        with pytest.raises(ValueError, match="in place"):
            second.node_map[0, 0] = 2
        with pytest.warns(SharingWarning, match="second"):
            first.node_map[0, 0] = 1
        second.node_map = second.node_map.copy()
        assert not second.connectivity_sharing and not first.connectivity_sharing


# ======================================================================================
# Computed variables
# ======================================================================================


class TestAddVariable:
    """``Dataset.add_variable`` from values or a function."""

    def test_values_and_functions(self, ext: str, output_path: Callable) -> None:
        """Compute variables per zone and write them.

        Demonstrates:
        - ``func(zone)`` per zone, a passive input gives a passive output
        - ``values`` as a number, an array, or one entry per zone
        - ``location`` and ``dtype`` as one value or one per zone
        - ``zones=`` fills only the zones chosen, ``aux=`` sets variable aux data
        - Data is never overwritten, a failure changes nothing
        """
        ds = Dataset()
        x = np.linspace(0.0, 1.0, 5)
        ds.create_ordered_zone(
            title="a", dimensions=(5,), data={"x": x, "u": 3 * x, "v": 4 * x}
        )
        ds.create_ordered_zone(title="b", dimensions=(5,), data={"x": x, "u": 6 * x})

        ds.add_variable(
            "speed", lambda z: np.hypot(z["u"], z["v"]), aux={"Units": "m/s"}
        )
        np.testing.assert_allclose(ds.zones[0]["speed"], 5 * x)
        assert ds.zones[1].variables["speed"].is_passive()  # b has no v
        assert ds.var_auxdata[ds.variable_names.index("speed")]["Units"] == "m/s"

        ds.add_variable("k", 4.0, dtype="float64")
        assert ds.zones[1]["k"].dtype == np.float64 and ds.zones[1]["k"][0] == 4.0
        ds.add_variable("m", [1.0, np.arange(5.0)], dtype=["float32", "float64"])
        assert (
            ds.zones[0]["m"].dtype == np.float32
            and ds.zones[1]["m"].dtype == np.float64
        )

        # Cell values from nodal inputs: the function gets the mean of the nodes
        ds.add_variable("uc", lambda z: z["u"] * 2, location="cell", zones=["a"])
        assert ds.zones[0]["uc"].location is ValueLocation.CELL_CENTERED
        np.testing.assert_allclose(ds.zones[0]["uc"], 2 * (3 * x[:-1] + 3 * x[1:]) / 2)
        assert ds.zones[1].variables["uc"].is_passive()
        ds.add_variable("uc", lambda z: z["u"], location="cell", zones=[1])
        assert not ds.zones[1].variables["uc"].is_passive()

        before = list(ds.variable_names)
        with pytest.raises(ValueError, match="does not overwrite"):
            ds.add_variable("k", 1.0)
        with pytest.raises(KeyError):
            ds.add_variable("new", lambda z: z["nope"])
        with pytest.raises(ValueError, match="not both"):
            ds.add_variable("both", 1.0, lambda z: z["x"])
        assert list(ds.variable_names) == before and "new" not in ds.variable_names
        assert np.all(ds.zones[1]["k"] == 4.0)

        path = output_path(f"computed.{ext}")
        ds.write(path, grid=False)
        back = Dataset(path)
        assert back.variable_names == ds.variable_names
        np.testing.assert_allclose(back.zones[0]["speed"].ravel(), 5 * x, rtol=1e-6)
        assert back.zones[1].variables["speed"].is_passive()

    def test_divide_by_zero(self) -> None:
        """Clamp divisions by zero where asked.

        Demonstrates:
        - ``ignore_divide_by_zero`` of ``add_variable`` and the context manager
        - 0/0 is 0, N/0 is the signed maximum, NaN stays NaN
        - The limit is that of the output type
        - Outside the context a division behaves as NumPy does
        """
        ds = Dataset()
        num = np.array([1.0, -1.0, 0.0, np.nan, 2.0], dtype=np.float32)
        den = np.array([0.0, 0.0, 0.0, 0.0, 2.0], dtype=np.float32)
        zone = ds.create_ordered_zone(
            title="z", dimensions=(5,), data={"n": num, "d": den}
        )
        big = np.finfo(np.float32).max
        ds.add_variable("r", lambda z: z["n"] / z["d"], ignore_divide_by_zero=True)
        got = zone["r"]
        assert got[0] == big and got[1] == -big and got[2] == 0.0
        assert np.isnan(got[3]) and got[4] == 1.0 and got.dtype == np.float32

        with tecio.ignore_divide_by_zero():
            inside = zone["n"] / zone["d"]
        np.testing.assert_array_equal(inside[:3], got[:3])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(RuntimeWarning):
                _ = zone["n"] / zone["d"]

        # Computed in float64 but stored as float32, the limit is the float32 one
        ds.add_variable(
            "wide",
            lambda z: z["n"].astype(np.float64) / z["d"],
            dtype="float32",
            ignore_divide_by_zero=True,
        )
        assert np.isfinite(zone["wide"][0]) and zone["wide"][0] == big


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
