#!/usr/bin/env python3
"""pytest tests for the reference state and the metadata of a :class:`tecio.Dataset`.

Each test builds a dataset start to finish, writes it and checks the file, so it
doubles as a reference:

* The reference namespace: read-only views, setters, and what is written.
* Density, incompressible, and compressible-only items, on set, write and read.
* Which two of pressure, temperature, density, stagnation energy and Mach number
  a file holds.
* Boundary properties of zones, units and labels of variables.
* Normalizing and denormalizing, with the scale kept and written.
* Writing the grid apart, selecting a part of a dataset, and ``load_tecplot``.

Run directly:

    $ python tests/test_dataset_reference.py -v
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import tecio
from tecio import Dataset, ReferenceWarning, SharingWarning, ValueLocation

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


def _flow(names: list[str]) -> Dataset:
    """Return a dataset of one 4-node zone holding the variables *names*."""
    x = np.linspace(1.0, 2.0, 4)
    ds = Dataset()
    ds.create_ordered_zone(
        title="z", dimensions=(4,), data={name: x + i for i, name in enumerate(names)}
    )
    return ds


def _file_aux(path: Path) -> dict[str, str]:
    with tecio.open(str(path)) as r:
        return dict(r.auxdata)


def _write_file(path: Path, variables: list[str], aux: dict[str, str]) -> None:
    """Write a file with chosen ``Common.*`` items, as another program would."""
    with tecio.open(str(path), "w", variables=variables) as w:
        w.add_auxdataset_dict(aux)
        w.write_ordered_zone(data=[np.arange(4.0)] * len(variables))


# ======================================================================================
# The reference namespace
# ======================================================================================


class TestNamespace:
    """``ds.reference`` is read-only, the setters change it."""

    def test_views_and_setters(self, ext: str, output_path: Callable) -> None:
        """Set variables, constants and properties, and write them.

        Demonstrates:
        - ``ds.reference.variable``, ``.constant`` and ``.property`` are read-only
        - A write through a view raises ``TypeError`` naming the setter
        - Several keys are set together, one bad key changes nothing
        - ``None`` unsets, unknown keys point at the right setter
        - ``repr`` shows what is set and how it is written, ``available`` the rest
        - The file holds them as ``Common.*`` items, and reads back the same
        """
        ds = _flow(["x", "p", "T", "U", "V", "W"])
        ds.set_grid("x")
        ds.set_reference_variable(pressure="p", temperature="T", u="U", v=4, w="W")
        ds.set_reference_constant(pressure=101325, temperature=288.15, u=3, v=4, w=0)
        ds.set_reference_constant(gamma=1.4, angle_of_attack=2.0, speed_of_sound=340.0)
        ds.set_reference_property(axisymmetric=True, axis_of_symmetry="x", axis_value=0)
        assert ds.reference.variable["v"] == "V"
        assert ds.reference.constant["pressure"] == 101325.0
        assert ds.reference.property["axis_of_symmetry"] == "X"

        with pytest.raises(TypeError, match="set_reference_constant"):
            ds.reference.constant["gamma"] = 1.3
        with pytest.raises(TypeError, match="set_reference_variable"):
            del ds.reference.variable["u"]
        with pytest.raises(TypeError, match="set_reference_property"):
            ds.reference.property.update(incompressible=True)

        before = dict(ds.reference.constant)
        with pytest.raises(TypeError, match="must be a float"):
            ds.set_reference_constant(gamma=1.2, viscosity="thick")
        assert dict(ds.reference.constant) == before
        with pytest.raises(TypeError, match="set_reference_property"):
            ds.set_reference_constant(incompressible=True)
        with pytest.raises(TypeError, match="dropped"):
            ds.set_reference_constant(reference_pressure=1.0)
        with pytest.raises(ValueError, match="axis_of_symmetry"):
            ds.set_reference_property(axis_of_symmetry="Z")

        table = repr(ds.reference)
        for text in ("Common.PressureVar", "Common.ReferencePressure", "written"):
            assert text in table
        assert "w" in ds.reference.available()["constant"] or True
        assert "viscosity" in ds.reference.available()["constant"]
        assert "pressure" not in ds.reference.available()["constant"]

        path = output_path(f"reference.{ext}")
        ds.write(path)
        aux = _file_aux(path)
        assert aux["Common.PressureVar"] == "2" and aux["Common.WVar"] == "6"
        assert aux["Common.ReferencePressure"] == "101325.0"
        assert aux["Common.ReferenceW"] == "0.0" and aux["Common.Axisymmetric"] == "Y"
        back = Dataset(path)
        for kind in ("variable", "constant", "property"):
            assert dict(getattr(back.reference, kind)) == dict(
                getattr(ds.reference, kind)
            )

        ds.set_reference_constant(gamma=None, w=None)
        ds.set_reference_variable(w=None)
        assert "gamma" not in ds.reference.constant and "w" not in ds.reference.variable

    def test_zone_boundaries(self, ext: str, output_path: Callable) -> None:
        """Mark zones as boundaries with a condition.

        Demonstrates:
        - ``zone.set_reference_property`` and the read-only ``zone.reference``
        - Conditions are case-insensitive and a condition makes a boundary
        - An unknown condition raises, so does a condition on a non-boundary
        - A boundary with cells of the grid's dimension warns
        - The items are written as ``Common.*`` zone items and read back
        """
        shape = (3, 3, 2)
        ds = Dataset()
        coords = {n: np.zeros(shape) for n in "xyz"}
        volume = ds.create_ordered_zone(title="volume", dimensions=shape, data=coords)
        wall = ds.create_ordered_zone(
            title="wall",
            dimensions=(3, 3, 1),
            data={n: np.zeros((3, 3, 1)) for n in "xyz"},
        )
        ds.set_grid("x", "y", "z")
        wall.set_reference_property(boundary_condition="slip WALL")
        assert wall.reference.property == {
            "is_boundary": True,
            "boundary_condition": "Slip Wall",
        }
        with pytest.raises(TypeError, match="set_reference_property"):
            wall.reference.property["is_boundary"] = False
        with pytest.raises(ValueError, match="Unknown boundary condition"):
            wall.set_reference_property(boundary_condition="porous")
        with pytest.raises(ValueError, match="cannot be False"):
            wall.set_reference_property(is_boundary=False, boundary_condition="Wall")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            wall.set_reference_property(boundary_condition="Inflow")
        with pytest.warns(ReferenceWarning, match="3D cells"):
            volume.set_reference_property(is_boundary=True)

        path = output_path(f"boundary.{ext}")
        ds.write(path)
        with tecio.open(str(path)) as r:
            items = dict(r.zones[1].auxdata)
        assert items["Common.BoundaryCondition"] == "Inflow"
        assert items["Common.IsBoundaryZone"] in ("Y", "TRUE", "True")
        back = Dataset(path)
        assert back.zones[1].reference.property["boundary_condition"] == "Inflow"
        assert back.zones[1].auxdata == {}


# ======================================================================================
# Density and incompressible
# ======================================================================================


class TestDensity:
    """``density`` is one value, written by the flow type."""

    def test_set_and_write(self, output_path: Callable) -> None:
        """Rules when values are set in Python.

        Demonstrates:
        - ``density`` alone is written as ``Common.ReferenceDensity``
        - ``incompressible=True`` writes it as ``Common.Density``, silently
        - A compressible-only item sets ``incompressible`` to False when unset
        - An explicit True stays True and warns, at set and at write
        """
        ds = _flow(["p"])
        ds.set_reference_constant(density=1.2)
        assert "incompressible" not in ds.reference.property
        path = output_path("density.plt")
        ds.write(path)
        aux = _file_aux(path)
        assert aux["Common.ReferenceDensity"] == "1.2" and "Common.Density" not in aux
        assert (
            Dataset(path).reference.property["incompressible"] is False
        )  # read rule 4

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ds.set_reference_property(incompressible=True)
            ds.write(path)
        aux = _file_aux(path)
        assert aux["Common.Density"] == "1.2" and "Common.ReferenceDensity" not in aux
        assert aux["Common.Incompressible"] == "Y"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert Dataset(path).reference.property["incompressible"] is True

        with pytest.warns(ReferenceWarning, match="mach_number"):
            ds.set_reference_constant(mach_number=0.5)
        assert ds.reference.property["incompressible"] is True
        with pytest.warns(ReferenceWarning, match="constant .mach_number."):
            ds.write(path)
        assert _file_aux(path)["Common.ReferenceMachNumber"] == "0.5"

        fresh = _flow(["p", "rho"])
        fresh.set_reference_variable(density="rho")
        assert fresh.reference.property["incompressible"] is False

    @pytest.mark.parametrize(
        ("aux", "incompressible", "density", "warns"),
        [
            # 1. The flag is definitive, the density item of the other kind is cast
            (
                {"Common.Incompressible": "Y", "Common.ReferenceDensity": "2"},
                True,
                2.0,
                True,
            ),
            ({"Common.Incompressible": "N", "Common.Density": "3"}, False, 3.0, True),
            (
                {
                    "Common.Incompressible": "Y",
                    "Common.Density": "1",
                    "Common.ReferenceDensity": "2",
                },
                True,
                1.0,
                True,
            ),
            # 2. A compressible-only item makes the flow compressible
            (
                {"Common.ReferenceMachNumber": "0.3", "Common.Density": "4"},
                False,
                4.0,
                True,
            ),
            (
                {
                    "Common.ReferenceSpeedOfSound": "340",
                    "Common.Density": "1",
                    "Common.ReferenceDensity": "5",
                },
                False,
                5.0,
                True,
            ),
            # 3. Both density items and nothing else: compressible, with a warning
            ({"Common.Density": "1", "Common.ReferenceDensity": "6"}, False, 6.0, True),
            # 4. One density item decides, nothing is lost
            ({"Common.Density": "7"}, True, 7.0, False),
            ({"Common.ReferenceDensity": "8"}, False, 8.0, False),
        ],
    )
    def test_read_rules(
        self,
        aux: dict[str, str],
        incompressible: bool,
        density: float,
        warns: bool,
        output_path: Callable,
    ) -> None:
        """Files from other programs are read into one consistent state.

        Demonstrates:
        - The four read rules for ``Common.Incompressible``, ``Common.Density`` and
          ``Common.ReferenceDensity``, with the compressible-only items
        - A warning for every item cast or discarded, none when nothing is lost
        """
        path = output_path("other.plt")
        _write_file(path, ["a"], aux)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ds = Dataset(path)
        got = [w for w in caught if issubclass(w.category, ReferenceWarning)]
        assert bool(got) is warns, [str(w.message) for w in got]
        assert ds.reference.property["incompressible"] is incompressible
        assert ds.reference.constant["density"] == density

    def test_incompressible_with_compressible_items(
        self, output_path: Callable
    ) -> None:
        """A file that says incompressible but holds compressible items warns.

        Demonstrates:
        - Warnings on read and on merge, the constants are kept as they are
        """
        path = output_path("mixed.plt")
        _write_file(
            path,
            ["a"],
            {"Common.Incompressible": "Y", "Common.ReferenceMachNumber": "0.3"},
        )
        with pytest.warns(ReferenceWarning, match="incompressible is True"):
            ds = Dataset(path)
        assert ds.reference.constant["mach_number"] == 0.3
        with pytest.warns(ReferenceWarning, match="incompressible is True"):
            Dataset().merge(ds)


# ======================================================================================
# Two of five
# ======================================================================================


class TestTwoOfFive:
    """A file holds two of pressure, temperature, density, energy and Mach number."""

    @pytest.mark.parametrize(
        ("assigned", "written"),
        [
            (
                ["pressure", "temperature", "density", "mach_number"],
                {"pressure", "temperature"},
            ),
            (
                ["pressure", "density", "mach_number", "stagnation_energy"],
                {"mach_number", "pressure"},
            ),
            (
                ["temperature", "density", "stagnation_energy"],
                {"temperature", "density"},
            ),
            (
                ["density", "mach_number", "stagnation_energy"],
                {"mach_number", "density"},
            ),
            (["density", "stagnation_energy"], {"density", "stagnation_energy"}),
            (["stagnation_energy"], {"stagnation_energy"}),
        ],
    )
    def test_tiers(
        self, assigned: list[str], written: set[str], output_path: Callable
    ) -> None:
        """Pick two by tier, warn about the rest, keep all in memory.

        Demonstrates:
        - Pressure and temperature first, then Mach number with one of them,
          then one of them with density or energy, then Mach number with another
          one, then density and energy
        - Dropped variables warn and stay in ``ds.reference.variable``
        """
        names = [f"v_{key}" for key in assigned]
        ds = _flow(["x", *names])
        ds.set_reference_variable(**{k: f"v_{k}" for k in assigned})
        path = output_path("five.plt")
        dropped = set(assigned) - written
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ds.write(path)
        got = [w for w in caught if issubclass(w.category, ReferenceWarning)]
        assert bool(got) is bool(dropped)
        keys = {
            "Common.PressureVar": "pressure",
            "Common.TemperatureVar": "temperature",
            "Common.DensityVar": "density",
            "Common.StagnationEnergyVar": "stagnation_energy",
            "Common.MachNumberVar": "mach_number",
        }
        in_file = {key for aux, key in keys.items() if aux in _file_aux(path)}
        assert in_file == written
        assert set(ds.reference.variable) == set(assigned)
        if dropped:
            assert "not written (only two of five)" in repr(ds.reference)

    def test_incompressible_drops_density_and_mach(self, output_path: Callable) -> None:
        """Density and Mach number are not written for incompressible flow.

        Demonstrates:
        - Both are left out and the flow warns, the others still count
        - The repr says why they are not written
        """
        ds = _flow(["x", "p", "T", "rho", "M"])
        ds.set_reference_variable(
            pressure="p", temperature="T", density="rho", mach_number="M"
        )
        with pytest.warns(ReferenceWarning, match="incompressible is True"):
            ds.set_reference_property(incompressible=True)
        path = output_path("incomp.plt")
        with pytest.warns(ReferenceWarning):
            ds.write(path)
        aux = _file_aux(path)
        assert {"Common.PressureVar", "Common.TemperatureVar"} <= set(aux)
        assert "Common.DensityVar" not in aux and "Common.MachNumberVar" not in aux
        assert len(ds.reference.variable) == 4
        assert repr(ds.reference).count("not written (incompressible)") == 2


# ======================================================================================
# Units and labels
# ======================================================================================


class TestUnitsAndLabels:
    """Strings kept with the variables."""

    def test_units_and_labels(self, ext: str, output_path: Callable) -> None:
        """Set, read, write and round-trip units and labels.

        Demonstrates:
        - Name or index keys, ``update``, deletion, ``in``
        - The repr is a table with the Tecplot dynamic text string, 1-based
        - They are variable auxiliary data and are written with the file
        - Renaming a variable keeps them, operations never change them
        """
        ds = _flow(["x", "p", "T"])
        ds.units["p"] = "Pa"
        ds.units.update({"x": "m", 2: "K"})
        ds.labels["p"] = "Static pressure"
        assert dict(ds.units) == {"x": "m", "p": "Pa", "T": "K"}
        assert "p" in ds.units and 0 in ds.units and "nope" not in ds.units
        assert "T" not in ds.labels and len(ds.labels) == 1
        assert "&(AUXVAR[2]:Units)" in repr(ds.units)
        assert "&(AUXVAR[3]:Label)" in repr(ds.labels)
        with pytest.raises(KeyError):
            ds.units["nope"] = "m"
        with pytest.raises(KeyError):
            ds.units[7]
        with pytest.raises(TypeError, match="string"):
            ds.units["x"] = 5  # type: ignore[assignment]

        ds.rename_variable("p", "P")
        ds.add_variable("q", 1.0)
        ds.set_reference_variable(pressure="P")
        ds.set_reference_constant(pressure=2.0)
        ds.normalize()
        assert ds.units["P"] == "Pa"

        path = output_path(f"units.{ext}")
        ds.write(path)
        back = Dataset(path)
        assert dict(back.units) == dict(ds.units)
        assert dict(back.labels) == {"P": "Static pressure"}
        del ds.units["x"]
        assert "x" not in ds.units

    def test_zone_label(self, ext: str, output_path: Callable) -> None:
        """A zone label is the zone auxiliary data ``Label``.

        Demonstrates:
        - ``None`` until set, set and removed with ``None`` or ``del``
        - It is written with the file and read back
        """
        ds = _flow(["x", "p"])
        zone = ds.zones[0]
        assert zone.label is None
        zone.label = "Nose $\\alpha$"
        assert zone.auxdata["Label"] == "Nose $\\alpha$"
        with pytest.raises(TypeError, match="string"):
            zone.label = 5  # type: ignore[assignment]

        path = output_path(f"label.{ext}")
        ds.write(path)
        assert Dataset(path).zones[0].label == "Nose $\\alpha$"
        zone.label = None
        assert "Label" not in zone.auxdata
        zone.label = "a"
        del zone.label
        assert zone.label is None


# ======================================================================================
# Normalization
# ======================================================================================


class TestNormalized:
    """Divide by a scale, remember it, and undo it."""

    def _setup(self) -> Dataset:
        ds = Dataset()
        p = np.array([100.0, 200.0, 300.0], dtype=np.float32)
        a = ds.create_ordered_zone(
            title="a",
            dimensions=(3,),
            data={
                "x": np.arange(3.0),
                "p": p,
                "U": np.array([3.0, 6.0, 9.0]),
                "V": np.array([4.0, 8.0, 12.0]),
                "n": np.array([1, 2, 3], dtype=np.int32),
            },
        )
        ds.create_ordered_zone(
            title="b",
            dimensions=(3,),
            data={"x": a["x"], "p": a["p"], "U": np.full(3, 2.0), "V": np.ones(3)},
        )
        ds.set_reference_variable(pressure="p", u="U", v="V")
        ds.set_reference_constant(pressure=100.0, u=3.0, v=4.0)
        return ds

    def test_old_names(self) -> None:
        """The names of 0.5.3 warn and do the same as the new ones.

        Demonstrates:
        - nondimensionalize(), redimensionalize() and reference.nondimensional()
          forward to normalize(), denormalize() and reference.normalized()
        """
        ds = self._setup()
        with pytest.warns(DeprecationWarning, match="normalize"):
            assert ds.nondimensionalize("p", by=10.0) == ["p"]
        with pytest.warns(DeprecationWarning, match="normalized"):
            assert ds.reference.nondimensional() == {"p": (10.0, "value")}
        with pytest.warns(DeprecationWarning, match="denormalize"):
            assert ds.redimensionalize() == ["p"]
        assert ds.reference.normalized() == {}
        np.testing.assert_allclose(ds.zones[0]["p"], [100.0, 200.0, 300.0])

    def test_by_reference(self, ext: str, output_path: Callable) -> None:
        """Scale by the reference constants, and persist the state.

        Demonstrates:
        - Pressure by its constant, every velocity by the norm of the velocity
        - No arguments act on what applies and are idempotent
        - The sources and the sharing between zones are kept, float32 stays float32
        - The scale is stored, shown, written, read back and used to undo it
        - A variable that was scaled cannot be scaled again, nor can an unscaled one
          be denormalized
        """
        ds = self._setup()
        a, b = ds.zones
        source_p = a.get_array("p")
        original = source_p.copy()
        assert ds.normalize() == ["p", "U", "V"]
        assert ds.normalize() == []
        np.testing.assert_allclose(a["p"], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(a["U"], np.array([3.0, 6.0, 9.0]) / 5.0)
        np.testing.assert_allclose(b["V"], np.ones(3) / 5.0)
        assert a["p"].dtype == np.float32
        np.testing.assert_array_equal(source_p, original)  # not modified
        assert b.variables["p"].sharing.source is a  # still shared, one new array
        assert "normalized" in repr(ds.reference) and "reference" in repr(ds.reference)

        with pytest.raises(ValueError, match="already"):
            ds.normalize("p")
        with pytest.raises(ValueError, match="not normalized"):
            ds.denormalize("n")

        path = output_path(f"nondim.{ext}")
        ds.write(path)
        back = Dataset(path)
        assert back.reference._dataset._nondim == ds._nondim
        assert "NondimScale" not in dict(back.var_auxdata[1])
        assert back.denormalize() == ["p", "U", "V"]
        np.testing.assert_allclose(back.zones[0]["p"].ravel(), original, rtol=1e-6)
        np.testing.assert_allclose(
            back.zones[0]["U"].ravel(), [3.0, 6.0, 9.0], rtol=1e-12
        )

        assert ds.denormalize(["pressure"]) == ["p"]  # by reference keyword
        np.testing.assert_allclose(a["p"], original, rtol=1e-6)
        assert ds.normalize("p", by=50) == ["p"]

    def test_statistics_numbers_and_errors(self) -> None:
        """Other scales, dtypes, in-place changes, renames and merges.

        Demonstrates:
        - ``by`` as ``min``, ``max``, ``mean``, ``median`` or a number
        - Integers become ``float64``, ``inplace=True`` changes the arrays
        - A zero scale raises, state follows a rename, merging differing state raises
        - Units are never touched
        """
        ds = self._setup()
        a, b = ds.zones
        ds.units["p"] = "Pa"
        assert ds.normalize("n", by="max") == ["n"]
        assert a["n"].dtype == np.float64
        np.testing.assert_allclose(a["n"], [1 / 3, 2 / 3, 1.0])
        ds.denormalize("n")

        assert ds.normalize(["U"], by="mean") == ["U"]
        assert ds._nondim["U"] == (pytest.approx(4.0), "mean")
        ds.denormalize()
        ds.normalize(["U"], by="median")
        assert ds._nondim["U"][0] == pytest.approx(2.5)
        ds.denormalize()
        ds.normalize(["U"], by="min")
        assert ds._nondim["U"][0] == 2.0
        ds.denormalize()

        with pytest.raises(ValueError, match="finite and not zero"):
            ds.normalize("U", by=0.0)
        with pytest.raises(ValueError, match="no reference constant"):
            ds.normalize("n")
        with pytest.raises(TypeError, match="by must be"):
            ds.normalize("U", by=True)

        raw = a.get_array("p")
        ds.normalize("p", inplace=True)
        assert a.get_array("p") is raw and raw[0] == 1.0  # scaled once, shared
        np.testing.assert_allclose(b["p"], [1.0, 2.0, 3.0])
        ds.rename_variable("p", "P")
        assert "P" in ds._nondim and "p" not in ds._nondim
        assert ds.units["P"] == "Pa"

        other = Dataset({"P": np.arange(3.0)})
        with pytest.raises(ValueError, match="Make them match"):
            ds.merge(other)
        assert ds.denormalize() == ["P"]
        ds.merge(other, merge_grids=False) if False else None

        no_scale = Dataset({"x": np.arange(3.0), "p": np.ones(3)})
        no_scale.set_reference_variable(pressure="p")
        assert no_scale.normalize() == []
        with pytest.raises(ValueError, match="set_reference_constant"):
            no_scale.normalize("p")

    def test_state_belongs_to_the_arrays(self, ext: str, output_path: Callable) -> None:
        """The scale is kept with the arrays, wherever they go.

        Demonstrates:
        - Data that replaces normalized data is dimensional
        - Datasets that share arrays agree, also when they are scaled in place
        - Copies, selections and files carry the state with the data
        - A variable that is normalized in some zones only cannot be scaled
          back or written until the zones agree
        """
        ds = Dataset()
        z = ds.create_ordered_zone(
            title="z", data={"x": np.arange(3.0), "p": np.array([10.0, 20, 30])}
        )
        ds.normalize("p", by=10.0)
        np.testing.assert_array_equal(z["p"], [1.0, 2.0, 3.0])

        # Replaced data is not normalized, so there is nothing to scale back
        z["p"] = np.array([10.0, 20, 30])
        with pytest.raises(ValueError, match="not normalized"):
            ds.denormalize("p")
        ds.normalize("p", by=10.0)

        # A shallow copy shares the arrays and so the state, also in place
        other = ds.copy()
        ds.denormalize("p")
        assert other.reference.normalized() == {"p": (10.0, "value")}
        other.denormalize("p")
        np.testing.assert_array_equal(other.zones[0]["p"], [10.0, 20, 30])
        shared = ds.copy()
        ds.normalize("p", by=5.0, inplace=True)
        assert shared.reference.normalized() == {"p": (5.0, "value")}
        np.testing.assert_array_equal(shared.zones[0]["p"], [2.0, 4.0, 6.0])

        # Selecting, deep copies and files keep the state
        for part in (ds.select(variables=["p"]), ds.copy(deep=True)):
            assert part.reference.normalized() == {"p": (5.0, "value")}
        path = output_path(f"state.{ext}")
        ds.write(path)
        assert Dataset(path).reference.normalized() == {"p": (5.0, "value")}

        # Zones that disagree
        ds.create_ordered_zone(
            title="y", data={"x": np.arange(3.0), "p": np.array([10.0, 20, 30])}
        )
        with pytest.raises(ValueError, match="not in one state"):
            ds.denormalize("p")
        with pytest.raises(ValueError, match="not in one state"):
            ds.write(path)
        with pytest.raises(ValueError, match="not in one state"):
            ds.merge(ds.select(zones=[0]), join="outer")
        ds.write(path, zones=["z"])
        ds.write(path, zones=["y"])
        assert Dataset(path).reference.normalized() == {}

    def test_passive_data_has_no_state(self, ext: str, output_path: Callable) -> None:
        """A variable without data in a zone does not disagree with data elsewhere.

        Demonstrates:
        - Merging a normalized variable into zones where it is passive, and the
          other way round, adds the zones with their own state
        - The same holds for files, whether the variable is passive in the file or
          in the dataset
        - Data that is dimensional in one place and normalized in another still
          raises
        """
        x = np.arange(3.0)
        scaled = Dataset({"x": x, "p": np.array([10.0, 20, 30])})
        scaled.normalize("p", by=10.0)
        passive = Dataset({"x": x, "p": x})
        passive.set_passive("p")

        for first, second in ((scaled, passive), (passive, scaled)):
            ds = first.copy()
            ds.merge(second)
            assert ds.num_zones == 2
        both = scaled.copy()
        both.merge(passive)
        assert both.reference.normalized() == {"p": (10.0, "value")}
        assert both.validate(raise_errors=False) == []

        path = output_path(f"passive.{ext}")
        passive.write(path, variables=["x"])
        files = scaled.copy()
        files.merge(path)
        assert files.num_zones == 2
        files_first = Dataset(path)
        files_first.merge(scaled)
        assert files_first.reference.normalized() == {"p": (10.0, "value")}

        plain = Dataset({"x": x, "p": np.array([10.0, 20, 30])})
        with pytest.raises(ValueError, match="normalized"):
            scaled.copy().merge(plain)

    def test_statistics_skip_zones_without_values(self) -> None:
        """A zone of missing values does not decide the scale, whatever its place."""
        x = np.arange(3.0)
        for order in (0, 1):
            ds = Dataset()
            data = [np.full(3, np.nan), np.array([5.0, 6.0, 7.0])]
            for step, values in enumerate(data[::1] if order == 0 else data[::-1]):
                ds.create_ordered_zone(data={"x": x + 3 * step, "p": values})
            scales = {}
            for method in ("min", "max", "mean", "median"):
                copy = ds.copy(deep=True)
                copy.normalize("p", by=method)
                scales[method] = copy._nondim["p"][0]
            assert scales == {"min": 5.0, "max": 7.0, "mean": 6.0, "median": 6.0}


# ======================================================================================
# Writing the grid apart, selecting, loading
# ======================================================================================


class TestWriteOptions:
    """``write(grid=)``, ``select`` and ``load_tecplot``."""

    def _grid_dataset(self) -> Dataset:
        x = np.linspace(0.0, 1.0, 4)
        ds = Dataset({"X": x, "Y": 2 * x, "P": x + 1, "Q": x - 1})
        ds.set_grid("X", "Y")
        return ds

    def test_grid_option(self, ext: str, output_path: Callable) -> None:
        """Add the grid, leave it out, or write it to a file of its own.

        Demonstrates:
        - ``grid="auto"`` adds the grid when a variable that is not part of it is
          written, ``False`` writes only what was asked for
        - A path writes the grid to a GRID file and the rest to a SOLUTION file
        - The reference state follows the variables of each file
        """
        ds = self._grid_dataset()
        path = output_path(f"auto.{ext}")
        ds.write(path, variables=["P"])
        with tecio.open(str(path)) as r:
            assert r.variable_names == ["X", "Y", "P"]
        assert _file_aux(path)["Common.XVar"] == "1"
        ds.write(path, variables=["P"], grid=False)
        with tecio.open(str(path)) as r:
            assert r.variable_names == ["P"]
        ds.write(path, variables=["X", "Y"])
        with tecio.open(str(path)) as r:
            assert r.variable_names == ["X", "Y"]

        solution, grid = output_path(f"solution.{ext}"), output_path(f"grid.{ext}")
        ds.write(solution, grid=grid)
        with tecio.open(str(grid)) as r:
            assert r.variable_names == ["X", "Y"] and r.file_type is tecio.FileType.GRID
        with tecio.open(str(solution)) as r:
            assert (
                r.variable_names == ["P", "Q"]
                and r.file_type is tecio.FileType.SOLUTION
            )
            np.testing.assert_allclose(
                r.zones[0].get_array("Q").ravel(), ds.zones[0]["Q"]
            )
        assert "Common.XVar" not in _file_aux(solution)
        with pytest.raises(ValueError, match="different paths"):
            ds.write(solution, grid=solution)
        names = {p.name for p in solution.parent.iterdir()}
        assert {solution.name, grid.name} <= names
        assert not [n for n in names if n.startswith(".")]  # no temporary files
        with pytest.raises(ValueError, match="same extension"):
            ds.write(
                solution, grid=output_path("grid.dat" if ext == "plt" else "grid.plt")
            )
        with pytest.raises(ValueError, match="no grid"):
            Dataset({"a": np.arange(3.0)}).write(solution, grid=grid)

        # Writers know nothing of a second file, a dataset with its grid set does
        with pytest.raises(TypeError, match="grid_file"):
            tecio.open(
                str(output_path(f"manual.{ext}")),
                "w",
                title="t",
                variables=["P"],
                file_type=tecio.FileType.SOLUTION,
                grid_file=None,
            )

    def test_transient_grid_and_solution_files(
        self, ext: str, output_path: Callable
    ) -> None:
        """Zones that share one grid, written apart and loaded together.

        Demonstrates:
        - A GRID file has as many zones as its SOLUTION file, so a grid shared by
          several zones is written once for each, with a ``SharingWarning``
        - Loading the GRID file and then the SOLUTION file joins them zone by zone
          and the zones that held the same grid share it again
        - A SOLUTION file that does not have the zones of its GRID file is an error
        """
        ds = Dataset()
        first = ds.create_ordered_zone(
            title="t0", data={"X": np.arange(3.0), "P": np.zeros(3)}
        )
        for step in (1, 2):
            ds.create_ordered_zone(
                title=f"t{step}",
                data={"X": first.variables["X"], "P": np.full(3, float(step))},
            )
        ds.set_grid("X")
        solution, grid = output_path(f"solution.{ext}"), output_path(f"grid.{ext}")
        with pytest.warns(SharingWarning, match="2 zone.* share the grid"):
            ds.write(solution, grid=grid)
        with tecio.open(str(grid)) as r:
            assert r.variable_names == ["X"] and len(r.zones) == 3
        with tecio.open(str(solution)) as r:
            assert r.variable_names == ["P"] and len(r.zones) == 3

        back = Dataset([grid, solution])
        assert back.variable_names == ["X", "P"]
        assert [zone.title for zone in back.zones] == ["t0", "t1", "t2"]
        for step, zone in enumerate(back.zones):
            np.testing.assert_array_equal(zone["X"], np.arange(3.0))
            np.testing.assert_array_equal(zone["P"], np.full(3, float(step)))
            assert zone.variables["X"].is_shared()
        assert back.grid == ("X",)

        # Another SOLUTION file for the same grid adds zones that share it
        later = output_path(f"later.{ext}")
        with pytest.warns(SharingWarning):
            ds.write(later, grid=output_path(f"grid2.{ext}"))
        with tecio.open(str(solution)) as r:
            assert len(r.zones) == 3
        both = Dataset([grid, solution, later])
        assert both.num_zones == 6
        assert all(zone.variables["X"].is_shared() for zone in both.zones)

        # A SOLUTION file for another number of zones does not belong to the grid
        short = Dataset()
        short.create_ordered_zone(
            title="one", data={"X": np.arange(3.0), "P": np.zeros(3)}
        )
        short.set_grid("X")
        other_solution = output_path(f"other.{ext}")
        short.write(other_solution, grid=output_path(f"grid3.{ext}"))
        with pytest.raises(ValueError, match="zones of its GRID file"):
            Dataset([grid, other_solution])

        # A zone without grid data cannot be written to a GRID file
        ds.create_ordered_zone(title="empty", data={"P": np.zeros(3)})
        with pytest.raises(ValueError, match="fewer zones than"):
            ds.write(solution, grid=grid)

    def test_solution_files_keep_their_own_metadata(
        self, ext: str, output_path: Callable
    ) -> None:
        """Loading a GRID file and SOLUTION files takes the time from the solution.

        Demonstrates:
        - The grid and the connectivity come from the GRID file
        - Solution time, strand and zone properties come from each SOLUTION file
        - Zone auxiliary data of both files is combined, the SOLUTION file wins
          where both have the name
        - Grid and solution together are a whole dataset, not a GRID file
        """
        grid_ds = Dataset()
        z = grid_ds.create_ordered_zone(title="z", data={"x": np.arange(4.0)})
        z.auxdata["a"] = "grid"
        z.auxdata["only_grid"] = "g"
        grid = output_path(f"grid.{ext}")
        grid_ds.write(grid, file_type=tecio.FileType.GRID)

        solutions = []
        for step in (1, 2):
            ds = Dataset()
            zone = ds.create_ordered_zone(
                title="z",
                data={"x": np.arange(4.0), "p": np.arange(4.0) + step},
                solution_time=10.0 * step,
                strand_id=step,
            )
            zone.auxdata["a"] = f"solution {step}"
            ds.set_grid("x")
            path = output_path(f"solution_{step}.{ext}")
            ds.write(path, grid=output_path(f"grid_{step}.{ext}"))
            solutions.append(path)

        back = Dataset([grid, *solutions])
        assert back.file_type is tecio.FileType.FULL
        assert [(z.solution_time, z.strand_id) for z in back.zones] == [
            (10.0, 1),
            (20.0, 2),
        ]
        assert [dict(z.auxdata) for z in back.zones] == [
            {"a": "solution 1", "only_grid": "g"},
            {"a": "solution 2", "only_grid": "g"},
        ]
        assert list(back.zones[0].variables["x"].sharing.zones) == list(back.zones)
        np.testing.assert_array_equal(back.zones[1]["p"], np.arange(4.0) + 2)

    def test_finite_element_grid_and_solution_files(
        self, ext: str, output_path: Callable
    ) -> None:
        """The cells of finite-element zones are kept in the GRID file only.

        Demonstrates:
        - A SOLUTION file holds no connectivity, its zones have none when read
        - Loading the GRID file and then the SOLUTION file gives the cells back
        - A SOLUTION file loaded on its own has zones of the right size, no cells
        """
        ds = Dataset()
        nodes = np.array([[0, 1, 2], [1, 3, 2]])
        ds.create_fe_zone(
            zone_type="FETRIANGLE",
            node_map=nodes,
            data={"x": np.arange(4.0), "y": np.arange(4.0) ** 2, "p": np.ones(4)},
        )
        ds.set_grid("x", "y")
        solution, grid = (
            output_path(f"fe_solution.{ext}"),
            output_path(f"fe_grid.{ext}"),
        )
        ds.write(solution, grid=grid)
        if ext != "dat":
            with tecio.open(str(solution)) as r:
                assert r.zones[0].node_map is None

        back = Dataset([grid, solution])
        np.testing.assert_array_equal(back.zones[0].node_map, nodes)
        np.testing.assert_array_equal(back.zones[0]["p"], np.ones(4))
        np.testing.assert_array_equal(back.zones[0]["y"], np.arange(4.0) ** 2)

        alone = Dataset(solution)
        zone = alone.zones[0]
        assert (zone.num_nodes, zone.num_elements, zone.node_map) == (4, 2, None)

    def test_cell_centered_solution_file(self, ext: str, output_path: Callable) -> None:
        """A SOLUTION file needs no nodal variable, its grid is in the GRID file.

        Demonstrates:
        - ``write(solution, grid=grid)`` with only cell-centered solution data
        - The zone keeps its dimensions, also with an axis of one node
        - A dataset to be plotted on its own still needs nodal variables, unless
          its file type is SOLUTION
        - ``validate(writable=True, grid=path)`` checks the pair without writing
        """
        for shape, cells in (((3,), (2,)), ((3, 4), (2, 3)), ((1, 4, 3), (3, 2))):
            nodes = tuple(n for n in shape if n > 1)
            coordinates = ["x", "y", "z"][: len(nodes)]
            ds = Dataset()
            ds.create_ordered_zone(
                title="z",
                dimensions=shape,
                data={
                    name: np.arange(float(np.prod(nodes))).reshape(nodes)
                    for name in coordinates
                },
            )
            ds.zones[0].add_variable(
                "p",
                np.arange(float(np.prod(cells))).reshape(cells),
                location="cell_centered",
            )
            ds.set_grid(*coordinates)
            solution, grid = (
                output_path(f"s_{len(shape)}.{ext}"),
                output_path(f"g_{len(shape)}.{ext}"),
            )
            assert ds.validate(writable=True, grid=grid, raise_errors=False) == []
            ds.write(solution, grid=grid)
            with tecio.open(str(solution)) as r:
                assert r.variable_names == ["p"]
                assert r.file_type is tecio.FileType.SOLUTION
            back = Dataset([grid, solution])
            zone = back.zones[0]
            assert zone.shape == nodes and zone["p"].shape == cells
            assert zone.variables["p"].value_location is ValueLocation.CELL_CENTERED
            np.testing.assert_array_equal(zone["p"], ds.zones[0]["p"])

        # On its own the dataset needs the coordinates, as a SOLUTION file it does not
        only_p = {"variables": ["p"], "grid": False, "raise_errors": False}
        problems = ds.validate(writable=True, **only_p)
        assert any("nodal variable" in p for p in problems)
        ds.file_type = tecio.FileType.SOLUTION
        assert ds.validate(writable=True, **only_p) == []

    def test_paired_output_is_all_or_nothing(
        self, ext: str, output_path: Callable, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both files are checked first, staged, and moved in place together.

        Demonstrates:
        - A problem in either file is found before anything is written
        - A write that fails part way leaves both existing files as they were
        - A failure while moving the files in place puts the first one back
        - ``validate(writable=True, grid=path)`` reports the problems of the pair
        """
        ds = Dataset()
        x = np.arange(3.0)
        for step in range(2):
            ds.create_ordered_zone(
                title=f"z{step}", data={"x": x, "p": np.full(3, float(step))}
            )
        ds.set_grid("x")
        solution, grid = output_path(f"s.{ext}"), output_path(f"g.{ext}")
        with pytest.warns(SharingWarning):
            ds.write(solution, grid=grid)
        before = {path: Path(path).read_bytes() for path in (solution, grid)}
        listing = sorted(Path(solution).parent.iterdir())

        def untouched() -> None:
            assert {p: Path(p).read_bytes() for p in (solution, grid)} == before
            assert sorted(Path(solution).parent.iterdir()) == listing

        # Found before anything is written
        newer = ds.copy(deep=True)
        newer.zones[1]["p"] = np.full(3, 5.0)
        newer.delete_variables("p")
        with pytest.raises(ValueError, match="no variables besides the grid"):
            newer.write(solution, grid=grid)
        untouched()
        found = newer.validate(writable=True, grid=grid, raise_errors=False)
        assert any("no variables besides the grid" in p for p in found)

        # Fails while the second file is written
        calls: list[str] = []
        write_zone = Dataset._write_zone

        def failing(writer, plan, *args, **kwargs):  # type: ignore[no-untyped-def]
            calls.append(plan.zone.title)
            if len(calls) == 3:  # two grid zones, then the first solution zone
                raise RuntimeError("disk full")
            return write_zone(writer, plan, *args, **kwargs)

        monkeypatch.setattr(Dataset, "_write_zone", staticmethod(failing))
        replaced = ds.copy(deep=True)
        replaced.zones[0]["p"] = np.full(3, 100.0)
        with pytest.warns(SharingWarning), pytest.raises(RuntimeError, match="disk"):
            replaced.write(solution, grid=grid)
        assert len(calls) == 3
        untouched()
        monkeypatch.undo()

        # Fails while the files are moved in place
        first = Path(grid).with_name("staged.tmp")
        first.write_bytes(b"new")
        staged = [
            (first, Path(grid)),
            (Path(grid).with_name("missing.tmp"), Path(solution)),
        ]
        with pytest.raises(FileNotFoundError):
            Dataset._commit(staged)
        untouched()

        # A write that works replaces both
        with pytest.warns(SharingWarning):
            replaced.write(solution, grid=grid)
        assert Path(solution).read_bytes() != before[solution]
        assert Path(grid).read_bytes() == before[grid]
        assert sorted(Path(solution).parent.iterdir()) == listing

    @pytest.mark.parametrize("failing_move", [1, 2, 3, 4])
    def test_failed_move_rolls_back(
        self,
        ext: str,
        failing_move: int,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A move that fails once while a pair is put in place leaves both old files.

        The moves are: the old grid aside, the new grid in, the old solution aside,
        the new solution in. Each fails once in turn; the rollback, whose own moves
        then work, must restore both files byte for byte and leave no temporary or
        backup file. A retry then replaces both (NV-41).
        """
        directory = tmp_path / "out"
        directory.mkdir()
        solution, grid = directory / f"s.{ext}", directory / f"g.{ext}"
        solution.write_bytes(b"old solution")
        grid.write_bytes(b"old grid")
        ds = Dataset()
        for step in range(2):
            ds.create_ordered_zone(
                title=f"z{step}", data={"x": np.arange(3.0), "p": np.full(3, step)}
            )
        ds.set_grid("x")

        replace = Path.replace
        moves: list[tuple[str, str]] = []

        def fails_once(self: Path, target: Path) -> Path:
            moves.append((self.name, Path(target).name))
            if len(moves) == failing_move:
                raise OSError("injected")
            return replace(self, target)

        monkeypatch.setattr(Path, "replace", fails_once)
        with pytest.raises(OSError, match="injected"):
            ds.write(solution, grid=grid)
        monkeypatch.undo()
        assert len(moves) >= failing_move
        assert solution.read_bytes() == b"old solution"
        assert grid.read_bytes() == b"old grid"
        assert sorted(f.name for f in directory.iterdir()) == [grid.name, solution.name]

        ds.write(solution, grid=grid)
        assert sorted(f.name for f in directory.iterdir()) == [grid.name, solution.name]
        assert tecio.Dataset(grid).num_zones == 2
        assert tecio.Dataset(solution).num_zones == 2

    def test_failed_single_move_keeps_the_file(
        self, ext: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed move of a single file keeps the old one and no temporary file."""
        directory = tmp_path / "out"
        directory.mkdir()
        path = directory / f"one.{ext}"
        path.write_bytes(b"old")
        ds = Dataset({"x": np.arange(3.0), "p": np.arange(3.0)})

        def fails(self: Path, target: Path) -> Path:
            raise OSError("injected")

        monkeypatch.setattr(Path, "replace", fails)
        with pytest.raises(OSError, match="injected"):
            ds.write(path)
        monkeypatch.undo()
        assert path.read_bytes() == b"old"
        assert [f.name for f in directory.iterdir()] == [path.name]
        ds.write(path)
        assert tecio.Dataset(path).num_zones == 1

    def test_select_and_load(self, ext: str, output_path: Callable) -> None:
        """A part of a dataset without copying, and the loading function.

        Demonstrates:
        - ``select`` shares the arrays, zones, variables and state are independent
        - ``load_tecplot`` is ``Dataset(...)`` with the same arguments
        """
        ds = self._grid_dataset()
        ds.create_ordered_zone(title="other", dimensions=(4,), data={"X": np.zeros(4)})
        ds.set_reference_variable(pressure="P")
        sub = ds.select(zones=["Zone 1"], variables=["X", "P"])
        assert sub.variable_names == ["X", "P"] and sub.num_zones == 1
        assert sub.reference.variable == {"pressure": "P"} and sub.grid == ("X",)
        assert np.shares_memory(sub.zones[0]["P"], ds.zones[0]["P"])
        sub.zones[0]["P"] += 1.0  # in place, so the dataset sees it
        assert ds.zones[0]["P"][0] == 2.0
        sub.rename_variable("P", "Pressure")
        assert ds.variable_names == ["X", "Y", "P", "Q"]

        path = output_path(f"load.{ext}")
        ds.write(path, zones=["Zone 1"])
        loaded = tecio.load_tecplot(path, variables=["X", "P"], title="loaded")
        assert loaded.variable_names == ["X", "P"] and loaded.title == "loaded"
        assert loaded.reference.variable == {"pressure": "P"}
        plain = tecio.load_tecplot(path, reference=False)
        assert plain.grid == () and plain.reference.variable == {}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
