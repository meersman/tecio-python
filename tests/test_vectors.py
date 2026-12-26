"""Tests for vectors and tensors: tecio.Vector, tecio.Tensor and the Dataset groups."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

import tecio
from tecio import ComponentWarning, Dataset, Tensor, ValueLocation, Vector, Zone

FORMATS = [".szplt", ".plt", ".dat"]
RNG = np.random.default_rng(7)


def _random_vector(n: int = 5, dim: int = 3) -> tuple[Vector, np.ndarray]:
    stacked = RNG.normal(size=(n, dim))
    return Vector([stacked[:, i] for i in range(dim)]), stacked


def _random_tensor(n: int = 5, dim: int = 3) -> tuple[Tensor, np.ndarray]:
    stacked = RNG.normal(size=(n, dim, dim))
    return Tensor(stacked), stacked


def _flow(n: int = 4) -> Dataset:
    """One ordered zone with a grid, velocity and a symmetric stress."""
    ds = Dataset()
    data = {name: RNG.normal(size=n) for name in ("x", "y", "z", "u", "v", "w")}
    for name in ("sxx", "syy", "szz", "sxy", "syz", "sxz"):
        data[name] = RNG.normal(size=n)
    data["p"] = RNG.normal(size=n)
    ds.create_ordered_zone(title="a", data=data)
    ds.set_grid(x="x", y="y", z="z")
    ds.set_vector("Velocity", ["u", "v", "w"])
    ds.set_tensor("Stress", ["sxx", "syy", "szz", "sxy", "syz", "sxz"])
    return ds


# --------------------------------------------------------------------------------------
# Vector and Tensor values
# --------------------------------------------------------------------------------------


class TestVector:
    def test_construction_forms(self) -> None:
        a = np.arange(3.0)
        by_seq = Vector([a, a + 1, a + 2])
        by_map = Vector({"z": a + 2, "x": a, "y": a + 1})
        by_stack = Vector(np.column_stack([a, a + 1, a + 2]))
        for v in (by_map, by_stack):
            np.testing.assert_array_equal(v.stack(), by_seq.stack())
        assert by_seq.labels == ("X", "Y", "Z")
        assert by_seq["y"] is by_seq.components[1]
        assert Vector([a, a]).dimension == 2

    @pytest.mark.parametrize("bad", [[np.ones(2)], [np.ones(2)] * 4, {"X": 1, "Z": 2}])
    def test_bad_components(self, bad) -> None:
        with pytest.raises(ValueError, match="component"):
            Vector(bad)

    def test_operations_match_numpy(self) -> None:
        a, sa = _random_vector()
        b, sb = _random_vector()
        np.testing.assert_allclose(a.magnitude(), np.linalg.norm(sa, axis=1))
        np.testing.assert_allclose(a.dot(b), np.einsum("ij,ij->i", sa, sb))
        np.testing.assert_allclose(a.cross(b).stack(), np.cross(sa, sb))
        np.testing.assert_allclose(
            a.normalized().stack(), sa / np.linalg.norm(sa, axis=1)[:, None]
        )
        np.testing.assert_allclose(a.outer(b).stack(), np.einsum("ni,nj->nij", sa, sb))
        np.testing.assert_allclose((a + b).stack(), sa + sb)
        np.testing.assert_allclose((a - b).stack(), sa - sb)
        np.testing.assert_allclose((-a).stack(), -sa)
        np.testing.assert_allclose((2 * a / 4).stack(), sa / 2)
        scale = np.arange(5.0)
        np.testing.assert_allclose((a * scale).stack(), sa * scale[:, None])

    def test_array_on_the_left(self) -> None:
        a, sa = _random_vector()
        scale = np.arange(5.0)
        result = scale * a
        assert isinstance(result, Vector)
        np.testing.assert_allclose(result.stack(), sa * scale[:, None])
        t, st = _random_tensor()
        assert isinstance(scale * t, Tensor)

    def test_constant_direction(self) -> None:
        a, sa = _random_vector()
        np.testing.assert_allclose(a.dot((0, 0, 1)), sa[:, 2])

    def test_2d(self) -> None:
        a, sa = _random_vector(dim=2)
        b, sb = _random_vector(dim=2)
        np.testing.assert_allclose(
            a.cross(b), sa[:, 0] * sb[:, 1] - sa[:, 1] * sb[:, 0]
        )
        r = tecio.rotation_matrix(30)
        np.testing.assert_allclose(a.rotate(r).stack(), sa @ r.T)
        with pytest.raises(ValueError, match="2-D vector cannot"):
            a.dot(_random_vector()[0])

    def test_rotate(self) -> None:
        a, sa = _random_vector()
        r = tecio.rotation_matrix(37, (1, 2, 3))
        np.testing.assert_allclose(a.rotate(r).stack(), sa @ r.T)
        np.testing.assert_allclose(a.rotate(r).magnitude(), a.magnitude())
        with pytest.raises(ValueError, match="3 x 3"):
            a.rotate(np.eye(2))

    def test_normalized_zero(self) -> None:
        v = Vector([np.array([0.0, 3.0]), np.array([0.0, 4.0])])
        np.testing.assert_allclose(v.normalized().stack(), [[0, 0], [0.6, 0.8]])


class TestRotationMatrix:
    @pytest.mark.parametrize(
        ("axis", "expected"),
        [("x", [1, -1, 1]), ("y", [1, 1, -1]), ("z", [-1, 1, 1])],
    )
    def test_axes(self, axis, expected) -> None:
        r = tecio.rotation_matrix(90, axis)
        np.testing.assert_array_equal(r @ [1, 1, 1], expected)

    def test_radians_and_orthogonal(self) -> None:
        r = tecio.rotation_matrix(np.pi / 3, (0, 1, 1), degrees=False)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-15)
        np.testing.assert_allclose(np.linalg.det(r), 1.0)

    @pytest.mark.parametrize("axis", ["w", (0, 0, 0), (1, 2)])
    def test_bad_axis(self, axis) -> None:
        with pytest.raises(ValueError, match="axis"):
            tecio.rotation_matrix(10, axis)


class TestTensor:
    def test_construction_forms(self) -> None:
        t, st = _random_tensor()
        assert not t.symmetric and t.dimension == 3
        by_seq = Tensor([st[:, i, j] for i in range(3) for j in range(3)])
        np.testing.assert_array_equal(by_seq.stack(), st)
        sym = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        assert sym.symmetric and sym["YX"] == sym["XY"] == 4.0
        assert sym["ZX"] == 6.0 and sym[2, 1] == 5.0
        two = Tensor({"xx": 1, "yy": 2, "xy": 3})
        assert two.dimension == 2 and two.symmetric
        with pytest.raises(ValueError, match="3, 4, 6, 9"):
            Tensor([1, 2, 3, 4, 5])
        with pytest.raises(ValueError, match="not a whole tensor"):
            Tensor({"XX": 1, "YY": 2})

    def test_operations_match_numpy(self) -> None:
        t, st = _random_tensor()
        s, ss = _random_tensor()
        v, sv = _random_vector()
        tr = np.trace(st, axis1=1, axis2=2)
        np.testing.assert_allclose(t.trace(), tr)
        np.testing.assert_allclose(t.T.stack(), st.transpose(0, 2, 1))
        np.testing.assert_allclose(t.determinant(), np.linalg.det(st))
        np.testing.assert_allclose(t.dot(v).stack(), np.einsum("nij,nj->ni", st, sv))
        np.testing.assert_allclose(t.dot(s).stack(), st @ ss)
        np.testing.assert_allclose(t.double_dot(s), np.einsum("nij,nij->n", st, ss))
        np.testing.assert_allclose(t.norm(), np.linalg.norm(st, axis=(1, 2)))
        sym = t.symmetric_part()
        assert sym.symmetric
        np.testing.assert_allclose(sym.stack(), (st + st.transpose(0, 2, 1)) / 2)
        np.testing.assert_allclose(
            t.antisymmetric_part().stack(), (st - st.transpose(0, 2, 1)) / 2
        )
        dev = t.deviatoric().stack()
        np.testing.assert_allclose(dev, st - tr[:, None, None] / 3 * np.eye(3))
        i1, i2, i3 = t.invariants()
        square = np.trace(st @ st, axis1=1, axis2=2)
        np.testing.assert_allclose(i2, (tr**2 - square) / 2)
        np.testing.assert_allclose(i3, np.linalg.det(st))
        np.testing.assert_allclose((t + s).stack(), st + ss)
        np.testing.assert_allclose((t - s).stack(), st - ss)
        np.testing.assert_allclose((t * 2).stack(), st * 2)

    def test_rotate(self) -> None:
        t, st = _random_tensor()
        r = tecio.rotation_matrix(25, (1, -1, 2))
        np.testing.assert_allclose(t.rotate(r).stack(), r @ st @ r.T)
        sym = t.symmetric_part()
        rotated = sym.rotate(r)
        assert rotated.symmetric
        np.testing.assert_allclose(rotated.stack(), r @ sym.stack() @ r.T)
        np.testing.assert_allclose(rotated.eigenvalues(), sym.eigenvalues())

    def test_von_mises(self) -> None:
        # Uniaxial stress: von Mises equals the stress
        t = Tensor([np.array([5.0]), 0.0, 0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(t.von_mises(), 5.0)
        # Pure shear: sqrt(3) tau
        t = Tensor([0.0, 0.0, 0.0, np.array([2.0]), 0.0, 0.0])
        np.testing.assert_allclose(t.von_mises(), 2 * np.sqrt(3))
        with pytest.raises(ValueError, match="3-D"):
            Tensor([1.0, 2.0, 3.0]).von_mises()

    def test_eigenvalues_need_symmetry(self) -> None:
        with pytest.raises(ValueError, match="symmetric"):
            _random_tensor()[0].eigenvalues()

    def test_2d(self) -> None:
        t, st = _random_tensor(dim=2)
        v, sv = _random_vector(dim=2)
        np.testing.assert_allclose(t.determinant(), np.linalg.det(st))
        np.testing.assert_allclose(t.dot(v).stack(), np.einsum("nij,nj->ni", st, sv))
        assert len(t.invariants()) == 2
        assert t.symmetric_part().labels == ("XX", "YY", "XY")


# --------------------------------------------------------------------------------------
# Dataset groups
# --------------------------------------------------------------------------------------


class TestDatasetGroups:
    def test_set_and_unset(self) -> None:
        ds = _flow()
        assert ds.vectors == {"Velocity": ("u", "v", "w")}
        assert ds.tensors["Stress"][3] == "sxy"
        aux = ds.get_var_auxdata("v")
        assert dict(aux) == {
            "VectorName": "Velocity",
            "VectorComponent": "Y",
            "VectorSize": "3",
        }
        ds.set_vector("Velocity", None)
        assert ds.vectors == {}
        assert len(ds.get_var_auxdata("v")) == 0
        assert "u" in ds.variable_names

    def test_mapping_and_indices(self) -> None:
        ds = _flow()
        ds.set_vector("Velocity", None)
        ds.set_vector("Velocity", {"y": 4, "x": "u", "z": "w"})
        assert ds.vectors == {"Velocity": ("u", "v", "w")}

    def test_redefine_replaces(self) -> None:
        ds = _flow()
        ds.set_vector("Velocity", ["u", "v"])
        assert ds.vectors == {"Velocity": ("u", "v")}
        assert "VectorName" not in ds.get_var_auxdata("w")

    @pytest.mark.parametrize(
        ("components", "error", "match"),
        [
            (["u", "v", "w", "p"], ValueError, "2, 3 components"),
            (["u", "u"], ValueError, "more than once"),
            (["p", "sxx"], ValueError, "component of tensor 'Stress'"),
            (["u", "nope"], KeyError, "nope"),
            ({"X": "p", "Z": "u"}, ValueError, "not a whole vector"),
            ("p", TypeError, "sequence or a mapping"),
        ],
    )
    def test_bad_definitions(self, components, error, match) -> None:
        ds = _flow()
        with pytest.raises(error, match=match):
            ds.set_vector("Other", components)

    def test_rename_and_reorder(self) -> None:
        ds = _flow()
        ds.rename_variable("v", "vel_y")
        ds.reorder_variables(["w", "u"])
        assert ds.vectors == {"Velocity": ("u", "vel_y", "w")}

    def test_delete_breaks_group(self) -> None:
        ds = _flow()
        ds.delete_variables(["w"])
        assert ds.vectors == {}
        # The others keep their items, a group with a lost component is not 2-D
        assert ds.get_var_auxdata("u")["VectorName"] == "Velocity"

    @pytest.mark.parametrize("suffix", FORMATS)
    def test_round_trip(self, tmp_path: Path, suffix: str) -> None:
        ds = _flow()
        path = tmp_path / f"flow{suffix}"
        ds.write(path)
        back = Dataset(path)
        assert back.vectors == ds.vectors
        assert back.tensors == ds.tensors

    def test_load_subset(self, tmp_path: Path) -> None:
        ds = _flow()
        path = tmp_path / "flow.szplt"
        ds.write(path)
        assert Dataset(path, variables=["x", "y", "z", "u", "v"]).vectors == {}

    def test_subset_write_strips_partial_group(self, tmp_path: Path) -> None:
        ds = _flow()
        path = tmp_path / "part.plt"
        with pytest.warns(ComponentWarning, match="Velocity"):
            ds.write(path, variables=["x", "y", "z", "u", "v", "p"])
        with tecio.open(str(path)) as r:
            assert len(r.get_var_auxdata(r.variable_names.index("u"))) == 0
        # The dataset keeps its vector
        assert ds.vectors == {"Velocity": ("u", "v", "w")}

    def test_whole_write_does_not_warn(self, tmp_path: Path) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ComponentWarning)
            _flow().write(tmp_path / "all.szplt")

    def test_file_without_size_items(self, tmp_path: Path) -> None:
        """Groups written by other tools, without VectorSize, are read by labels."""
        ds = _flow()
        for name in ("u", "v", "w"):
            del ds.get_var_auxdata(name)["VectorSize"]
        assert ds.vectors == {"Velocity": ("u", "v", "w")}

    def test_merge_keeps_groups(self, tmp_path: Path) -> None:
        ds = _flow()
        ds.write(tmp_path / "a.szplt")
        both = Dataset([tmp_path / "a.szplt", tmp_path / "a.szplt"])
        assert both.vectors == ds.vectors


class TestZoneGroups:
    def test_new_group_leaves_other_groups(self) -> None:
        """A failed set_vector changes no data."""
        ds = tecio.Dataset()
        zone = ds.create_ordered_zone(
            title="a", data={n: np.zeros(2) for n in ("V_X", "V_Y", "V_Z")}
        )
        _KEEP.append(ds)
        ds.set_vector("A", ("V_X", "V_Y", "V_Z"))
        with pytest.raises(ValueError, match="component of vector 'A'"):
            zone.set_vector("V", tecio.Vector((np.ones(2), np.ones(2), np.ones(2))))
        np.testing.assert_array_equal(zone.get_array("V_X"), [0, 0])
        assert ds.vectors == {"A": ("V_X", "V_Y", "V_Z")}

    def test_vector_views(self) -> None:
        ds = _flow()
        zone = ds.zones[0]
        vel = zone.vector("Velocity")
        assert vel["X"].base is zone.get_array("u") or np.shares_memory(
            vel["X"], zone.get_array("u")
        )
        zone["speed"] = vel.magnitude()
        np.testing.assert_allclose(
            zone.get_array("speed"), np.linalg.norm(vel.stack(), axis=1)
        )
        with pytest.raises(KeyError, match="No vector 'Nope'"):
            zone.vector("Nope")

    def test_set_existing(self) -> None:
        ds = _flow()
        zone = ds.zones[0]
        vel = zone.vector("Velocity")
        doubled = (vel * 2).stack()
        zone.set_vector("Velocity", vel * 2)
        np.testing.assert_allclose(zone.vector("Velocity").stack(), doubled)
        with pytest.raises(ValueError, match="has 3 components, got 2"):
            zone.set_vector("Velocity", [np.ones(4), np.ones(4)])

    def test_set_new(self) -> None:
        ds = _flow()
        zone = ds.zones[0]
        stress = zone.tensor("Stress")
        zone.set_vector("Traction", stress.dot((0, 0, 1)))
        assert ds.vectors["Traction"] == ("Traction_X", "Traction_Y", "Traction_Z")
        np.testing.assert_allclose(zone.get_array("Traction_Y"), stress["YZ"])
        zone.set_tensor("Rate", stress.deviatoric())
        assert ds.tensors["Rate"][0] == "Rate_XX"
        np.testing.assert_allclose(zone.tensor("Rate").trace(), 0, atol=1e-12)

    def test_passive_component(self) -> None:
        ds = _flow()
        ds.create_ordered_zone(title="b", data={"x": np.ones(4)})
        with pytest.raises(ValueError, match="no data in zone 'b'"):
            ds.zones[1].vector("Velocity")

    def test_cell_centered(self) -> None:
        ds = Dataset()
        cell = {"u": np.ones(4), "v": np.zeros(4)}
        ds.create_ordered_zone(
            title="a",
            dimensions=(3, 3),
            data={"x": np.zeros((3, 3)), **cell},
            locations={"u": "cell", "v": "cell"},
        )
        ds.set_vector("V", ["u", "v"])
        zone = ds.zones[0]
        zone.set_vector("W", zone.vector("V") * 2)
        assert zone.variables["W_X"].value_location is ValueLocation.CELL_CENTERED


def _line() -> tuple[Dataset, Zone]:
    """One 1-D ordered zone of 4 nodes and 3 cells."""
    ds = Dataset()
    zone = ds.create_ordered_zone(title="a", data={"x": np.arange(4.0)})
    return ds, zone


def _square() -> tuple[Dataset, Zone]:
    """A triangle zone with as many nodes as cells, 4."""
    ds = Dataset()
    zone = ds.create_fe_zone(
        title="t",
        zone_type="FETRIANGLE",
        node_map=[[0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3]],
        data={"x": np.array([0.0, 1, 1, 0]), "y": np.array([0.0, 0, 1, 1])},
        locations={"x": "nodal", "y": "nodal"},
    )
    return ds, zone


class TestSetGroupChecks:
    """A set_vector or set_tensor that raises leaves the zone and dataset unchanged."""

    def test_mixed_locations(self) -> None:
        ds, zone = _line()
        with pytest.raises(ValueError, match="different shapes"):
            zone.set_vector("V", [np.ones(4), np.ones(3)])
        assert ds.variable_names == ["x"]
        assert ds.vectors == {}

    def test_component_does_not_fit(self) -> None:
        ds, zone = _line()
        with pytest.raises(ValueError, match="different shapes"):
            zone.set_vector("V", [np.ones(4), np.ones(10)])
        with pytest.raises(ValueError, match="'V_X'.*do not fit"):
            zone.set_vector("V", [np.ones(10), np.ones(10)])
        assert ds.variable_names == ["x"]
        assert ds.vectors == {}

    def test_later_component_fails(self) -> None:
        """The first component fits, the second fails: neither is written."""
        ds, zone = _line()
        with pytest.raises(TypeError, match="numeric"):
            zone.set_vector("V", [np.ones(4), np.array(["a"] * 4)])
        with pytest.raises(TypeError, match="numeric"):
            zone.set_tensor("T", [np.ones(4), np.ones(4), np.array(["a"] * 4)])
        assert ds.variable_names == ["x"]
        assert ds.vectors == ds.tensors == {}

    def test_existing_vector_kept(self) -> None:
        ds, zone = _line()
        zone.set_vector("V", [np.zeros(4), np.zeros(4)])
        with pytest.raises(TypeError, match="numeric"):
            zone.set_vector("V", [np.ones(4), np.array(["a"] * 4)])
        np.testing.assert_array_equal(zone.get_array("V_X"), 0)
        np.testing.assert_array_equal(zone.get_array("V_Y"), 0)

    def test_existing_location_kept(self) -> None:
        ds, zone = _line()
        zone.set_vector("V", [np.zeros(3), np.zeros(3)])
        zone.set_vector("V", [np.ones(3), np.ones(3)])
        assert {v.value_location for v in zone.variables[1:]} == {
            ValueLocation.CELL_CENTERED
        }

    def test_located_mixed(self) -> None:
        """Arrays that fit both locations, located at different ones."""
        ds, zone = _square()
        nodal = zone["x"]
        cell = zone["x"].as_cell_centered()
        assert nodal.shape == cell.shape
        with pytest.raises(ValueError, match="different value locations"):
            zone.set_vector("V", [nodal, cell])
        with pytest.raises(ValueError, match="NODAL but CELL_CENTERED"):
            zone.set_vector("V", {"X": nodal, "Y": np.ones(4)}, location="cell")
        with pytest.raises(ValueError, match="fit both"):
            zone.set_vector("V", [np.ones(4), np.ones(4)])
        assert ds.variable_names == ["x", "y"]

    def test_constant_takes_array_location(self) -> None:
        ds, zone = _line()
        zone.set_vector("V", [zone["x"].as_cell_centered(), np.ones(3), 0])
        assert {zone.variables[n].value_location for n in ("V_X", "V_Y", "V_Z")} == {
            ValueLocation.CELL_CENTERED
        }
        np.testing.assert_array_equal(zone.get_array("V_Z"), 0)
        assert zone.vector("V").dimension == 3

    def test_grid_stays_nodal(self) -> None:
        ds, zone = _line()
        zone["y"] = np.zeros(4)
        ds.set_vector("G", ["x", "y"])
        ds.set_grid(x="x", y="y")
        with pytest.raises(ValueError, match="must stay nodal"):
            zone.set_vector("G", [np.ones(3), np.ones(3)], location="cell")
        np.testing.assert_array_equal(zone.get_array("x"), np.arange(4.0))


class TestDatasetGroupChecks:
    def test_mixed_locations(self) -> None:
        ds = Dataset()
        ds.create_ordered_zone(
            title="a", data={"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(3)}
        )
        with pytest.raises(ValueError, match="zone 'a' has u nodal, v cell_centered"):
            ds.set_vector("V", ["u", "v"])
        with pytest.raises(ValueError, match="one value location"):
            ds.set_tensor("T", ["x", "u", "v"])
        assert ds.vectors == ds.tensors == {}
        assert not ds.get_var_auxdata("u")

    def test_passive_and_per_zone(self) -> None:
        """Locations may differ between zones, and components may be passive."""
        ds = Dataset()
        ds.create_ordered_zone(title="a", data={"x": np.arange(4.0), "u": np.ones(4)})
        ds.create_ordered_zone(
            title="b",
            data={"x": np.arange(4.0), "u": np.ones(3), "v": np.ones(3)},
            locations={"u": "cell", "v": "cell"},
        )
        ds.set_vector("V", ["u", "v"])
        assert ds.vectors == {"V": ("u", "v")}
        assert ds.zones[1].vector("V").dimension == 2


class TestAtomicGroups:
    """Everything is checked against the dataset as it will be, before any change."""

    def test_other_zone_mixed(self) -> None:
        """Registering a new vector fails on zone b: zone a keeps its data."""
        ds = Dataset()
        a = ds.create_ordered_zone(
            title="a",
            data={"x": np.arange(4.0), "V_X": np.zeros(4), "V_Y": np.zeros(4)},
        )
        ds.create_ordered_zone(
            title="b",
            data={"x": np.arange(4.0), "V_X": np.ones(3), "V_Y": np.ones(4)},
            locations={"V_X": "cell"},
        )
        with pytest.raises(ValueError, match="zone 'b' has V_X cell_centered, V_Y"):
            a.set_vector("V", [np.full(4, 2.0), np.full(4, 3.0)])
        with pytest.raises(ValueError, match="zone 'b'"):
            ds.set_vector("V", ["V_X", "V_Y"])
        assert ds.vectors == {}
        np.testing.assert_array_equal(a.get_array("V_X"), 0)
        np.testing.assert_array_equal(a.get_array("V_Y"), 0)

    def test_target_zone_checked_as_planned(self) -> None:
        """The zone being assigned counts with its new location, not its old one."""
        ds = Dataset()
        a = ds.create_ordered_zone(
            title="a",
            data={"x": np.arange(4.0), "V_X": np.zeros(3), "V_Y": np.zeros(4)},
            locations={"V_X": "cell"},
        )
        a.set_vector("V", [np.ones(4), np.ones(4)])
        assert a.variables["V_X"].value_location is ValueLocation.NODAL
        assert ds.vectors == {"V": ("V_X", "V_Y")}

    def test_bad_name_changes_nothing(self) -> None:
        ds, a = _line()
        with pytest.raises(TypeError, match="non-empty string"):
            a.set_vector("  ", [np.ones(4), np.ones(4)])
        with pytest.raises(TypeError, match="non-empty string"):
            a.set_vector(3, [np.ones(4), np.ones(4)])  # type: ignore[arg-type]
        assert ds.variable_names == ["x"]

    def test_component_of_other_group_changes_nothing(self) -> None:
        ds, a = _line()
        a["V_X"] = np.zeros(4)
        a["V_Y"] = np.zeros(4)
        ds.set_vector("A", ["V_X", "V_Y"])
        with pytest.raises(ValueError, match="component of vector 'A'"):
            a.set_vector("V", [np.ones(4), np.ones(4)])
        np.testing.assert_array_equal(a.get_array("V_X"), 0)
        assert ds.vectors == {"A": ("V_X", "V_Y")}


class TestComponentLocation:
    """A component keeps the location of its group, unless the group is assigned."""

    @staticmethod
    def _velocity() -> tuple[Dataset, Zone]:
        ds, zone = _line()
        zone["u"] = np.ones(4)
        zone["v"] = np.ones(4)
        ds.set_vector("Velocity", ["u", "v"])
        return ds, zone

    def test_single_component_refused(self) -> None:
        ds, zone = self._velocity()
        with pytest.raises(ValueError, match="set_vector\\('Velocity', ...\\)"):
            zone["u"] = zone["u"].as_cell_centered()
        with pytest.raises(ValueError, match="component of vector 'Velocity'"):
            zone.variables["u"].set_values(np.ones(3), value_location="cell")
        assert zone.variables["u"].value_location is ValueLocation.NODAL
        zone["u"] = np.full(4, 2.0)  # same location: fine

    def test_whole_group_moves(self) -> None:
        ds, zone = self._velocity()
        vel = zone.vector("Velocity")
        zone.set_vector("Velocity", [c.as_cell_centered() for c in vel])
        assert zone.vector("Velocity").stack().shape == (3, 2)
        assert zone.variables["u"].value_location is ValueLocation.CELL_CENTERED

    def test_subset_of_a_vector_loaded(self, tmp_path: Path) -> None:
        ds, zone = self._velocity()
        ds.write(tmp_path / "v.szplt")
        sub = tecio.Dataset(tmp_path / "v.szplt", variables=["x", "u"])
        sub.zones[0]["u"] = sub.zones[0]["u"] * 2
        np.testing.assert_array_equal(sub.zones[0].get_array("u"), 2)

    def test_dataset_add_variable_refused(self) -> None:
        ds = Dataset()
        ds.create_ordered_zone(
            title="a", data={"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(4)}
        )
        b = ds.create_ordered_zone(
            title="b", data={"x": np.arange(4.0), "u": np.ones(4)}
        )
        ds.set_vector("V", ["u", "v"])
        with pytest.raises(ValueError, match="component of vector 'V'"):
            ds.add_variable("v", np.ones(3), location="cell", zones=[1])
        assert b.variables["v"].is_passive()
        ds.add_variable("v", np.ones(4), zones=[1])
        assert b.vector("V").dimension == 2

    def test_new_zone_refused(self) -> None:
        ds, zone = self._velocity()
        data = {"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(3)}
        with pytest.raises(ValueError, match="zone 'b' has u nodal, v cell_centered"):
            ds.create_ordered_zone(title="b", data=data, locations={"v": "cell"})
        other = tecio.Zone("b", data=data, locations={"v": "cell"})
        with pytest.raises(ValueError, match="zone 'b'"):
            ds.add_zone(other)
        assert len(ds.zones) == 1
        ds.create_ordered_zone(title="c", data={"x": np.arange(4.0), "u": np.ones(4)})

    def test_replace_zone_refused(self) -> None:
        ds, zone = self._velocity()
        bad = tecio.Zone(
            "b",
            data={"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(3)},
            locations={"v": "cell"},
        )
        with pytest.raises(ValueError, match="zone 'b' has u nodal, v cell_centered"):
            ds.zones[0] = bad
        assert ds.zones[0] is zone
        np.testing.assert_array_equal(zone.get_array("u"), 1)
        good = tecio.Zone("c", data={"x": np.arange(4.0), "u": np.ones(4)})
        ds.zones[0] = good
        assert ds.zones[0].title == "c"

    def test_replace_inconsistent_zone(self) -> None:
        """The zone that leaves is not checked: replacing it repairs the dataset."""
        target = Dataset()
        target.create_ordered_zone(
            title="a",
            data={"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(3)},
            locations={"v": "cell"},
        )
        source = Dataset()
        zone = source.create_ordered_zone(
            title="b", data={"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(4)}
        )
        source.set_vector("Velocity", ["u", "v"])
        target.zones[0] = zone
        assert target.vectors == {"Velocity": ("u", "v")}
        assert target.validate(raise_errors=False) == []

    def test_zone_brings_vector_that_breaks_others(self) -> None:
        """A zone whose metadata makes a vector of variables that mix in other zones."""
        target = Dataset()
        first = target.create_ordered_zone(
            title="a",
            data={"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(3)},
            locations={"v": "cell"},
        )
        source = Dataset()
        zone = source.create_ordered_zone(
            title="b", data={"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(4)}
        )
        source.set_vector("Velocity", ["u", "v"])
        with pytest.raises(ValueError, match="zone 'a' has u nodal, v cell_centered"):
            target.add_zone(zone)
        assert list(target.zones) == [first]
        assert target.vectors == {}
        assert not target.get_var_auxdata("u")
        assert target.validate(raise_errors=False) == []

    def test_zone_completes_partial_metadata(self) -> None:
        """A zone that brings only the missing component label completes a vector."""
        target = Dataset()
        target.create_ordered_zone(
            title="a",
            data={"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(3)},
            locations={"v": "cell"},
        )
        target.get_var_auxdata("u").update({
            "VectorName": "V",
            "VectorComponent": "X",
            "VectorSize": "2",
        })
        target.get_var_auxdata("v").update({"VectorName": "V", "VectorSize": "2"})
        assert target.vectors == {}
        source = Dataset()
        zone = source.create_ordered_zone(
            title="b", data={"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(4)}
        )
        source.get_var_auxdata("v").update({"VectorComponent": "Y"})
        with pytest.raises(ValueError, match="zone 'a' has u nodal, v cell_centered"):
            target.add_zone(zone)
        assert len(target.zones) == 1
        assert "VectorComponent" not in target.get_var_auxdata("v")

    def test_adding_zones_is_linear(self) -> None:
        """Adding a zone does not walk the others unless it brings a new group."""
        passes = 0

        class Counting(list):
            def __iter__(self):  # type: ignore[override]
                nonlocal passes
                passes += 1
                return list.__iter__(self)

        def data() -> dict[str, np.ndarray]:
            return {"x": np.zeros(2), "u": np.zeros(2), "v": np.zeros(2)}

        ds = Dataset()
        ds.create_ordered_zone(data=data())
        ds.set_vector("V", ["u", "v"])
        ds.create_ordered_zone(data=data())
        ds._zones = Counting(ds._zones)
        ds.create_ordered_zone(data=data())
        ds.add_zone(tecio.Zone("z", data=data()))
        assert passes == 0

    def test_zone_brings_vector_consistent(self) -> None:
        target = Dataset()
        target.create_ordered_zone(
            title="a",
            data={"x": np.arange(4.0), "u": np.ones(3), "v": np.ones(3)},
            locations={"u": "cell", "v": "cell"},
        )
        source = Dataset()
        zone = source.create_ordered_zone(
            title="b", data={"x": np.arange(4.0), "u": np.ones(4), "v": np.ones(4)}
        )
        source.set_vector("Velocity", ["u", "v"])
        target.add_zone(zone)
        assert target.vectors == {"Velocity": ("u", "v")}
        assert target.validate(raise_errors=False) == []

    def test_incomplete_group_is_scalars(self, tmp_path: Path) -> None:
        """Two components of a 3-D vector loaded: they are scalars, free to move."""
        ds, zone = self._velocity()
        zone["w"] = np.ones(4)
        ds.set_vector("Velocity", None)
        ds.set_vector("Velocity", ["u", "v", "w"])
        ds.write(tmp_path / "flow.szplt")
        sub = tecio.Dataset(tmp_path / "flow.szplt", variables=["x", "u", "v"])
        assert sub.vectors == {}
        part = sub.zones[0]
        part["u"] = part["u"].as_cell_centered()
        assert part.variables["u"].value_location is ValueLocation.CELL_CENTERED

    def test_validate_reports(self, tmp_path: Path) -> None:
        ds, zone = self._velocity()
        # As a file written elsewhere could hold it
        var = zone.variables["u"]
        var._values, var._location = np.ones(3), ValueLocation.CELL_CENTERED
        problems = ds.validate(raise_errors=False)
        assert any("vector 'Velocity'" in p for p in problems)
        assert any(
            "vector 'Velocity'" in p
            for p in ds.validate(raise_errors=False, writable=True)
        )
        with pytest.raises(ValueError, match="set_vector\\('Velocity', None\\)"):
            ds.write(tmp_path / "out.szplt")
        ds.set_vector("Velocity", None)
        ds.write(tmp_path / "out.szplt")


class TestFieldShapes:
    def test_stack_broadcasts_constants(self) -> None:
        vector = Vector([np.ones(4), np.ones(4), 0])
        stacked = vector.stack()
        assert stacked.shape == (4, 3)
        np.testing.assert_array_equal(stacked[:, 2], 0)
        tensor = Tensor([np.full(4, 2.0), np.ones(4), 0, 0, 0, 0])
        assert tensor.stack().shape == (4, 3, 3)
        np.testing.assert_allclose(tensor.eigenvalues()[0], [0, 1, 2])
        np.testing.assert_array_equal(Vector((1, 0, 0)).stack(), [1, 0, 0])

    @pytest.mark.parametrize(
        "operation",
        [
            lambda a, b: a.dot(b),
            lambda a, b: a + b,
            lambda a, b: a.cross(b),
            lambda a, b: a.outer(b),
        ],
    )
    def test_vectors(self, operation) -> None:
        a = Vector([np.ones((3, 1))] * 3)
        b = Vector([np.ones(3)] * 3)
        with pytest.raises(ValueError, match="shapes \\(3, 1\\) and \\(3,\\)"):
            operation(a, b)
        assert a.dot((1, 0, 0)).shape == (3, 1)

    def test_scales(self) -> None:
        b = Vector([np.ones(3)] * 2)
        with pytest.raises(ValueError, match="a field and a scale"):
            b * np.ones((3, 1))
        with pytest.raises(ValueError, match="a field and a scale"):
            b / np.ones(4)
        assert (b * np.arange(3.0))._shape == (3,)
        tensor = Tensor([np.ones(3)] * 3)
        with pytest.raises(ValueError, match="a field and a scale"):
            tensor * np.ones((3, 1))

    def test_tensors(self) -> None:
        t = Tensor([np.ones(3)] * 3)
        s = Tensor([np.ones((3, 1))] * 3)
        with pytest.raises(ValueError, match="tensors of shapes"):
            t.double_dot(s)
        with pytest.raises(ValueError, match="a tensor and a vector"):
            t.dot(Vector([np.ones((3, 1))] * 2))
        assert t.dot((1, 0)).dimension == 2


class TestComponentChecks:
    def test_vector_shapes(self) -> None:
        with pytest.raises(
            ValueError, match="different shapes: X \\(4,\\), Y \\(3,\\)"
        ):
            Vector([np.ones(4), np.ones(3)])

    def test_tensor_shapes(self) -> None:
        with pytest.raises(ValueError, match="different shapes"):
            Tensor([np.ones(4), np.ones(4), np.ones(3)])

    def test_constants_broadcast(self) -> None:
        vector = Vector([np.ones(4), np.zeros(4), 0])
        np.testing.assert_array_equal(vector.magnitude(), 1)
        assert Vector((1, 0, 0)).dimension == 3

    def test_located_locations(self) -> None:
        ds, zone = _square()
        with pytest.raises(ValueError, match="different value locations"):
            Vector([zone["x"], zone["y"].as_cell_centered()])


class TestIntegerComponents:
    """Operations on integer components work in float64 instead of wrapping."""

    @pytest.mark.parametrize("dtype", [np.int16, np.int32, np.uint8])
    def test_magnitude(self, dtype: type) -> None:
        big = np.iinfo(dtype).max
        vector = Vector([np.array([big], dtype=dtype)] * 2)
        np.testing.assert_allclose(vector.magnitude(), [big * np.sqrt(2)])
        np.testing.assert_allclose(vector.dot(vector), [2.0 * big * big])
        np.testing.assert_allclose(vector.normalized()["X"], [np.sqrt(0.5)])

    def test_arithmetic(self) -> None:
        a = Vector([np.array([0], dtype=np.uint8)] * 3)
        b = Vector([np.array([1], dtype=np.uint8)] * 3)
        np.testing.assert_array_equal((a - b)["X"], [-1.0])
        np.testing.assert_array_equal((-b)["Y"], [-1.0])
        big = Vector([np.array([30000], dtype=np.int16)] * 3)
        np.testing.assert_array_equal((big + big)["Z"], [60000.0])
        np.testing.assert_array_equal((big * 2)["Z"], [60000.0])
        np.testing.assert_array_equal(big.cross(b * 2)["X"], [0.0])
        assert big.outer(big)["XY"][0] == 9e8

    def test_tensor(self) -> None:
        big = np.array([30000], dtype=np.int16)
        tensor = Tensor([big, big, big, big, big, big])
        np.testing.assert_allclose(tensor.norm(), [30000 * 3.0])
        np.testing.assert_allclose(tensor.trace(), [90000.0])
        np.testing.assert_allclose(tensor.determinant(), [0.0])
        np.testing.assert_allclose(tensor.deviatoric()["XX"], [0.0])
        assert tensor.invariants()[1][0] == 0

    def test_no_overflow_in_magnitude(self) -> None:
        big = np.array([3e20], dtype=np.float32)
        vector = Vector([big, big, big])
        np.testing.assert_allclose(vector.magnitude(), [3e20 * np.sqrt(3)], rtol=1e-6)
        tiny = np.array([1e-200])
        np.testing.assert_allclose(
            Vector([tiny, tiny]).normalized()["X"], [np.sqrt(0.5)]
        )
        tensor = Tensor([big] * 9)
        np.testing.assert_allclose(tensor.norm(), [9e20], rtol=1e-6)
        assert Vector([np.array([255], dtype=np.uint8)] * 2).magnitude().dtype == (
            np.float64
        )

    def test_tensor_access_keeps_dtype(self) -> None:
        parts = [np.arange(3, dtype=np.int32) + k for k in range(4)]
        tensor = Tensor(parts)
        assert tensor[0, 1] is tensor["XY"]
        assert tensor.stack().dtype == np.int32
        assert tensor.transpose()["YX"].dtype == np.int32
        np.testing.assert_array_equal(tensor.T["YX"], parts[1])

    def test_components_keep_dtype(self) -> None:
        ds, zone = _line()
        counts = [np.arange(4, dtype=np.int16), np.arange(4, dtype=np.int16)]
        zone.set_vector("N", counts)
        assert zone.get_array("N_X").dtype == np.int16
        vector = zone.vector("N")
        assert vector["X"].dtype == np.int16
        zone.set_vector("N", vector)
        assert zone.get_array("N_Y").dtype == np.int16


class TestRotate:
    def test_grid_vectors_tensors(self) -> None:
        ds = _flow()
        zone = ds.zones[0]
        r = tecio.rotation_matrix(30, "z")
        grid = np.column_stack([zone.get_array(a) for a in "xyz"])
        vel = zone.vector("Velocity").stack()
        stress = zone.tensor("Stress").stack()
        p = zone.get_array("p").copy()
        ds.rotate(r, origin=(1, 0, 0))
        new_grid = np.column_stack([zone.get_array(a) for a in "xyz"])
        np.testing.assert_allclose(new_grid, (grid - [1, 0, 0]) @ r.T + [1, 0, 0])
        np.testing.assert_allclose(zone.vector("Velocity").stack(), vel @ r.T)
        np.testing.assert_allclose(zone.tensor("Stress").stack(), r @ stress @ r.T)
        np.testing.assert_array_equal(zone.get_array("p"), p)

    def test_shared_rotated_once(self) -> None:
        ds = _flow()
        first = ds.zones[0]
        ds.create_ordered_zone(
            title="b",
            data={name: first.variables[name] for name in ds.variable_names},
        )
        u = first.get_array("u").copy()
        ds.rotate(tecio.rotation_matrix(90, "z"))
        second = ds.zones[1]
        assert second.get_array("u") is first.get_array("u")
        np.testing.assert_allclose(first.get_array("v"), u)

    def test_zones_subset_leaves_others(self) -> None:
        ds = _flow()
        ds.create_ordered_zone(
            title="b", data={n: RNG.normal(size=4) for n in ds.variable_names}
        )
        before = ds.zones[1].get_array("u").copy()
        ds.rotate(tecio.rotation_matrix(45, "x"), zones=[0])
        np.testing.assert_array_equal(ds.zones[1].get_array("u"), before)

    def test_single_precision_kept(self) -> None:
        ds = Dataset()
        ds.create_ordered_zone(
            title="a",
            data={n: np.ones(3, dtype=np.float32) for n in ("x", "y", "u", "v")},
        )
        ds.set_grid(x="x", y="y")
        ds.set_vector("V", ["u", "v"])
        ds.rotate(tecio.rotation_matrix(90))
        assert ds.zones[0].get_array("u").dtype == np.float32
        np.testing.assert_allclose(ds.zones[0].get_array("u"), -1)

    def test_2d_vector_on_3d_grid(self) -> None:
        """A 2-D vector lies in the x-y plane of a 3-D grid, it turns about z only."""
        ds = _flow()
        ds.set_vector("Velocity", ["u", "v"])
        u, v, w = (ds.zones[0].get_array(n).copy() for n in "uvw")
        with pytest.raises(ValueError, match="2-D vector 'Velocity' lies in the xy"):
            ds.rotate(tecio.rotation_matrix(90, "x"))
        ds.rotate(tecio.rotation_matrix(90, "z"))
        zone = ds.zones[0]
        np.testing.assert_allclose(zone.get_array("u"), -v)
        np.testing.assert_allclose(zone.get_array("v"), u)
        np.testing.assert_array_equal(zone.get_array("w"), w)

    @staticmethod
    def _planar() -> Dataset:
        """A 2-D grid of x and y with a 3-D velocity and a 3-D symmetric stress."""
        ds = Dataset()
        names = ("x", "y", "u", "v", "w", "sxx", "syy", "szz", "sxy", "syz", "sxz")
        ds.create_ordered_zone(
            title="a", data={name: RNG.normal(size=4) for name in names}
        )
        ds.set_grid(x="x", y="y")
        ds.set_vector("Velocity", ["u", "v", "w"])
        ds.set_tensor("Stress", ["sxx", "syy", "szz", "sxy", "syz", "sxz"])
        return ds

    @pytest.mark.parametrize("two_by_two", [False, True])
    def test_3d_fields_on_2d_grid(self, two_by_two: bool) -> None:
        ds = self._planar()
        zone = ds.zones[0]
        r = tecio.rotation_matrix(30, "z")
        grid = np.column_stack([zone.get_array(a) for a in "xy"])
        vel = zone.vector("Velocity").stack()
        stress = zone.tensor("Stress").stack()
        ds.rotate(r[:2, :2] if two_by_two else r, origin=(1, 2))
        new_grid = np.column_stack([zone.get_array(a) for a in "xy"])
        np.testing.assert_allclose(new_grid, (grid - [1, 2]) @ r[:2, :2].T + [1, 2])
        np.testing.assert_allclose(zone.vector("Velocity").stack(), vel @ r.T)
        np.testing.assert_allclose(zone.get_array("w"), vel[:, 2])
        np.testing.assert_allclose(zone.tensor("Stress").stack(), r @ stress @ r.T)

    def test_3d_fields_on_2d_grid_out_of_plane(self) -> None:
        ds = self._planar()
        before = ds.zones[0].get_array("u").copy()
        with pytest.raises(ValueError, match="grid lies in the xy plane"):
            ds.rotate(tecio.rotation_matrix(30, "x"))
        np.testing.assert_array_equal(ds.zones[0].get_array("u"), before)

    def test_out_of_plane_after_adding_z(self) -> None:
        """Turning a 2-D grid out of its plane is refused, with how to add z."""
        ds = Dataset()
        zone = ds.create_ordered_zone(
            title="a",
            data={
                "x": np.array([1.0, 2.0]),
                "y": np.array([0.0, 3.0]),
                "u": np.ones(2),
                "v": np.zeros(2),
            },
        )
        ds.set_grid(x="x", y="y")
        ds.set_vector("Velocity", ["u", "v"])
        r = tecio.rotation_matrix(90, "y")
        with pytest.raises(
            ValueError,
            match=r"zone\['z'\] = 0.0 in every zone, then "
            r"ds.set_grid\(x='x', y='y', z='z'\)",
        ):
            ds.rotate(r)
        zone["z"] = 0.0
        ds.set_grid(x="x", y="y", z="z")
        with pytest.raises(
            ValueError,
            match=r"ds.set_vector\('Velocity', \['u', 'v', 'Velocity_Z'\]\)",
        ):
            ds.rotate(r)
        zone["Velocity_Z"] = 0.0
        ds.set_vector("Velocity", ["u", "v", "Velocity_Z"])
        ds.rotate(r)
        np.testing.assert_allclose(zone.get_array("x"), 0, atol=1e-15)
        np.testing.assert_allclose(zone.get_array("z"), [-1, -2])
        np.testing.assert_allclose(zone.get_array("Velocity_Z"), -1)

    def test_xz_grid(self) -> None:
        """A grid of x and z turns about y, a 2-D vector on it lies in its plane."""
        ds = Dataset()
        ds.create_ordered_zone(
            title="a",
            data={
                "x": np.array([1.0]),
                "z": np.zeros(1),
                "u": np.array([1.0]),
                "w": np.zeros(1),
            },
        )
        ds.set_grid(x="x", z="z")
        ds.set_vector("V", ["u", "w"])
        r = tecio.rotation_matrix(90, "y")
        ds.rotate(r)
        zone = ds.zones[0]
        np.testing.assert_allclose(
            [zone.get_array("x")[0], zone.get_array("z")[0]], [0, -1], atol=1e-15
        )
        np.testing.assert_allclose(
            [zone.get_array("u")[0], zone.get_array("w")[0]], [0, -1], atol=1e-15
        )
        with pytest.raises(ValueError, match="xz plane and turns about y only"):
            ds.rotate(tecio.rotation_matrix(90, "z"))

    def test_components_shared_from_different_zones(self) -> None:
        ds = Dataset()
        a = ds.create_ordered_zone(
            title="A",
            data={"x": np.zeros(1), "y": np.zeros(1), "u": [1.0], "v": [2.0]},
        )
        b = ds.create_ordered_zone(
            title="B",
            data={"x": np.zeros(1), "y": np.zeros(1), "u": [3.0], "v": [4.0]},
        )
        c = ds.create_ordered_zone(
            title="C",
            data={
                "x": a.variables["x"],
                "y": a.variables["y"],
                "u": a.variables["u"],
                "v": b.variables["v"],
            },
        )
        ds.set_grid(x="x", y="y")
        ds.set_vector("V", ["u", "v"])
        ds.rotate(tecio.rotation_matrix(90))
        np.testing.assert_allclose([c.get_array("u")[0], c.get_array("v")[0]], [-4, 1])
        np.testing.assert_allclose([a.get_array("u")[0], a.get_array("v")[0]], [-2, 1])

    def test_same_arrays_as_grid_and_vector(self) -> None:
        """The grid turns about the origin, a vector of the same arrays does not."""
        x = np.arange(4.0)
        y = x**2
        ds = Dataset()
        zone = ds.create_ordered_zone(title="a", data={"x": x, "y": y, "u": x, "v": y})
        ds.set_grid(x="x", y="y")
        ds.set_vector("Velocity", ["u", "v"])
        ds.rotate(tecio.rotation_matrix(90), origin=(1, 2))
        np.testing.assert_allclose(zone.get_array("x"), 1 - (y - 2))
        np.testing.assert_allclose(zone.get_array("y"), 2 + (x - 1))
        np.testing.assert_allclose(zone.get_array("u"), -y)
        np.testing.assert_allclose(zone.get_array("v"), x)

    def test_mixed_passive(self) -> None:
        ds = _flow()
        ds.create_ordered_zone(
            title="b",
            data={n: np.ones(4) for n in ("x", "y", "z", "u", "v")},
        )
        u = ds.zones[0].get_array("u").copy()
        with pytest.raises(ValueError, match="passive in part in zone 'b'"):
            ds.rotate(tecio.rotation_matrix(10, "z"))
        np.testing.assert_array_equal(ds.zones[0].get_array("u"), u)


# --------------------------------------------------------------------------------------
# Euler angles and rotation checks
# --------------------------------------------------------------------------------------


class TestEulerMatrix:
    def test_extrinsic_and_intrinsic(self) -> None:
        rx = tecio.rotation_matrix(10, "x")
        ry = tecio.rotation_matrix(20, "y")
        rz = tecio.rotation_matrix(30, "z")
        np.testing.assert_allclose(
            tecio.euler_matrix("zyx", [30, 20, 10]), rx @ ry @ rz
        )
        np.testing.assert_allclose(
            tecio.euler_matrix("ZYX", [30, 20, 10]), rz @ ry @ rx
        )
        np.testing.assert_allclose(
            tecio.euler_matrix("ZYX", [30, 20, 10]),
            tecio.euler_matrix("xyz", [10, 20, 30]),
        )
        np.testing.assert_allclose(tecio.euler_matrix("y", 20), ry)
        np.testing.assert_allclose(
            tecio.euler_matrix("y", np.pi / 9, degrees=False), ry
        )

    @pytest.mark.parametrize(
        ("sequence", "angles", "match"),
        [
            ("zX", [1, 2], "all lowercase"),
            ("zw", [1, 2], "all lowercase"),
            ("", [], "all lowercase"),
            ("zy", [1], "needs 2 angles"),
        ],
    )
    def test_errors(self, sequence, angles, match) -> None:
        with pytest.raises(ValueError, match=match):
            tecio.euler_matrix(sequence, angles)

    def test_rotate_refuses_reflection(self) -> None:
        ds = _flow()
        with pytest.raises(ValueError, match="not a rotation"):
            ds.rotate(np.diag([1.0, 1.0, -1.0]))
        with pytest.raises(ValueError, match="not a rotation"):
            ds.rotate(2 * np.eye(3))

    @pytest.mark.parametrize(
        ("matrix", "message"),
        [
            (np.diag([1.0, 1.0, -1.0]), "not a rotation"),
            # A 180 degree turn about x: a rotation, but it mirrors the x-y plane
            (np.diag([1.0, -1.0, -1.0]), "about z only"),
            (np.diag([1.0, -1.0]), "not a rotation"),
        ],
    )
    def test_rotate_2d_grid_refuses_reflection(
        self, matrix: np.ndarray, message: str
    ) -> None:
        ds = Dataset()
        ds.create_ordered_zone(title="a", data={"x": np.array([1.0]), "y": np.ones(1)})
        ds.set_grid(x="x", y="y")
        with pytest.raises(ValueError, match=message):
            ds.rotate(matrix)
        np.testing.assert_array_equal(ds.zones[0].get_array("y"), [1.0])

    @pytest.mark.parametrize("angle", [0.1, 1e-6])
    def test_rotate_2d_grid_refuses_small_tilt(self, angle: float) -> None:
        ds = Dataset()
        ds.create_ordered_zone(title="a", data={"x": np.array([1.0]), "y": np.ones(1)})
        ds.set_grid(x="x", y="y")
        with pytest.raises(ValueError, match="about z only"):
            ds.rotate(tecio.rotation_matrix(angle, "x"))
        ds.rotate(tecio.euler_matrix("zz", [0.1, 1e-6]))

    def test_rotate_2x2_on_3d_grid(self) -> None:
        with pytest.raises(ValueError, match="give a 3 x 3 matrix"):
            _flow().rotate(np.eye(2))

    def test_rotate_2d_grid_about_z(self) -> None:
        ds = Dataset()
        ds.create_ordered_zone(title="a", data={"x": np.array([1.0]), "y": np.zeros(1)})
        ds.set_grid(x="x", y="y")
        ds.rotate(tecio.rotation_matrix(90, "z"))
        np.testing.assert_allclose(ds.zones[0].get_array("y"), [1.0])
        with pytest.raises(ValueError, match="about z only"):
            ds.rotate(tecio.rotation_matrix(90, "x"))


# --------------------------------------------------------------------------------------
# Gradients
# --------------------------------------------------------------------------------------

A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])


def _curvilinear(dims=(5, 4, 3)) -> tuple[Dataset, np.ndarray]:
    """An ordered zone on a curved grid with the linear field ``u = A @ p``."""
    i, j, k = np.meshgrid(*(np.linspace(0, 1, n) for n in dims), indexing="ij")
    p = np.stack([i + 0.3 * j**2, j + 0.2 * np.sin(i), k + 0.1 * i * j], -1)
    u = p @ A.T
    ds = Dataset()
    data = {name: p[..., d] for d, name in enumerate("xyz")}
    data |= {name: u[..., d] for d, name in enumerate("uvw")}
    ds.create_ordered_zone(title="o", data=data)
    ds.set_grid(x="x", y="y", z="z")
    ds.set_vector("Velocity", ["u", "v", "w"])
    return ds, p


def _tets() -> Dataset:
    """Six tetrahedra filling a distorted cube, the same linear field."""
    corners = np.array(
        [[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], dtype=float
    )
    corners += 0.1 * np.sin(np.arange(24.0)).reshape(8, 3)
    tets = [
        [0, 1, 3, 7],
        [0, 3, 2, 7],
        [0, 2, 6, 7],
        [0, 6, 4, 7],
        [0, 4, 5, 7],
        [0, 5, 1, 7],
    ]
    u = corners @ A.T
    ds = Dataset()
    data = {name: corners[:, d] for d, name in enumerate("xyz")}
    data |= {name: u[:, d] for d, name in enumerate("uvw")}
    ds.create_fe_zone(title="t", zone_type="FETETRAHEDRON", node_map=tets, data=data)
    ds.set_grid(x="x", y="y", z="z")
    ds.set_vector("Velocity", ["u", "v", "w"])
    return ds


class TestGradient:
    def test_ordered_nodal_exact(self) -> None:
        ds, _ = _curvilinear()
        grad = ds.zones[0]._gradient("Velocity")
        assert isinstance(grad, Tensor) and not grad.symmetric
        assert grad["XY"].location is ValueLocation.NODAL
        assert grad["XY"].shape == ds.zones[0].shape
        np.testing.assert_allclose(
            grad.stack(), np.broadcast_to(A, (5, 4, 3, 3, 3)), atol=1e-10
        )

    def test_ordered_quadratic_exact(self) -> None:
        """Second-order differences are exact for a quadratic on a uniform grid."""
        x = np.linspace(0, 2, 7)
        ds = Dataset()
        ds.create_ordered_zone(title="q", data={"x": x, "f": x**2})
        ds.set_grid(x="x")
        grad = ds.zones[0]._gradient("f")
        np.testing.assert_allclose(grad["X"], 2 * x, atol=1e-12)
        np.testing.assert_allclose(grad["Y"], 0.0)

    def test_ordered_cell_centered_exact(self) -> None:
        ds, _ = _curvilinear()
        zone = ds.zones[0]
        grad = zone._gradient(zone["v"].as_cell_centered())
        assert isinstance(grad, Vector)
        assert grad["X"].location is ValueLocation.CELL_CENTERED
        assert grad["X"].shape == zone.cell_shape
        np.testing.assert_allclose(
            grad.stack(), np.broadcast_to(A[1], (4, 3, 2, 3)), atol=1e-10
        )

    def test_fe_nodal_exact(self) -> None:
        ds = _tets()
        grad = ds.zones[0]._gradient("Velocity")
        np.testing.assert_allclose(
            grad.stack(), np.broadcast_to(A, (8, 3, 3)), atol=1e-10
        )

    def test_fe_cell_centered(self) -> None:
        ds = _tets()
        zone = ds.zones[0]
        grad = zone._gradient(zone["u"].as_cell_centered())
        assert grad["X"].location is ValueLocation.CELL_CENTERED
        assert grad["X"].shape == (6,)

    def test_degenerate_bricks(self) -> None:
        """Tetrahedra given as bricks with repeated corners fit the same field."""
        ds = _tets()
        tets = ds.zones[0].node_map
        bricks = tets[:, [0, 1, 2, 2, 3, 3, 3, 3]]
        zone = ds.create_fe_zone(
            title="b",
            zone_type="FEBRICK",
            node_map=bricks,
            data={n: ds.zones[0].variables[n] for n in ds.variable_names},
        )
        np.testing.assert_allclose(
            zone._gradient("Velocity").stack(),
            np.broadcast_to(A, (8, 3, 3)),
            atol=1e-10,
        )

    def test_polyhedron(self) -> None:
        from create_test_data import create_polyhedron_cube

        x, y, z, face_nodes, counts, left, right = create_polyhedron_cube()
        p = np.column_stack([x, y, z]).astype(float)
        ds = Dataset()
        ds.create_poly_zone(
            title="c",
            zone_type="FEPOLYHEDRON",
            face_nodes=face_nodes,
            face_node_counts=counts,
            face_left_elements=left,
            face_right_elements=right,
            data={"x": p[:, 0], "y": p[:, 1], "z": p[:, 2], "f": p @ A[2]},
        )
        ds.set_grid(x="x", y="y", z="z")
        np.testing.assert_allclose(
            ds.zones[0]._gradient("f").stack(), np.tile(A[2], (8, 1))
        )

    def test_surface_is_tangential(self) -> None:
        """On a tilted plane the gradient is the part of A along the plane."""
        normal = np.array([1.0, 2.0, 2.0]) / 3
        e1 = np.array([2.0, -1.0, 0.0]) / np.sqrt(5)
        e2 = np.cross(normal, e1)
        s, t = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 3), indexing="ij")
        p = s[..., None] * e1 + t[..., None] * e2
        ds = Dataset()
        ds.create_ordered_zone(
            title="s",
            data={"x": p[..., 0], "y": p[..., 1], "z": p[..., 2], "f": p @ A[0]},
        )
        ds.set_grid(x="x", y="y", z="z")
        tangential = A[0] - (A[0] @ normal) * normal
        grad = ds.zones[0]._gradient("f").stack()
        np.testing.assert_allclose(
            grad, np.broadcast_to(tangential, (4, 3, 3)), atol=1e-10
        )

    def test_3d_vector_on_2d_grid(self) -> None:
        x, y = np.meshgrid(np.linspace(0, 1, 3), np.linspace(0, 1, 4), indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            title="p",
            data={"x": x, "y": y, "u": x + 2 * y, "v": 3 * x, "w": y},
        )
        ds.set_grid(x="x", y="y")
        ds.set_vector("V", ["u", "v", "w"])
        grad = ds.zones[0]._gradient("V")
        assert grad.dimension == 3
        np.testing.assert_allclose(grad["XY"], 2.0)
        np.testing.assert_allclose(grad["ZY"], 1.0)
        np.testing.assert_allclose(grad["XZ"], 0.0)

    def test_array_and_vector_sources(self) -> None:
        ds, p = _curvilinear()
        zone = ds.zones[0]
        by_array = zone._gradient(p @ A[0])
        np.testing.assert_allclose(
            by_array.stack(), np.broadcast_to(A[0], (5, 4, 3, 3)), atol=1e-10
        )
        by_vector = zone._gradient(zone.vector("Velocity") * 2)
        np.testing.assert_allclose(by_vector["ZZ"], 20.0)
        # Results assign back with their location
        zone["div"] = by_vector.trace()
        assert zone.variables["div"].value_location is ValueLocation.NODAL

    @pytest.mark.parametrize(
        ("source", "match"),
        [(np.ones(7), "fit neither"), ("nope", "nope")],
    )
    def test_errors(self, source, match) -> None:
        ds, _ = _curvilinear()
        with pytest.raises((ValueError, KeyError), match=match):
            ds.zones[0]._gradient(source)

    def test_needs_grid(self) -> None:
        ds = Dataset()
        ds.create_ordered_zone(title="a", data={"f": np.ones(3)})
        with pytest.raises(ValueError, match="guess_grid"):
            ds.zones[0]._gradient("f")


# --------------------------------------------------------------------------------------
# Normals
# --------------------------------------------------------------------------------------


_KEEP: list[Dataset] = []


def _surface(zone_type: str, node_map, points) -> Zone:
    """A surface zone; its dataset is kept alive, a zone only refers to it weakly."""
    ds = Dataset()
    _KEEP.append(ds)
    p = np.asarray(points, dtype=float)
    zone = ds.create_fe_zone(
        title="s",
        zone_type=zone_type,
        node_map=node_map,
        data={"x": p[:, 0], "y": p[:, 1], "z": p[:, 2]},
    )
    ds.set_grid(x="x", y="y", z="z")
    return zone


SQUARE = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]


class TestNormals:
    def test_triangles(self) -> None:
        zone = _surface("FETRIANGLE", [[0, 1, 2], [0, 2, 3]], SQUARE)
        n = zone.normals()
        assert n["Z"].location is ValueLocation.CELL_CENTERED
        np.testing.assert_allclose(n.stack(), [[0, 0, 1], [0, 0, 1]])
        np.testing.assert_allclose(zone.normals(area=True)["Z"], [0.5, 0.5])
        flipped = _surface("FETRIANGLE", [[0, 2, 1], [0, 3, 2]], SQUARE)
        np.testing.assert_allclose(flipped.normals().stack(), [[0, 0, -1]] * 2)

    def test_quads_and_degenerate(self) -> None:
        zone = _surface("FEQUADRILATERAL", [[0, 1, 2, 3], [0, 1, 2, 2]], SQUARE)
        np.testing.assert_allclose(zone.normals(area=True)["Z"], [1.0, 0.5])

    def test_nodal(self) -> None:
        # A roof: two quads folded along y, normals tilted +-45 degrees about y
        points = [[0, 0, 0], [1, 0, 1], [2, 0, 0], [0, 1, 0], [1, 1, 1], [2, 1, 0]]
        zone = _surface("FEQUADRILATERAL", [[0, 1, 4, 3], [1, 2, 5, 4]], points)
        nodal = zone.normals("nodal")
        assert nodal["X"].location is ValueLocation.NODAL
        np.testing.assert_allclose(nodal.stack()[1], [0, 0, 1], atol=1e-12)
        h = np.sqrt(0.5)
        np.testing.assert_allclose(nodal.stack()[0], [-h, 0, h])
        area = zone.normals("nodal", area=True)
        cell = zone.normals(area=True)
        np.testing.assert_allclose(area.stack().sum(0), cell.stack().sum(0))

    def test_ordered(self) -> None:
        i, j = np.meshgrid(np.arange(3.0), np.arange(2.0), indexing="ij")
        ds = Dataset()
        ij = ds.create_ordered_zone(title="ij", data={"x": i, "y": j, "z": 0 * i})
        ik = ds.create_ordered_zone(
            title="ik",
            dimensions=(3, 1, 2),
            data={
                "x": i.reshape(3, 1, 2),
                "y": 0 * i.reshape(3, 1, 2),
                "z": j.reshape(3, 1, 2),
            },
        )
        ds.set_grid(x="x", y="y", z="z")
        np.testing.assert_allclose(
            ij.normals().stack(), np.tile([0, 0, 1.0], (2, 1, 1))
        )
        # I x K is x x z, which is -y
        np.testing.assert_allclose(
            ik.normals().stack().reshape(-1, 3), [[0, -1, 0]] * 2
        )
        assert ij.normals("nodal")["Z"].shape == (3, 2)
        np.testing.assert_allclose(ij.normals(area=True)["Z"].sum(), 2.0)

    def test_2d_grid_is_the_plane(self) -> None:
        ds = Dataset()
        p = np.array(SQUARE, dtype=float)
        zone = ds.create_fe_zone(
            title="s",
            zone_type="FEQUADRILATERAL",
            node_map=[[0, 1, 2, 3]],
            data={"x": p[:, 0], "y": p[:, 1]},
        )
        ds.set_grid(x="x", y="y")
        np.testing.assert_allclose(zone.normals().stack(), [[0, 0, 1]])

    def test_femixed(self) -> None:
        ds = Dataset()
        p = np.array([*SQUARE, [2, 0, 0]], dtype=float)
        zone = ds.create_femixed_zone(
            title="m",
            cell_shapes=["TRIANGLE", "QUADRILATERAL"],
            node_maps=[[[1, 4, 2]], [[0, 1, 2, 3]]],
            data={"x": p[:, 0], "y": p[:, 1], "z": p[:, 2]},
        )
        ds.set_grid(x="x", y="y", z="z")
        np.testing.assert_allclose(zone.normals(area=True)["Z"], [0.5, 1.0])

    def test_not_a_surface(self) -> None:
        tets = _tets()
        with pytest.raises(ValueError, match="FETETRAHEDRON"):
            tets.zones[0].normals()
        ds, _ = _curvilinear()
        with pytest.raises(ValueError, match="two of them"):
            ds.zones[0].normals()


# --------------------------------------------------------------------------------------
# Guessing groups by name
# --------------------------------------------------------------------------------------


def _named(names, locations=None) -> Dataset:
    ds = Dataset()
    ds.create_ordered_zone(
        title="a",
        dimensions=(3, 3),
        data={
            n: np.ones((2, 2) if (locations or {}).get(n) == "cell" else (3, 3))
            for n in names
        },
        locations=locations or {},
    )
    return ds


class TestNormalsPlane:
    @pytest.mark.parametrize(
        ("axes", "normal"),
        [(("x", "y"), [0, 0, 1]), (("x", "z"), [0, -1, 0]), (("y", "z"), [1, 0, 0])],
    )
    def test_ordered_plane(self, axes: tuple[str, str], normal: list[int]) -> None:
        """The normal of an ordered surface of two coordinates is on its own axis."""
        first, second = np.meshgrid(np.arange(3.0), np.arange(2.0), indexing="ij")
        ds = Dataset()
        zone = ds.create_ordered_zone(
            title="a", dimensions=(3, 2), data={axes[0]: first, axes[1]: second}
        )
        ds.set_grid(**{axes[0]: axes[0], axes[1]: axes[1]})
        np.testing.assert_allclose(
            np.column_stack([np.ravel(c) for c in zone.normals()]),
            np.tile(normal, (2, 1)),
            atol=1e-15,
        )


class TestNormalsCurve:
    """Normals of curves in a grid of two coordinates: the tangent turned."""

    @staticmethod
    def _curve(x, y, kind: str = "ordered", axes=("x", "y")) -> tuple[Dataset, Zone]:
        ds = Dataset()
        data = {axes[0]: np.asarray(x, float), axes[1]: np.asarray(y, float)}
        if kind == "ordered":
            zone = ds.create_ordered_zone(title="c", data=data)
        else:
            n = len(data[axes[0]])
            pairs = np.column_stack([np.arange(n - 1), np.arange(1, n)])
            if kind == "lineseg":
                zone = ds.create_fe_zone(
                    zone_type="FELINESEG", title="c", data=data, node_map=pairs
                )
            else:
                zone = ds.create_femixed_zone(
                    title="c", data=data, cell_shapes=["BAR"], node_maps=[pairs]
                )
        ds.set_grid(**dict(zip(axes, axes, strict=True)))
        return ds, zone

    @pytest.mark.parametrize("kind", ["ordered", "lineseg", "femixed"])
    def test_circle(self, kind: str) -> None:
        """Around a circle counterclockwise, the normals point out of it.

        Demonstrates:
        - Each segment's normal is its tangent turned clockwise, as long as it
        - The nodal normals are radial, each node half of each segment beside it
        - The area vectors of a closed curve add up to zero
        """
        angle = np.linspace(0, 2 * np.pi, 13)
        _, zone = self._curve(np.cos(angle), np.sin(angle), kind)
        middle = (angle[:-1] + angle[1:]) / 2
        n = zone.normals().stack()
        np.testing.assert_allclose(n[:, :2], np.c_[np.cos(middle), np.sin(middle)])
        np.testing.assert_array_equal(n[:, 2], 0.0)
        length = 2 * np.sin(np.pi / 12)
        area = zone.normals(area=True).stack()
        np.testing.assert_allclose(np.linalg.norm(area, axis=1), length)
        np.testing.assert_allclose(area.sum(axis=0), 0.0, atol=1e-15)
        nodal = zone.normals("nodal").stack()[1:-1]
        np.testing.assert_allclose(
            nodal[:, :2], np.c_[np.cos(angle), np.sin(angle)][1:-1], atol=1e-15
        )
        nodal_area = zone.normals("nodal", area=True).stack()
        np.testing.assert_allclose(nodal_area.sum(axis=0), area.sum(axis=0), atol=1e-15)

    @pytest.mark.parametrize(
        ("axes", "normal"),
        [(("x", "y"), [0, -1, 0]), (("x", "z"), [0, 0, -1]), (("y", "z"), [0, 0, -1])],
    )
    def test_grid_axes(self, axes: tuple[str, str], normal: list[int]) -> None:
        """Along the first grid variable, the normal is minus the second's axis."""
        _, zone = self._curve([0.0, 1.0, 3.0], [0.0, 0.0, 0.0], axes=axes)
        np.testing.assert_allclose(zone.normals().stack(), [normal] * 2)

    def test_needs_plane(self) -> None:
        """A curve in a 3-D grid has no one normal."""
        ds = Dataset()
        zone = ds.create_ordered_zone(
            data={"x": np.arange(3.0), "y": np.zeros(3), "z": np.zeros(3)}
        )
        ds.set_grid("x", "y", "z")
        with pytest.raises(ValueError, match="two coordinates"):
            zone.normals()


class TestNormalsToward:
    """Normals turned into the cells of a volume, whatever the node order."""

    @staticmethod
    def _flow_2d() -> tuple[Dataset, Zone]:
        """A 5 x 4 volume over 0 <= x <= 2, 0 <= y <= 1."""
        ds = Dataset()
        x, y = np.meshgrid(np.linspace(0, 2, 5), np.linspace(0, 1, 4), indexing="ij")
        volume = ds.create_ordered_zone(title="volume", data={"x": x, "y": y})
        ds.set_grid("x", "y")
        return ds, volume

    def test_walls_2d(self) -> None:
        """Walls at y = 0 written either way, or segment by segment, turn up.

        Demonstrates:
        - An ordered wall along +x has its normal down, into the body; toward
          the volume it turns up, as does the wall along -x, already up
        - Segments in alternating directions, whose nodal normals cancel, all
          turn up, and so do their nodal normals
        """
        ds, volume = self._flow_2d()
        x = np.linspace(0, 2, 5)
        along = ds.create_ordered_zone(title="+x", data={"x": x, "y": 0 * x})
        back = ds.create_ordered_zone(title="-x", data={"x": x[::-1], "y": 0 * x})
        mixed = ds.create_fe_zone(
            zone_type="FELINESEG",
            title="mixed",
            data={"x": x, "y": 0 * x},
            node_map=np.array([[1, 0], [1, 2], [3, 2], [3, 4]]),
        )
        np.testing.assert_array_equal(along.normals()["Y"], -1.0)
        np.testing.assert_array_equal(mixed.normals()["Y"], [1, -1, 1, -1])
        for wall in (along, back, mixed):
            np.testing.assert_array_equal(wall.normals(toward=volume)["Y"], 1.0)
            nodal = wall.normals("nodal", toward=[volume])
            np.testing.assert_allclose(nodal["Y"], 1.0)

    def test_surfaces_3d(self) -> None:
        """Faces of an ordered and of an FE volume turn into them.

        The bottom of a brick, its corners in either order, as quadrilaterals and
        as triangles, turns up into the brick; its top turns down.
        """
        ds = Dataset()
        x, y, z = np.meshgrid([0.0, 1], [0.0, 1], [0.0, 1], indexing="ij")
        ordered = ds.create_ordered_zone(title="ordered", data={"x": x, "y": y, "z": z})
        corners = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
        top = [[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 1]]
        brick = np.array(corners + [[c[0], c[1], 1] for c in corners], float)
        fe = ds.create_fe_zone(
            zone_type="FEBRICK",
            title="fe",
            data=dict(zip("xyz", brick.T, strict=True)),
            node_map=[list(range(8))],
        )
        faces = {
            "up": (corners, [[0, 1, 2, 3]], 1.0),
            "down": (corners, [[0, 3, 2, 1]], 1.0),
            "triangles": (corners, [[0, 1, 2], [0, 3, 2]], 1.0),
            "top": (top, [[0, 1, 2, 3]], -1.0),
        }
        made = {}
        for title, (points, cells, _) in faces.items():
            points = np.array(points, float)
            made[title] = ds.create_fe_zone(
                zone_type="FEQUADRILATERAL" if len(cells[0]) == 4 else "FETRIANGLE",
                title=title,
                data=dict(zip("xyz", points.T, strict=True)),
                node_map=cells,
            )
        ds.set_grid("x", "y", "z")
        for title, (_, _, sign) in faces.items():
            for volume in (ordered, fe):
                n = made[title].normals(toward=volume).stack()
                np.testing.assert_allclose(n[:, 2], sign, err_msg=title)

    def test_no_volume_cell(self) -> None:
        """Cells whose nodes are in no volume cell keep their way, with a warning."""
        ds, volume = self._flow_2d()
        x = np.linspace(0, 2, 5)
        below = ds.create_ordered_zone(title="below", data={"x": x, "y": 0 * x - 1})
        with pytest.warns(UserWarning, match="4 of 4 cells"):
            n = below.normals(toward=volume)
        np.testing.assert_array_equal(n["Y"], -1.0)

    def test_degenerate_cells(self) -> None:
        """A volume of repeated nodes, a triangle as a quadrilateral, a prism and a
        tetrahedron as bricks, still holds the faces at them.

        Demonstrates:
        - The edge through the repeated node of the triangle turns into it
        - The faces of a prism and a tetrahedron through their repeated nodes turn
          into them
        """
        ds = Dataset()
        tri = ds.create_fe_zone(
            zone_type="FEQUADRILATERAL",
            title="triangle",
            data={"x": np.array([0.0, 1, 0]), "y": np.array([0.0, 0, 1])},
            node_map=[[0, 1, 2, 2]],
        )
        edge = ds.create_fe_zone(
            zone_type="FELINESEG",
            title="edge",
            data={"x": np.array([0.0, 1]), "y": np.array([1.0, 0])},
            node_map=[[0, 1]],
        )
        ds.set_grid("x", "y")
        n = edge.normals(toward=tri).stack()
        assert n[0, :2] @ [-1.0, -1.0] > 0  # toward the triangle's center
        ds = Dataset()
        # Prism: triangle (0, 1, 2) at z = 0 and (3, 4, 5) at z = 1
        xyz = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
        ])
        prism = ds.create_fe_zone(
            zone_type="FEBRICK",
            title="prism",
            data=dict(zip("xyz", xyz.T.astype(float), strict=True)),
            node_map=[[0, 1, 2, 2, 3, 4, 5, 5]],
        )
        tet_xyz = xyz[:4].astype(float) + [5.0, 0, 0]
        tet = ds.create_fe_zone(
            zone_type="FEBRICK",
            title="tet",
            data=dict(zip("xyz", tet_xyz.T, strict=True)),
            node_map=[[0, 1, 2, 2, 3, 3, 3, 3]],
        )
        slanted = ds.create_fe_zone(  # the prism's face x + y = 1, outward
            zone_type="FEQUADRILATERAL",
            title="slanted",
            data=dict(zip("xyz", xyz[[1, 2, 5, 4]].T.astype(float), strict=True)),
            node_map=[[0, 1, 2, 3]],
        )
        lid = ds.create_fe_zone(  # the tetrahedron's face x + y + z = 1
            zone_type="FETRIANGLE",
            title="lid",
            data=dict(zip("xyz", tet_xyz[[1, 2, 3]].T, strict=True)),
            node_map=[[0, 1, 2]],
        )
        ds.set_grid("x", "y", "z")
        for face, volume in ((slanted, prism), (lid, tet)):
            for flip in (False, True):
                if flip:
                    face.node_map[:] = face.node_map[:, ::-1]
                n = face.normals(toward=volume).stack()
                assert n[0] @ [1.0, 1.0, 0.0] < 0, face.title

    def test_coincident_nodes(self) -> None:
        """Volumes joined without merging their nodes hold the faces at the seam.

        Demonstrates:
        - Two quadrilaterals with nodes of their own at x = 1: both segments of a
          wall along them turn up
        - A wall with a node of its own at each end of every segment, too
        """
        ds = Dataset()
        volume = ds.create_fe_zone(
            zone_type="FEQUADRILATERAL",
            title="volume",
            data={
                "x": np.array([0.0, 1, 1, 0, 1, 2, 2, 1]),
                "y": np.array([0.0, 0, 1, 1, 0, 0, 1, 1]),
            },
            node_map=[[0, 1, 2, 3], [4, 5, 6, 7]],
        )
        wall = ds.create_ordered_zone(
            title="wall", data={"x": np.array([0.0, 1, 2]), "y": np.zeros(3)}
        )
        apart = ds.create_fe_zone(
            zone_type="FELINESEG",
            title="apart",
            data={"x": np.array([0.0, 1, 1, 2]), "y": np.zeros(4)},
            node_map=[[1, 0], [2, 3]],
        )
        ds.set_grid("x", "y")
        for zone in (wall, apart):
            n = zone.normals(toward=volume).stack()
            np.testing.assert_allclose(n[:, :2], [[0.0, 1.0], [0.0, 1.0]], atol=0)

    @pytest.mark.parametrize("gap", [1e-4, 1e-7])
    @pytest.mark.parametrize("x0", [0.0, 1000.0])
    @pytest.mark.parametrize("order", [[0, 1], [1, 0]])
    def test_nearest_cell(self, x0: float, order: list[int], gap: float) -> None:
        """A cell near the wall does not win over the cell at it.

        Demonstrates:
        - float32 quadrilaterals at y = 0 to 1 and y = -1 to -0.0001: the wall at
          y = 0 turns up, in either order of the cells
        - Far from x = 0 too: x = 1000 does not widen the tolerance in y
        - A gap of 1e-7, within the rounding of float32: both cells hold the wall,
          and the one at it decides
        """
        ds = Dataset()
        x = np.array([0, 1, 1, 0, 0, 1, 1, 0], dtype=np.float32) + np.float32(x0)
        y = np.array([0, 0, 1, 1, -1, -1, -gap, -gap], dtype=np.float32)
        cells = [[0, 1, 2, 3], [4, 5, 6, 7]]
        volume = ds.create_fe_zone(
            zone_type="FEQUADRILATERAL",
            title="volume",
            data={"x": x, "y": y},
            node_map=[cells[i] for i in order],
        )
        wall = ds.create_ordered_zone(
            title="wall",
            data={
                "x": np.array([0, 1], dtype=np.float32) + np.float32(x0),
                "y": np.zeros(2, dtype=np.float32),
            },
        )
        ds.set_grid("x", "y")
        n = wall.normals(toward=volume).stack()
        np.testing.assert_allclose(n[:, :2], [[0.0, 1.0]], atol=0)

    @pytest.mark.parametrize("gap", [1e-4, 1e-7])
    @pytest.mark.parametrize("x0", [0.0, 1000.0])
    @pytest.mark.parametrize("order", [[0, 1], [1, 0]])
    def test_nearest_zone(self, x0: float, order: list[int], gap: float) -> None:
        """The cell at the wall decides, whichever volume zone it is in.

        Demonstrates:
        - Ordered float32 zones of one cell at y = -1 to -gap and y = 0 to 1, in
          either order of *toward*: the wall at y = 0 turns up
        - Equally near cells in two zones: the first zone decides
        """
        ds = Dataset()
        x, y = np.meshgrid(
            np.array([0, 1], dtype=np.float32) + np.float32(x0),
            np.array([0, 1], dtype=np.float32),
            indexing="ij",
        )
        above = ds.create_ordered_zone(title="above", data={"x": x, "y": y})
        below = ds.create_ordered_zone(
            title="below",
            data={"x": x, "y": (y - 1) * np.float32(1 - gap) - np.float32(gap)},
        )
        wall = ds.create_ordered_zone(
            title="wall",
            data={"x": x[:, 0].copy(), "y": np.zeros(2, dtype=np.float32)},
        )
        ds.set_grid("x", "y")
        volumes = [[above, below][i] for i in order]
        n = wall.normals(toward=volumes).stack()
        np.testing.assert_allclose(n[:, :2], [[0.0, 1.0]], atol=0)
        mirror = ds.create_ordered_zone(title="mirror", data={"x": x, "y": -y})
        for first, second, up in ((above, mirror, 1.0), (mirror, above, -1.0)):
            n = wall.normals(toward=[first, second]).stack()
            np.testing.assert_allclose(n[:, :2], [[0.0, up]], atol=0)

    def test_toward_no_connectivity(self) -> None:
        """A volume whose connectivity is not assigned yet says so."""
        ds, _ = self._flow_2d()
        x = np.linspace(0, 2, 5)
        wall = ds.create_ordered_zone(title="wall", data={"x": x, "y": 0 * x})
        later = ds.create_fe_zone(
            zone_type="FEQUADRILATERAL", num_nodes=4, num_elements=1, title="later"
        )
        with pytest.raises(ValueError, match="'later' has no connectivity yet"):
            wall.normals(toward=later)

    def test_toward_dimension(self) -> None:
        """The zones *toward* must have cells of one dimension more."""
        ds, volume = self._flow_2d()
        x = np.linspace(0, 2, 5)
        wall = ds.create_ordered_zone(title="wall", data={"x": x, "y": 0 * x})
        with pytest.raises(ValueError, match="1-D cells"):
            wall.normals(toward=wall)
        with pytest.raises(ValueError, match="'wall' has 1-D cells"):
            wall.normals(toward=[volume, wall])
        with pytest.raises(TypeError, match="takes zones"):
            wall.normals(toward=["volume"])  # type: ignore[list-item]

    def test_float32_wall_layer(self) -> None:
        """Nodes match within the rounding of single precision, not the layer.

        A first cell 1e-5 high at a wall 1000 long: the wall's nodes match the
        volume's, not those 1e-5 above, in either precision.
        """
        for dtype in (np.float32, np.float64):
            ds = Dataset()
            x, y = np.meshgrid(
                np.linspace(0, 1000, 11), [0.0, 1e-5, 1.0], indexing="ij"
            )
            volume = ds.create_ordered_zone(
                title="v", data={"x": x.astype(dtype), "y": y.astype(dtype)}
            )
            wall = ds.create_ordered_zone(
                title="w",
                data={"x": x[::-1, 0].astype(dtype), "y": y[:, 0].astype(dtype)},
            )
            ds.set_grid("x", "y")
            np.testing.assert_array_equal(wall.normals(toward=volume)["Y"], 1.0)


class TestGuessGrid:
    @pytest.mark.parametrize(
        "names",
        [
            ["X", "Y", "Z"],
            ["x [m]", "y [m]", "z [m]"],
            ["CoordinateX", "CoordinateY", "CoordinateZ"],
            ["xgrid", "ygrid", "zgrid"],
            ["x_coord", "y_coord", "z_coord"],
        ],
    )
    def test_spellings(self, names) -> None:
        ds = _named(["p", *names])
        assert ds.guess_grid() == tuple(names)
        assert ds.grid == tuple(names)

    def test_most_axes_win(self) -> None:
        ds = _named(["x", "y", "xgrid", "ygrid", "zgrid"])
        assert ds.guess_grid() == ("xgrid", "ygrid", "zgrid")

    def test_cell_centered_is_not_a_coordinate(self) -> None:
        ds = _named(
            ["x", "y", "z", "xc", "x_coord", "y_coord", "z_coord"], {"x": "cell"}
        )
        assert ds.guess_grid() == ("x_coord", "y_coord", "z_coord")

    def test_nothing_found(self) -> None:
        ds = _named(["p", "q"])
        assert ds.guess_grid() == ()
        assert ds.grid == ()

    def test_mixed_spellings(self) -> None:
        ds = tecio.Dataset()
        ds.create_ordered_zone(
            title="a", data={n: np.zeros(2) for n in ("X", "Y", "z_grid", "p")}
        )
        _KEEP.append(ds)
        assert ds.guess_grid() == ("X", "Y", "z_grid")


class TestGuessVectors:
    def test_forms(self) -> None:
        names = ["x", "y", "z", "Velocity_X", "Velocity_Y", "Velocity_Z"]
        names += ["X Momentum", "Y Momentum", "Vx", "Vy", "xvel", "yvel", "zvel"]
        names += ["tau_x [Pa]", "tau_y [Pa]", "p", "max"]
        ds = _named(names)
        ds.guess_grid()
        found = ds.guess_vectors()
        assert found == {
            "Velocity": ("Velocity_X", "Velocity_Y", "Velocity_Z"),
            "tau": ("tau_x [Pa]", "tau_y [Pa]"),
            "Momentum": ("X Momentum", "Y Momentum"),
            "V": ("Vx", "Vy"),
            "vel": ("xvel", "yvel", "zvel"),
        }
        assert ds.vectors == found

    def test_tensor_components_left_out(self) -> None:
        ds = _named(["sxx", "syy", "szz", "sxy", "syz", "sxz"])
        assert ds.guess_vectors() == {}
        assert ds.guess_tensors() == {"s": ("sxx", "syy", "szz", "sxy", "syz", "sxz")}

    def test_uvw(self) -> None:
        ds = _named(["x", "y", "u", "v"])
        ds.guess_grid()
        assert ds.guess_vectors() == {"Velocity": ("u", "v")}

    def test_reference_variables(self) -> None:
        ds = _named(["a", "b", "c"])
        ds.set_reference_variable(u="a", v="b", w="c")
        assert ds.guess_vectors() == {"Momentum": ("a", "b", "c")}
        ds.set_vector("Momentum", None)
        ds.set_reference_property(vector_vars_are_velocity=True)
        assert ds.guess_vectors() == {"Velocity": ("a", "b", "c")}

    def test_location_mismatch_warns(self) -> None:
        ds = _named(["ax", "ay"], {"ax": "cell"})
        with pytest.warns(ComponentWarning, match="different value locations"):
            assert ds.guess_vectors() == {}

    def test_passive_in_part_warns(self) -> None:
        ds = _named(["ax", "ay"])
        ds.create_ordered_zone(title="b", data={"ax": np.ones(2)})
        with pytest.warns(ComponentWarning, match="passive in zone 'b'"):
            assert ds.guess_vectors() == {}

    def test_existing_groups_kept(self) -> None:
        ds = _named(["Vx", "Vy", "a", "b"])
        ds.set_vector("V", ["a", "b"])
        assert ds.guess_vectors() == {}
        assert ds.vectors == {"V": ("a", "b")}

    def test_guessed_groups_written(self, tmp_path: Path) -> None:
        ds = _named(["x", "y", "Velocity_X", "Velocity_Y"])
        ds.guess_grid()
        ds.guess_vectors()
        ds.write(tmp_path / "g.szplt")
        back = Dataset(tmp_path / "g.szplt")
        assert back.grid == ("x", "y")
        assert back.vectors == {"Velocity": ("Velocity_X", "Velocity_Y")}
