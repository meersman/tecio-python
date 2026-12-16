#!/usr/bin/env python3
"""pytest tests for the zone creation methods of :class:`tecio.Dataset`.

Each test builds a zone start to finish and checks it, so it doubles as a reference:

* One method per zone type: ``create_ordered_zone``, ``create_fe_zone``,
  ``create_femixed_zone`` and ``create_poly_zone``. Every argument is a keyword and
  optional, and the arguments shared by all methods have the same names.
* A finite-element zone is made from its connectivity, or from the counts it will
  have. The counts fix the shape of every array, so arrays are checked as they are
  assigned and the connectivity assigned later is checked against them.
* A zone with counts but no connectivity can hold and share variables. It cannot be
  converted or written, and ``validate()`` says why.

Run directly:

    $ python tests/test_dataset_create.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

import tecio
from tecio import Dataset, FeCellShape, ValueLocation, ZoneType

# Two triangles on the unit square, and the same square as two quadrilateral halves
SQUARE_X = np.array([0.0, 1.0, 1.0, 0.0])
SQUARE_Y = np.array([0.0, 0.0, 1.0, 1.0])
TRIANGLES = np.array([[0, 1, 2], [0, 2, 3]])

# A quadrilateral and a triangle: five nodes, two cells in two sections
MIXED_X = np.array([0.0, 1.0, 1.0, 0.0, 2.0])
MIXED_Y = np.array([0.0, 0.0, 1.0, 1.0, 0.5])
MIXED_SHAPES = [FeCellShape.QUADRILATERAL, FeCellShape.TRIANGLE]
MIXED_MAPS = [np.array([[0, 1, 2, 3]]), np.array([[1, 4, 2]])]

# Two square polygons side by side: six nodes, seven edges, two cells
POLY_X = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
POLY_Y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
POLY_NODES = np.array([0, 1, 1, 2, 2, 5, 5, 4, 4, 3, 3, 0, 1, 4])
POLY_LEFT = np.array([0, 1, 1, 1, 0, 0, 0])
POLY_RIGHT = np.array([-1, -1, -1, -1, -1, -1, 1])


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, away from an alias file of the machine."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


class TestOrdered:
    """An ordered zone is initialized by its dimensions or its first nodal array."""

    def test_ordered_zone_states(self) -> None:
        """Demonstrates the three ways a zone gets its dimensions."""
        ds = Dataset()
        plate = ds.create_ordered_zone(
            title="plate",
            data={"x": np.zeros((4, 3)), "p": np.zeros((3, 2))},
            solution_time=0.5,
            strand_id=1,
            aux={"origin": "test"},
        )
        sized = ds.create_ordered_zone(dimensions=(5, 2))
        later = ds.create_ordered_zone()

        assert plate.shape == (4, 3)
        assert plate.variables["p"].value_location is ValueLocation.CELL_CENTERED
        assert (plate.solution_time, plate.strand_id) == (0.5, 1)
        assert sized.shape == (5, 2)
        assert sized.title == "Zone 2"
        assert not later.is_initialized
        assert "uninitialized" in repr(later)
        assert "initialized, I=5, J=2, K=1" in repr(sized)
        assert "uninitialized=1" in repr(ds)

        later["x"] = np.zeros(7)
        assert later.is_initialized
        assert "uninitialized" not in repr(ds)

    def test_arguments_are_keywords_of_the_zone_type(self) -> None:
        ds = Dataset()
        with pytest.raises(TypeError):
            ds.create_ordered_zone("plate")  # type: ignore[misc]
        with pytest.raises(TypeError):
            ds.create_ordered_zone(node_map=TRIANGLES)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            ds.create_fe_zone(zone_type="FETRIANGLE", dimensions=(2, 2))  # type: ignore[call-arg]
        assert len(ds.zones) == 0


class TestFiniteElement:
    """A classic finite-element zone, from its node map or from its counts."""

    def test_node_map_to_file(self, tmp_path: Path) -> None:
        """Two triangles from a node map, written and read back."""
        ds = Dataset()
        zone = ds.create_fe_zone(
            zone_type=ZoneType.FETRIANGLE,
            node_map=TRIANGLES,
            data={"x": SQUARE_X, "y": SQUARE_Y, "c": np.array([1.0, 2.0])},
            title="square",
        )
        assert (zone.num_nodes, zone.num_elements) == (4, 2)
        assert zone.variables["c"].value_location is ValueLocation.CELL_CENTERED
        assert zone.validate(raise_errors=False) == []
        assert "no connectivity" not in repr(zone)

        path = tmp_path / "square.szplt"
        ds.write(path)
        back = Dataset(path)
        np.testing.assert_array_equal(back.zones[0].node_map, TRIANGLES)
        np.testing.assert_array_equal(back.zones[0]["c"], [1.0, 2.0])

    def test_counts_first_then_node_map(self, tmp_path: Path) -> None:
        """Arrays are checked against the counts, the node map is assigned later."""
        ds = Dataset()
        zone = ds.create_fe_zone(
            zone_type="FETRIANGLE", num_nodes=4, num_elements=2, title="later"
        )
        assert zone.node_map is None
        assert "initialized, N=4, E=2, no connectivity" in repr(zone)
        assert "no_connectivity=1" in repr(ds)

        # Sizes decide the location, and wrong sizes are refused
        zone["x"], zone["y"] = SQUARE_X, SQUARE_Y
        zone["c"] = np.array([1.0, 2.0])
        assert zone.variables["c"].value_location is ValueLocation.CELL_CENTERED
        with pytest.raises(ValueError, match="do not fit"):
            zone["bad"] = np.zeros(3)

        # Nothing needs the connectivity until it is converted or written
        with pytest.raises(ValueError, match="no connectivity yet"):
            zone["c"].as_nodal()
        with pytest.raises(ValueError, match="no connectivity yet"):
            ds.write(tmp_path / "early.szplt")
        assert not (tmp_path / "early.szplt").exists()
        problems = zone.validate(raise_errors=False)
        assert len(problems) == 1
        assert "has no connectivity yet" in problems[0]

        # The node map is checked against the counts
        with pytest.raises(ValueError, match="1 cells, num_elements is 2"):
            zone.node_map = TRIANGLES[:1]
        with pytest.raises(ValueError, match="past 4 nodes"):
            zone.node_map = [[0, 1, 2], [0, 2, 9]]
        assert zone.node_map is None

        zone.node_map = TRIANGLES
        np.testing.assert_array_equal(zone.node_map, TRIANGLES)
        assert zone.validate(raise_errors=False) == []
        assert "no_connectivity" not in repr(ds)
        np.testing.assert_allclose(zone["c"].as_nodal(), [1.5, 1.0, 1.5, 2.0])
        ds.write(tmp_path / "done.szplt")
        assert Dataset(tmp_path / "done.szplt").zones[0].num_elements == 2

    def test_counts_and_node_map_must_agree(self) -> None:
        ds = Dataset()
        with pytest.raises(ValueError, match="num_elements is 3"):
            ds.create_fe_zone(
                zone_type="FETRIANGLE", node_map=TRIANGLES, num_elements=3
            )
        with pytest.raises(ValueError, match="past 3 nodes"):
            ds.create_fe_zone(zone_type="FETRIANGLE", node_map=TRIANGLES, num_nodes=3)
        # More nodes than the node map reaches is allowed, they may be unconnected
        zone = ds.create_fe_zone(
            zone_type="FETRIANGLE", node_map=TRIANGLES, num_nodes=6, num_elements=2
        )
        assert zone.num_nodes == 6

    def test_zone_type_and_topology_are_required(self) -> None:
        ds = Dataset()
        with pytest.raises(ValueError, match="needs a node_map, or the counts"):
            ds.create_fe_zone(zone_type="FETRIANGLE")
        with pytest.raises(ValueError, match="Missing: num_elements"):
            ds.create_fe_zone(zone_type="FETRIANGLE", num_nodes=4)
        with pytest.raises(ValueError, match="positive"):
            ds.create_fe_zone(zone_type="FETRIANGLE", num_nodes=0, num_elements=1)
        with pytest.raises(ValueError, match="need a node_map"):
            ds.create_fe_zone(
                zone_type="FETRIANGLE", num_nodes=4, num_elements=2, face_neighbors=[0]
            )
        with pytest.raises(TypeError):
            ds.create_fe_zone(node_map=TRIANGLES)  # type: ignore[call-arg]
        assert len(ds.zones) == 0

    def test_wrong_method_names_the_right_one(self) -> None:
        ds = Dataset()
        for kind, use in [
            ("ORDERED", "create_ordered_zone"),
            ("FEMIXED", "create_femixed_zone"),
            ("FEPOLYGON", "create_poly_zone"),
        ]:
            with pytest.raises(ValueError, match=use):
                ds.create_fe_zone(zone_type=kind, num_nodes=4, num_elements=2)
        for kind, use in [
            ("FEBRICK", "create_fe_zone"),
            ("ORDERED", "create_ordered_zone"),
        ]:
            with pytest.raises(ValueError, match=use):
                ds.create_poly_zone(zone_type=kind, num_nodes=4, num_elements=1)
        with pytest.raises(ValueError, match="Unknown zone type"):
            ds.create_fe_zone(zone_type="FEHEXAGON", num_nodes=4, num_elements=2)

    def test_variables_are_shared_before_the_connectivity(self) -> None:
        """Same-sized zones share arrays, and connectivity once there is a source."""
        ds = Dataset()
        source = ds.create_fe_zone(
            zone_type="FETRIANGLE",
            node_map=TRIANGLES,
            data={"x": SQUARE_X, "y": SQUARE_Y},
            title="source",
        )
        target = ds.create_fe_zone(
            zone_type="FETRIANGLE",
            num_nodes=4,
            num_elements=2,
            data={"x": source["x"], "y": source["y"]},
            title="target",
        )
        assert target.variables["x"].shared_zone is not None
        assert target.node_map is None

        target.share_connectivity(source)
        assert target.shared_connectivity == 0
        np.testing.assert_array_equal(target.node_map, TRIANGLES)

        other = ds.create_fe_zone(
            zone_type="FETRIANGLE", num_nodes=3, num_elements=1, title="other"
        )
        with pytest.raises(ValueError, match="cannot share"):
            other.share_connectivity(source)
        with pytest.raises(ValueError, match="cannot share"):
            source.share_connectivity(other)
        other["x"], other["y"] = np.zeros(3), np.zeros(3)
        with pytest.raises(ValueError, match="no connectivity yet"):
            ds.write("never.szplt")
        assert not Path("never.szplt").exists()


class TestFeMixed:
    """A FEMIXED zone, from its sections or from the total counts."""

    def test_sections_to_file(self, tmp_path: Path) -> None:
        ds = Dataset()
        zone = ds.create_femixed_zone(
            cell_shapes=MIXED_SHAPES,
            node_maps=MIXED_MAPS,
            data={"x": MIXED_X, "y": MIXED_Y, "c": np.array([1.0, 2.0])},
            title="mixed",
        )
        assert (zone.num_nodes, zone.num_elements, zone.num_sections) == (5, 2, 2)
        assert zone.section_num_elements == (1, 1)
        assert zone.variables["c"].value_location is ValueLocation.CELL_CENTERED

        ds.write(tmp_path / "mixed.szplt")
        back = Dataset(tmp_path / "mixed.szplt").zones[0]
        assert back.section_shapes == tuple(MIXED_SHAPES)

    def test_counts_first_then_sections(self) -> None:
        ds = Dataset()
        zone = ds.create_femixed_zone(num_nodes=5, num_elements=2, title="later")
        assert zone.section_shapes is None
        assert zone.node_maps is None
        assert zone.num_sections == 0
        assert "no connectivity" in repr(zone)
        zone["x"], zone["y"] = MIXED_X, MIXED_Y
        zone["c"] = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="cell dimension"):
            zone.cell_dimension  # noqa: B018
        assert "set_sections" in zone.validate(raise_errors=False)[0]

        with pytest.raises(ValueError, match="3 cells, num_elements is 2"):
            zone.set_sections(MIXED_SHAPES, [MIXED_MAPS[0], [[1, 4, 2], [0, 1, 4]]])
        with pytest.raises(ValueError, match="past 5 nodes"):
            zone.set_sections(MIXED_SHAPES, [MIXED_MAPS[0], [[1, 7, 2]]])
        assert zone.node_maps is None

        zone.set_sections(MIXED_SHAPES, MIXED_MAPS)
        assert zone.num_sections == 2
        assert zone.cell_dimension == 2
        assert zone.validate(raise_errors=False) == []

    def test_wrong_method_and_missing_sections(self) -> None:
        ds = Dataset()
        with pytest.raises(ValueError, match="needs cell_shapes and node_maps"):
            ds.create_femixed_zone()
        with pytest.raises(ValueError, match="one of each per section"):
            ds.create_femixed_zone(cell_shapes=MIXED_SHAPES)
        with pytest.raises(ValueError, match="num_elements is 3"):
            ds.create_femixed_zone(
                cell_shapes=MIXED_SHAPES, node_maps=MIXED_MAPS, num_elements=3
            )
        with pytest.raises(AttributeError):
            ds.create_fe_zone(zone_type="FETRIANGLE", node_map=TRIANGLES).set_sections(
                MIXED_SHAPES, MIXED_MAPS
            )


class TestPoly:
    """A polygon zone, from its faces or from the counts."""

    def test_faces_are_checked_against_the_counts(self) -> None:
        ds = Dataset()
        zone = ds.create_poly_zone(
            zone_type="FEPOLYGON",
            face_nodes=POLY_NODES,
            face_left_elements=POLY_LEFT,
            face_right_elements=POLY_RIGHT,
            num_nodes=6,
            num_elements=2,
            num_faces=7,
            data={"x": POLY_X, "y": POLY_Y, "c": np.array([1.0, 2.0])},
            title="poly",
        )
        assert (zone.num_nodes, zone.num_elements, zone.num_faces) == (6, 2, 7)
        np.testing.assert_array_equal(zone.face_nodes, POLY_NODES)
        assert zone.validate(raise_errors=False) == []
        with pytest.raises(ValueError, match="num_faces is 6"):
            ds.create_poly_zone(
                zone_type="FEPOLYGON",
                face_nodes=POLY_NODES,
                face_left_elements=POLY_LEFT,
                face_right_elements=POLY_RIGHT,
                num_faces=6,
            )

    def test_counts_first_then_faces(self) -> None:
        ds = Dataset()
        zone = ds.create_poly_zone(
            zone_type=ZoneType.FEPOLYGON,
            num_nodes=6,
            num_elements=2,
            num_faces=7,
            title="later",
        )
        assert zone.face_nodes is None
        assert zone.face_left_elements is None
        assert zone.num_faces == 7
        assert "no connectivity" in repr(zone)
        zone["x"], zone["y"] = POLY_X, POLY_Y
        zone["c"] = np.array([1.0, 2.0])
        assert zone.variables["c"].value_location is ValueLocation.CELL_CENTERED
        assert "set_faces" in zone.validate(raise_errors=False)[0]
        with pytest.raises(ValueError, match="no connectivity yet"):
            zone["c"].as_nodal()

        with pytest.raises(ValueError, match="num_faces is 7"):
            zone.set_faces(POLY_NODES[:-2], POLY_LEFT[:-1], POLY_RIGHT[:-1])
        with pytest.raises(ValueError, match="past 2 cells"):
            zone.set_faces(POLY_NODES, [0, 1, 1, 1, 0, 0, 2], POLY_RIGHT)
        assert zone.face_nodes is None

        zone.set_faces(POLY_NODES, POLY_LEFT, POLY_RIGHT)
        np.testing.assert_array_equal(zone.face_right_elements, POLY_RIGHT)
        assert zone.validate(raise_errors=False) == []
        assert zone["c"].as_nodal().shape == (6,)

    def test_polyhedron_needs_face_node_counts(self) -> None:
        ds = Dataset()
        with pytest.raises(ValueError, match="face_node_counts"):
            ds.create_poly_zone(
                zone_type="FEPOLYHEDRON",
                face_nodes=[0, 1, 2],
                face_left_elements=[0],
                face_right_elements=[-1],
            )
        with pytest.raises(ValueError, match="Missing: num_faces"):
            ds.create_poly_zone(zone_type="FEPOLYGON", num_nodes=6, num_elements=2)
        zone = ds.create_poly_zone(
            zone_type="FEPOLYHEDRON", num_nodes=4, num_elements=1, num_faces=4
        )
        assert zone.face_node_counts is None
        assert zone.zone_type is ZoneType.FEPOLYHEDRON


class TestDetachedZones:
    """``tecio.Zone`` still builds a zone that belongs to no dataset."""

    def test_zone_with_counts_joins_a_dataset(self) -> None:
        zone = tecio.Zone(
            "free",
            "FETRIANGLE",
            {"x": SQUARE_X, "y": SQUARE_Y},
            num_nodes=4,
            num_elements=2,
        )
        assert zone.node_map is None
        ds = Dataset()
        ds.add_zone(zone)
        zone.node_map = TRIANGLES
        assert ds.zones[0].validate(raise_errors=False) == []

    def test_copy_keeps_the_counts(self) -> None:
        ds = Dataset()
        zone = ds.create_fe_zone(
            zone_type="FEQUADRILATERAL", num_nodes=6, num_elements=2
        )
        clone = zone.copy(deep=True)
        assert clone.node_map is None
        assert (clone.num_nodes, clone.num_elements) == (6, 2)
        clone.node_map = [[0, 1, 4, 3], [1, 2, 5, 4]]
        assert zone.node_map is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
