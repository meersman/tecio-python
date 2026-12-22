"""pytest test suite for :func:`tecio._copy.copy_zone`, the zone copy of the CLI tools.

Input files are made with :class:`tecio.Dataset`, copied zone by zone through
``copy_zone`` and read back, so that both the data and what the copy shares are checked.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from create_test_data import (
    create_fe_tri,
    create_poly_bconn_coarse,
    create_poly_bconn_fine,
)

import tecio
from tecio import Dataset, ZoneType
from tecio._copy import copy_zone

TESTS_DIR = Path(__file__).parent


def _shared_grid_file(path: Path) -> None:
    """Write zones A, B and C: C shares the grid and connectivity of B, A has its own.

    Every zone has a pressure ``p`` of its own.
    """
    x, y, nodes = create_fe_tri()
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    ds = Dataset(title="shared")
    ds.create_fe_zone(
        zone_type="FETRIANGLE",
        title="A",
        node_map=nodes.copy(),  # its own array, sharing is by identity
        data={"x": x + 10.0, "y": y.copy(), "p": np.array([1.0, 2.0, 3.0, 4.0])},
    )
    b = ds.create_fe_zone(
        zone_type="FETRIANGLE",
        title="B",
        node_map=nodes,
        data={"x": x, "y": y, "p": np.array([5.0, 6.0, 7.0, 8.0])},
    )
    c = ds.create_fe_zone(
        zone_type="FETRIANGLE",
        title="C",
        data={"x": b["x"], "y": b["y"], "p": np.array([9.0, 10.0, 11.0, 12.0])},
        num_nodes=4,
        num_elements=2,
    )
    c.share_connectivity(b)
    ds.set_grid(x="x", y="y")
    ds.write(path)


def _copy(
    src: Path, dst: Path, zones: list[int], *, remap: bool = True, **kwargs
) -> list[bool]:
    """Copy *zones* of *src* to *dst* in order, renumbering sharing if *remap*.

    Returns:
        Whether each zone was written.
    """
    written: list[bool] = []
    with (
        tecio.open(str(src), "r") as reader,
        tecio.open(
            str(dst),
            "w",
            title=reader.title,
            variables=reader.variable_names,
            file_type=reader.file_type,
        ) as writer,
    ):
        zone_map: dict[int, int] = {}
        for index in zones:
            zone_map[index] = writer.current_zone + 1
            done = copy_zone(
                reader.zones[index],
                writer,
                zone_map=zone_map if remap else None,
                **kwargs,
            )
            if not done:
                del zone_map[index]
            written.append(done)
    return written


class TestCopyZone:
    """Copying zones as the CLI tools do."""

    @pytest.mark.parametrize("ext", [".plt", ".szplt", ".dat"])
    def test_identity_copy_keeps_data_and_sharing(
        self, ext: str, output_path: Callable
    ) -> None:
        """A copy of every zone has the same arrays and the same sharing."""
        src = Path(output_path(f"copy_src{ext}"))
        dst = Path(output_path(f"copy_dst{ext}"))
        _shared_grid_file(src)
        assert _copy(src, dst, [0, 1, 2], remap=False) == [True, True, True]

        with tecio.open(str(src), "r") as a, tecio.open(str(dst), "r") as b:
            assert b.variable_names == a.variable_names
            for za, zb in zip(a.zones, b.zones, strict=True):
                assert zb.title == za.title
                assert zb.shared_connectivity == za.shared_connectivity
                np.testing.assert_array_equal(zb.node_map, za.node_map)
                for va, vb in zip(za.variables, zb.variables, strict=True):
                    assert vb.shared_zone == va.shared_zone
                    np.testing.assert_array_equal(vb.values, va.values)
            assert b.zones[2].shared_connectivity == 1
            assert b.zones[2].variables["x"].shared_zone == 1

    def test_subset_remaps_sharing(self, output_path: Callable) -> None:
        """Without zone A, zone C shares from zone B at its new index."""
        src = Path(output_path("subset_src.plt"))
        dst = Path(output_path("subset_dst.plt"))
        _shared_grid_file(src)
        assert _copy(src, dst, [1, 2]) == [True, True]

        with tecio.open(str(dst), "r") as r:
            assert [z.title for z in r.zones] == ["B", "C"]
            assert r.zones[1].shared_connectivity == 0
            assert r.zones[1].variables["x"].shared_zone == 0
            assert r.zones[1].variables["p"].shared_zone is None

    def test_missing_source_is_written_as_data(self, output_path: Callable) -> None:
        """Without zone B, zone C gets its grid and connectivity as its own data."""
        src = Path(output_path("alone_src.plt"))
        dst = Path(output_path("alone_dst.plt"))
        _shared_grid_file(src)
        assert _copy(src, dst, [2]) == [True]

        with (
            tecio.open(str(src), "r") as a,
            tecio.open(str(dst), "r") as b,
        ):
            zone = b.zones[0]
            assert zone.shared_connectivity is None
            assert zone.variables["x"].shared_zone is None
            np.testing.assert_array_equal(zone.node_map, a.zones[1].node_map)
            np.testing.assert_array_equal(
                zone.get_array("x"), a.zones[1].get_array("x")
            )

    def test_overrides(self, output_path: Callable) -> None:
        """Values, passive variables, metadata and aux data can be replaced."""
        src = Path(output_path("over_src.plt"))
        dst = Path(output_path("over_dst.plt"))
        _shared_grid_file(src)
        p = np.array([0.5, 0.25, 0.125, 0.0625])
        _copy(
            src,
            dst,
            [0],
            values={2: p},
            passive=[1],
            title="renamed",
            solution_time=2.5,
            strand_id=7,
            aux={"Source": "test"},
        )
        with tecio.open(str(dst), "r") as r:
            zone = r.zones[0]
            assert zone.title == "renamed"
            assert zone.solution_time == 2.5
            assert zone.strand_id == 7
            assert dict(zone.auxdata.items()) == {"Source": "test"}
            assert zone.variables["y"].is_passive()
            np.testing.assert_array_equal(zone.get_array("p"), p)

    def test_empty_aux_strips(self, output_path: Callable) -> None:
        """``aux={}`` writes the zone without its auxiliary data."""
        src = Path(output_path("strip_src.plt"))
        dst = Path(output_path("strip_dst.plt"))
        _shared_grid_file(src)
        _copy(src, dst, [0], aux={"Key": "value"})
        again = Path(output_path("strip_again.plt"))
        _copy(dst, again, [0], aux={})
        with tecio.open(str(again), "r") as r:
            assert len(r.zones[0].auxdata) == 0

    def test_variable_subset_and_union(self, output_path: Callable) -> None:
        """Output variables are chosen by source index, ``None`` is passive."""
        src = Path(output_path("union_src.plt"))
        dst = Path(output_path("union_dst.plt"))
        _shared_grid_file(src)
        with (
            tecio.open(str(src), "r") as reader,
            tecio.open(str(dst), "w", variables=["x", "y", "q", "p"]) as writer,
        ):
            assert copy_zone(reader.zones[0], writer, variables=[0, 1, None, 2])
        with tecio.open(str(dst), "r") as r:
            zone = r.zones[0]
            assert zone.variables["q"].is_passive()
            np.testing.assert_array_equal(
                zone.get_array("p"), np.array([1.0, 2.0, 3.0, 4.0])
            )

    def test_explicit_sharing(self, output_path: Callable) -> None:
        """``var_sharing`` and ``con_sharing`` share from a chosen output zone."""
        src = Path(output_path("explicit_src.plt"))
        dst = Path(output_path("explicit_dst.plt"))
        _shared_grid_file(src)
        with (
            tecio.open(str(src), "r") as reader,
            tecio.open(str(dst), "w", variables=reader.variable_names) as writer,
        ):
            copy_zone(reader.zones[1], writer)
            # Zone A has its own grid, made to share the one just written
            copy_zone(reader.zones[0], writer, var_sharing={0: 0, 1: 0}, con_sharing=0)
        with tecio.open(str(dst), "r") as r:
            zone = r.zones[1]
            assert zone.shared_connectivity == 0
            assert zone.variables["x"].shared_zone == 0
            assert zone.variables["p"].shared_zone is None

    def test_zone_with_no_data_of_its_own_is_skipped(
        self, output_path: Callable
    ) -> None:
        """A zone left with only passive and shared variables is not written."""
        src = Path(output_path("skip_src.plt"))
        dst = Path(output_path("skip_dst.plt"))
        _shared_grid_file(src)
        with pytest.warns(tecio.EmptyZoneWarning):
            assert _copy(src, dst, [1, 2], passive=[2]) == [True, False]


class TestCopyPoly:
    """Boundary connections of poly zones follow the zones written."""

    @staticmethod
    def _bconn_file(path: Path) -> None:
        fx, fy, ffaces, fleft, fright = create_poly_bconn_fine()
        cx, cy, cfaces, cleft, cright, counts, elems, zones = create_poly_bconn_coarse()
        ds = Dataset()
        ds.create_poly_zone(
            title="fine",
            zone_type="FEPOLYGON",
            data={"x": fx.astype(float), "y": fy.astype(float)},
            face_nodes=ffaces,
            face_left_elements=fleft,
            face_right_elements=fright,
        )
        ds.create_poly_zone(
            title="coarse",
            zone_type="FEPOLYGON",
            data={"x": cx.astype(float), "y": cy.astype(float)},
            face_nodes=cfaces,
            face_left_elements=cleft,
            face_right_elements=cright,
            boundary_connection_counts=counts,
            boundary_connection_elements=elems,
            boundary_connection_zones=zones,
        )
        ds.write(path)

    def test_connections_kept(self, output_path: Callable) -> None:
        src = Path(output_path("bconn_src.plt"))
        dst = Path(output_path("bconn_dst.plt"))
        self._bconn_file(src)
        _copy(src, dst, [0, 1])
        with tecio.open(str(dst), "r") as r:
            coarse = r.zones[1]
            assert coarse.num_boundary_faces == 2
            np.testing.assert_array_equal(coarse.boundary_connection_zones, 0)

    def test_connections_to_dropped_zone_removed(self, output_path: Callable) -> None:
        src = Path(output_path("bconn_drop_src.plt"))
        dst = Path(output_path("bconn_drop_dst.plt"))
        self._bconn_file(src)
        with pytest.warns(UserWarning, match="dropped 4 boundary connection"):
            _copy(src, dst, [1])
        with tecio.open(str(dst), "r") as r:
            coarse = r.zones[0]
            assert coarse.zone_type is ZoneType.FEPOLYGON
            assert coarse.num_boundary_faces == 0


@pytest.fixture(scope="module")
def face_neighbor_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The Onera zones written with their face-neighbor connections."""
    path = tmp_path_factory.mktemp("face_neighbors") / "onera_fn.plt"
    ds = Dataset(TESTS_DIR / "Onera.plt")
    out = Dataset()
    for zone in ds.zones:
        node_map = np.asarray(zone.node_map)
        neighbors = tecio.cell_face_neighbors(node_map, zone.zone_type)
        cells, faces = np.nonzero(neighbors >= 0)
        connections = np.column_stack([cells, faces, neighbors[cells, faces]])
        out.create_fe_zone(
            title=zone.title,
            zone_type=zone.zone_type,
            node_map=node_map,
            data={n: zone.get_array(n) for n in ds.variable_names},
            face_neighbors=connections.ravel(),
        )
    out.write(path)
    return path


class TestCopyFaceNeighbors:
    """Face-neighbor connections are copied where the format holds them."""

    @pytest.fixture(autouse=True)
    def _source(self, face_neighbor_file: Path) -> None:
        self.SOURCE = face_neighbor_file

    def _modes(self, path: Path) -> list:
        with tecio.open(str(path), "r") as r:
            return [z.face_neighbor_mode for z in r.zones]

    def test_plt_keeps_face_neighbors(self, output_path: Callable) -> None:
        local = tecio.FaceNeighborMode.LOCAL_ONE_TO_ONE
        assert self._modes(self.SOURCE) == [local, local]
        dst = Path(output_path("fn_copy.plt"))
        _copy(self.SOURCE, dst, [0, 1], remap=False)
        assert self._modes(dst) == self._modes(self.SOURCE)
        with tecio.open(str(self.SOURCE), "r") as a, tecio.open(str(dst), "r") as b:
            np.testing.assert_array_equal(
                b.zones[0].get_face_connections(), a.zones[0].get_face_connections()
            )

    def test_face_neighbors_can_be_left_out(self, output_path: Callable) -> None:
        dst = Path(output_path("fn_none.plt"))
        _copy(self.SOURCE, dst, [0, 1], remap=False, face_neighbors=False)
        assert self._modes(dst) == [None, None]

    def test_szplt_drops_face_neighbors(self, output_path: Callable) -> None:
        dst = Path(output_path("fn_copy.szplt"))
        _copy(self.SOURCE, dst, [0, 1], remap=False)
        assert self._modes(dst) == [None, None]

    def test_append_keeps_face_neighbors(self, tmp_path: Path) -> None:
        """Appending to a file copies its face neighbors with its zones."""
        path = tmp_path / "append.plt"
        shutil.copy(self.SOURCE, path)
        with tecio.open(str(path), "a") as tec:
            assert tec.current_zone == 1
        assert self._modes(path) == self._modes(self.SOURCE)
