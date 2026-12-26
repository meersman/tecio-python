#!/usr/bin/env python3
"""pytest test suite for all tecio CLI tools.

Onera test file contents (confirmed via tecdump):
    Zones  : 2
        Zone 1 — FluidVolume   FEBRICK        46 417 nodes / 43 008 elements
        Zone 2 — WingSurface   FEQUADRILATERAL  1 453 nodes /  1 408 elements
    Variables : 18
        1 x, 2 y, 3 z, 4 Density, 5 Momentum U, 6 Momentum V, 7 Momentum W,
        8 Energy, 9 SA Turbulent Eddy Viscosity, 10 Pressure, 11 Temperature,
        12 Pressure_Coefficient, 13 Mach, 14 Laminar_Viscosity,
        15 Skin_Friction_Coefficient, 16 Heat_Flux, 17 Y_Plus, 18 Eddy_Viscosity
    Both zones: static (strand 0, solution_time 0.0), all variables NODAL FLOAT.
    Zone 2 has zone-level aux data.

Design notes:
    - All ``main()`` functions return int. All error-path assertions use
      ``assert ret == 1`` — no ``pytest.raises(SystemExit)`` needed.
      (Requires the tecscale and tecmerge patches that replace sys.exit calls
      in helper functions with return-None / raise-FileNotFoundError.)
    - File-writing tests use pytest's ``tmp_path`` fixture; the ``tests/``
      directory is never modified.
    - ``tecstats --csv`` auto-names the CSV next to the input, so those tests
      copy the source file into ``tmp_path`` first.
    - The ``onera_path`` fixture is parametrised over all three formats;
      single-format tests reference ``_ONERA["szplt"]`` directly.
    - Both Onera zones are FE, so ``tecslice`` IJK flags produce verbatim
      copies with a warning. Tests verify the warning and zone count.

Test files required in ``tests/``:
    Onera.szplt  Onera.plt  Onera.dat
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from create_test_data import create_fe_two_bricks, create_femixed_volume, create_ordered
from helpers import reordered_node_maps, scramble_zone

import tecio
from tecio import DataType, ValueLocation, ZoneType
from tecio.cli.tec2mat import main as tec2mat
from tecio.cli.tecaux import main as tecaux
from tecio.cli.tecdump import main as tecdump
from tecio.cli.tecextract import main as tecextract
from tecio.cli.tecfix import main as tecfix
from tecio.cli.tecmerge import main as tecmerge
from tecio.cli.teconvert import main as teconvert
from tecio.cli.tecscale import main as tecscale
from tecio.cli.tecslice import main as tecslice
from tecio.cli.tecstack import main as tecstack
from tecio.cli.tecstats import main as tecstats
from tecio.cli.tectable import main as tectable

try:
    import scipy.io as sio
except ImportError:  # pragma: no cover -> tec2mat requires scipy
    sio = None

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

_TEST_DIR = Path(tecio.__file__).parent.parent / "tests"
_FORMATS = ["szplt", "plt", "dat"]
_ONERA: dict[str, Path] = {fmt: _TEST_DIR / f"Onera.{fmt}" for fmt in _FORMATS}

_NUM_ZONES = 2
_NUM_VARS = 18

# Per-zone (nodes, elements, nodes_per_cell) -- FluidVolume FEBrick, WingSurface
# FEQuad. Used only by the tec2mat tests below.
_Z1_NODES, _Z1_ELEMS, _Z1_NPC = 46417, 43008, 8
_Z2_NODES, _Z2_ELEMS, _Z2_NPC = 1453, 1408, 4


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _is_readable(path: Path) -> bool:
    """Return True if *path* can be opened as a valid Tecplot file."""
    try:
        with tecio.open(str(path), "r") as r:
            return r.num_vars > 0
    except Exception:
        return False


def _copy_onera(src_fmt: str, dst_dir: Path, name: str) -> Path:
    """Copy an Onera file into *dst_dir* under *name*, preserving extension.

    Returns:
        Path of the copy.
    """
    src = _ONERA[src_fmt]
    dst = dst_dir / f"{name}{src.suffix}"
    shutil.copy(src, dst)
    return dst


def _load_mat(path: Path, *, squeeze: bool = True) -> dict[str, Any]:
    """Load a ``.mat`` file as MATLAB structs (``mat_struct`` objects).

    Used only by the tec2mat tests.

    Returns:
        The loaded MATLAB variables.
    """
    return sio.loadmat(str(path), struct_as_record=False, squeeze_me=squeeze)


def _struct(container: dict[str, Any], name: str) -> Any:
    """Return struct *name*, unwrapping the 1x1 object array left by squeeze=False.

    Used only by the tec2mat tests.
    """
    obj = container[name]
    if isinstance(obj, np.ndarray):
        obj = obj.reshape(-1)[0]
    return obj


def _write_synthetic_ijk(path: Path) -> None:
    """Write a small 2-zone ASCII DAT exercising passive and shared variables.

    Zone 1 (``Z1``) has all three variables active. Zone 2 (``Z2``) shares
    variable 1 from zone 1, marks variable 2 passive, and keeps variable 3
    active. Each active array has four values.

    Ordered (IJK) zones have no connectivity, so this only exercises
    variable sharing -- see ``shared_dataset``/``shared_path`` above for FE
    zones with connectivity sharing too.
    """
    x = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    y = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    p = np.array([10.0, 11.0, 12.0, 13.0], dtype=np.float64)
    p2 = np.array([20.0, 21.0, 22.0, 23.0], dtype=np.float64)
    with tecio.open(str(path), "w", title="syn", variables=["x", "y", "p"]) as w:
        w.write_ordered_zone(data=[x, y, p], title="Z1")
        w.write_ordered_zone(
            data=[p2],
            title="Z2",
            passive_vars={"y"},
            var_sharing={"x": 0},
        )


def _read_zones(path: Path) -> list[dict[str, Any]]:
    """Read every zone of *path* into a plain dict for comparisons.

    Returns:
        dict: zone data as a dictionary after writing to file.
    """
    zones: list[dict[str, Any]] = []
    with tecio.open(str(path), "r") as r:
        for zone in r.zones:
            info: dict[str, Any] = {
                "title": zone.title,
                "poly": isinstance(zone, tecio.TecplotPolyZoneReader),
                "zone_type": zone.zone_type,
                "strand_id": zone.strand_id,
                "solution_time": zone.solution_time,
                "aux": dict(zone.auxdata.items()),
                "variables": [
                    (v.name, v.is_passive(), v.shared_zone, v.value_location)
                    for v in zone.variables
                ],
                "data": {
                    v.name: np.array(zone.get_array(v.name))
                    for v in zone.variables
                    if not v.is_passive() and zone.get_array(v.name) is not None
                },
            }
            if info["poly"]:
                info["shared_connectivity"] = zone.shared_connectivity
                info["num_boundary_faces"] = zone.num_boundary_faces
                for key in _FACE_KEYS + _BCONN_KEYS:
                    info[key] = np.array(getattr(zone, key))
            zones.append(info)
    return zones


def _assert_same_zones(
    got: list[dict[str, Any]],
    expected: list[dict[str, Any]],
    *,
    check_aux: bool = True,
) -> None:
    """Assert two zone lists from :func:`_read_zones` hold the same data."""
    assert len(got) == len(expected)
    for i, (g, e) in enumerate(zip(got, expected, strict=True)):
        for key in ("title", "poly", "zone_type", "strand_id", "variables"):
            assert g[key] == e[key], f"zone {i} {key}"
        assert g["solution_time"] == pytest.approx(e["solution_time"])
        if check_aux:
            assert g["aux"] == e["aux"], f"zone {i} aux"
        assert g["data"].keys() == e["data"].keys()
        for name, values in e["data"].items():
            np.testing.assert_allclose(g["data"][name], values, rtol=1e-6)
        if e["poly"]:
            assert g["shared_connectivity"] == e["shared_connectivity"]
            assert g["num_boundary_faces"] == e["num_boundary_faces"]
            # A zone sharing connectivity reads the face map of its source zone.
            for key in _FACE_KEYS + _BCONN_KEYS:
                np.testing.assert_array_equal(g[key], e[key], err_msg=f"zone {i} {key}")


# --------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def meta() -> dict:
    """Dataset metadata from Onera.szplt, read once per test session.

    Returns:
        Number of zones and variables, and the variable names.
    """
    with tecio.open(str(_ONERA["szplt"]), "r") as r:
        return {
            "num_zones": r.num_zones,
            "num_vars": r.num_vars,
            "variables": r.variable_names,
        }


@pytest.fixture(params=_FORMATS)
def onera_path(request) -> Path:
    """Yield the Onera input file for each supported format.

    Returns:
        Path of the Onera file in the current format.
    """
    return _ONERA[request.param]


# --------------------------------------------------------------------------------------
# Shared-data fixture
# --------------------------------------------------------------------------------------


def _write_shared_dataset(path: Path) -> None:
    """Write a 3-zone FETETRAHEDRON dataset with real variable/connectivity sharing.

    Zone 0 (t=0.0): owns x, y, z, connectivity, c, and w.
    Zone 1 (t=1.0): shares x, y, z, connectivity, and w from zone 0; c is its own.
    Zone 2 (t=2.0): shares x, y, z, and connectivity from zone 0, and shares c from zone
                    1.
    """
    x = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    y = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    z = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    nodes = np.array([[0, 1, 2, 3]], dtype=np.int64)
    c1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    c2 = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    w1 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    w3 = np.array([50.0, 60.0, 70.0, 80.0], dtype=np.float64)

    with tecio.open(str(path), "w", variables=["x", "y", "z", "c", "w"]) as w:
        w.write_fe_zone(
            zone_type=ZoneType.FETETRAHEDRON,
            data=[x, y, z, c1, w1],
            node_map=nodes,
            title="Zone1_Owner",
            strand_id=1,
            solution_time=0.0,
        )
        w.write_fe_zone(
            zone_type=ZoneType.FETETRAHEDRON,
            data=[c2],
            var_sharing={"x": 0, "y": 0, "z": 0, "w": 0},
            con_sharing=0,
            title="Zone2_SharesFromZone1",
            strand_id=1,
            solution_time=1.0,
        )
        w.write_fe_zone(
            zone_type=ZoneType.FETETRAHEDRON,
            data=[w3],
            var_sharing={"x": 0, "y": 0, "z": 0, "c": 1},
            con_sharing=0,
            title="Zone3_SharesFromZone1And2",
            strand_id=1,
            solution_time=2.0,
        )


@pytest.fixture(scope="session")
def shared_dataset(tmp_path_factory) -> dict[str, Path]:
    """Write the shared dataset once per session, in every format.

    Returns:
        Path of the dataset file for each format.
    """
    out_dir = tmp_path_factory.mktemp("shared_dataset")
    paths: dict[str, Path] = {}
    for fmt, ext in zip(_FORMATS, ["szplt", "plt", "dat"], strict=True):
        p = out_dir / f"shared.{ext}"
        _write_shared_dataset(p)
        paths[fmt] = p
    return paths


@pytest.fixture(params=_FORMATS)
def shared_path(request, shared_dataset: dict[str, Path]) -> Path:
    """Yield the shared-dataset input file for each supported format.

    Returns:
        Path of the dataset file in the current format.
    """
    return shared_dataset[request.param]


def _write_aux_dataset(path: Path) -> None:
    """Same 3-zone sharing layout as ``_write_shared_dataset``, plus real
    auxiliary data at all three levels (dataset, two of three zones, two of
    five variables -- deliberately sparse, so the sparse-export behavior of
    ``--export-json`` gets exercised too).  ``shared_dataset`` is used
    everywhere else specifically *because* it has no pre-existing aux data,
    so this is a separate fixture rather than a modification of it.
    """
    x = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    y = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    z = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    nodes = np.array([[0, 1, 2, 3]], dtype=np.int64)
    c1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    c2 = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    w1 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    w3 = np.array([50.0, 60.0, 70.0, 80.0], dtype=np.float64)

    with tecio.open(str(path), "w", variables=["x", "y", "z", "c", "w"]) as w:
        w.add_auxdataset_dict({"Solver": "MyCFD", "Version": "2.1"})
        w.add_auxvar_dict({0: {"Units": "m"}, 3: {"Units": "Pa"}})
        w.flush_aux()
        w.write_fe_zone(
            zone_type=ZoneType.FETETRAHEDRON,
            data=[x, y, z, c1, w1],
            node_map=nodes,
            title="Zone1_Owner",
            strand_id=1,
            solution_time=0.0,
            aux={"Description": "Wing"},
        )
        w.write_fe_zone(
            zone_type=ZoneType.FETETRAHEDRON,
            data=[c2],
            var_sharing={"x": 0, "y": 0, "z": 0, "w": 0},
            con_sharing=0,
            title="Zone2_SharesFromZone1",
            strand_id=1,
            solution_time=1.0,
        )
        w.write_fe_zone(
            zone_type=ZoneType.FETETRAHEDRON,
            data=[w3],
            var_sharing={"x": 0, "y": 0, "z": 0, "c": 1},
            con_sharing=0,
            title="Zone3_SharesFromZone1And2",
            strand_id=1,
            solution_time=2.0,
            aux={"Description": "Empennage"},
        )


@pytest.fixture(scope="session")
def aux_dataset(tmp_path_factory) -> dict[str, Path]:
    """Write the aux-populated dataset once per session, in every format.

    Returns:
        Path of the dataset file for each format.
    """
    out_dir = tmp_path_factory.mktemp("aux_dataset")
    paths: dict[str, Path] = {}
    for fmt, ext in zip(_FORMATS, ["szplt", "plt", "dat"], strict=True):
        p = out_dir / f"aux.{ext}"
        _write_aux_dataset(p)
        paths[fmt] = p
    return paths


@pytest.fixture(params=_FORMATS)
def aux_path(request, aux_dataset: dict[str, Path]) -> Path:
    """Yield the aux-populated dataset's input file for each supported format.

    Returns:
        Path of the dataset file in the current format.
    """
    return aux_dataset[request.param]


_FLAG_TO_EXT = {"-szplt": ".szplt", "-plt": ".plt", "-dat": ".dat"}


def _other_format_flag(src: Path) -> str:
    """Return a teconvert format flag guaranteed to differ from *src*'s own format.

    ``shared_path`` is parametrized over all three formats, so a fixed
    target flag would silently no-op (and write nothing at all) whenever
    the source happens to already be that format.
    """
    return {".szplt": "-plt", ".plt": "-dat", ".dat": "-szplt"}[src.suffix]


# ======================================================================================
# tecdump
# ======================================================================================


class TestTecdump:
    """Tests for tecdump - prints Tecplot file contents to stdout."""

    def test_basic_output(self, onera_path: Path, capsys) -> None:
        """File header fields appear in stdout; return code is 0."""
        ret = tecdump([str(onera_path)])
        assert ret == 0
        out = capsys.readouterr().out
        assert "File Type" in out
        assert "Dataset Title" in out
        assert "Num Vars" in out
        assert "Num Zones" in out

    def test_zone_record_present(self, onera_path: Path, capsys) -> None:
        """Zone titles FluidVolume and WingSurface appear in the output."""
        ret = tecdump([str(onera_path)])
        assert ret == 0
        out = capsys.readouterr().out
        assert "FluidVolume" in out
        assert "WingSurface" in out

    def test_ignore_zones_flag(self, onera_path: Path, capsys) -> None:
        """--ignore-zones suppresses zone records."""
        ret = tecdump(["--ignore-zones", str(onera_path)])
        assert ret == 0
        assert "Zone Record" not in capsys.readouterr().out

    def test_ignore_variables_flag(self, onera_path: Path, capsys) -> None:
        """--ignore-variables suppresses variable value output."""
        ret = tecdump(["--ignore-variables", str(onera_path)])
        assert ret == 0
        assert "Values" not in capsys.readouterr().out

    def test_zone_filter(self, onera_path: Path) -> None:
        """-z 1 limits output to zone 1 without error."""
        assert tecdump(["-z", "1", str(onera_path)]) == 0

    def test_variable_filter(self, onera_path: Path) -> None:
        """-v 1 limits output to variable 1 without error."""
        assert tecdump(["-v", "1", str(onera_path)]) == 0

    def test_maxvals(self, onera_path: Path) -> None:
        """--maxvals changes the array truncation threshold without error."""
        assert tecdump(["--maxvals", "5", str(onera_path)]) == 0


# ======================================================================================
# teconvert
# ======================================================================================


class TestTeconvert:
    """Tests for teconvert - converts between SZL, PLT, and DAT."""

    @pytest.mark.parametrize(
        "src_fmt,dst_flag,dst_ext",
        [
            ("szplt", "-dat", ".dat"),
            ("szplt", "-plt", ".plt"),
            ("plt", "-dat", ".dat"),
            ("plt", "-szplt", ".szplt"),
            ("dat", "-szplt", ".szplt"),
            ("dat", "-plt", ".plt"),
        ],
    )
    def test_convert_between_formats(
        self, src_fmt: str, dst_flag: str, dst_ext: str, tmp_path: Path
    ) -> None:
        """Convert between every supported format pair; output must be readable."""
        dst = tmp_path / f"out{dst_ext}"
        ret = teconvert([
            dst_flag,
            "--force",
            "-o",
            str(dst),
            str(_ONERA[src_fmt]),
        ])
        assert ret == 0
        assert dst.exists()
        assert dst.stat().st_size > 0
        assert _is_readable(dst)

    @pytest.mark.parametrize(
        "fmt,flag",
        [
            ("szplt", "-szplt"),
            ("plt", "-plt"),
            ("dat", "-dat"),
        ],
    )
    def test_same_format_noop(self, fmt: str, flag: str) -> None:
        """Same-format conversion warns and returns 0."""
        ret = teconvert([flag, str(_ONERA[fmt])])
        assert ret == 0

    def test_missing_input_returns_1(self, tmp_path: Path) -> None:
        """Non-existent source file returns exit code 1."""
        assert teconvert(["-dat", str(tmp_path / "ghost.szplt")]) == 1

    def test_existing_output_no_force_returns_1(self, tmp_path: Path) -> None:
        """Existing output without --force returns exit code 1."""
        dst = tmp_path / "out.dat"
        dst.touch()
        assert teconvert(["-dat", "-o", str(dst), str(_ONERA["szplt"])]) == 1

    def test_force_overwrites_existing(self, tmp_path: Path) -> None:
        """--force overwrites an existing output file."""
        dst = tmp_path / "out.dat"
        dst.touch()
        ret = teconvert(["-dat", "--force", "-o", str(dst), str(_ONERA["szplt"])])
        assert ret == 0
        assert dst.stat().st_size > 0


# ======================================================================================
# tecextract
# ======================================================================================


class TestTecextract:
    """Tests for tecextract - extracts a subset of zones and/or variables."""

    def test_extract_all(self, onera_path: Path, tmp_path: Path) -> None:
        """No filter produces a readable verbatim copy."""
        dst = tmp_path / "out.szplt"
        assert tecextract(["-o", str(dst), "--force", str(onera_path)]) == 0
        assert _is_readable(dst)

    def test_extract_zone_0_only(self, onera_path: Path, tmp_path: Path) -> None:
        """``-z 0`` extracts FluidVolume; output has 1 zone."""
        dst = tmp_path / "out.szplt"
        ret = tecextract(["-z", "0", "-o", str(dst), str(onera_path)])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 1

    def test_extract_zone_1_only(self, onera_path: Path, tmp_path: Path) -> None:
        """``-z 1`` extracts WingSurface; output has 1 zone."""
        dst = tmp_path / "out.szplt"
        ret = tecextract(["-z", "1", "-o", str(dst), str(onera_path)])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 1

    def test_extract_variable_0_reduces_count(self, tmp_path: Path) -> None:
        """Output is written to DAT format because the SZL C library requires
        variables 0, 1, and 2 (x, y, z) to be present to compute its
        subzone layout — writing a single-variable SZL file is not supported.
        """
        dst = tmp_path / "out.dat"
        ret = tecextract(["-v", "0", "-o", str(dst), str(_ONERA["szplt"])])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_vars == 1
            assert r.variable_names == ["x"]

    def test_extract_variable_0_szplt_requires_xyz(self, tmp_path: Path) -> None:
        """Extracting a single variable to SZL fails — the format requires
        variables 0, 1, and 2 (x, y, z) to compute its subzone layout.
        """
        dst = tmp_path / "out.szplt"
        ret = tecextract(["-v", "0", "-o", str(dst), str(_ONERA["szplt"])])
        assert ret == 1

    def test_extract_multiple_variables(self, tmp_path: Path) -> None:
        """``-v 0,1,2`` produces a file with exactly 3 variables."""
        dst = tmp_path / "out.szplt"
        ret = tecextract([
            "-v",
            "0,1,2",
            "-o",
            str(dst),
            str(_ONERA["szplt"]),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_vars == 3
            assert r.variable_names == ["x", "y", "z"]

    def test_extract_zone_and_variable(self, tmp_path: Path) -> None:
        """Combined zone + variable filter applies both restrictions."""
        dst = tmp_path / "out.szplt"
        ret = tecextract([
            "-z",
            "1",
            "-v",
            "9",
            "-o",
            str(dst),
            str(_ONERA["szplt"]),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 1
            assert r.num_vars == 1
            assert r.variable_names == ["Pressure"]

    def test_output_format_controlled_by_extension(self, tmp_path: Path) -> None:
        """Writing to .dat produces a readable ASCII output."""
        dst = tmp_path / "out.dat"
        assert tecextract(["-o", str(dst), "--force", str(_ONERA["szplt"])]) == 0
        assert _is_readable(dst)

    def test_zone_out_of_range_returns_1(self, tmp_path: Path) -> None:
        """Zone index beyond num_zones (2) returns exit code 1."""
        assert (
            tecextract([
                "-z",
                "99",
                "-o",
                str(tmp_path / "out.szplt"),
                str(_ONERA["szplt"]),
            ])
            == 1
        )

    def test_variable_out_of_range_returns_1(self, tmp_path: Path) -> None:
        """Variable index beyond num_vars (18) returns exit code 1."""
        assert (
            tecextract([
                "-v",
                "99",
                "-o",
                str(tmp_path / "out.szplt"),
                str(_ONERA["szplt"]),
            ])
            == 1
        )

    def test_missing_input_returns_1(self, tmp_path: Path) -> None:
        """Non-existent source file returns exit code 1."""
        assert (
            tecextract([
                "-o",
                str(tmp_path / "out.szplt"),
                str(tmp_path / "ghost.szplt"),
            ])
            == 1
        )

    def test_existing_output_no_force_returns_1(self, tmp_path: Path) -> None:
        """Existing output without --force returns exit code 1."""
        dst = tmp_path / "out.szplt"
        dst.touch()
        assert tecextract(["-o", str(dst), str(_ONERA["szplt"])]) == 1

    def test_force_overwrites_existing(self, tmp_path: Path) -> None:
        """--force overwrites an existing output file."""
        dst = tmp_path / "out.szplt"
        dst.touch()
        ret = tecextract(["--force", "-o", str(dst), str(_ONERA["szplt"])])
        assert ret == 0
        assert dst.stat().st_size > 0


# ======================================================================================
# tecfix
# ======================================================================================


class TestTecfix:
    """Tests for tecfix — marks NaN / Inf variable arrays as passive."""

    def test_clean_file_produces_copy(
        self, onera_path: Path, tmp_path: Path, capsys
    ) -> None:
        """A file with no NaN/Inf yields a clean copy and a 'clean' message."""
        dst = tmp_path / "fixed.szplt"
        ret = tecfix(["-o", str(dst), "--force", str(onera_path)])
        assert ret == 0
        assert _is_readable(dst)
        assert "clean" in capsys.readouterr().out.lower()

    def test_clean_copy_preserves_structure(self, tmp_path: Path) -> None:
        """Fixed file has the same zone and variable counts as the source."""
        dst = tmp_path / "fixed.szplt"
        tecfix(["--force", "-o", str(dst), str(_ONERA["szplt"])])
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == _NUM_ZONES
            assert r.num_vars == _NUM_VARS

    def test_dry_run_does_not_write(self, onera_path: Path, tmp_path: Path) -> None:
        """--dry-run scans for issues without creating an output file."""
        dst = tmp_path / "fixed.szplt"
        assert tecfix(["--dry-run", str(onera_path)]) == 0
        assert not dst.exists()

    def test_dry_run_clean_message(self, onera_path: Path, capsys) -> None:
        """--dry-run on a clean file reports it is clean."""
        tecfix(["--dry-run", str(onera_path)])
        assert "clean" in capsys.readouterr().out.lower()

    def test_missing_input_returns_1(self, tmp_path: Path) -> None:
        """Non-existent source file returns exit code 1."""
        assert tecfix([str(tmp_path / "ghost.szplt")]) == 1

    def test_existing_output_no_force_returns_1(self, tmp_path: Path) -> None:
        """Existing output without --force returns exit code 1."""
        dst = tmp_path / "fixed.szplt"
        dst.touch()
        assert tecfix(["-o", str(dst), str(_ONERA["szplt"])]) == 1

    def test_force_overwrites_existing(self, tmp_path: Path) -> None:
        """--force overwrites an existing output file."""
        dst = tmp_path / "fixed.szplt"
        dst.touch()
        ret = tecfix(["--force", "-o", str(dst), str(_ONERA["szplt"])])
        assert ret == 0
        assert dst.stat().st_size > 0


# ======================================================================================
# tecmerge
# ======================================================================================


class TestTecmerge:
    """Tests for tecmerge - merges zones from multiple files into one.

    Design note on deduplication:
        tecmerge._expand_inputs deduplicates resolved paths, so passing the
        same path twice is equivalent to passing it once — intended behaviour
        for glob patterns. Tests that need N distinct "files" therefore copy
        the source into tmp_path under different names so each resolves to a
        unique path.
    """

    def test_merge_two_distinct_files_doubles_zones(self, tmp_path: Path) -> None:
        """Merging two distinct copies produces a file with 4 zones (2 × 2)."""
        src1 = _copy_onera("szplt", tmp_path, "a")
        src2 = _copy_onera("dat", tmp_path, "b")
        dst = tmp_path / "merged.szplt"
        ret = tecmerge(["-o", str(dst), str(src1), str(src2)])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == _NUM_ZONES * 2
            assert r.num_vars == _NUM_VARS

    def test_merge_mixed_formats(self, tmp_path: Path) -> None:
        """SZL + DAT inputs are merged into a single readable output."""
        dst = tmp_path / "merged.szplt"
        ret = tecmerge(["-o", str(dst), str(_ONERA["szplt"]), str(_ONERA["dat"])])
        assert ret == 0
        assert _is_readable(dst)

    def test_merge_three_formats(self, tmp_path: Path) -> None:
        """Three distinct copies produce 6 zones (3 × 2)."""
        src1 = _copy_onera("szplt", tmp_path, "a")
        src2 = _copy_onera("dat", tmp_path, "b")
        src3 = _copy_onera("szplt", tmp_path, "c")
        dst = tmp_path / "merged.szplt"
        ret = tecmerge(["-o", str(dst), str(src1), str(src2), str(src3)])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == _NUM_ZONES * 3

    def test_assign_time_strands_with_delta(self, tmp_path: Path) -> None:
        """``-d``/``--delta`` assigns evenly-spaced solution times per input file."""
        src1 = _copy_onera("szplt", tmp_path, "t0")
        src2 = _copy_onera("dat", tmp_path, "t1")
        dst = tmp_path / "transient.szplt"
        ret = tecmerge([
            "--assign-time-strands",
            "-s",
            "0.0",
            "-d",
            "1.0",
            "--strand",
            "1",
            "-o",
            str(dst),
            str(src1),
            str(src2),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            # Zones 0..N-1 from file 0 → time 0.0; zones N..2N-1 from file 1 → 1.0
            assert r.zones[0].solution_time == pytest.approx(0.0)
            assert r.zones[_NUM_ZONES].solution_time == pytest.approx(1.0)

    def test_assign_time_strands_with_end(self, tmp_path: Path) -> None:
        """-e/--end computes the step size automatically from start/end/N."""
        src1 = _copy_onera("szplt", tmp_path, "t0")
        src2 = _copy_onera("dat", tmp_path, "t1")
        src3 = _copy_onera("szplt", tmp_path, "t2")
        dst = tmp_path / "transient_end.szplt"
        ret = tecmerge([
            "--assign-time-strands",
            "-s",
            "0.0",
            "-e",
            "4.0",
            "--strand",
            "1",
            "-o",
            str(dst),
            str(src1),
            str(src2),
            str(src3),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.zones[0].solution_time == pytest.approx(0.0)
            assert r.zones[_NUM_ZONES * 2].solution_time == pytest.approx(4.0)

    def test_strand_offset_shifts_per_zone_position_strand(
        self, tmp_path: Path
    ) -> None:
        """--strand-offset shifts the default per-zone-position strand IDs."""
        src1 = _copy_onera("szplt", tmp_path, "t0")
        src2 = _copy_onera("dat", tmp_path, "t1")
        dst = tmp_path / "transient_offset.szplt"
        ret = tecmerge([
            "--assign-time-strands",
            "-s",
            "0.0",
            "-d",
            "1.0",
            "--strand-offset",
            "100",
            "-o",
            str(dst),
            str(src1),
            str(src2),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            # Without an offset, zones within each file get strand 1, 2, ...;
            # with --strand-offset 100 they become 101, 102, ...
            for zi in range(_NUM_ZONES):
                assert r.zones[zi].strand_id == zi + 1 + 100
                assert r.zones[_NUM_ZONES + zi].strand_id == zi + 1 + 100

    def test_strand_offset_shifts_fixed_strand(self, tmp_path: Path) -> None:
        """--strand-offset also shifts a --strand override, not just the default."""
        src1 = _copy_onera("szplt", tmp_path, "t0")
        src2 = _copy_onera("dat", tmp_path, "t1")
        dst = tmp_path / "transient_fixed_offset.szplt"
        ret = tecmerge([
            "--assign-time-strands",
            "-s",
            "0.0",
            "-d",
            "1.0",
            "--strand",
            "1",
            "--strand-offset",
            "100",
            "-o",
            str(dst),
            str(src1),
            str(src2),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            for zone in r.zones:
                assert zone.strand_id == 101

    def test_missing_start_with_assign_ts_returns_1(self, tmp_path: Path) -> None:
        """--assign-time-strands without -s/--start returns exit code 1."""
        assert (
            tecmerge([
                "--assign-time-strands",
                "-d",
                "1.0",
                "-o",
                str(tmp_path / "out.szplt"),
                str(_ONERA["szplt"]),
            ])
            == 1
        )

    def test_missing_delta_and_end_returns_1(self, tmp_path: Path) -> None:
        """--assign-time-strands without -d/--delta or -e/--end returns exit code 1."""
        assert (
            tecmerge([
                "--assign-time-strands",
                "-s",
                "0.0",
                "-o",
                str(tmp_path / "out.szplt"),
                str(_ONERA["szplt"]),
            ])
            == 1
        )

    def test_missing_input_returns_1(self, tmp_path: Path) -> None:
        """Non-existent input file returns exit code 1."""
        assert (
            tecmerge([
                "-o",
                str(tmp_path / "out.szplt"),
                str(tmp_path / "ghost.szplt"),
            ])
            == 1
        )

    def test_existing_output_no_force_returns_1(self, tmp_path: Path) -> None:
        """Existing output without --force returns exit code 1."""
        dst = tmp_path / "merged.szplt"
        dst.touch()
        assert (
            tecmerge([
                "-o",
                str(dst),
                str(_ONERA["szplt"]),
                str(_ONERA["dat"]),
            ])
            == 1
        )

    def test_force_overwrites_existing(self, tmp_path: Path) -> None:
        """--force overwrites an existing output file."""
        dst = tmp_path / "merged.szplt"
        dst.touch()
        ret = tecmerge([
            "--force",
            "-o",
            str(dst),
            str(_ONERA["szplt"]),
            str(_ONERA["dat"]),
        ])
        assert ret == 0
        assert dst.stat().st_size > 0

    def test_merge_grid_shares_one_mesh_stored_in_every_format(
        self, tmp_path: Path
    ) -> None:
        """--merge-grid shares the grid of the same mesh in PLT, DAT and SZPLT files.

        Demonstrates:
        - Zones of the later files hold no grid of their own, they share the
          coordinates and the connectivity of the zones of the first file
        - Merged zones are compared with their source zones by ``match_nodes`` and
          ``match_cells``, so the files need not store the mesh in the same order
        """
        sources = [_copy_onera(fmt, tmp_path, f"onera_{fmt}") for fmt in _FORMATS]
        dst = tmp_path / "merged.szplt"

        assert tecmerge(["--merge-grid", "-o", str(dst), *map(str, sources)]) == 0

        with tecio.open(str(dst), "r") as merged:
            assert merged.num_zones == len(sources) * _NUM_ZONES
            for k, zone in enumerate(merged.zones):
                first = k % _NUM_ZONES
                shared = k >= _NUM_ZONES
                assert zone.shared_connectivity == (first if shared else None)
                for var in zone.variables:
                    is_grid = var.name in ("x", "y", "z")
                    assert var.shared_zone == (first if shared and is_grid else None)
            for fi, source in enumerate(sources):
                with tecio.open(str(source), "r") as src:
                    for zi, src_zone in enumerate(src.zones):
                        zone = merged.zones[fi * _NUM_ZONES + zi]
                        node_order = tecio.match_nodes(
                            zone.get_array(["x", "y", "z"]),
                            src_zone.get_array(["x", "y", "z"]),
                        )
                        assert node_order is not None
                        cell_order = tecio.match_cells(
                            [zone.node_map], [src_zone.node_map], node_order
                        )
                        assert cell_order is not None
                        for name in src.variable_names:  # all nodal
                            np.testing.assert_allclose(
                                src_zone.get_array(name)[node_order],
                                zone.get_array(name),
                                rtol=1e-6,
                            )

    def test_merge_grid_reorders_data_onto_the_shared_grid(
        self, tmp_path: Path
    ) -> None:
        """A copy of Onera with its nodes and cells shuffled still shares the grid.

        Demonstrates:
        - A zone whose nodes and cells are in another order than the first file's
          shares its coordinates and connectivity with it
        - Its variables are reordered to match, so they equal those of the first file
        - Compared with the shuffled source, ``match_nodes`` and ``match_cells`` give
          the order that undoes the merge
        """
        original = _ONERA["plt"]
        scrambled = tmp_path / "scrambled.plt"
        with tecio.open(str(original), "r") as r:
            names = list(r.variable_names)
            with tecio.open(str(scrambled), "w", variables=names) as w:
                for k, zone in enumerate(r.zones):
                    data = [zone.get_array(name) for name in names]
                    _, (node_map,), perm, _ = scramble_zone(
                        data[:3], [zone.node_map], seed=k
                    )
                    w.write_fe_zone(
                        zone_type=zone.zone_type,
                        data=[values[perm] for values in data],  # all nodal
                        node_map=node_map,
                        title=zone.title,
                    )
        dst = tmp_path / "merged.plt"

        assert tecmerge(["--merge-grid", "-o", str(dst), str(original),
                         str(scrambled)]) == 0  # fmt: skip

        with (
            tecio.open(str(original), "r") as orig,
            tecio.open(str(scrambled), "r") as shuffled,
            tecio.open(str(dst), "r") as merged,
        ):
            assert merged.num_zones == 2 * _NUM_ZONES
            for zi in range(_NUM_ZONES):
                ref, got, out = (
                    orig.zones[zi],
                    shuffled.zones[zi],
                    merged.zones[_NUM_ZONES + zi],
                )
                ref_xyz = ref.get_array(["x", "y", "z"])
                got_xyz = got.get_array(["x", "y", "z"])
                assert not np.array_equal(got_xyz[0], ref_xyz[0])  # really shuffled

                assert out.shared_connectivity == zi
                assert all(out.variables[n].shared_zone == zi for n in "xyz")
                np.testing.assert_array_equal(out.node_map, ref.node_map)
                for name in names:
                    np.testing.assert_array_equal(
                        out.get_array(name), ref.get_array(name)
                    )

                node_order = tecio.match_nodes(out.get_array(["x", "y", "z"]), got_xyz)
                assert node_order is not None
                assert (
                    tecio.match_cells([out.node_map], [got.node_map], node_order)
                    is not None
                )
                for name in names:
                    np.testing.assert_array_equal(
                        got.get_array(name)[node_order], out.get_array(name)
                    )

    def test_merge_grid_reorders_cell_centered_data(self, tmp_path: Path) -> None:
        """Cell-centered variables follow the cells, nodal ones follow the nodes.

        Demonstrates:
        - A shuffled copy of a two-brick zone shares its grid with the first zone
        - Its nodal variable and its cell-centered variable come out in the order of
          the first zone
        """
        x, y, z, nodes, _ = create_fe_two_bricks()
        x, y, z = (a.astype(np.float64) for a in (x, y, z))
        pressure = np.arange(len(x)) * 1.5
        flux = np.array([10.0, 20.0])
        (sx, sy, sz), (snodes,), perm, cell_perm = scramble_zone(
            [x, y, z], [nodes], seed=0
        )
        assert cell_perm.tolist() == [1, 0]  # both orders really change

        sources = []
        for name, data, node_map in (
            ("first", [x, y, z, pressure, flux], nodes),
            ("shuffled", [sx, sy, sz, pressure[perm], flux[cell_perm]], snodes),
        ):
            sources.append(tmp_path / f"{name}.plt")
            with tecio.open(str(sources[-1]), "w") as w:
                w.write_fe_zone(
                    zone_type=ZoneType.FEBRICK,
                    data=data,
                    node_map=node_map,
                    variables=["x", "y", "z", "p", "c"],
                    value_locations=[ValueLocation.NODAL] * 4
                    + [ValueLocation.CELL_CENTERED],
                )
        dst = tmp_path / "merged.plt"

        assert tecmerge(["--merge-grid", "-o", str(dst), *map(str, sources)]) == 0

        with tecio.open(str(dst), "r") as r:
            first, second = r.zones
            assert second.shared_connectivity == 0
            np.testing.assert_array_equal(second.node_map, first.node_map)
            np.testing.assert_array_equal(second.get_array("x"), x)
            np.testing.assert_array_equal(second.get_array("p"), pressure)
            np.testing.assert_array_equal(second.get_array("c"), flux)
            assert second.variables["c"].value_location == ValueLocation.CELL_CENTERED

    def test_merge_grid_shares_only_equal_grids(self, tmp_path: Path) -> None:
        """A zone shares its grid with the first earlier zone that has the same one.

        Demonstrates:
        - Zones with the same node and cell counts but another coordinate, another
          cell or a moved node write their own grid
        - Each zone is compared with every earlier grid of its size, so a repeat of
          the second grid shares from the second zone, not the first
        - Coordinates that differ by rounding only still match
        - A zone stored in another order is compared after being put in the order of
          the earlier zone, so a node or cell that differs there is still found
        """
        x, y, z, nodes, _ = create_fe_two_bricks()
        x, y, z = (a.astype(np.float64) for a in (x, y, z))
        moved = z.copy()
        moved[5] = 0.5
        other_cell = nodes.copy()
        other_cell[1, 7] = 7
        # Stored in another order, but one node or one cell still differs
        (ax, ay, az), (anodes,), _, _ = scramble_zone(
            [x, y, np.where(np.arange(len(z)) == 5, 0.25, z)], [nodes], seed=1
        )
        different_cell = nodes.copy()
        different_cell[1, 7] = 3
        (bx, by, bz), (bnodes,), _, _ = scramble_zone(
            [x, y, z], [different_cell], seed=1
        )
        cases = [  # coordinates, node map, zone this one shares with
            ([x, y, z], nodes, None),
            ([2.0 * x, y, z], nodes, None),
            ([2.0 * x, y, z], nodes, 1),
            ([x, y, z], other_cell, None),
            ([x, y, moved], nodes, None),
            ([x + 1e-12, y, z], nodes, 0),
            ([x, y, z], nodes, 0),
            ([ax, ay, az], anodes, None),
            ([bx, by, bz], bnodes, None),
        ]
        sources = []
        for k, (coords, node_map, _) in enumerate(cases):
            sources.append(tmp_path / f"case_{k}.plt")
            with tecio.open(str(sources[-1]), "w") as w:
                w.write_fe_zone(
                    zone_type=ZoneType.FEBRICK,
                    data=[*coords, np.arange(len(x)) + 100.0 * k],
                    node_map=node_map,
                    variables=["x", "y", "z", "p"],
                )
        dst = tmp_path / "merged.plt"

        assert tecmerge(["--merge-grid", "-o", str(dst), *map(str, sources)]) == 0

        with tecio.open(str(dst), "r") as r:
            for k, (zone, (coords, node_map, shares)) in enumerate(
                zip(r.zones, cases, strict=True)
            ):
                assert zone.shared_connectivity == shares
                assert zone.variables["x"].shared_zone == shares
                assert zone.variables["p"].shared_zone is None
                np.testing.assert_array_equal(
                    zone.get_array("p"), np.arange(len(x)) + 100.0 * k
                )
                expected = r.zones[shares] if shares is not None else zone
                np.testing.assert_array_equal(zone.node_map, expected.node_map)
                if shares is None:
                    np.testing.assert_array_equal(zone.get_array("x"), coords[0])
                    np.testing.assert_array_equal(zone.node_map, node_map)

    def test_merge_grid_does_not_reorder_face_neighbors(self, tmp_path: Path) -> None:
        """A zone with face neighbors shares its grid only if stored in the same order.

        Its connections name its cells, so reordering the cells would invalidate them.
        """
        x, y, z, nodes, neighbors = create_fe_two_bricks()
        (sx, sy, sz), (snodes,), perm, cell_perm = scramble_zone(
            [x, y, z], [nodes], seed=0
        )
        inverse = np.argsort(cell_perm)
        shuffled_neighbors = np.column_stack([
            inverse[neighbors[:, 0]], neighbors[:, 1], inverse[neighbors[:, 2]]
        ])  # fmt: skip
        sources = []
        for name, coords, node_map, connections in (
            ("first", (x, y, z), nodes, neighbors),
            ("shuffled", (sx, sy, sz), snodes, shuffled_neighbors),
            ("copy", (x, y, z), nodes, neighbors),
        ):
            sources.append(tmp_path / f"{name}.plt")
            with tecio.open(str(sources[-1]), "w") as w:
                w.write_fe_zone(
                    zone_type=ZoneType.FEBRICK,
                    data=[*(a.astype(np.float64) for a in coords), np.arange(12.0)],
                    node_map=node_map,
                    variables=["x", "y", "z", "p"],
                    face_neighbors=connections,
                )
        dst = tmp_path / "merged.plt"

        assert tecmerge(["--merge-grid", "-o", str(dst), *map(str, sources)]) == 0

        with tecio.open(str(dst), "r") as r:
            assert [zone.shared_connectivity for zone in r.zones] == [None, None, 0]

    def test_merge_grid_ordered_zones_need_equal_coordinates(
        self, tmp_path: Path
    ) -> None:
        """Ordered zones share coordinates only when they are equal, never reordered."""
        x, y, z = create_ordered((3, 4, 5))
        cases = [(x, None), (x, 0), (2.0 * x, None), (x[::-1], None)]
        sources = []
        for k, (xs, _) in enumerate(cases):
            sources.append(tmp_path / f"ordered_{k}.plt")
            with tecio.open(str(sources[-1]), "w") as w:
                w.write_ordered_zone(
                    data=[xs, y, z, xs + k], variables=["x", "y", "z", "c"]
                )
        dst = tmp_path / "merged.plt"

        assert tecmerge(["--merge-grid", "-o", str(dst), *map(str, sources)]) == 0

        with tecio.open(str(dst), "r") as r:
            for k, (zone, (xs, shares)) in enumerate(zip(r.zones, cases, strict=True)):
                assert zone.variables["x"].shared_zone == shares
                np.testing.assert_array_equal(
                    zone.get_array("x"), xs if shares is None else x
                )
                np.testing.assert_array_equal(zone.get_array("c"), xs + k)

    def test_merge_grid_needs_every_grid_variable(self, tmp_path: Path) -> None:
        """A zone without a usable grid variable neither shares nor is shared from.

        Demonstrates:
        - A grid variable missing from the file, or passive in the zone, means the grid
          cannot be compared, so the zone writes what it has
        - A later zone with every grid variable still shares from the first zone
        """
        x, y, z = create_ordered((3, 4, 5))
        cases = [  # variables, passive variables, zone this one shares with
            (["x", "y", "z", "c"], set(), None),
            (["x", "y", "c"], set(), None),
            (["x", "y", "z", "c"], {"z"}, None),
            (["x", "y", "z", "c"], set(), 0),
        ]
        grid = {"x": x, "y": y, "z": z, "c": x + y}
        sources = []
        for k, (names, passive, _) in enumerate(cases):
            sources.append(tmp_path / f"ordered_{k}.plt")
            with tecio.open(str(sources[-1]), "w") as w:
                w.write_ordered_zone(
                    data=[grid[n] for n in names if n not in passive],
                    variables=names,
                    passive_vars=passive,
                )
        dst = tmp_path / "merged.plt"

        assert tecmerge(["--merge-grid", "-o", str(dst), *map(str, sources)]) == 0

        with tecio.open(str(dst), "r") as r:
            for zone, (_, _, shares) in zip(r.zones, cases, strict=True):
                assert zone.variables["x"].shared_zone == shares
            assert r.zones[1].variables["z"].is_passive()
            assert r.zones[2].variables["z"].is_passive()
            np.testing.assert_array_equal(r.zones[3].get_array("z"), z)


# ======================================================================================
# tecscale
# ======================================================================================


class TestTecscale:
    """Tests for tecscale - scales and/or offsets one or more variables."""

    @staticmethod
    def _read(path: Path, zone: int, var: int) -> np.ndarray:
        """Return one variable of one zone as a flat float64 array."""
        with tecio.open(str(path), "r") as r:
            return r.zones[zone].variables[var].values.ravel().astype(np.float64)

    def test_scale_by_index(self, onera_path: Path, tmp_path: Path) -> None:
        """Scale variable 0 (x) by a constant factor; output is readable."""
        dst = tmp_path / "scaled.szplt"
        ret = tecscale(["-v", "0", "-s", "2.0", "-o", str(dst), str(onera_path)])
        assert ret == 0
        assert _is_readable(dst)

    def test_scale_by_name(self, onera_path: Path, tmp_path: Path) -> None:
        """Scale the Pressure variable identified by name."""
        dst = tmp_path / "scaled.szplt"
        ret = tecscale([
            "-v",
            "Pressure",
            "--scale",
            "1e-3",
            "-o",
            str(dst),
            str(onera_path),
        ])
        assert ret == 0
        assert _is_readable(dst)

    def test_offset_only(self, onera_path: Path, tmp_path: Path) -> None:
        """Offset alone leaves the scale at its default of 1."""
        dst = tmp_path / "scaled.szplt"
        ret = tecscale([
            "-v",
            "Temperature",
            "--offset",
            "-273.15",
            "-o",
            str(dst),
            str(onera_path),
        ])
        assert ret == 0
        with tecio.open(str(onera_path), "r") as r:
            names = [v.name for v in r.zones[0].variables]
        t_idx = names.index("Temperature")
        orig = self._read(onera_path, 0, t_idx)
        np.testing.assert_allclose(self._read(dst, 0, t_idx), orig - 273.15, rtol=1e-5)

    def test_scale_with_offset(self, onera_path: Path, tmp_path: Path) -> None:
        """Scale and offset together apply new = old * scale + offset."""
        dst = tmp_path / "scaled.szplt"
        ret = tecscale([
            "-v",
            "0",
            "-s",
            "2.0",
            "--offset",
            "5.0",
            "-o",
            str(dst),
            str(onera_path),
        ])
        assert ret == 0
        orig = self._read(onera_path, 0, 0)
        np.testing.assert_allclose(self._read(dst, 0, 0), orig * 2.0 + 5.0, rtol=1e-5)

    def test_offset_before_scale(self, onera_path: Path, tmp_path: Path) -> None:
        """The order of --scale and --offset after -v does not matter."""
        dst = tmp_path / "scaled.szplt"
        ret = tecscale([
            "-v",
            "0",
            "--offset",
            "5.0",
            "-s",
            "2.0",
            "-o",
            str(dst),
            str(onera_path),
        ])
        assert ret == 0
        orig = self._read(onera_path, 0, 0)
        np.testing.assert_allclose(self._read(dst, 0, 0), orig * 2.0 + 5.0, rtol=1e-5)

    def test_variable_alone_is_identity(self, onera_path: Path, tmp_path: Path) -> None:
        """A bare -v with no --scale/--offset defaults to scale 1, offset 0."""
        dst = tmp_path / "scaled.szplt"
        assert tecscale(["-v", "0", "-o", str(dst), str(onera_path)]) == 0
        orig = self._read(onera_path, 0, 0)
        np.testing.assert_allclose(self._read(dst, 0, 0), orig, rtol=1e-5)

    def test_scale_single_zone(self, onera_path: Path, tmp_path: Path) -> None:
        """-z restricts scaling to zone 0 only."""
        dst = tmp_path / "scaled.szplt"
        ret = tecscale([
            "-v",
            "Density",
            "-s",
            "1000.0",
            "-z",
            "0",
            "-o",
            str(dst),
            str(onera_path),
        ])
        assert ret == 0
        assert dst.exists()

    def test_scale_values_correct(self, tmp_path: Path) -> None:
        """Scaled values in zone 0 equal original x scale_factor."""
        src = _ONERA["szplt"]
        dst = tmp_path / "scaled.szplt"
        scale = 2.0
        tecscale(["-v", "0", "-s", str(scale), "--force", "-o", str(dst), str(src)])
        orig = self._read(src, 0, 0)
        np.testing.assert_allclose(self._read(dst, 0, 0), orig * scale, rtol=1e-5)

    def test_unscaled_zone_unchanged(self, tmp_path: Path) -> None:
        """When -z 0 is active, zone 1 values are identical to source."""
        src = _ONERA["szplt"]
        dst = tmp_path / "scaled.szplt"
        tecscale([
            "-v",
            "Pressure",
            "-s",
            "999.0",
            "-z",
            "0",
            "--force",
            "-o",
            str(dst),
            str(src),
        ])
        np.testing.assert_allclose(
            self._read(dst, 1, 9), self._read(src, 1, 9), rtol=1e-5
        )

    def test_multiple_variables_in_one_pass(self, tmp_path: Path) -> None:
        """Each -v binds the --scale/--offset that follow it, not the others."""
        src = _ONERA["szplt"]
        dst = tmp_path / "scaled.szplt"
        ret = tecscale([
            "-v",
            "0",
            "-s",
            "2.0",
            "-v",
            "Temperature",
            "--offset",
            "-273.15",
            "--force",
            "-o",
            str(dst),
            str(src),
        ])
        assert ret == 0
        with tecio.open(str(src), "r") as r_src:
            names = [v.name for v in r_src.zones[0].variables]
        temp_idx = names.index("Temperature")
        np.testing.assert_allclose(
            self._read(dst, 0, 0), self._read(src, 0, 0) * 2.0, rtol=1e-5
        )
        np.testing.assert_allclose(
            self._read(dst, 0, temp_idx),
            self._read(src, 0, temp_idx) - 273.15,
            rtol=1e-5,
        )

    def test_options_do_not_leak_to_next_variable(self, tmp_path: Path) -> None:
        """A second -v without its own flags falls back to the defaults."""
        src = _ONERA["szplt"]
        dst = tmp_path / "scaled.szplt"
        ret = tecscale([
            "-v",
            "0",
            "-s",
            "2.0",
            "--offset",
            "5.0",
            "-v",
            "1",
            "--force",
            "-o",
            str(dst),
            str(src),
        ])
        assert ret == 0
        np.testing.assert_allclose(
            self._read(dst, 0, 1), self._read(src, 0, 1), rtol=1e-5
        )

    def test_repeated_same_variable_keeps_last(self, tmp_path: Path) -> None:
        """Naming the same variable twice in one call keeps only the last -v."""
        src = _ONERA["szplt"]
        dst = tmp_path / "scaled.szplt"
        tecscale([
            "-v",
            "0",
            "-s",
            "999.0",
            "-v",
            "0",
            "-s",
            "2.0",
            "--force",
            "-o",
            str(dst),
            str(src),
        ])
        np.testing.assert_allclose(
            self._read(dst, 0, 0), self._read(src, 0, 0) * 2.0, rtol=1e-5
        )

    def test_scale_before_variable_errors(
        self, onera_path: Path, tmp_path: Path
    ) -> None:
        """--scale or --offset with no preceding -v is an argparse error."""
        for flag in ("--scale", "--offset"):
            with pytest.raises(SystemExit) as exc:
                tecscale([
                    flag,
                    "2.0",
                    "-v",
                    "0",
                    "-o",
                    str(tmp_path / "scaled.szplt"),
                    str(onera_path),
                ])
            assert exc.value.code == 2

    def test_missing_variable_errors(self, onera_path: Path, tmp_path: Path) -> None:
        """Omitting -v entirely is an argparse error."""
        with pytest.raises(SystemExit) as exc:
            tecscale(["-s", "2.0", "-o", str(tmp_path / "s.szplt"), str(onera_path)])
        assert exc.value.code == 2

    def test_invalid_variable_name_returns_1(
        self, onera_path: Path, tmp_path: Path
    ) -> None:
        """Unknown variable name returns exit code 1."""
        assert (
            tecscale([
                "-v",
                "DOES_NOT_EXIST_XYZ",
                "-o",
                str(tmp_path / "scaled.szplt"),
                str(onera_path),
            ])
            == 1
        )

    def test_variable_index_out_of_range_returns_1(
        self, onera_path: Path, tmp_path: Path
    ) -> None:
        """Variable index beyond num_vars (18) returns exit code 1."""
        assert (
            tecscale([
                "-v",
                "99",
                "-o",
                str(tmp_path / "scaled.szplt"),
                str(onera_path),
            ])
            == 1
        )

    @pytest.mark.parametrize("flag", ["--scale", "--offset"])
    def test_non_numeric_value_returns_1(
        self, flag: str, onera_path: Path, tmp_path: Path
    ) -> None:
        """A non-numeric --scale/--offset returns exit code 1 rather than raising."""
        assert (
            tecscale([
                "-v",
                "0",
                flag,
                "not-a-number",
                "-o",
                str(tmp_path / "scaled.szplt"),
                str(onera_path),
            ])
            == 1
        )

    def test_zone_out_of_range_returns_1(
        self, onera_path: Path, tmp_path: Path
    ) -> None:
        """Zone index beyond num_zones (2) returns exit code 1."""
        assert (
            tecscale([
                "-v",
                "1",
                "-z",
                "99",
                "-o",
                str(tmp_path / "scaled.szplt"),
                str(onera_path),
            ])
            == 1
        )

    def test_missing_input_returns_1(self, tmp_path: Path) -> None:
        """Non-existent source file returns exit code 1."""
        assert (
            tecscale([
                "-v",
                "1",
                "-o",
                str(tmp_path / "out.szplt"),
                str(tmp_path / "ghost.szplt"),
            ])
            == 1
        )

    def test_existing_output_no_force_returns_1(self, tmp_path: Path) -> None:
        """Existing output without --force returns exit code 1."""
        dst = tmp_path / "out.szplt"
        dst.touch()
        assert tecscale(["-v", "1", "-o", str(dst), str(_ONERA["szplt"])]) == 1


def _flow_file(path: Path) -> tecio.Dataset:
    """Two zones sharing a curvilinear grid, with a velocity and a stress tensor."""
    rng = np.random.default_rng(3)
    ds = tecio.Dataset()
    names = ["x", "y", "z", "u", "v", "w", "sxx", "syy", "szz", "sxy", "syz", "sxz"]
    first = ds.create_ordered_zone(
        title="a", data={n: rng.normal(size=(3, 4)) for n in names}
    )
    ds.create_ordered_zone(
        title="b",
        data={
            **{n: first.variables[n] for n in ("x", "y", "z")},
            **{n: rng.normal(size=(3, 4)) for n in names[3:]},
            "p": rng.normal(size=(3, 4)),
        },
    )
    ds.set_grid(x="x", y="y", z="z")
    ds.set_vector("Velocity", ["u", "v", "w"])
    ds.set_tensor("Stress", names[6:])
    ds.write(path)
    return ds


class TestTecscaleRotate:
    """tecscale --rotate turns the grid, vectors and tensors like Dataset.rotate."""

    @pytest.mark.parametrize(
        ("steps", "matrix"),
        [
            (["-z", "30"], tecio.rotation_matrix(30, "z")),
            (
                ["-z", "30", "-y", "10", "-x", "5"],
                tecio.euler_matrix("zyx", [30, 10, 5]),
            ),
            (
                ["-Z", "30", "-Y", "10", "-X", "5"],
                tecio.euler_matrix("ZYX", [30, 10, 5]),
            ),
            (
                ["-Z", "30", "-Y", "10", "-X", "5"],
                tecio.euler_matrix("xyz", [5, 10, 30]),
            ),
            (
                ["-x", "90", "-x=-30", "-Y", "20"],
                tecio.rotation_matrix(60, "x") @ tecio.rotation_matrix(20, "y"),
            ),
            (
                ["-z", "30", "--rotate", "-x", "10"],
                tecio.rotation_matrix(10, "x") @ tecio.rotation_matrix(30, "z"),
            ),
        ],
    )
    def test_matches_dataset(self, tmp_path: Path, steps, matrix) -> None:
        src = tmp_path / "flow.plt"
        expected = _flow_file(src)
        expected.rotate(matrix, origin=(1, 2, 3))
        dst = tmp_path / "out.szplt"
        argv = ["--rotate", *steps, "--origin", "1,2,3", "-o", str(dst), str(src)]
        assert tecscale(argv) == 0
        out = tecio.Dataset(dst)
        for zone, ref in zip(out.zones, expected.zones, strict=True):
            for name in ref.dataset.variable_names:
                if ref.get_array(name) is None:
                    assert zone.get_array(name) is None
                    continue
                np.testing.assert_allclose(
                    zone.get_array(name), ref.get_array(name), rtol=1e-12, atol=1e-12
                )
        # The second zone still shares the grid of the first
        with tecio.open(str(dst)) as r:
            assert r.zones[1].variables["x"].shared_zone == 0
        assert out.vectors == expected.vectors and out.tensors == expected.tensors

    def test_radians_and_scale(self, tmp_path: Path) -> None:
        src = tmp_path / "flow.plt"
        expected = _flow_file(src)
        for zone in expected.zones:
            zone["u"] = zone["u"] * 2
        expected.rotate(tecio.rotation_matrix(0.5, "y", degrees=False))
        dst = tmp_path / "out.plt"
        argv = ["-v", "u", "-s", "2", "--rotate", "-y", "0.5", "--radians"]
        assert tecscale([*argv, "-o", str(dst), str(src)]) == 0
        out = tecio.Dataset(dst)
        np.testing.assert_allclose(
            out.zones[1].get_array("w"), expected.zones[1].get_array("w")
        )

    def test_grid_found_by_name(self, tmp_path: Path) -> None:
        src = tmp_path / "plain.dat"
        ds = tecio.Dataset()
        ds.create_ordered_zone(
            title="a", data={"X": np.array([1.0, 0]), "Y": np.zeros(2)}
        )
        ds.write(src)
        dst = tmp_path / "out.dat"
        assert tecscale(["--rotate", "-z", "90", "-o", str(dst), str(src)]) == 0
        np.testing.assert_allclose(
            tecio.Dataset(dst).zones[0].get_array("Y"), [1, 0], atol=1e-12
        )

    @pytest.mark.parametrize("ext", [".plt", ".szplt"])
    def test_components_shared_from_different_zones(
        self, tmp_path: Path, ext: str
    ) -> None:
        """Zone C shares u from A and v from B: its vector is turned on its own."""
        ds = tecio.Dataset()

        def grid() -> dict[str, np.ndarray]:
            return {"x": np.zeros(1), "y": np.zeros(1)}

        a = ds.create_ordered_zone(
            title="A", data={**grid(), "u": np.array([1.0]), "v": np.array([2.0])}
        )
        b = ds.create_ordered_zone(
            title="B", data={**grid(), "u": np.array([3.0]), "v": np.array([4.0])}
        )
        ds.create_ordered_zone(
            title="C", data={**grid(), "u": a.variables["u"], "v": b.variables["v"]}
        )
        ds.set_grid(x="x", y="y")
        ds.set_vector("V", ["u", "v"])
        src, dst = tmp_path / f"in{ext}", tmp_path / f"out{ext}"
        ds.write(src)
        assert tecscale(["--rotate", "-z", "90", "-o", str(dst), str(src)]) == 0
        out = tecio.Dataset(dst)
        got = [(z.get_array("u")[0], z.get_array("v")[0]) for z in out.zones]
        np.testing.assert_allclose(got, [(-2, 1), (-4, 3), (-4, 1)], atol=1e-12)

        # Scaled and rotated: zone C takes u scaled in A, v scaled in B
        assert (
            tecscale([
                "-v",
                "u",
                "-s",
                "2",
                "-v",
                "v",
                "--offset",
                "1",
                "--rotate",
                "-z",
                "90",
                "-o",
                str(dst),
                "-f",
                str(src),
            ])
            == 0
        )
        out = tecio.Dataset(dst)
        got = [(z.get_array("u")[0], z.get_array("v")[0]) for z in out.zones]
        np.testing.assert_allclose(got, [(-3, 2), (-5, 6), (-5, 2)], atol=1e-12)

    def test_2d_grid_out_of_plane(self, tmp_path: Path, capsys) -> None:
        src = tmp_path / "plane.szplt"
        ds = tecio.Dataset()
        ds.create_ordered_zone(title="a", data={"x": np.ones(2), "y": np.zeros(2)})
        ds.set_grid(x="x", y="y")
        ds.write(src)
        dst = tmp_path / "out.szplt"
        assert tecscale(["--rotate", "-y", "90", "-o", str(dst), str(src)]) == 1
        err = capsys.readouterr().err
        assert "turns about z only" in err
        assert "The file has no z coordinate" in err
        assert not dst.exists()

    def test_one_zone_shared_from(self, tmp_path: Path) -> None:
        """Rotating the zone others share the grid from leaves theirs as it was."""
        src = tmp_path / "flow.plt"
        ds = _flow_file(src)
        dst = tmp_path / "out.plt"
        assert (
            tecscale(["-z", "0", "--rotate", "-x", "90", "-o", str(dst), str(src)]) == 0
        )
        out = tecio.Dataset(dst)
        for name in ("x", "y", "z"):
            np.testing.assert_array_equal(
                out.zones[1].get_array(name), ds.zones[1].get_array(name)
            )
        np.testing.assert_allclose(
            out.zones[0].get_array("z"), ds.zones[0].get_array("y"), atol=1e-12
        )

    def test_one_zone_sharing(self, tmp_path: Path) -> None:
        """Scaling a zone that shares a variable scales its copy only."""
        src = tmp_path / "flow.plt"
        ds = _flow_file(src)
        dst = tmp_path / "out.plt"
        assert (
            tecscale(["-z", "1", "-v", "x", "-s", "2", "-o", str(dst), str(src)]) == 0
        )
        out = tecio.Dataset(dst)
        np.testing.assert_allclose(
            out.zones[1].get_array("x"), 2 * ds.zones[1].get_array("x")
        )
        np.testing.assert_array_equal(
            out.zones[0].get_array("x"), ds.zones[0].get_array("x")
        )

    def test_zone_after_steps(self, tmp_path: Path) -> None:
        """-z before --rotate, or as --zone after it, picks a zone."""
        src = tmp_path / "flow.plt"
        _flow_file(src)
        for argv in (
            ["-z", "1", "--rotate", "-x", "90"],
            ["--rotate", "-x", "90", "--zone", "1"],
        ):
            dst = tmp_path / "out.plt"
            assert tecscale([*argv, "-f", "-o", str(dst), str(src)]) == 0
            with tecio.open(str(dst)) as r:
                assert r.zones[0].variables["x"].shared_zone is None

    @pytest.mark.parametrize(
        ("argv", "message"),
        [
            (["--rotate", "-q", "1"], "--rotate needs steps"),
            (["--rotate", "-x", "ninety"], "needs an angle, got 'ninety'"),
            (["--rot", "-q"], "--rotate needs steps"),
        ],
    )
    def test_parse_errors(self, tmp_path: Path, capsys, argv, message) -> None:
        with pytest.raises(SystemExit):
            tecscale([*argv, str(tmp_path / "f.plt")])
        assert message in capsys.readouterr().err

    def test_trailing_flag(self, capsys) -> None:
        with pytest.raises(SystemExit):
            tecscale(["f.plt", "--rotate", "-x"])
        assert "--rotate -x needs an angle" in capsys.readouterr().err

    @pytest.mark.parametrize(
        ("argv", "message"),
        [
            (["--rotate", "-x", "10", "--origin", "1,2"], "needs 3 coordinates"),
            (["--rotate", "-x", "10", "--origin", "1,a,2"], "comma-separated"),
        ],
    )
    def test_errors(self, tmp_path: Path, capsys, argv, message) -> None:
        src = tmp_path / "flow.plt"
        _flow_file(src)
        assert tecscale([*argv, "-o", str(tmp_path / "o.plt"), str(src)]) == 1
        assert message in capsys.readouterr().err

    def test_needs_an_operation(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit):
            tecscale([str(tmp_path / "f.plt")])


class TestTecextractGroups:
    """tecextract -v takes vector and tensor names."""

    def test_group_names(self, tmp_path: Path) -> None:
        src = tmp_path / "flow.szplt"
        _flow_file(src)
        dst = tmp_path / "out.szplt"
        assert tecextract(["-v", "x,y,z,Stress", "-o", str(dst), str(src)]) == 0
        out = tecio.Dataset(dst)
        assert out.variable_names == [
            "x",
            "y",
            "z",
            "sxx",
            "syy",
            "szz",
            "sxy",
            "syz",
            "sxz",
        ]
        assert out.tensors == {"Stress": ("sxx", "syy", "szz", "sxy", "syz", "sxz")}
        assert out.grid == ("x", "y", "z")

    def test_part_of_a_vector(self, tmp_path: Path, capsys) -> None:
        src = tmp_path / "flow.plt"
        _flow_file(src)
        dst = tmp_path / "out.plt"
        assert tecextract(["-v", "x,u,v", "-o", str(dst), str(src)]) == 0
        assert "Velocity" in capsys.readouterr().err
        with tecio.open(str(dst)) as r:
            assert len(r.get_var_auxdata(1)) == 0
        assert tecio.Dataset(dst).vectors == {}

    def test_unknown_name_lists_groups(self, tmp_path: Path, capsys) -> None:
        src = tmp_path / "flow.plt"
        _flow_file(src)
        assert (
            tecextract(["-v", "x,Nope", "-o", str(tmp_path / "o.plt"), str(src)]) == 1
        )
        assert "vectors and tensors: Velocity, Stress" in capsys.readouterr().err


def _repeated_names_file(path: Path) -> None:
    """Variables x, y, x, p, p: the second x is the grid X, the p differ in units."""
    names = ["x", "y", "x", "p", "p"]
    with tecio.open(str(path), "w", variables=names) as writer:
        writer.add_auxdataset_dict({"Common.XVar": "3", "Common.YVar": "2"})
        writer.add_auxvar_dict({3: {"Units": "kPa"}, 4: {"Units": "Pa"}})
        writer.write_ordered_zone(
            [np.arange(3.0) + i for i in range(5)], title="a", dimensions=(3, 1, 1)
        )


class TestRepeatedVariableNames:
    """Variables of the same name keep their own aux data."""

    def test_tecextract_aux_by_variable(self, tmp_path: Path) -> None:
        src = tmp_path / "rep.plt"
        _repeated_names_file(src)
        dst = tmp_path / "out.plt"
        assert tecextract(["-v", "1,3,4", "-o", str(dst), str(src)]) == 0
        with tecio.open(str(dst)) as r:
            assert dict(r.get_var_auxdata(1)) == {"Units": "kPa"}
            assert dict(r.get_var_auxdata(2)) == {"Units": "Pa"}

    def test_tecdump_grid(self, tmp_path: Path, capsys) -> None:
        src = tmp_path / "rep.plt"
        _repeated_names_file(src)
        assert tecdump(["--ignore-zones", str(src)]) == 0
        assert "Grid                 : x(2), y(1)" in capsys.readouterr().out


class TestRefuseOverwritingInput:
    """A tool reading its input while it writes does not write over it."""

    @pytest.mark.parametrize(
        ("tool", "argv"),
        [
            (tecscale, ["-v", "u", "-s", "2"]),
            (tecextract, ["-v", "x,y,z"]),
            (teconvert, ["-szplt"]),
            (tecfix, []),
            (tecslice, ["-i", "0:2"]),
            (tecaux, ["-d", "a=1"]),
            (tecmerge, []),
        ],
    )
    def test_same_path(self, tmp_path: Path, capsys, tool, argv) -> None:
        src = tmp_path / "flow.plt"
        _flow_file(src)
        before = src.read_bytes()
        assert tool([*argv, "-o", str(src), "-f", str(src)]) == 1
        assert "would overwrite the input" in capsys.readouterr().err
        assert src.read_bytes() == before


class TestTecdumpGroups:
    """tecdump shows the grid, vectors and tensors, and prints groups side by side."""

    def test_variables_section(self, tmp_path: Path, capsys) -> None:
        src = tmp_path / "flow.plt"
        _flow_file(src)
        assert tecdump(["--ignore-zones", str(src)]) == 0
        out = capsys.readouterr().out
        assert "Grid                 : x(0), y(1), z(2)" in out
        assert "Vector Velocity      : (3D) X=u(3), Y=v(4), Z=w(5)" in out
        assert "Tensor Stress        : (3D symmetric) XX=sxx(6)" in out
        assert "Scalars              : p(12)" in out
        # The group items are shown once, in the Variables section
        assert "VectorName" not in out and "TensorComponent" not in out

    def test_group_side_by_side(self, tmp_path: Path, capsys) -> None:
        src = tmp_path / "flow.plt"
        ds = _flow_file(src)
        assert tecdump(["-z", "1", "-v", "Velocity", str(src)]) == 0
        out = capsys.readouterr().out
        assert "Vector Velocity (3D)" in out
        assert "Columns            : X, Y, Z" in out
        assert "Name               :" not in out
        zone = ds.zones[1]
        first = [zone.get_array(n).ravel()[0] for n in ("u", "v", "w")]
        row = out.split("Values             : [[")[1].split("]")[0]
        np.testing.assert_allclose([float(x) for x in row.split(",")], first)

    def test_part_of_a_group_is_per_variable(self, tmp_path: Path, capsys) -> None:
        src = tmp_path / "flow.plt"
        _flow_file(src)
        assert tecdump(["-v", "u,P", str(src)]) == 0
        out = capsys.readouterr().out
        assert "Vector Velocity (3D)" not in out
        assert "Name               : u" in out and "Name               : p" in out
        assert "Name               : v" not in out

    def test_number_still_works(self, tmp_path: Path, capsys) -> None:
        src = tmp_path / "flow.plt"
        _flow_file(src)
        assert tecdump(["-v", "12", str(src)]) == 0
        assert "Name               : p" in capsys.readouterr().out

    def test_zone_out_of_range(self, tmp_path: Path, capsys) -> None:
        src = tmp_path / "flow.plt"
        _flow_file(src)
        assert tecdump(["-z", "2", str(src)]) == 1
        assert "out of range [0, 1]" in capsys.readouterr().err

    def test_unknown_variable(self, tmp_path: Path, capsys) -> None:
        src = tmp_path / "flow.plt"
        _flow_file(src)
        assert tecdump(["-v", "Nope", str(src)]) == 1
        captured = capsys.readouterr()
        assert "is not a variable index (0-12)" in captured.err
        assert captured.out == ""


# ======================================================================================
# tecslice
# ======================================================================================


class TestTecslice:
    """Tests for tecslice - slices structured zones along IJK or time.

    Both Onera zones are FE (FEBRICK and FEQUADRILATERAL), so IJK slice flags
    produce verbatim copies with a warning to stderr. Tests verify that
    behaviour explicitly.
    """

    def test_ijk_slice_on_fe_copies_verbatim(
        self, onera_path: Path, tmp_path: Path, capsys
    ) -> None:
        """IJK ::2 on FE data returns 0; each zone is copied verbatim."""
        dst = tmp_path / "sliced.szplt"
        ret = tecslice(["-i", "::2", "-o", str(dst), str(onera_path)])
        assert ret == 0
        assert dst.exists()
        assert "unstructured" in capsys.readouterr().err.lower()

    def test_ijk_slice_preserves_all_zones(self, tmp_path: Path) -> None:
        """Verbatim copy retains the full zone and variable counts."""
        dst = tmp_path / "sliced.szplt"
        tecslice(["-i", "::2", "-j", "::2", "-o", str(dst), str(_ONERA["szplt"])])
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == _NUM_ZONES
            assert r.num_vars == _NUM_VARS

    def test_no_flags_warns_and_copies(
        self, onera_path: Path, tmp_path: Path, capsys
    ) -> None:
        """No slice flags prints a warning to stderr and returns 0."""
        dst = tmp_path / "copy.szplt"
        ret = tecslice(["-o", str(dst), str(onera_path)])
        assert ret == 0
        assert dst.exists()
        assert "no slice" in capsys.readouterr().err.lower()

    def test_time_filter_on_static_keeps_all_zones(self, tmp_path: Path) -> None:
        """Static zones (strand 0) are always kept regardless of time filter."""
        dst = tmp_path / "sliced.szplt"
        ret = tecslice(["-t", "0.5:1.0", "-o", str(dst), str(_ONERA["szplt"])])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == _NUM_ZONES

    def test_strand_filter_on_static_keeps_all_zones(self, tmp_path: Path) -> None:
        """--strand-id on a static file keeps all zones (strand 0 is immune)."""
        dst = tmp_path / "sliced.szplt"
        ret = tecslice([
            "--strand-id",
            "1",
            "-t",
            "0.0:10.0",
            "-o",
            str(dst),
            str(_ONERA["szplt"]),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == _NUM_ZONES

    def test_output_format_controlled_by_extension(self, tmp_path: Path) -> None:
        """Output extension controls the file format."""
        dst = tmp_path / "sliced.dat"
        ret = tecslice(["-i", "::2", "-o", str(dst), str(_ONERA["szplt"])])
        assert ret == 0
        assert _is_readable(dst)

    def test_invalid_time_skip_returns_1(self, tmp_path: Path) -> None:
        """Negative time skip (::-1) returns exit code 1."""
        assert (
            tecslice([
                "-t",
                "::-1",
                "-o",
                str(tmp_path / "out.szplt"),
                str(_ONERA["szplt"]),
            ])
            == 1
        )

    def test_missing_input_returns_1(self, tmp_path: Path) -> None:
        """Non-existent source file returns exit code 1."""
        assert (
            tecslice([
                "-i",
                "::2",
                "-o",
                str(tmp_path / "sliced.szplt"),
                str(tmp_path / "ghost.szplt"),
            ])
            == 1
        )

    def test_existing_output_no_force_returns_1(self, tmp_path: Path) -> None:
        """Existing output without --force returns exit code 1."""
        dst = tmp_path / "sliced.szplt"
        dst.touch()
        assert tecslice(["-i", "::2", "-o", str(dst), str(_ONERA["szplt"])]) == 1

    def test_force_overwrites_existing(self, tmp_path: Path) -> None:
        """--force overwrites an existing output file."""
        dst = tmp_path / "sliced.szplt"
        dst.touch()
        ret = tecslice([
            "--force",
            "-i",
            "::2",
            "-o",
            str(dst),
            str(_ONERA["szplt"]),
        ])
        assert ret == 0
        assert dst.stat().st_size > 0


# ======================================================================================
# tecstats
# ======================================================================================


class TestTecstats:
    """Tests for tecstats - prints and optionally exports variable statistics."""

    def test_basic_console_output(self, onera_path: Path, capsys) -> None:
        """Statistics table is printed with the expected headers; returns 0."""
        ret = tecstats([str(onera_path)])
        assert ret == 0
        out = capsys.readouterr().out
        assert "Zone" in out
        assert "Zone Title" in out
        assert "Min" in out
        assert "Max" in out

    def test_zone_titles_in_output(self, onera_path: Path, capsys) -> None:
        """Zone titles FluidVolume and WingSurface appear in the table."""
        tecstats([str(onera_path)])
        out = capsys.readouterr().out
        assert "FluidVolume" in out
        assert "WingSurface" in out

    def test_zone_filter(self, onera_path: Path) -> None:
        """-z 1 runs without error."""
        assert tecstats(["-z", "1", str(onera_path)]) == 0

    def test_variable_filter(self, onera_path: Path) -> None:
        """-v 9 (Pressure) runs without error."""
        assert tecstats(["-v", "9", str(onera_path)]) == 0

    def test_zone_and_variable_filter(self, onera_path: Path) -> None:
        """Combined -z 1 -v 9 runs without error."""
        assert tecstats(["-z", "1", "-v", "9", str(onera_path)]) == 0

    def test_csv_created_with_stats_suffix(self, tmp_path: Path) -> None:
        """--csv creates <stem>_stats.csv next to the input file."""
        src = tmp_path / "Onera.szplt"
        shutil.copy(_ONERA["szplt"], src)
        assert tecstats(["--csv", str(src)]) == 0
        assert (tmp_path / "Onera_stats.csv").exists()

    def test_csv_zone_suffix(self, tmp_path: Path) -> None:
        """--csv -z N produces <stem>_zone_N_stats.csv."""
        src = tmp_path / "Onera.szplt"
        shutil.copy(_ONERA["szplt"], src)
        assert tecstats(["--csv", "-z", "1", str(src)]) == 0
        assert (tmp_path / "Onera_zone_1_stats.csv").exists()

    def test_csv_variable_suffix(self, tmp_path: Path) -> None:
        """--csv -v N produces <stem>_var_N_stats.csv."""
        src = tmp_path / "Onera.szplt"
        shutil.copy(_ONERA["szplt"], src)
        assert tecstats(["--csv", "-v", "9", str(src)]) == 0
        assert (tmp_path / "Onera_var_9_stats.csv").exists()

    def test_csv_zone_and_variable_suffix(self, tmp_path: Path) -> None:
        """Combined filters produce <stem>_zone_N_var_M_stats.csv."""
        src = tmp_path / "Onera.szplt"
        shutil.copy(_ONERA["szplt"], src)
        assert tecstats(["--csv", "-z", "1", "-v", "9", str(src)]) == 0
        assert (tmp_path / "Onera_zone_1_var_9_stats.csv").exists()

    def test_csv_header_and_data_rows(self, tmp_path: Path) -> None:
        """CSV has the correct header and 36 data rows (2 zones × 18 vars)."""
        src = tmp_path / "Onera.szplt"
        shutil.copy(_ONERA["szplt"], src)
        tecstats(["--csv", str(src)])
        lines = (tmp_path / "Onera_stats.csv").read_text(encoding="utf-8").splitlines()
        expected_header = (
            "zone_num,zone_title,var_num,var_name,min,max,mean,std,location,note"
        )
        assert lines[0] == expected_header
        assert len(lines) == _NUM_ZONES * _NUM_VARS + 1  # 36 data rows + header

    def test_csv_zone_title_in_rows(self, tmp_path: Path) -> None:
        """Zone title column contains the expected zone names."""
        src = tmp_path / "Onera.szplt"
        shutil.copy(_ONERA["szplt"], src)
        tecstats(["--csv", str(src)])
        content = (tmp_path / "Onera_stats.csv").read_text(encoding="utf-8")
        assert "FluidVolume" in content
        assert "WingSurface" in content

    def test_csv_existing_no_force_returns_1(self, tmp_path: Path) -> None:
        """Existing CSV without --force returns exit code 1."""
        src = tmp_path / "Onera.szplt"
        shutil.copy(_ONERA["szplt"], src)
        (tmp_path / "Onera_stats.csv").touch()
        assert tecstats(["--csv", str(src)]) == 1

    def test_csv_force_overwrites_existing(self, tmp_path: Path) -> None:
        """--force replaces an existing CSV with fresh content."""
        src = tmp_path / "Onera.szplt"
        shutil.copy(_ONERA["szplt"], src)
        stale = tmp_path / "Onera_stats.csv"
        stale.write_text("stale", encoding="utf-8")
        ret = tecstats(["--csv", "--force", str(src)])
        assert ret == 0
        assert stale.read_text(encoding="utf-8") != "stale"

    def test_missing_input_returns_1(self, tmp_path: Path) -> None:
        """Non-existent source file returns exit code 1."""
        assert tecstats([str(tmp_path / "ghost.szplt")]) == 1


# ======================================================================================
# tectable
# ======================================================================================


def _read_ordered_zones(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Read every zone of a file written by tectable.

    Returns:
        The variable names and, per zone, its title, zone type, aux data and the values
        of each variable as a 1-D array.
    """
    with tecio.open(str(path), "r") as reader:
        names = list(reader.variable_names)
        zones = [
            {
                "title": zone.title,
                "type": zone.zone_type,
                "aux": dict(zone.auxdata.items()),
                "data": {n: zone.get_array(n).ravel() for n in names},
            }
            for zone in reader.zones
        ]
    return names, zones


class TestTectable:
    """Tests for tectable - converts delimited text tables to ordered zones."""

    @pytest.mark.parametrize("fmt", _FORMATS)
    def test_comma_table_with_header_becomes_one_zone(
        self, tmp_path: Path, fmt: str
    ) -> None:
        """A CSV file with a header row becomes one ordered zone in any format.

        Demonstrates:
        - The delimiter and the header row are detected
        - Each numeric column is a variable, with the values as written in the table
        - The output is named by ``-o``, and the dataset title is the input name
        """
        src = tmp_path / "results.csv"
        src.write_text("x, y, p\n0, 0.1, 1.5\n1, 0.2, 2.5\n2, 0.3, 1e-20\n")
        dst = tmp_path / f"results.{fmt}"

        assert tectable([str(src), "-o", str(dst)]) == 0

        names, zones = _read_ordered_zones(dst)
        assert names == ["x", "y", "p"]
        assert len(zones) == 1
        assert zones[0]["type"] == ZoneType.ORDERED
        assert zones[0]["aux"] == {}
        np.testing.assert_array_equal(zones[0]["data"]["x"], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(zones[0]["data"]["y"], [0.1, 0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(zones[0]["data"]["p"], [1.5, 2.5, 1e-20], rtol=1e-6)
        with tecio.open(str(dst), "r") as reader:
            assert reader.title == "results"

    def test_default_output_name_is_next_to_the_input(self, tmp_path: Path) -> None:
        """Without -o the output is the input path with the extension .szplt."""
        src = tmp_path / "table.txt"
        src.write_text("a b\n1 2\n3 4\n")

        assert tectable([str(src)]) == 0

        names, zones = _read_ordered_zones(tmp_path / "table.szplt")
        assert names == ["a", "b"]
        np.testing.assert_array_equal(zones[0]["data"]["b"], [2.0, 4.0])

    @pytest.mark.parametrize(
        ("delimiter", "text"),
        [
            ("auto", "x   y\tp\n1   2\t3\n4   5\t6\n"),
            ("space", "x y p\n1 2 3\n4 5 6\n"),
            ("tab", "x\ty\tp\n1\t2\t3\n4\t5\t6\n"),
            (";", "x;y;p\n1;2;3\n4;5;6\n"),
            ("comma", "x,y,p\n1,2,3\n4,5,6\n"),
        ],
    )
    def test_delimiters(self, tmp_path: Path, delimiter: str, text: str) -> None:
        """Whitespace, comma, tab and any single character separate the columns."""
        src = tmp_path / "table.txt"
        src.write_text(text)
        dst = tmp_path / "table.szplt"

        assert tectable(["-d", delimiter, str(src), "-o", str(dst)]) == 0

        names, zones = _read_ordered_zones(dst)
        assert names == ["x", "y", "p"]
        np.testing.assert_array_equal(zones[0]["data"]["p"], [3.0, 6.0])

    def test_names_and_header_options(self, tmp_path: Path) -> None:
        """Names come from the header, from -n, or default to V1, V2, ...

        Demonstrates:
        - A table of numbers has no header, comment and blank lines are ignored
        - ``--header yes`` takes the first line as names even if it is numeric
        - ``-n`` names the columns and keeps the first line as data
        - Empty and repeated header names are made unique
        """
        src = tmp_path / "table.txt"
        src.write_text("# solver output\n\n1 2\n3 4  # trailing comment\n")
        dst = tmp_path / "table.szplt"

        assert tectable([str(src), "-o", str(dst)]) == 0
        names, zones = _read_ordered_zones(dst)
        assert names == ["V1", "V2"]
        np.testing.assert_array_equal(zones[0]["data"]["V1"], [1.0, 3.0])

        assert tectable(["--header", "yes", str(src), "-o", str(dst), "-f"]) == 0
        names, zones = _read_ordered_zones(dst)
        assert names == ["1", "2"]
        np.testing.assert_array_equal(zones[0]["data"]["1"], [3.0])

        assert tectable(["-n", "a, b", str(src), "-o", str(dst), "-f"]) == 0
        names, zones = _read_ordered_zones(dst)
        assert names == ["a", "b"]
        np.testing.assert_array_equal(zones[0]["data"]["a"], [1.0, 3.0])

        dup = tmp_path / "dup.csv"
        dup.write_text("v,,v\n1,2,3\n")
        assert tectable([str(dup), "-o", str(dst), "-f"]) == 0
        assert _read_ordered_zones(dst)[0] == ["v", "V2", "v_2"]

        # Comments can be turned off, which makes the first line text
        assert tectable(["--comment", "", str(src), "-o", str(dst), "-f"]) == 1

    def test_group_column_splits_the_table_into_zones(self, tmp_path: Path) -> None:
        """One zone per category, named and tagged with the category.

        Demonstrates:
        - ``-g`` takes a column name exactly as in the header, which may hold spaces
        - The group column is not a variable, its value is zone aux data and title
        - Rows keep their order within a zone
        """
        src = tmp_path / "table.csv"
        src.write_text("Catagory, val\nA, 0\nA, 1\nA, 2\nB, 3\nB, 6\nC, 1\n")
        dst = tmp_path / "table.szplt"

        assert tectable(["-g", "Catagory", str(src), "-o", str(dst), "-f"]) == 0

        names, zones = _read_ordered_zones(dst)
        assert names == ["val"]
        assert [z["title"] for z in zones] == ["Catagory=A", "Catagory=B", "Catagory=C"]
        assert [z["aux"] for z in zones] == [
            {"Catagory": "A"},
            {"Catagory": "B"},
            {"Catagory": "C"},
        ]
        assert [z["data"]["val"].tolist() for z in zones] == [
            [0.0, 1.0, 2.0],
            [3.0, 6.0],
            [1.0],
        ]

        spaced = tmp_path / "spaced.csv"
        spaced.write_text("Test case,val\nx,1\ny,2\n")
        assert tectable(["-g", "Test case", str(spaced), "-o", str(dst), "-f"]) == 0
        _, zones = _read_ordered_zones(dst)
        assert zones[1]["title"] == "Test case=y"
        assert zones[1]["aux"] == {"Test_case": "y"}  # aux names have no spaces

    def test_nested_groups_and_zone_order(self, tmp_path: Path) -> None:
        """Several -g columns nest, and the zone order can be reversed or as read.

        Demonstrates:
        - Zones are sorted by the first group, then the second, numerically for
          numbers and alphabetically for text
        - ``-r`` reverses the order, ``--no-sort`` keeps the first appearance
        - Numeric group columns are dropped unless ``--keep-group`` is given
        """
        src = tmp_path / "runs.csv"
        src.write_text("Case,Step,val\nb,10,1\na,2,2\nb,2,3\na,10,4\nb,10,5\na,2,6\n")
        dst = tmp_path / "runs.szplt"

        def titles(*options: str) -> list[str]:
            assert tectable(["-g", "Case", "-g", "Step", *options, str(src),
                             "-o", str(dst), "-f"]) == 0  # fmt: skip
            return [z["title"] for z in _read_ordered_zones(dst)[1]]

        ascending = [
            "Case=a, Step=2",
            "Case=a, Step=10",
            "Case=b, Step=2",
            "Case=b, Step=10",
        ]
        assert titles() == ascending
        names, zones = _read_ordered_zones(dst)
        assert names == ["val"]
        assert zones[0]["aux"] == {"Case": "a", "Step": "2"}
        assert zones[0]["data"]["val"].tolist() == [2.0, 6.0]
        assert zones[3]["data"]["val"].tolist() == [1.0, 5.0]

        assert titles("-r") == ascending[::-1]
        assert titles("--no-sort") == [
            "Case=b, Step=10",
            "Case=a, Step=2",
            "Case=b, Step=2",
            "Case=a, Step=10",
        ]

        decimals = tmp_path / "decimals.csv"
        decimals.write_text("t,val\n0.5,1\n1,2\n0.5,3\n")
        assert tectable(["-g", "t", str(decimals), "-o", str(dst), "-f"]) == 0
        assert [z["title"] for z in _read_ordered_zones(dst)[1]] == ["t=0.5", "t=1"]

        titles("--keep-group")
        names, zones = _read_ordered_zones(dst)
        assert names == ["Step", "val"]
        assert zones[1]["data"]["Step"].tolist() == [10.0]

    def test_text_columns_are_aux_data_or_skipped(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A text column is zone aux data when constant in the zone, else skipped.

        Demonstrates:
        - A constant text column becomes ``column_header=column_text``
        - A text column that varies is left out, with a note on standard error
        - With groups, constancy is judged within each zone
        - Quoted fields keep their commas, aux names are made safe, empty text is
          not stored
        """
        src = tmp_path / "table.csv"
        src.write_text(
            "Run ID,note,site,empty,case,val\n"
            'r1,"a, b",north,,x,1\nr1,"a, b",north,,x,2\n'
            'r1,"a, b",south,,y,3\nr1,"a, b",south,,y,4\n'
        )
        dst = tmp_path / "table.szplt"

        assert tectable([str(src), "-o", str(dst)]) == 0
        names, zones = _read_ordered_zones(dst)
        assert names == ["val"]
        assert zones[0]["aux"] == {"Run_ID": "r1", "note": "a, b"}
        assert "site, case" in capsys.readouterr().err.replace(
            "case, site", "site, case"
        )

        assert tectable(["-g", "site", str(src), "-o", str(dst), "-f"]) == 0
        _, zones = _read_ordered_zones(dst)
        assert zones[0]["aux"] == {
            "site": "north",
            "Run_ID": "r1",
            "note": "a, b",
            "case": "x",
        }
        assert zones[1]["aux"]["case"] == "y"
        assert "Skipped" not in capsys.readouterr().err

    def test_missing_values_and_fortran_exponents(self, tmp_path: Path) -> None:
        """Empty fields and NA words read as NaN, and 1.5D+02 reads as 150."""
        src = tmp_path / "table.csv"
        src.write_text("a,b\n1,1.5D+02\n,2.5d1\nNA,N/A\nnull,none\n4,nan\n")
        dst = tmp_path / "table.szplt"

        assert tectable([str(src), "-o", str(dst)]) == 0

        _, zones = _read_ordered_zones(dst)
        np.testing.assert_array_equal(
            zones[0]["data"]["a"], [1.0, np.nan, np.nan, np.nan, 4.0]
        )
        np.testing.assert_array_equal(
            zones[0]["data"]["b"], [150.0, 25.0, np.nan, np.nan, np.nan]
        )

    def test_reads_standard_input(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A table piped in is converted like a file, as with awk.

        Demonstrates:
        - Standard input is read when the file is ``-`` or left out
        - Without ``-o`` the output is ``table.szplt`` in the current directory
        """
        text = "x y label\n1 2 run1\n3 4 run1\n"
        dst = tmp_path / "piped.plt"

        for args in (["-o", str(dst), "-f"], ["-", "-o", str(dst), "-f"]):
            monkeypatch.setattr(sys, "stdin", io.StringIO(text))
            assert tectable(args) == 0

            names, zones = _read_ordered_zones(dst)
            assert names == ["x", "y"]
            assert zones[0]["aux"] == {"label": "run1"}
            np.testing.assert_array_equal(zones[0]["data"]["y"], [2.0, 4.0])
            with tecio.open(str(dst), "r") as reader:
                assert reader.title == ""

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "stdin", io.StringIO(text))
        assert tectable([]) == 0
        assert _read_ordered_zones(tmp_path / "table.szplt")[0] == ["x", "y"]
        monkeypatch.setattr(sys, "stdin", io.StringIO(text))
        assert tectable([]) == 1  # table.szplt exists now

        class Terminal(io.StringIO):
            def isatty(self) -> bool:
                return True

        monkeypatch.setattr(sys, "stdin", Terminal(text))
        assert tectable(["-o", str(dst), "-f"]) == 1  # nothing was piped

    def test_table_larger_than_a_chunk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Tables are parsed in chunks of rows without changing the result.

        Demonstrates:
        - Numeric, text and group columns are the same for chunks of 1, 4 and all rows
        - The first line is the header even when the first chunk is a single row
        """
        rows = [(("a", "b", "c")[k % 3], f"tag{k % 2}", k * 0.5) for k in range(11)]
        src = tmp_path / "table.csv"
        src.write_text("g,tag,v\n" + "".join(f"{g},{t},{v}\n" for g, t, v in rows))
        dst = tmp_path / "table.szplt"
        results = []

        for chunk in (1, 4, 1000):
            monkeypatch.setattr("tecio.cli.tectable._CHUNK_ROWS", chunk)
            assert tectable(["-g", "g", str(src), "-o", str(dst), "-f"]) == 0
            results.append(_read_ordered_zones(dst))

        names, zones = results[2]
        assert names == ["v"]
        assert [z["data"]["v"].tolist() for z in zones] == [
            [k * 0.5 for k in range(11) if k % 3 == i] for i in range(3)
        ]
        assert [z["aux"] for z in zones] == [{"g": g} for g in "abc"]  # tag varies
        for other in results[:2]:
            assert other[0] == names
            for got, want in zip(other[1], zones, strict=True):
                assert got["aux"] == want["aux"]
                np.testing.assert_array_equal(got["data"]["v"], want["data"]["v"])

    _ALPHAS = (-4, 0, 4, 8)
    _BETAS = (-2, 0, 2, 4, 6)
    _MACHS = (0.5, 1.2)
    _ALTS = (1000, 5000)

    def _write_aero(self, path: Path, *, shuffle: bool = False) -> None:
        """Write an aerodynamic database: CX = Alpha + 0.1 Beta, CY = Mach * Beta."""
        rows = [
            f"{m},{h},{a},{b},{a + 0.1 * b:.1f},{m * b:.2f},run7"
            for m in self._MACHS
            for h in self._ALTS
            for a in self._ALPHAS
            for b in self._BETAS
        ]
        if shuffle:
            rows = rows[::-1]
        path.write_text(
            "Mach,Altitude,Alpha,Beta,CX,CY,Case\n" + "\n".join(rows) + "\n"
        )

    def test_families_of_curves_with_group_columns_as_aux_data(
        self, tmp_path: Path
    ) -> None:
        """Group columns select the curves, and their values stay on each zone.

        Demonstrates:
        - ``-g Mach -g Altitude -g Beta`` gives one zone for each combination
        - The variables are the remaining numeric columns
        - Each zone has the group columns and their values as aux data and in its title
        - Zones are ordered by Mach, then Altitude, then Beta
        """
        src = tmp_path / "aero.csv"
        self._write_aero(src)
        dst = tmp_path / "aero.szplt"

        assert tectable(["-g", "Mach", "-g", "Altitude", "-g", "Beta", str(src),
                         "-o", str(dst)]) == 0  # fmt: skip

        names, zones = _read_ordered_zones(dst)
        assert names == ["Alpha", "CX", "CY"]
        assert len(zones) == 20
        assert zones[0]["title"] == "Mach=0.5, Altitude=1000, Beta=-2"
        assert zones[0]["aux"] == {
            "Mach": "0.5",
            "Altitude": "1000",
            "Beta": "-2",
            "Case": "run7",
        }
        assert zones[-1]["aux"]["Mach"] == "1.2"
        assert zones[-1]["aux"]["Altitude"] == "5000"
        assert zones[-1]["aux"]["Beta"] == "6"
        np.testing.assert_array_equal(zones[0]["data"]["Alpha"], self._ALPHAS)
        np.testing.assert_allclose(
            zones[0]["data"]["CX"], np.array(self._ALPHAS) - 0.2, rtol=1e-6
        )
        np.testing.assert_allclose(zones[-1]["data"]["CY"], [7.2] * 4, rtol=1e-6)

    @pytest.mark.parametrize("shuffle", [False, True])
    def test_mesh_makes_surfaces_over_two_columns(
        self, tmp_path: Path, shuffle: bool
    ) -> None:
        """``-m`` turns the rows of each zone into an IJ grid, in any row order.

        Demonstrates:
        - ``-g Mach -g Altitude -m Alpha -m Beta`` gives a surface per Mach and
          Altitude, with Alpha along I and Beta along J
        - The mesh columns stay variables, the group columns are aux data
        - A third ``-m`` column makes an IJK zone
        """
        src = tmp_path / "aero.csv"
        self._write_aero(src, shuffle=shuffle)
        dst = tmp_path / "aero.szplt"
        alpha = np.array(self._ALPHAS, dtype=float)[:, None]
        beta = np.array(self._BETAS, dtype=float)[None, :]

        assert tectable(["-g", "Mach", "-g", "Altitude", "-m", "Alpha", "-m", "Beta",
                         str(src), "-o", str(dst)]) == 0  # fmt: skip

        with tecio.open(str(dst), "r") as reader:
            assert list(reader.variable_names) == ["Alpha", "Beta", "CX", "CY"]
            assert reader.num_zones == 4
            zone = reader.zones[3]
            assert dict(zone.auxdata.items()) == {
                "Mach": "1.2",
                "Altitude": "5000",
                "Case": "run7",
            }
            assert zone.get_array("CX").shape == (4, 5, 1)
            np.testing.assert_array_equal(
                zone.get_array("Alpha")[:, :, 0], alpha + 0 * beta
            )
            np.testing.assert_array_equal(
                zone.get_array("Beta")[:, :, 0], beta + 0 * alpha
            )
            np.testing.assert_allclose(
                zone.get_array("CX")[:, :, 0], alpha + 0.1 * beta, rtol=1e-6
            )
            np.testing.assert_allclose(
                zone.get_array("CY")[:, :, 0], 1.2 * beta + 0 * alpha, rtol=1e-6
            )

        assert tectable(["-g", "Altitude", "-m", "Alpha", "-m", "Beta", "-m", "Mach",
                         str(src), "-o", str(dst), "-f"]) == 0  # fmt: skip
        with tecio.open(str(dst), "r") as reader:
            assert reader.num_zones == 2
            mach = reader.zones[0].get_array("Mach")
            assert mach.shape == (4, 5, 2)
            np.testing.assert_allclose(mach[:, :, 1], 1.2, rtol=1e-6)

    def test_mesh_must_be_a_complete_grid_in_every_zone(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A zone that is not each Alpha and Beta combination once is an error.

        Demonstrates:
        - A missing point and a repeated point are both found, with the zone named
        - The mesh columns must be numeric, different, up to 3, and not group columns
        - No partial output is left behind
        """
        dst = tmp_path / "out.szplt"

        def run(text: str, *options: str) -> str:
            src = tmp_path / "table.csv"
            src.write_text(text)
            assert tectable([*options, str(src), "-o", str(dst), "-f"]) == 1
            assert not dst.exists()
            return capsys.readouterr().err

        grid = "g,a,b,v\n1,0,0,1\n1,1,0,2\n1,0,1,3\n1,1,1,4\n"
        assert "zone 'g=2'" in run(grid + "2,0,0,1\n2,1,1,4\n", "-g", "g", "-m", "a",
                                   "-m", "b")  # fmt: skip
        assert "2 x 2 = 4 points" in run(grid.replace("1,1,0,2", "1,1,0,2\n1,1,0,2"),
                                         "-m", "a", "-m", "b")  # fmt: skip
        assert "repeated" in run("a,b,v\n0,0,1\n0,0,2\n1,0,3\n1,1,4\n", "-m", "a",
                                 "-m", "b")  # fmt: skip
        assert "missing" in run("a,v\n0,1\n,2\n", "-m", "a")
        assert "numeric" in run("g,a,v\nx,1,1\n", "-m", "g")
        assert "numeric" in run(grid, "-g", "a", "-m", "a")
        assert "1 to 3" in run(grid, "-m", "a", "-m", "a")
        assert "1 to 3" in run("a,b,c,d,v\n1,1,1,1,1\n", *["-m", "a", "-m", "b",
                               "-m", "c", "-m", "d"])  # fmt: skip

    def test_filters_keep_rows_that_satisfy_all_conditions(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``--filter`` drops rows before grouping, and several filters combine.

        Demonstrates:
        - The operators ``==``, ``!=``, ``<``, ``<=``, ``>`` and ``>=``
        - Repeated filters must all hold, spaces around the operator are fine
        - Text columns are compared with ``==`` and ``!=``, with an optional quote
        - Names with spaces and operator characters are matched exactly
        """
        src = tmp_path / "aero.csv"
        self._write_aero(src)
        dst = tmp_path / "aero.szplt"
        every = [
            (m, h, a, b)
            for m in self._MACHS
            for h in self._ALTS
            for a in self._ALPHAS
            for b in self._BETAS
        ]
        cases = {
            ("Alpha!=0",): lambda m, h, a, b: a != 0,
            ("Beta<3",): lambda m, h, a, b: b < 3,
            ("Mach>=1",): lambda m, h, a, b: m >= 1,
            ("Beta<=0",): lambda m, h, a, b: b <= 0,
            ("Altitude==1000",): lambda m, h, a, b: h == 1000,
            ("Alpha > 0",): lambda m, h, a, b: a > 0,
            ("Alpha!=0", "Beta<3", "Mach>=1"): lambda m, h, a, b: (
                a != 0 and b < 3 and m >= 1
            ),
            ("Case==run7",): lambda m, h, a, b: True,
            ('Case=="run7"',): lambda m, h, a, b: True,
        }

        for filters, keep in cases.items():
            options = [f"--filter={f}" for f in filters]
            assert tectable([*options, str(src), "-o", str(dst), "-f"]) == 0

            names, zones = _read_ordered_zones(dst)
            want = [row for row in every if keep(*row)]
            np.testing.assert_array_equal(
                zones[0]["data"]["Alpha"], [r[2] for r in want]
            )
            np.testing.assert_array_equal(
                zones[0]["data"]["Beta"], [r[3] for r in want]
            )
        assert f"Kept {len(want)} of {len(every)} rows." in capsys.readouterr().out

        assert tectable(["--filter", "Mach>=1", "-g", "Mach", str(src), "-o", str(dst),
                         "-f"]) == 0  # fmt: skip
        assert [z["title"] for z in _read_ordered_zones(dst)[1]] == ["Mach=1.2"]

        odd = tmp_path / "odd.csv"
        odd.write_text('Test case,a,a<b,v\n"x, y",1,5,10\nz,2,6,20\n"x, y",3,6,30\n')
        for expr, kept in [
            ("Test case==x, y", [10.0, 30.0]),
            ('Test case=="x, y"', [10.0, 30.0]),
            ("Test case != z", [10.0, 30.0]),
            ("a<b==6", [20.0, 30.0]),
            ("a<2.5", [10.0, 20.0]),
        ]:
            assert tectable(["--filter", expr, str(odd), "-o", str(dst), "-f"]) == 0
            assert _read_ordered_zones(dst)[1][0]["data"]["v"].tolist() == kept

        nan = tmp_path / "nan.csv"
        nan.write_text("w,v\n1,1\n1,\n1,NA\n1,0\n")
        for expr, count in [("v!=0", 3), ("v>0", 1), ("v==0", 1)]:
            assert tectable(["--filter", expr, str(nan), "-o", str(dst), "-f"]) == 0
            assert len(_read_ordered_zones(dst)[1][0]["data"]["v"]) == count

        capsys.readouterr()

        def bad(expr: str) -> str:
            assert tectable(["--filter", expr, str(src), "-o", str(dst), "-f"]) == 1
            return capsys.readouterr().err

        assert "cannot read filter" in bad("Alpha")
        assert "cannot read filter" in bad("alpha>1")  # case matters
        assert "cannot read filter" in bad("Gamma>1")
        assert "not a number" in bad("Alpha>x")
        assert "only == and !=" in bad("Case<run7")
        assert "no row satisfies" in bad("Alpha>100")
        assert "no row satisfies" in bad("Case==other")

    def test_precision_is_single_only_where_the_text_allows(
        self, tmp_path: Path
    ) -> None:
        """Columns with at most 6 significant digits are stored in single precision.

        Demonstrates:
        - ``.szplt`` chooses per variable, ``.plt`` and ``.dat`` for the whole file
        - A 7 digit value, a value outside the single range, or a value late in a
          long column makes a column double
        - Zero, NaN and infinity do not decide the precision
        - ``--precision`` forces single or double
        """
        src = tmp_path / "table.csv"
        src.write_text(
            "a,b,c,d\n1.5,0.1234567,1e-40,0\n2.25,0.2,1,NA\n-100000,0.3,2,inf\n"
        )
        fits = tmp_path / "fits.csv"
        fits.write_text("a,d\n1.5,0\n2.25,NA\n-999999,inf\n")

        def dtypes(path: Path) -> dict[str, np.dtype]:
            with tecio.open(str(path), "r") as reader:
                return {
                    n: reader.zones[0].get_array(n).dtype for n in reader.variable_names
                }

        def convert(table: Path, suffix: str, *options: str) -> Path:
            dst = tmp_path / f"out{suffix}"
            assert tectable([*options, str(table), "-o", str(dst), "-f"]) == 0
            return dst

        f32, f64 = np.dtype(np.float32), np.dtype(np.float64)
        assert dtypes(convert(src, ".szplt")) == {
            "a": f32, "b": f64, "c": f64, "d": f32
        }  # fmt: skip
        assert set(
            dtypes(convert(src, ".szplt", "--precision", "single")).values()
        ) == {f32}
        assert set(
            dtypes(convert(src, ".szplt", "--precision", "double")).values()
        ) == {f64}
        assert set(dtypes(convert(src, ".plt")).values()) == {f64}
        assert set(dtypes(convert(fits, ".plt")).values()) == {f32}
        assert "SINGLE SINGLE" in convert(fits, ".dat").read_text()
        assert "DOUBLE" in convert(src, ".dat").read_text()

    def test_whole_number_columns_are_stored_as_the_smallest_integer(
        self, tmp_path: Path
    ) -> None:
        """Columns of whole numbers become uint8, int16 or int32 variables.

        Demonstrates:
        - The smallest type that holds the column is used in ``.szplt`` files
        - A column with a gap, a fraction or a value beyond int32 stays a float
        - ``.dat`` files take integers below 1e9, and one precision for the rest
        - ``.plt`` files have no integer variables
        - ``--precision`` stores everything as floats
        """
        src = tmp_path / "table.csv"
        src.write_text(
            "u,s,i,big,huge,fl,gap\n"
            "0,-4,70000,1234567890,10000000000,0.5,1\n"
            "7,0,-5,5,5,1.5,NA\n"
            "255,300,2147483647,6,6,2.5,3\n"
        )
        small = tmp_path / "small.csv"
        small.write_text("u,s,fl\n0,-4,0.5\n7,0,1.5\n255,300,2.5\n")

        def dtypes(path: Path) -> list[str]:
            with tecio.open(str(path), "r") as reader:
                return [
                    reader.zones[0].get_array(n).dtype.str
                    for n in reader.variable_names
                ]

        def convert(table: Path, suffix: str, *options: str) -> Path:
            dst = tmp_path / f"out{suffix}"
            assert tectable([*options, str(table), "-o", str(dst), "-f"]) == 0
            return dst

        szplt = convert(src, ".szplt")
        assert dtypes(szplt) == ["|u1", "<i2", "<i4", "<i4", "<f4", "<f4", "<f4"]
        _, zones = _read_ordered_zones(szplt)
        assert zones[0]["data"]["i"].tolist() == [70000, -5, 2147483647]
        assert zones[0]["data"]["s"].tolist() == [-4, 0, 300]

        dat = convert(src, ".dat")
        assert (
            "DT=(BYTE SHORTINT DOUBLE DOUBLE DOUBLE DOUBLE DOUBLE)" in dat.read_text()
        )
        assert _read_ordered_zones(dat)[1][0]["data"]["i"].tolist() == [
            70000.0,
            -5.0,
            2147483647.0,
        ]
        assert "DT=(BYTE SHORTINT SINGLE)" in convert(small, ".dat").read_text()

        assert set(dtypes(convert(src, ".plt"))) == {"<f8"}
        assert set(dtypes(convert(small, ".plt"))) == {"<f4"}
        assert set(dtypes(convert(src, ".szplt", "--precision", "single"))) == {"<f4"}
        assert set(dtypes(convert(src, ".szplt", "--precision", "double"))) == {"<f8"}

    def test_precision_checks_every_block_of_a_long_column(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A late value that needs double precision is found after the first values.

        Demonstrates:
        - The first values and each following block of a column are checked
        - Numeric chunks are read directly, and a later chunk with missing values or
          text-like fields falls back to the slower text parse, with the same result
        """
        monkeypatch.setattr("tecio.cli.tectable._SAMPLE_ROWS", 2)
        monkeypatch.setattr("tecio.cli.tectable._CHUNK_ROWS", 4)
        rows = [(k * 0.25, 1 + k * 0.001) for k in range(11)]
        src = tmp_path / "table.csv"
        src.write_text("a,b\n" + "".join(f"{a},{b:.3f}\n" for a, b in rows))
        late = tmp_path / "late.csv"
        late.write_text("a,b\n" + "".join(f"{a},{b:.3f}\n" for a, b in rows[:-1])
                        + "9.0,1.2345678\n")  # fmt: skip
        gaps = tmp_path / "gaps.csv"
        gaps.write_text("a,b\n1,2\n3,4\n5,6\n7,8\n9,\n,NA\n11,12\n")
        dst = tmp_path / "out.szplt"

        def dtypes(path: Path) -> list[np.dtype]:
            assert tectable([str(path), "-o", str(dst), "-f"]) == 0
            with tecio.open(str(dst), "r") as reader:
                return [
                    reader.zones[0].get_array(n).dtype for n in reader.variable_names
                ]

        assert dtypes(src) == [np.float32, np.float32]
        assert dtypes(late) == [np.float32, np.float64]

        def column(values: list[str]) -> Path:
            path = tmp_path / "column.csv"
            path.write_text("a,b\n" + "".join(f"{v},{v}\n" for v in values))
            return path

        whole = [str(k) for k in range(11)]
        assert dtypes(column(whole)) == [np.uint8, np.uint8]
        assert dtypes(column([*whole, "-1"])) == [np.int16, np.int16]  # late negative
        assert dtypes(column([*whole, "70000"])) == [np.int32, np.int32]  # late large
        assert dtypes(column([*whole, "2.5"])) == [np.float32, np.float32]  # late gap
        assert dtypes(column([*whole, "3e9"])) == [np.float32, np.float32]  # not int32

        dtypes(gaps)
        _, zones = _read_ordered_zones(dst)
        np.testing.assert_array_equal(
            zones[0]["data"]["a"], [1, 3, 5, 7, 9, np.nan, 11]
        )
        np.testing.assert_array_equal(
            zones[0]["data"]["b"], [2, 4, 6, 8, np.nan, np.nan, 12]
        )

    def test_input_errors(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Bad input or options exit with code 1 and say what is wrong."""
        dst = tmp_path / "out.szplt"

        def run(text: str, *options: str, name: str = "table.csv") -> str:
            src = tmp_path / name
            src.write_text(text)
            assert tectable([*options, str(src), "-o", str(dst), "-f"]) == 1
            return capsys.readouterr().err

        assert tectable([str(tmp_path / "ghost.csv"), "-o", str(dst)]) == 1
        assert "not found" in capsys.readouterr().err
        assert "no data" in run("# only a comment\n\n")
        assert "line 3" in run("a,b\n1,2\n3\n4,5\n")
        assert "no numeric" in run("a,b\nx,y\nz,w\n")
        assert "no numeric" in run("g,v\nA,1\nB,2\n", "-g", "v")
        assert "not found" in run("g,v\nA,1\n", "-g", "nope")
        assert "not found" in run("g,v\nA,1\n", "-g", "G")  # case matters
        assert "not found" in run("g,v\nA,1\n", "-g", "0")  # no indices
        assert "no data rows" in run("a,b\n", "--header", "yes")
        assert "2 columns" in run("a,b\n1,2\n", "-n", "x,y,z")
        assert "delimiter" in run("a,b\n1,2\n", "-d", "ab")

        assert "quote" in run('a,b\n1,2\n3,"4\n5,6\n')

        monkeypatch.setattr("tecio.cli.tectable._CHUNK_ROWS", 2)
        text = run("v\n1\n2\n3\nfour\n", "--header", "yes")
        assert "'v'" in text
        assert "text" in text
        assert "line 4: expected 2 fields" in run("a,b\n1,2\n3,4\n5,6,7\n8,9\n")
        assert "expected 2 fields" in run("a,b\n1,2\n3,4\n5,6,7\n8,9,10\n")
        monkeypatch.undo()

        src = tmp_path / "ok.csv"
        src.write_text("a,b\n1,2\n")
        assert tectable([str(src), "-o", str(tmp_path / "out.txt")]) == 1
        assert "extension" in capsys.readouterr().err
        same = tmp_path / "same.dat"
        same.write_text("a b\n1 2\n")
        assert tectable([str(same), "-o", str(same)]) == 1
        assert "overwrite the input" in capsys.readouterr().err
        stale = tmp_path / "stale.szplt"
        stale.write_text("stale")
        assert tectable([str(src), "-o", str(stale)]) == 1
        assert "--force" in capsys.readouterr().err
        assert tectable([str(src), "-o", str(stale), "--force"]) == 0

        def failing_open(path: str, mode: str, **kwargs: Any) -> None:
            Path(path).write_text("partial")
            raise RuntimeError("disk full")

        monkeypatch.setattr("tecio.cli.tectable.tecio_open", failing_open)
        assert tectable([str(src), "-o", str(tmp_path / "half.szplt")]) == 1
        assert "disk full" in capsys.readouterr().err
        assert not (tmp_path / "half.szplt").exists()
        monkeypatch.undo()

        bad = tmp_path / "latin.csv"
        bad.write_bytes(b"a,b\n\xff,2\n")
        assert tectable([str(bad), "-o", str(dst), "-f"]) == 1


# ======================================================================================
# Sharing preservation
# ======================================================================================


def _run_teconvert_other_format(tmp_path: Path, src: Path) -> tuple[Path, int]:
    """Run teconvert to a format guaranteed to differ from *src*'s own.

    Returns:
        Path of the converted file and the exit code of the tool.
    """
    flag = _other_format_flag(src)
    dst = tmp_path / f"copy{_FLAG_TO_EXT[flag]}"
    ret = teconvert([flag, "-o", str(dst), "--force", str(src)])
    return dst, ret


class TestSharingPreservation:
    """Verify variable/connectivity sharing survives each tool correctly.

    Covers both fixed bugs (a shared variable used to come out as an empty
    placeholder in tecextract/tecmerge; tecstats double-offset the zone
    number) and new capability (tecextract/tecmerge now remap sharing to the
    new, compacted zone indices instead of unconditionally dropping it).
    """

    # -- tecextract: source zone included -> remap -------------------------------------

    def test_tecextract_remaps_sharing_when_source_included(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """Extracting all 3 zones preserves sharing at the (unchanged) indices."""
        dst = tmp_path / f"extract_all{shared_path.suffix}"
        ret = tecextract(["-o", str(dst), "--force", str(shared_path)])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 3
            assert r.zones[1].variables[0].shared_zone == 0  # zone 1's x <- zone 0
            assert r.zones[1].shared_connectivity == 0
            assert r.zones[2].variables[0].shared_zone == 0  # zone 2's x <- zone 0
            assert r.zones[2].variables[3].shared_zone == 1  # zone 2's c <- zone 1
            np.testing.assert_allclose(
                r.zones[1].variables[0].values.ravel(), [0.0, 1.0, 0.0, 0.0]
            )

    def test_tecextract_remaps_sharing_to_compacted_indices(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """Extracting zones 0 and 2 (dropping 1) remaps zone 2's shares correctly.

        Zone 2 shares x/y/z/connectivity from zone 0 (still present, becomes
        output zone 1) but shares c from zone 1 (excluded) -- so c must fall
        back to real data while x/y/z/connectivity remap to output zone 0.
        """
        dst = tmp_path / f"extract_0_2{shared_path.suffix}"
        ret = tecextract(["-z", "0,2", "-o", str(dst), "--force", str(shared_path)])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 2
            # Output zone 1 (was source zone 2): x/y/z/connectivity remap to
            # output zone 0 (was source zone 0).
            assert r.zones[1].variables[0].shared_zone == 0
            assert r.zones[1].shared_connectivity == 0
            # c was shared from zone 1, which isn't in this extraction --
            # must be real, independent data, not an empty placeholder.
            assert r.zones[1].variables[3].shared_zone is None
            c_vals = r.zones[1].variables[3].values
            assert c_vals is not None
            np.testing.assert_allclose(c_vals.ravel(), [5.0, 6.0, 7.0, 8.0])

    def test_tecextract_materializes_when_source_excluded(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """Extracting only zone 1 (source zone 0 excluded) writes real data.

        This is the regression case for the original bug: zone 1's shared
        x/y/z/connectivity must come out as actual values, not an empty
        array that would corrupt or crash the output.
        """
        dst = tmp_path / f"extract_1_only{shared_path.suffix}"
        ret = tecextract(["-z", "1", "-o", str(dst), "--force", str(shared_path)])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 1
            zone = r.zones[0]
            assert zone.variables[0].shared_zone is None
            assert zone.shared_connectivity is None
            np.testing.assert_allclose(
                zone.variables[0].values.ravel(), [0.0, 1.0, 0.0, 0.0]
            )
            np.testing.assert_array_equal(zone.node_map, [[0, 1, 2, 3]])

    # -- tecmerge: sharing preserved within each file -> offset for later files --------

    def test_tecmerge_preserves_sharing_per_file(self, tmp_path: Path) -> None:
        """Merging two copies preserves sharing within each file's own block.

        File 2's zones must share from file 2's own (re-offset) zone
        indices, not file 1's -- sharing is always file-local.
        """
        src1 = tmp_path / "a.szplt"
        src2 = tmp_path / "b.szplt"
        _write_shared_dataset(src1)
        _write_shared_dataset(src2)
        dst = tmp_path / "merged.szplt"

        ret = tecmerge(["-o", str(dst), str(src1), str(src2)])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 6
            # File 1's block: zones 0-2, unchanged indices.
            assert r.zones[1].variables[0].shared_zone == 0
            assert r.zones[2].variables[3].shared_zone == 1
            # File 2's block: zones 3-5, offset by 3.
            assert r.zones[4].variables[0].shared_zone == 3
            assert r.zones[4].shared_connectivity == 3
            assert r.zones[5].variables[3].shared_zone == 4

    # -- 1:1 zone-copy tools: sharing preserved unchanged ------------------------------

    @pytest.mark.parametrize(
        "run_tool",
        [
            lambda tmp_path, src: (
                tmp_path / "copy.szplt",
                tecfix(["-o", str(tmp_path / "copy.szplt"), "--force", str(src)]),
            ),
            lambda tmp_path, src: (
                tmp_path / "copy.szplt",
                tecscale([
                    "-v",
                    "c",
                    "-s",
                    "1.0",
                    "-o",
                    str(tmp_path / "copy.szplt"),
                    "--force",
                    str(src),
                ]),
            ),
            lambda tmp_path, src: _run_teconvert_other_format(tmp_path, src),
            lambda tmp_path, src: (
                tmp_path / "copy.szplt",
                tecslice(["-o", str(tmp_path / "copy.szplt"), str(src)]),
            ),
        ],
        ids=["tecfix", "tecscale", "teconvert", "tecslice_verbatim"],
    )
    def test_verbatim_copy_tools_preserve_sharing(
        self, run_tool, shared_path: Path, tmp_path: Path
    ) -> None:
        """A tool that copies every zone in order keeps sharing at the same indices."""
        dst, ret = run_tool(tmp_path, shared_path)
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 3
            assert r.zones[1].variables[0].shared_zone == 0
            assert r.zones[1].shared_connectivity == 0
            assert r.zones[2].variables[3].shared_zone == 1
            # Shared values still resolve to the real source data.
            np.testing.assert_allclose(
                r.zones[1].variables[0].values.ravel(), [0.0, 1.0, 0.0, 0.0]
            )

    # -- tecstats: off-by-one fix ------------------------------------------------------

    def test_tecstats_shared_note_zone_number_correct(
        self, shared_path: Path, capsys
    ) -> None:
        """The 'shared (zone N)' note uses the correct 0-based zone number.

        Regression test for a double-offset: shared_zone is already
        0-based, and the note used to add 1 on top of it.
        """
        ret = tecstats([str(shared_path)])
        assert ret == 0
        out = capsys.readouterr().out
        # Zone 1's x is shared from zone 0, and zone 2's c is shared from
        # zone 1 specifically -- both distinct notes should appear exactly,
        # confirming the fix isn't just "any single value happens to look
        # right" (the old +1 bug would have printed "zone 1" and "zone 2"
        # here instead).
        assert "shared (zone 0)" in out
        assert "shared (zone 1)" in out


# ======================================================================================
# tec2mat
# ======================================================================================


@pytest.mark.skipif(sio is None, reason="scipy is required by tec2mat itself")
class TestTec2mat:
    """Tests for tec2mat - converts a Tecplot file to a MATLAB .mat file."""

    # -- File naming and basic output --------------------------------------------------

    def test_default_output_name(self, onera_path: Path, tmp_path: Path) -> None:
        """With no -o, output is <stem>.mat next to the input file."""
        src = tmp_path / onera_path.name
        shutil.copy(onera_path, src)
        assert tec2mat([str(src)]) == 0
        assert (tmp_path / "Onera.mat").exists()

    def test_explicit_output_path(self, onera_path: Path, tmp_path: Path) -> None:
        """-o writes the .mat to the requested path."""
        dst = tmp_path / "out.mat"
        assert tec2mat(["-o", str(dst), str(onera_path)]) == 0
        assert dst.exists()
        assert dst.stat().st_size > 0

    # -- Info struct -------------------------------------------------------------------

    def test_info_struct(self, onera_path: Path, tmp_path: Path) -> None:
        """The info struct mirrors the dataset title, counts, and variable names."""
        dst = tmp_path / "out.mat"
        assert tec2mat(["-o", str(dst), str(onera_path)]) == 0
        info = _struct(_load_mat(dst), "info")
        assert int(info.num_zones) == _NUM_ZONES
        assert int(info.num_vars) == _NUM_VARS
        names = [str(v) for v in np.atleast_1d(info.var_names)]
        with tecio.open(str(onera_path), "r") as r:
            assert str(info.title) == r.title
            assert str(info.file_type) == r.file_type.name
            assert names == r.variable_names

    # -- Zone structs ------------------------------------------------------------------

    def test_zone_structs_present(self, onera_path: Path, tmp_path: Path) -> None:
        """One struct per zone is emitted, 1-based, with no extras."""
        dst = tmp_path / "out.mat"
        tec2mat(["-o", str(dst), str(onera_path)])
        d = _load_mat(dst)
        assert "zone_1" in d
        assert "zone_2" in d
        assert "zone_3" not in d

    def test_zone_metadata(self, onera_path: Path, tmp_path: Path) -> None:
        """Zone titles, types, and node/element counts are preserved."""
        dst = tmp_path / "out.mat"
        tec2mat(["-o", str(dst), str(onera_path)])
        d = _load_mat(dst)
        z1 = _struct(d, "zone_1")
        z2 = _struct(d, "zone_2")
        assert str(z1.title) == "FluidVolume"
        assert str(z1.zone_type) == "FEBRICK"
        assert int(z1.num_nodes) == _Z1_NODES
        assert int(z1.num_elements) == _Z1_ELEMS
        assert str(z2.title) == "WingSurface"
        assert str(z2.zone_type) == "FEQUADRILATERAL"
        assert int(z2.num_nodes) == _Z2_NODES
        assert int(z2.num_elements) == _Z2_ELEMS

    def test_node_map_for_fe_zones(self, onera_path: Path, tmp_path: Path) -> None:
        """Both FE zones carry a 1-based (num_elements x nodes_per_cell) node map."""
        dst = tmp_path / "out.mat"
        tec2mat(["-o", str(dst), str(onera_path)])
        d = _load_mat(dst)
        z1 = _struct(d, "zone_1")
        z2 = _struct(d, "zone_2")
        assert z1.node_map.shape == (_Z1_ELEMS, _Z1_NPC)
        assert z2.node_map.shape == (_Z2_ELEMS, _Z2_NPC)
        assert int(z1.node_map.min()) >= 1
        assert int(z2.node_map.min()) >= 1

    def test_variable_arrays_match_node_count(
        self, onera_path: Path, tmp_path: Path
    ) -> None:
        """Every active nodal variable has one value per node."""
        dst = tmp_path / "out.mat"
        tec2mat(["-o", str(dst), str(onera_path)])
        z1 = _struct(_load_mat(dst), "zone_1")
        for k in range(1, _NUM_VARS + 1):
            assert getattr(z1, f"var_{k}").size == _Z1_NODES

    def test_metadata_arrays_active_nodal(
        self, onera_path: Path, tmp_path: Path
    ) -> None:
        """Onera variables are all active, nodal, and unshared."""
        dst = tmp_path / "out.mat"
        tec2mat(["-o", str(dst), str(onera_path)])
        z1 = _struct(_load_mat(dst), "zone_1")
        assert [str(s) for s in np.atleast_1d(z1.var_status)] == ["active"] * _NUM_VARS
        assert [str(s) for s in np.atleast_1d(z1.var_locations)] == [
            "NODAL"
        ] * _NUM_VARS
        assert np.array_equal(np.atleast_1d(z1.var_shared_from), [0] * _NUM_VARS)

    # -- dtype preservation ------------------------------------------------------------

    def test_dtype_preserved(self, onera_path: Path, tmp_path: Path) -> None:
        """Each stored array keeps the reader's on-disk dtype (DAT=double, PLT/SZL=single)."""  # noqa: E501
        dst = tmp_path / "out.mat"
        tec2mat(["-o", str(dst), str(onera_path)])
        z1 = _struct(_load_mat(dst), "zone_1")
        with tecio.open(str(onera_path), "r") as r:
            zone0 = r.zones[0]
            for k in range(1, _NUM_VARS + 1):
                vals = zone0.variables[k - 1].values
                assert vals is not None
                assert getattr(z1, f"var_{k}").dtype == vals.dtype

    # -- Options: --compress -----------------------------------------------------------

    def test_compress_reduces_size(self, tmp_path: Path) -> None:
        """-c yields a smaller file than the uncompressed conversion."""
        plain = tmp_path / "plain.mat"
        comp = tmp_path / "comp.mat"
        assert tec2mat(["-o", str(plain), str(_ONERA["szplt"])]) == 0
        assert tec2mat(["-c", "-o", str(comp), str(_ONERA["szplt"])]) == 0
        assert comp.stat().st_size < plain.stat().st_size

    def test_compress_roundtrips(self, tmp_path: Path) -> None:
        """A compressed file still loads with the expected structure."""
        dst = tmp_path / "comp.mat"
        assert tec2mat(["--compress", "-o", str(dst), str(_ONERA["szplt"])]) == 0
        info = _struct(_load_mat(dst), "info")
        assert int(info.num_zones) == _NUM_ZONES

    # -- Options: --oned-as ------------------------------------------------------------

    def test_oned_as_column_default(self, tmp_path: Path) -> None:
        """1-D FE variable arrays default to N x 1 column vectors."""
        dst = tmp_path / "out.mat"
        assert tec2mat(["-o", str(dst), str(_ONERA["szplt"])]) == 0
        z1 = _struct(_load_mat(dst, squeeze=False), "zone_1")
        assert z1.var_1.shape == (_Z1_NODES, 1)

    def test_oned_as_row(self, tmp_path: Path) -> None:
        """--oned-as row stores 1-D FE variable arrays as 1 x N row vectors."""
        dst = tmp_path / "out.mat"
        ret = tec2mat(["--oned-as", "row", "-o", str(dst), str(_ONERA["szplt"])])
        assert ret == 0
        z1 = _struct(_load_mat(dst, squeeze=False), "zone_1")
        assert z1.var_1.shape == (1, _Z1_NODES)

    # -- Passive / Shared / Active (synthetic IJK data) --------------------------------

    def test_synthetic_zone1_all_active(self, tmp_path: Path) -> None:
        """In the synthetic file, zone 1 has three active variables with data."""
        src = tmp_path / "syn.dat"
        _write_synthetic_ijk(src)
        dst = tmp_path / "syn.mat"
        assert tec2mat(["-o", str(dst), str(src)]) == 0
        z1 = _struct(_load_mat(dst), "zone_1")
        assert [str(s) for s in np.atleast_1d(z1.var_status)] == [
            "active",
            "active",
            "active",
        ]
        for k in (1, 2, 3):
            assert getattr(z1, f"var_{k}").size == 4

    def test_synthetic_passive_and_shared(self, tmp_path: Path) -> None:
        """Zone 2: var 1 shared, var 2 passive (both empty), var 3 active."""
        src = tmp_path / "syn.dat"
        _write_synthetic_ijk(src)
        dst = tmp_path / "syn.mat"
        assert tec2mat(["-o", str(dst), str(src)]) == 0
        z2 = _struct(_load_mat(dst), "zone_2")
        assert [str(s) for s in np.atleast_1d(z2.var_status)] == [
            "shared",
            "passive",
            "active",
        ]
        # Shared and passive variables carry no data (MATLAB []).
        assert np.size(z2.var_1) == 0
        assert np.size(z2.var_2) == 0
        # The active variable retains its data.
        assert np.size(z2.var_3) == 4
        # var 1 is shared from zone 1 (1-based); the others are not shared.
        assert np.array_equal(np.atleast_1d(z2.var_shared_from), [1, 0, 0])

    # -- Connectivity sharing ----------------------------------------------------------

    def test_synthetic_node_map_shared_from(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """A zone sharing FE connectivity stores node_map_shared_from, not a duplicate.

        The IJK-based synthetic fixture above can't exercise this at all --
        ordered zones have no connectivity -- so this reuses the
        ``shared_dataset``/``shared_path`` fixture (see TestSharingPreservation)
        instead, which is FE-based with real con_sharing.
        """
        dst = tmp_path / "shared.mat"
        assert tec2mat(["-o", str(dst), "--force", str(shared_path)]) == 0
        d = _load_mat(dst)
        z1 = _struct(d, "zone_1")
        z2 = _struct(d, "zone_2")
        assert hasattr(z1, "node_map")
        assert not hasattr(z2, "node_map")
        assert int(z2.node_map_shared_from) == 1

    # -- Error and overwrite paths -----------------------------------------------------

    def test_missing_input_returns_1(self, tmp_path: Path) -> None:
        """A non-existent source file returns exit code 1."""
        assert tec2mat([str(tmp_path / "ghost.dat")]) == 1

    def test_existing_output_no_force_returns_1(self, tmp_path: Path) -> None:
        """An existing output without --force returns exit code 1."""
        dst = tmp_path / "out.mat"
        dst.touch()
        assert tec2mat(["-o", str(dst), str(_ONERA["szplt"])]) == 1

    def test_force_overwrites_existing(self, tmp_path: Path) -> None:
        """--force overwrites an existing output file."""
        dst = tmp_path / "out.mat"
        dst.touch()
        ret = tec2mat(["-f", "-o", str(dst), str(_ONERA["szplt"])])
        assert ret == 0
        assert dst.stat().st_size > 0


# ======================================================================================
# tecaux
# ======================================================================================


class TestTecaux:
    """Tests for tecaux - adds dataset-, zone-, or variable-level auxiliary data."""

    # -- Dataset level aux -------------------------------------------------------------

    def test_dataset_aux_added(self, shared_path: Path, tmp_path: Path) -> None:
        """-d KEY=VALUE sets dataset-level auxiliary data."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-d",
            "Solver=MyCFD",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert dict(r.auxdata.items())["Solver"] == "MyCFD"

    def test_repeated_dataset_aux_flags_all_applied(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """Repeating -d accumulates multiple pairs, not just the last one."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-d",
            "Solver=MyCFD",
            "-d",
            "Version=2.1",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            aux = dict(r.auxdata.items())
            assert aux["Solver"] == "MyCFD"
            assert aux["Version"] == "2.1"

    def test_default_output_naming(self, shared_path: Path, tmp_path: Path) -> None:
        """With no -o, output is <stem>_aux<ext> next to the input."""
        src = tmp_path / f"flow{shared_path.suffix}"
        shutil.copy(shared_path, src)
        ret = tecaux(["-d", "Solver=MyCFD", str(src)])
        assert ret == 0
        assert (tmp_path / f"flow_aux{shared_path.suffix}").exists()

    # -- Zone level aux ----------------------------------------------------------------

    def test_zone_aux_specific_zone_only(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """-z INDEX KEY=VALUE applies only to that zone."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-z",
            "0",
            "Description=Wing",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert dict(r.zones[0].auxdata.items())["Description"] == "Wing"
            assert "Description" not in dict(r.zones[1].auxdata.items())

    def test_zone_aux_repeated_same_zone_merges(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """Multiple -z occurrences on the same zone merge and not overwrite."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-z",
            "0",
            "Description=Wing",
            "-z",
            "0",
            "Area=120sqm",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            aux = dict(r.zones[0].auxdata.items())
            assert aux["Description"] == "Wing"
            assert aux["Area"] == "120sqm"

    def test_zone_aux_all_broadcasts_to_every_zone(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """-z all KEY=VALUE applies to every zone."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-z",
            "all",
            "Batch=2024",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            for i in range(r.num_zones):
                assert dict(r.zones[i].auxdata.items())["Batch"] == "2024"

    def test_zone_aux_broadcast_and_specific_combine(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """A broadcast (-z all) and a specific (-z N) target compose in one call."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-z",
            "all",
            "Batch=2024",
            "-z",
            "0",
            "Special=true",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            aux1 = dict(r.zones[0].auxdata.items())
            aux2 = dict(r.zones[1].auxdata.items())
            assert aux1["Batch"] == "2024"
            assert aux1["Special"] == "true"
            assert aux2["Batch"] == "2024"
            assert "Special" not in aux2

    def test_zone_aux_out_of_range_returns_1(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """A zone index beyond num_zones returns exit code 1."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-z",
            "99",
            "X=1",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 1

    # -- Variable level aux ------------------------------------------------------------

    def test_var_aux_by_name(self, shared_path: Path, tmp_path: Path) -> None:
        """-v NAME KEY=VALUE resolves the variable case-insensitively by name."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-v",
            "c",
            "Units=Pa",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            # "c" is variable 3 (0-based) in the shared fixture.
            assert dict(r.get_var_auxdata(3).items())["Units"] == "Pa"

    def test_var_aux_by_index(self, shared_path: Path, tmp_path: Path) -> None:
        """-v INDEX KEY=VALUE resolves the variable by 0-based index."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-v",
            "0",
            "Units=m",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert dict(r.get_var_auxdata(0).items())["Units"] == "m"

    def test_var_aux_all_broadcasts_to_every_variable(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """-v all KEY=VALUE applies to every variable."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-v",
            "all",
            "Source=Test",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            for i in range(r.num_vars):
                assert dict(r.get_var_auxdata(i).items())["Source"] == "Test"

    def test_var_aux_unresolvable_returns_1(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """An unresolvable variable target (bad name and non-valid index) returns 1."""
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-v",
            "nonexistent",
            "X=1",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 1

    # -- Test preserve sharing ---------------------------------------------------------

    def test_everything_at_once_single_pass_preserves_sharing(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """Add all aux item types checking that sharing is preserved.

        This is the central thing tecaux has to get right: it's built on the same
        verbatim zone-copy approach as tecfix, so adding aux data must never require
        materializing a shared variable's or zone's data independently.

        """
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-d",
            "Solver=MyCFD",
            "-z",
            "0",
            "Case=A",
            "-z",
            "1",
            "Case=B",
            "-v",
            "w",
            "Units=K",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert dict(r.auxdata.items())["Solver"] == "MyCFD"
            assert dict(r.zones[0].auxdata.items())["Case"] == "A"
            assert dict(r.zones[1].auxdata.items())["Case"] == "B"
            assert dict(r.get_var_auxdata(4).items())["Units"] == "K"
            # The whole point: sharing relationships from the source file
            # are still exactly what they were.
            assert r.zones[1].variables[0].shared_zone == 0
            assert r.zones[2].shared_connectivity == 0
            np.testing.assert_allclose(
                r.zones[1].variables[0].values.ravel(), [0.0, 1.0, 0.0, 0.0]
            )

    def test_existing_aux_preserved_across_chained_runs(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """Running tecaux again on its own output keeps what an earlier run added."""
        first = tmp_path / "first.dat"
        second = tmp_path / "second.dat"
        assert (
            tecaux([
                "-d",
                "Solver=MyCFD",
                "-o",
                str(first),
                "--force",
                str(shared_path),
            ])
            == 0
        )
        assert (
            tecaux(["-d", "Version=2.1", "-o", str(second), "--force", str(first)]) == 0
        )
        with tecio.open(str(second), "r") as r:
            aux = dict(r.auxdata.items())
            assert aux["Solver"] == "MyCFD"
            assert aux["Version"] == "2.1"

    def test_output_format_controlled_by_extension(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """Writing to a different extension than the input converts format too."""
        dst = tmp_path / f"out{_other_format_flag(shared_path).replace('-', '.')}"
        ret = tecaux([
            "-d",
            "Solver=MyCFD",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        assert _is_readable(dst)

    # -- JSON input --------------------------------------------------------------------

    def test_json_all_three_levels_applied(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """A JSON file with AUXDATASET/AUXZONE/AUXVAR applies at all three levels."""
        json_path = tmp_path / "meta.json"
        json_path.write_text(
            json.dumps({
                "AUXDATASET": {"Solver": "FromJSON"},
                "AUXZONE": {"0": {"Description": "Wing"}},
                "AUXVAR": {"c": {"Units": "Pa"}},
            })
        )
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-j",
            str(json_path),
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            assert dict(r.auxdata.items())["Solver"] == "FromJSON"
            assert dict(r.zones[0].auxdata.items())["Description"] == "Wing"
            assert dict(r.get_var_auxdata(3).items())["Units"] == "Pa"

    def test_json_all_sentinel_broadcasts(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """The "all" key in AUXZONE/AUXVAR broadcasts, matching -z all/-v all."""
        json_path = tmp_path / "meta.json"
        json_path.write_text(json.dumps({"AUXZONE": {"all": {"Batch": "json-batch"}}}))
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-j",
            str(json_path),
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            for i in range(r.num_zones):
                assert dict(r.zones[i].auxdata.items())["Batch"] == "json-batch"

    def test_json_cli_override_wins_on_collision(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """A CLI -d flag overrides a JSON AUXDATASET value with the same key."""
        json_path = tmp_path / "meta.json"
        json_path.write_text(
            json.dumps({"AUXDATASET": {"Solver": "FromJSON", "Extra": "kept"}})
        )
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-j",
            str(json_path),
            "-d",
            "Solver=FromCLI",
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 0
        with tecio.open(str(dst), "r") as r:
            aux = dict(r.auxdata.items())
            assert aux["Solver"] == "FromCLI"
            assert aux["Extra"] == "kept"

    def test_json_unrecognized_top_level_key_returns_1(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """A JSON file using the old/wrong key names (e.g. "dataset") is rejected."""
        json_path = tmp_path / "bad.json"
        json_path.write_text(json.dumps({"dataset": {"Solver": "MyCFD"}}))
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-j",
            str(json_path),
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 1

    def test_json_malformed_returns_1(self, shared_path: Path, tmp_path: Path) -> None:
        """Genuinely invalid JSON syntax fails cleanly, not with a raw traceback."""
        json_path = tmp_path / "bad.json"
        json_path.write_text("{not valid json")
        dst = tmp_path / "out.dat"
        ret = tecaux([
            "-j",
            str(json_path),
            "-o",
            str(dst),
            "--force",
            str(shared_path),
        ])
        assert ret == 1

    # -- Error and overwrite paths -----------------------------------------------------

    def test_malformed_kv_returns_1(self, shared_path: Path, tmp_path: Path) -> None:
        """A -d value without '=' returns exit code 1."""
        dst = tmp_path / "out.dat"
        ret = tecaux(["-d", "NoEquals", "-o", str(dst), "--force", str(shared_path)])
        assert ret == 1

    def test_no_flags_verbatim_copy_with_warning(
        self, shared_path: Path, tmp_path: Path, capsys
    ) -> None:
        """No -d/-z/-v/-j prints a warning to stderr and still writes a full copy."""
        dst = tmp_path / "out.dat"
        ret = tecaux(["-o", str(dst), "--force", str(shared_path)])
        assert ret == 0
        assert "no -d, -z, -v, or -j" in capsys.readouterr().err
        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 3

    def test_missing_input_returns_1(self, tmp_path: Path) -> None:
        """A non-existent source file returns exit code 1."""
        assert tecaux(["-d", "X=1", str(tmp_path / "ghost.dat")]) == 1

    def test_existing_output_no_force_returns_1(
        self, shared_path: Path, tmp_path: Path
    ) -> None:
        """An existing output without --force returns exit code 1."""
        dst = tmp_path / "out.dat"
        dst.touch()
        ret = tecaux(["-d", "X=1", "-o", str(dst), str(shared_path)])
        assert ret == 1

    def test_force_overwrites_existing(self, shared_path: Path, tmp_path: Path) -> None:
        """--force overwrites an existing output file."""
        dst = tmp_path / "out.dat"
        dst.touch()
        ret = tecaux(["-d", "X=1", "-f", "-o", str(dst), str(shared_path)])
        assert ret == 0
        assert dst.stat().st_size > 0

    # -- Strip / Export json --------------------------------------------------------

    def test_strip_and_export_together(self, aux_path: Path, tmp_path: Path) -> None:
        """--strip --export-json in one call covers the mechanical happy path for both.

        Uses ``aux_path`` (see ``_write_aux_dataset`` above), not
        ``shared_path`` -- the latter deliberately has no pre-existing aux
        data, so it can't exercise stripping/exporting anything real.
        """
        src = tmp_path / f"flow{aux_path.suffix}"
        shutil.copy(aux_path, src)
        strip_dst = tmp_path / f"stripped{aux_path.suffix}"

        ret = tecaux([
            "--strip",
            "--export-json",
            "-o",
            str(strip_dst),
            "--force",
            str(src),
        ])
        assert ret == 0

        # Stripped file: nothing left at any level, sharing still intact
        with tecio.open(str(strip_dst), "r") as r:
            assert dict(r.auxdata.items()) == {}
            assert dict(r.zones[0].auxdata.items()) == {}
            assert dict(r.zones[2].auxdata.items()) == {}
            assert dict(r.get_var_auxdata(0).items()) == {}
            assert dict(r.get_var_auxdata(3).items()) == {}
            assert r.zones[1].variables[0].shared_zone == 0
            assert r.zones[2].shared_connectivity == 0
            np.testing.assert_allclose(
                r.zones[1].variables[0].values.ravel(), [0.0, 1.0, 0.0, 0.0]
            )

        # JSON: exactly the original (pre-strip) data, sparse
        json_dst = src.with_name(f"{src.stem}_aux.json")
        assert json_dst.exists()
        with open(json_dst) as f:
            dumped = json.load(f)
        assert dumped["AUXDATASET"] == {"Solver": "MyCFD", "Version": "2.1"}
        assert dumped["AUXZONE"] == {
            "0": {"Description": "Wing"},
            "2": {"Description": "Empennage"},
        }
        assert dumped["AUXVAR"] == {"0": {"Units": "m"}, "3": {"Units": "Pa"}}

        # And it round-trips: feeding the export back in via -j reproduces the original
        # aux data on a fresh copy
        reimported = tmp_path / f"reimported{aux_path.suffix}"
        assert (
            tecaux(["-j", str(json_dst), "-o", str(reimported), "--force", str(src)])
            == 0
        )
        with tecio.open(str(reimported), "r") as r:
            assert dict(r.auxdata.items())["Solver"] == "MyCFD"
            assert dict(r.zones[0].auxdata.items())["Description"] == "Wing"

    def test_export_json_alone_leaves_source_untouched(
        self, aux_path: Path, tmp_path: Path
    ) -> None:
        """--export-json without --strip never modifies the source file.

        Only checkable without --strip: with --strip also given, the source is
        *expected* to be left alone too (only the separate strip output changes), so
        this specific guarantee has no combined-mode equivalent.
        """
        src = tmp_path / f"flow{aux_path.suffix}"
        shutil.copy(aux_path, src)
        before = src.read_bytes()

        assert tecaux(["--export-json", str(src)]) == 0

        assert src.read_bytes() == before
        assert (tmp_path / "flow_aux.json").exists()

    def test_strip_alone_does_not_write_json(
        self, aux_path: Path, tmp_path: Path
    ) -> None:
        """--strip without --export-json produces no JSON file at all.

        Regression guard: if a future edit ever dropped the ``if args.export_json:``
        guard around the JSON-writing step, a test that only ever exercised the combined
        case would never notice, since a JSON file would legitimately exist either way.
        """
        src = tmp_path / f"flow{aux_path.suffix}"
        shutil.copy(aux_path, src)

        assert tecaux(["--strip", str(src)]) == 0

        assert (tmp_path / f"flow_no_aux{aux_path.suffix}").exists()
        assert not (tmp_path / "flow_aux.json").exists()

    def test_output_flag_ignored_with_warning_for_export_only(
        self, aux_path: Path, tmp_path: Path, capsys
    ) -> None:
        """-o is meaningless (and warned about) for --export-json without --strip.

        Only reachable in export-only mode: when --strip is also given, -o legitimately
        applies to the strip output, so this warning path can't be exercised through the
        combined call at all.
        """
        src = tmp_path / f"flow{aux_path.suffix}"
        shutil.copy(aux_path, src)
        ignored_path = tmp_path / "ignored.dat"

        ret = tecaux(["--export-json", "-o", str(ignored_path), str(src)])
        assert ret == 0
        assert "is ignored" in capsys.readouterr().err
        assert not ignored_path.exists()
        assert (tmp_path / "flow_aux.json").exists()

    def test_strip_export_rejects_add_flags(
        self, aux_path: Path, tmp_path: Path
    ) -> None:
        """--strip/--export-json combined with -d/-z/-v/-j is rejected."""
        dst = tmp_path / f"out{aux_path.suffix}"
        assert tecaux(["--strip", "-d", "X=1", "-o", str(dst), str(aux_path)]) == 1
        assert tecaux(["--export-json", "-z", "1", "X=1", str(aux_path)]) == 1


# --------------------------------------------------------------------------------------
# Poly zones Sphere.plt and Sphere.dat
#
# One FEPOLYHEDRON zone (5202 nodes, 1380 elements, 7238 faces) written by Tecplot, so
# these tests run every tool on poly data that the tecio writer did not make.
# --------------------------------------------------------------------------------------

_POLY_FORMATS = ["plt", "dat"]
_FACE_KEYS = (
    "face_nodes",
    "face_node_counts",
    "face_left_elements",
    "face_right_elements",
)
_BCONN_KEYS = (
    "boundary_connection_counts",
    "boundary_connection_elements",
    "boundary_connection_zones",
)
_SPHERE_VARS = ["X", "Y", "Z", "Cycling"]
_SPHERE_NODES, _SPHERE_ELEMS, _SPHERE_FACES, _SPHERE_FACE_NODES = (
    5202,
    1380,
    7238,
    35145,
)

# Each tool that rewrites a file, with the arguments that leave the data unchanged.
# tecmerge records the source file and tecaux the aux item, so aux is not compared.
_REWRITE_TOOLS: dict[str, tuple[Any, list[str], bool]] = {
    "tecextract": (tecextract, [], True),
    "tecfix": (tecfix, [], True),
    "tecslice": (tecslice, [], True),
    "tecscale": (tecscale, ["-v", "0", "-s", "1"], True),
    "tecmerge": (tecmerge, [], False),
    "tecaux": (tecaux, ["-d", "Key=Value"], False),
}

# Every tool that writes a file, with the arguments that leave the data unchanged, and
# teconvert, which takes the format as a flag instead of through the extension.
_SZPLT_TOOLS: dict[str, tuple[Any, list[str]]] = {
    "teconvert": (teconvert, ["-szplt"]),
    **{name: (main, extra) for name, (main, extra, _) in _REWRITE_TOOLS.items()},
}


@pytest.fixture(params=_POLY_FORMATS)
def poly_fmt(request) -> str:
    """Parametrize a test across the formats that can hold poly zones.

    Returns:
        The file format extension.
    """
    return request.param


@pytest.fixture
def sphere_path(poly_fmt: str) -> Path:
    """Yield the Sphere reference file for each format that can hold poly zones.

    Returns:
        Path of the Sphere file in the current format.
    """
    path = _TEST_DIR / f"Sphere.{poly_fmt}"
    if not path.exists():
        pytest.skip(f"No Sphere fixture at {path}")
    return path


def _sphere_copy(sphere_path: Path, tmp_path: Path, name: str = "sphere") -> Path:
    """Copy the Sphere file into *tmp_path*, for tools that write next to the input.

    Returns:
        Path of the copy.
    """
    dst = tmp_path / f"{name}{sphere_path.suffix}"
    shutil.copy(sphere_path, dst)
    return dst


class TestCliPoly:
    """Every tool on a polyhedral zone exported by Tecplot 360."""

    @pytest.mark.parametrize("tool", list(_REWRITE_TOOLS))
    @pytest.mark.parametrize("out_fmt", _POLY_FORMATS)
    def test_rewrite_keeps_sphere(
        self, tool: str, out_fmt: str, sphere_path: Path, tmp_path: Path
    ) -> None:
        """Each tool writes the same zone back, also when it changes the format."""
        main, extra, check_aux = _REWRITE_TOOLS[tool]
        dst = tmp_path / f"out.{out_fmt}"

        assert main([*extra, "-o", str(dst), str(sphere_path)]) == 0

        got, expected = _read_zones(dst), _read_zones(sphere_path)
        _assert_same_zones(got, expected, check_aux=check_aux)
        (zone,) = got
        assert zone["zone_type"] == ZoneType.FEPOLYHEDRON
        assert zone["face_nodes"].size == _SPHERE_FACE_NODES
        assert zone["face_node_counts"].size == _SPHERE_FACES

    @pytest.mark.parametrize("tool", list(_SZPLT_TOOLS))
    def test_szplt_output_is_refused(
        self, tool: str, sphere_path: Path, tmp_path: Path, capsys
    ) -> None:
        """SZPLT cannot hold poly zones: exit code 1, a clear message, no file."""
        main, extra = _SZPLT_TOOLS[tool]
        dst = tmp_path / "out.szplt"

        assert main([*extra, "-o", str(dst), str(sphere_path)]) == 1

        assert "SZPLT" in capsys.readouterr().err
        assert not dst.exists()

    def test_teconvert_between_formats(self, sphere_path: Path, tmp_path: Path) -> None:
        """PLT to DAT and DAT to PLT keep the zone."""
        flag = "-dat" if sphere_path.suffix == ".plt" else "-plt"
        dst = tmp_path / f"out.{flag[1:]}"

        assert teconvert([flag, "-o", str(dst), str(sphere_path)]) == 0

        _assert_same_zones(_read_zones(dst), _read_zones(sphere_path))

    def test_tecextract_zone_and_variables(
        self, sphere_path: Path, tmp_path: Path
    ) -> None:
        """Extracting by zone and by variable name or index keeps the face map."""
        expected = _read_zones(sphere_path)[0]
        by_name = tmp_path / f"by_name{sphere_path.suffix}"
        by_index = tmp_path / f"by_index{sphere_path.suffix}"

        assert tecextract(["-z", "0", "-v", "X,Cycling", "-o", str(by_name),
                           str(sphere_path)]) == 0  # fmt: skip
        assert tecextract(["-v", "0,3", "-o", str(by_index), str(sphere_path)]) == 0

        for dst in (by_name, by_index):
            (zone,) = _read_zones(dst)
            assert [v[0] for v in zone["variables"]] == ["X", "Cycling"]
            for key in _FACE_KEYS:
                np.testing.assert_array_equal(zone[key], expected[key])
            np.testing.assert_allclose(zone["data"]["X"], expected["data"]["X"])
            np.testing.assert_array_equal(zone["data"]["Cycling"], np.arange(1, 5203))

    def test_tecscale_scales_variable(self, sphere_path: Path, tmp_path: Path) -> None:
        """Only the scaled variable changes, the face map is untouched."""
        expected = _read_zones(sphere_path)[0]
        dst = tmp_path / f"scaled{sphere_path.suffix}"

        assert tecscale(["-v", "Cycling", "-s", "2", "-o", str(dst),
                         str(sphere_path)]) == 0  # fmt: skip

        (zone,) = _read_zones(dst)
        np.testing.assert_array_equal(zone["data"]["Cycling"], 2 * np.arange(1, 5203))
        np.testing.assert_allclose(zone["data"]["Z"], expected["data"]["Z"])
        for key in _FACE_KEYS:
            np.testing.assert_array_equal(zone[key], expected[key])

    def test_tecfix_dry_run_and_fix(self, sphere_path: Path, tmp_path: Path) -> None:
        """tecfix finds nothing to fix in either mode."""
        dst = tmp_path / f"fixed{sphere_path.suffix}"

        assert tecfix(["--dry-run", str(sphere_path)]) == 0
        assert tecfix(["-o", str(dst), str(sphere_path)]) == 0

        assert dst.exists()
        _assert_same_zones(_read_zones(dst), _read_zones(sphere_path))

    def test_tecaux_adds_aux_at_every_level(
        self, sphere_path: Path, tmp_path: Path
    ) -> None:
        """Dataset, zone and variable aux data are added and the face map is kept."""
        dst = tmp_path / f"aux{sphere_path.suffix}"

        assert tecaux([
            *("-d", "Solver=MyCFD"),
            *("-z", "0", "Description=Sphere"),
            *("-v", "X", "Units=m"),
            *("-o", str(dst)),
            str(sphere_path),
        ]) == 0  # fmt: skip

        with tecio.open(str(dst), "r") as r:
            assert dict(r.auxdata.items()) == {"Solver": "MyCFD"}
            assert dict(r.zones[0].auxdata.items()) == {"Description": "Sphere"}
            assert dict(r.get_var_auxdata(0).items()) == {"Units": "m"}
        _assert_same_zones(_read_zones(dst), _read_zones(sphere_path), check_aux=False)

    def test_tecaux_strip_and_export(self, sphere_path: Path, tmp_path: Path) -> None:
        """Aux data added to the Sphere zone can be exported and stripped again."""
        src = _sphere_copy(sphere_path, tmp_path)
        tagged = tmp_path / f"tagged{sphere_path.suffix}"
        stripped = tmp_path / f"stripped{sphere_path.suffix}"
        assert tecaux(["-z", "0", "Description=Sphere", "-o", str(tagged),
                       str(src)]) == 0  # fmt: skip

        assert tecaux(["--strip", "--export-json", "-o", str(stripped),
                       str(tagged)]) == 0  # fmt: skip

        with open(tmp_path / "tagged_aux.json") as f:
            assert json.load(f)["AUXZONE"] == {"0": {"Description": "Sphere"}}
        with tecio.open(str(stripped), "r") as r:
            assert dict(r.zones[0].auxdata.items()) == {}
        _assert_same_zones(_read_zones(stripped), _read_zones(src))

    def test_tecmerge_two_copies(self, sphere_path: Path, tmp_path: Path) -> None:
        """Merging two files gives two zones, each with its own face map."""
        second = _sphere_copy(sphere_path, tmp_path, "second")
        dst = tmp_path / f"merged{sphere_path.suffix}"

        assert tecmerge(["-o", str(dst), str(sphere_path), str(second)]) == 0

        expected = _read_zones(sphere_path)[0]
        zones = _read_zones(dst)
        assert len(zones) == 2
        for zone in zones:
            assert zone["shared_connectivity"] is None
            for key in _FACE_KEYS:
                np.testing.assert_array_equal(zone[key], expected[key])
            assert zone["aux"]["SourceFileName"].startswith(("Sphere", "second"))

    def test_tecmerge_across_formats(self, tmp_path: Path) -> None:
        """A PLT and a DAT file can be merged, and --merge-grid shares the grid.

        The two files hold the same face map, so the second zone shares its
        connectivity and its coordinates with the first.
        """
        plt, dat = _TEST_DIR / "Sphere.plt", _TEST_DIR / "Sphere.dat"
        if not (plt.exists() and dat.exists()):
            pytest.skip("Sphere.plt and Sphere.dat are both needed")
        dst = tmp_path / "merged.plt"

        assert tecmerge(["--merge-grid", "-o", str(dst), str(plt), str(dat)]) == 0

        first, second = _read_zones(dst)
        assert first["shared_connectivity"] is None
        assert second["shared_connectivity"] == 0
        assert [v[2] for v in second["variables"]] == [0, 0, 0, None]
        for key in _FACE_KEYS:
            np.testing.assert_array_equal(second[key], first[key])
        np.testing.assert_allclose(second["data"]["Cycling"], first["data"]["Cycling"])

    def test_tecmerge_time_series_then_tecslice(
        self, sphere_path: Path, tmp_path: Path
    ) -> None:
        """A merged transient series, with the grid shared, can be sliced in time.

        Dropping the first step keeps it as a strand-0 anchor with only the variables
        the later steps share from it, and the shares are renumbered.
        """
        copies = [_sphere_copy(sphere_path, tmp_path, f"step_{i}") for i in range(3)]
        series = tmp_path / f"series{sphere_path.suffix}"
        assert tecmerge([
            *("--merge-grid", "--assign-time-strands"),
            *("-s", "0", "-d", "1"),
            *("-o", str(series)),
            *map(str, copies),
        ]) == 0  # fmt: skip
        merged = _read_zones(series)
        assert [z["solution_time"] for z in merged] == [0.0, 1.0, 2.0]
        assert [z["shared_connectivity"] for z in merged] == [None, 0, 0]

        later = tmp_path / f"later{sphere_path.suffix}"
        assert tecslice(["-t", "1:", "-o", str(later), str(series)]) == 0

        zones = _read_zones(later)
        assert [z["solution_time"] for z in zones] == [0.0, 1.0, 2.0]
        assert [z["strand_id"] for z in zones] == [0, 1, 1]  # step 0 is the anchor
        assert [z["shared_connectivity"] for z in zones] == [None, 0, 0]
        for zone in zones:
            for key in _FACE_KEYS:
                np.testing.assert_array_equal(zone[key], merged[0][key])
        np.testing.assert_allclose(zones[1]["data"]["Cycling"], np.arange(1, 5203))

        every_other = tmp_path / f"every_other{sphere_path.suffix}"
        assert tecslice(["-t", "::2", "-o", str(every_other), str(series)]) == 0
        zones = _read_zones(every_other)
        assert [z["solution_time"] for z in zones] == [0.0, 2.0]
        assert [z["shared_connectivity"] for z in zones] == [None, 0]

    def test_tecslice_ijk_is_ignored(
        self, sphere_path: Path, tmp_path: Path, capsys
    ) -> None:
        """Index slicing does not apply to poly zones: warn and copy the zone."""
        dst = tmp_path / f"sliced{sphere_path.suffix}"

        assert (
            tecslice(["-i", "::2", "-j", "1:5", "-o", str(dst), str(sphere_path)]) == 0
        )

        assert "IJK slice ignored" in capsys.readouterr().err
        _assert_same_zones(_read_zones(dst), _read_zones(sphere_path))

    def test_tecstats_reports_each_variable(self, sphere_path: Path, capsys) -> None:
        """tecstats lists the four variables with the range of Cycling."""
        assert tecstats([str(sphere_path)]) == 0

        out = capsys.readouterr().out
        for name in _SPHERE_VARS:
            assert name in out
        row = next(line for line in out.splitlines() if "Cycling" in line)
        assert "5202" in row
        assert "2601.5" in row  # mean of 1..5202

    def test_tecstats_csv(self, sphere_path: Path, tmp_path: Path) -> None:
        """--csv writes one row per variable."""
        src = _sphere_copy(sphere_path, tmp_path, "Sphere")

        assert tecstats(["--csv", str(src)]) == 0

        lines = (tmp_path / "Sphere_stats.csv").read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(_SPHERE_VARS) + 1
        assert [line.split(",")[3] for line in lines[1:]] == _SPHERE_VARS
        cycling = lines[-1].split(",")
        assert float(cycling[4]) == 1.0
        assert float(cycling[5]) == 5202.0

    def test_tecdump_prints_poly_zone(self, sphere_path: Path, capsys) -> None:
        """tecdump reports the type and the node, element and face counts."""
        assert tecdump([str(sphere_path)]) == 0

        out = capsys.readouterr().out
        assert "FEPOLYHEDRON" in out
        for label, count in (
            ("Num Nodes", _SPHERE_NODES),
            ("Num Elements", _SPHERE_ELEMS),
            ("Num Faces", _SPHERE_FACES),
        ):
            line = next(ln for ln in out.splitlines() if label in ln)
            assert str(count) in line
        assert "Num Boundary Faces   : 0" in out

    def test_tec2mat_exports_face_map(self, sphere_path: Path, tmp_path: Path) -> None:
        """The MATLAB struct holds the variables and the 1-based face map."""
        dst = tmp_path / "sphere.mat"
        expected = _read_zones(sphere_path)[0]

        assert tec2mat(["-o", str(dst), str(sphere_path)]) == 0

        zone = _struct(_load_mat(dst), "zone_1")
        assert int(zone.num_nodes) == _SPHERE_NODES
        assert int(zone.num_elements) == _SPHERE_ELEMS
        assert int(zone.num_faces) == _SPHERE_FACES
        np.testing.assert_array_equal(
            zone.face_node_counts, expected["face_node_counts"]
        )
        np.testing.assert_array_equal(zone.face_nodes, expected["face_nodes"] + 1)
        assert zone.face_nodes.min() == 1
        assert zone.face_nodes.max() == _SPHERE_NODES
        np.testing.assert_array_equal(
            zone.face_left_elements, expected["face_left_elements"] + 1
        )
        np.testing.assert_array_equal(
            zone.face_right_elements, expected["face_right_elements"] + 1
        )
        assert (zone.face_right_elements == 0).sum() == 330  # faces with one element
        assert not hasattr(zone, "boundary_connection_counts")
        np.testing.assert_array_equal(zone.var_4, np.arange(1, 5203))


# --------------------------------------------------------------------------------------
# FEMIXED zones (SZPLT only)
#
# Each test writes a file with one FEMIXED zone of four sections (a tetrahedron, a
# pyramid, a prism and a hexahedron), then runs the tool on it.
# --------------------------------------------------------------------------------------


class TestCliFEMixed:
    """Every tool on a FEMIXED zone, which only SZPLT files can hold."""

    def test_tecdump_prints_sections(self, tmp_path: Path, capsys) -> None:
        """tecdump reports the zone type, the sections and their node maps."""
        x, y, z, shapes, maps = create_femixed_volume()
        src = tmp_path / "volume.szplt"
        with tecio.open(str(src), "w") as w:
            w.write_femixed_zone(
                data=[x, y, z],
                cell_shapes=shapes,
                node_maps=maps,
                variables=["x", "y", "z"],
            )

        assert tecdump([str(src)]) == 0

        out = capsys.readouterr().out
        assert "FEMIXED" in out
        line = next(ln for ln in out.splitlines() if "Num Sections" in ln)
        assert line.split(":")[1].strip() == "4"
        for shape in shapes:
            assert shape.name in out

    @pytest.mark.parametrize(
        "tool,extra",
        [
            (tecextract, []),
            (tecfix, []),
            (tecscale, ["-v", "x", "-s", "1.0"]),
            (tecaux, ["-d", "Solver=Test"]),
            (tecslice, ["-i", "::2"]),
        ],
        ids=["tecextract", "tecfix", "tecscale", "tecaux", "tecslice"],
    )
    def test_rewrite_tools_keep_femixed_zone(
        self, tool: Any, extra: list[str], tmp_path: Path
    ) -> None:
        """Each tool that rewrites a file writes the FEMIXED zone back unchanged."""
        x, y, z, shapes, maps = create_femixed_volume()
        pressure = np.array([1.0, 2.0, 3.0, 4.0])
        src = tmp_path / "volume.szplt"
        with tecio.open(str(src), "w") as w:
            w.write_femixed_zone(
                data=[x, y, z, pressure],
                cell_shapes=shapes,
                node_maps=maps,
                variables=["x", "y", "z", "p"],
                value_locations=[ValueLocation.NODAL] * 3
                + [ValueLocation.CELL_CENTERED],
                title="Volume",
                solution_time=1.5,
                strand_id=1,
            )
        dst = tmp_path / "out.szplt"

        assert tool([*extra, "-o", str(dst), "--force", str(src)]) == 0

        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 1
            zone = r.zones[0]
            assert isinstance(zone, tecio.TecplotFEMixedZoneReader)
            assert zone.title == "Volume"
            assert (zone.solution_time, zone.strand_id) == (1.5, 1)
            assert zone.section_shapes == tuple(shapes)
            assert zone.section_num_elements == (1, 1, 1, 1)
            assert zone.num_nodes == 18
            node_order = tecio.match_nodes([x, y, z], zone.get_array(["x", "y", "z"]))
            assert node_order is not None
            cell_order = tecio.match_cells(maps, zone.node_maps, node_order)
            assert cell_order is not None
            for got, want in zip(
                reordered_node_maps(zone.node_maps, node_order, cell_order),
                maps,
                strict=True,
            ):
                np.testing.assert_array_equal(got, want)
            np.testing.assert_array_equal(
                zone.variables["p"].values[cell_order], pressure
            )

    def test_tecscale_scales_nodal_variable(self, tmp_path: Path) -> None:
        """Only the scaled variable changes, node maps and sections are untouched."""
        x, y, z, shapes, maps = create_femixed_volume()
        src = tmp_path / "volume.szplt"
        with tecio.open(str(src), "w") as w:
            w.write_femixed_zone(
                data=[x, y, z],
                cell_shapes=shapes,
                node_maps=maps,
                variables=["x", "y", "z"],
            )
        dst = tmp_path / "scaled.szplt"

        assert tecscale(["-v", "x", "-s", "2.0", "-o", str(dst), str(src)]) == 0

        with tecio.open(str(dst), "r") as r:
            zone = r.zones[0]
            node_order = tecio.match_nodes(
                [2.0 * x, y, z], zone.get_array(["x", "y", "z"])
            )
            assert node_order is not None
            cell_order = tecio.match_cells(maps, zone.node_maps, node_order)
            assert cell_order is not None
            for got, want in zip(
                reordered_node_maps(zone.node_maps, node_order, cell_order),
                maps,
                strict=True,
            ):
                np.testing.assert_array_equal(got, want)
            for name, want in zip("xyz", (2.0 * x, y, z), strict=True):
                np.testing.assert_array_equal(
                    zone.variables[name].values[node_order], want
                )

    def test_tecmerge_two_files(self, tmp_path: Path) -> None:
        """Merging two files gives one FEMIXED zone for each, in file order."""
        x, y, z, shapes, maps = create_femixed_volume()
        sources = [tmp_path / "first.szplt", tmp_path / "second.szplt"]
        for src, scale in zip(sources, (1.0, 3.0), strict=True):
            with tecio.open(str(src), "w") as w:
                w.write_femixed_zone(
                    data=[x * scale, y, z],
                    cell_shapes=shapes,
                    node_maps=maps,
                    variables=["x", "y", "z"],
                )
        dst = tmp_path / "merged.szplt"

        assert tecmerge(["-o", str(dst), *map(str, sources)]) == 0

        with tecio.open(str(dst), "r") as r:
            assert r.num_zones == 2
            for zone, scale in zip(r.zones, (1.0, 3.0), strict=True):
                assert isinstance(zone, tecio.TecplotFEMixedZoneReader)
                assert zone.section_shapes == tuple(shapes)
                node_order = tecio.match_nodes(
                    [x * scale, y, z], zone.get_array(["x", "y", "z"])
                )
                assert node_order is not None
                cell_order = tecio.match_cells(maps, zone.node_maps, node_order)
                assert cell_order is not None
                for got, want in zip(
                    reordered_node_maps(zone.node_maps, node_order, cell_order),
                    maps,
                    strict=True,
                ):
                    np.testing.assert_array_equal(got, want)

    def test_teconvert_to_plt_is_refused(self, tmp_path: Path, capsys) -> None:
        """PLT cannot hold FEMIXED zones: exit code 1 and a message naming the type."""
        x, y, z, shapes, maps = create_femixed_volume()
        src = tmp_path / "volume.szplt"
        with tecio.open(str(src), "w") as w:
            w.write_femixed_zone(
                data=[x, y, z],
                cell_shapes=shapes,
                node_maps=maps,
                variables=["x", "y", "z"],
            )
        dst = tmp_path / "out.plt"

        assert teconvert(["-plt", "-o", str(dst), "--force", str(src)]) == 1

        assert "FEMIXED" in capsys.readouterr().err

    @pytest.mark.skipif(sio is None, reason="scipy is required by tec2mat itself")
    def test_tec2mat_exports_sections(self, tmp_path: Path) -> None:
        """The MATLAB struct holds the section layout and the 1-based node maps."""
        x, y, z, shapes, maps = create_femixed_volume()
        src = tmp_path / "volume.szplt"
        with tecio.open(str(src), "w") as w:
            w.write_femixed_zone(
                data=[x, y, z],
                cell_shapes=shapes,
                node_maps=maps,
                variables=["x", "y", "z"],
            )
        dst = tmp_path / "volume.mat"

        assert tec2mat(["-o", str(dst), str(src)]) == 0

        zone = _struct(_load_mat(dst), "zone_1")
        assert int(zone.num_sections) == 4
        assert list(zone.section_shapes) == [shape.name for shape in shapes]
        assert list(zone.section_num_elements) == [1, 1, 1, 1]
        node_order = tecio.match_nodes([x, y, z], [zone.var_1, zone.var_2, zone.var_3])
        assert node_order is not None
        cell_order = tecio.match_cells(
            maps,
            [np.atleast_2d(getattr(zone, f"node_map_{k}")) - 1 for k in range(1, 5)],
            node_order,
        )
        assert cell_order is not None
        for got, want in zip(
            reordered_node_maps(
                [
                    np.atleast_2d(getattr(zone, f"node_map_{k}")) - 1
                    for k in range(1, 5)
                ],
                node_order,
                cell_order,
            ),
            maps,
            strict=True,
        ):
            np.testing.assert_array_equal(got, want)


# --------------------------------------------------------------------------------------
# Direct execution
# --------------------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"] + sys.argv[1:]))


class TestTeconvertPltPrecision:
    """teconvert writes PLT at the narrowest precision that holds every variable."""

    @pytest.mark.parametrize(
        "types,expected",
        [
            ("SINGLE SINGLE", DataType.FLOAT),
            ("SINGLE SHORTINT", DataType.FLOAT),
            ("BYTE SHORTINT", DataType.FLOAT),
            ("SINGLE DOUBLE", DataType.DOUBLE),
            ("SINGLE LONGINT", DataType.DOUBLE),
        ],
    )
    def test_precision_from_variable_types(
        self, tmp_path: Path, types: str, expected: DataType
    ) -> None:
        """Every variable is read back with its values at the chosen precision."""
        src = tmp_path / "types.dat"
        src.write_text(
            'VARIABLES = "x" "p"\n'
            f'ZONE T="a", I=3, DATAPACKING=BLOCK, DT=({types})\n'
            "1 2 3\n"
            "16777217 -2 7\n",
            encoding="utf-8",
        )
        dst = tmp_path / "types.plt"
        assert teconvert(["-plt", "-o", str(dst), str(src)]) == 0
        with tecio.open(str(dst)) as reader:
            x, p = reader.zones[0].variables
            assert x.data_type is p.data_type is expected
            np.testing.assert_array_equal(x.values.ravel(), [1, 2, 3])
            if expected is DataType.DOUBLE:
                np.testing.assert_array_equal(p.values.ravel(), [16777217, -2, 7])

    def test_passive_double_does_not_count(self, tmp_path: Path) -> None:
        """A passive variable has no values, so its declared type does not count."""
        src = tmp_path / "passive.dat"
        src.write_text(
            'VARIABLES = "x" "p"\n'
            'ZONE T="a", I=2, DT=(SINGLE SINGLE)\n'
            "1 2\n3 4\n"
            'ZONE T="b", I=2, PASSIVEVARLIST=[2], DT=(SINGLE DOUBLE)\n'
            "5 6\n",
            encoding="utf-8",
        )
        dst = tmp_path / "passive.plt"
        assert teconvert(["-plt", "-o", str(dst), str(src)]) == 0
        with tecio.open(str(dst)) as reader:
            assert reader.zones[0].variables[0].data_type is DataType.FLOAT


def test_teconvert_dat_keeps_double(tmp_path: Path) -> None:
    """Double variables are written to DAT as double, single ones as single."""
    src = tmp_path / "types.dat"
    src.write_text(
        'VARIABLES = "x" "p"\n'
        'ZONE T="a", I=3, DATAPACKING=BLOCK, DT=(SINGLE DOUBLE)\n'
        "1 2 3\n"
        "0.1 0.333333333333333314829616256247 7\n",
        encoding="utf-8",
    )
    plt = tmp_path / "types.plt"
    assert teconvert(["-plt", "-o", str(plt), str(src)]) == 0
    dst = tmp_path / "back.dat"
    assert teconvert(["-dat", "-o", str(dst), str(plt)]) == 0
    with tecio.open(str(dst)) as reader:
        p = reader.zones[0].variables[1]
        assert p.data_type is DataType.DOUBLE
        np.testing.assert_array_equal(p.values.ravel(), [0.1, 1 / 3, 7])


# ======================================================================================
# tecstack
# ======================================================================================

_STEPS = (0.0, 1.0, 2.0, 3.0)


def _field(x: np.ndarray, y: np.ndarray, z: np.ndarray, t: float) -> np.ndarray:
    """Return a field linear in space at each time, which slices reproduce exactly."""
    return x + 2.0 * y + 3.0 * z + 10.0 * t


def _write_volume(path: Path, *, wall: bool = False, moving: bool = False) -> None:
    """Write two transient blocks, x 0 to 1 and 1 to 2, their grid shared over time.

    With *wall*, a transient I x J surface at z = 0 too; with *moving*, one block
    whose length grows with time instead.
    """
    ds = tecio.Dataset()
    blocks = [(0.0, 1.0)] if moving else [(0.0, 1.0), (1.0, 2.0)]
    for t in _STEPS:
        for b, (x0, x1) in enumerate(blocks):
            stretch = 1.0 + 0.5 * t if moving else 1.0
            x, y, z = np.meshgrid(
                np.linspace(x0, x1 * stretch, 5),
                np.linspace(0.0, 1.0, 4),
                np.linspace(0.0, 1.0, 3),
                indexing="ij",
            )
            zone = ds.create_ordered_zone(
                title=f"block {b} t={t:g}",
                data={"x": x, "y": y, "z": z, "p": _field(x, y, z, t)},
                solution_time=t,
                strand_id=b + 1,
            )
            first = ds.zones[b]
            if t and not moving:
                zone.share_variables(["x", "y", "z"], first)
        if wall:
            x, y = np.meshgrid(
                np.linspace(0, 2, 6), np.linspace(0, 1, 4), indexing="ij"
            )
            ds.create_ordered_zone(
                title=f"wall t={t:g}",
                data={"x": x, "y": y, "z": np.zeros_like(x), "p": _field(x, y, 0, t)},
                solution_time=t,
                strand_id=9,
            )
    ds.set_grid("x", "y", "z")
    ds.write(path)


def _write_wall(path: Path, *, strand_per_step: bool) -> None:
    """Write a transient 6 x 4 surface, one strand, or a strand per step."""
    ds = tecio.Dataset()
    x, y = np.meshgrid(np.linspace(0, 2, 6), np.linspace(0, 1, 4), indexing="ij")
    for n, t in enumerate(_STEPS):
        ds.create_ordered_zone(
            title=f"wall t={t:g}",
            data={"x": x, "y": y, "z": np.zeros_like(x), "p": _field(x, y, 0, t)},
            solution_time=t,
            strand_id=n + 1 if strand_per_step else 1,
        )
    ds.set_grid("x", "y", "z")
    ds.write(path)


class TestTecstack:
    """Tests for tecstack - stacks time steps, or extractions from volumes."""

    @staticmethod
    def _zones(path: Path) -> list[tecio.Zone]:
        ds = tecio.Dataset(str(path))
        ds.set_grid("x", "y", "z")
        return list(ds.zones)

    @staticmethod
    def _exact(zone: tecio.Zone) -> None:
        """Assert the zone's p is the linear field at its nodes and times."""
        x, y, z, t = (np.asarray(zone[n], dtype=np.float64) for n in "xyzt")
        p = np.asarray(zone["p"], dtype=np.float64)
        good = np.isfinite(p)
        assert good.any()
        np.testing.assert_allclose(p[good], _field(x, y, z, t)[good], atol=1e-9)

    @pytest.mark.parametrize("fmt", ["plt", "szplt"])
    def test_surface(self, tmp_path: Path, fmt: str) -> None:
        """A transient I x J surface becomes one I x J x T zone, t its times."""
        src, dst = tmp_path / f"wall.{fmt}", tmp_path / f"out.{fmt}"
        _write_wall(src, strand_per_step=False)
        assert tecstack(["-o", str(dst), str(src)]) == 0
        (zone,) = self._zones(dst)
        assert zone.dimensions == (6, 4, 4)
        np.testing.assert_array_equal(np.asarray(zone["t"])[0, 0], _STEPS)
        self._exact(zone)

    def test_strand_per_step(self, tmp_path: Path, capsys) -> None:
        """Steps of their own strands need --group mesh, which the error says."""
        src, dst = tmp_path / "wall.plt", tmp_path / "out.plt"
        _write_wall(src, strand_per_step=True)
        assert tecstack(["-o", str(dst), str(src)]) == 1
        err = capsys.readouterr().err
        assert "--group mesh" in err and "group='mesh'" not in err
        assert not dst.exists()
        assert tecstack(["--group", "mesh", "-o", str(dst), str(src)]) == 0
        (zone,) = self._zones(dst)
        assert zone.dimensions == (6, 4, 4)

    def test_volume_left_out(self, tmp_path: Path, capsys) -> None:
        """Volumes warn and are left out; with nothing else, it is an error."""
        both, alone = tmp_path / "both.plt", tmp_path / "alone.plt"
        _write_volume(both, wall=True)
        _write_volume(alone)
        assert tecstack(["-o", str(tmp_path / "a.plt"), str(both)]) == 0
        assert "volume zone(s)" in capsys.readouterr().err
        (zone,) = self._zones(tmp_path / "a.plt")
        assert zone.title.startswith("wall")
        assert tecstack(["-o", str(tmp_path / "b.plt"), str(alone)]) == 1
        assert "other than volumes" in capsys.readouterr().err

    @pytest.mark.parametrize("fmt", ["plt", "szplt"])
    def test_extractions_in_order(self, tmp_path: Path, fmt: str) -> None:
        """Each extraction is one zone, in the order given, across both blocks.

        Demonstrates:
        - A point gives a T line, a line an I x T surface, a plane a surface in time
        - The plane z = 0.5 crosses both blocks and is one zone
        - Values are the linear field at every node and time
        """
        src, dst = tmp_path / f"flow.{fmt}", tmp_path / f"out.{fmt}"
        _write_volume(src)
        args = [
            *("--plane", "z=0.5"),
            *("--point", "1.5,0.5,0.25"),
            *("--line", "0.1,0.5,0.5", "1.9,0.5,0.5"),
            *("--plane", "1,0,0,-0.6"),
            *("--plane", "0,0,1"),
        ]
        assert tecstack([*args, "-o", str(dst), str(src)]) == 0
        zones = self._zones(dst)
        assert [z.title for z in zones] == [
            "plane z=0.5",
            "point 1.5,0.5,0.25",
            "line 0.1,0.5,0.5 1.9,0.5,0.5",
            "plane 1,0,0,-0.6",
            "plane 0,0,1",
        ]
        assert zones[1].dimensions == (4, 1, 1)
        assert zones[2].dimensions[1:] == (4, 1)
        np.testing.assert_array_equal(zones[4]["z"], 0.0)  # no D: the plane z = 0
        assert zones[0].num_nodes == 9 * 4 * 4  # both blocks, the x = 1 face once
        for zone in zones:
            assert zone.strand_id == 0
            self._exact(zone)

    def test_steps_read_in_parts(self, tmp_path: Path) -> None:
        """Reading one step at a time gives what reading all at once gives."""
        src = tmp_path / "flow.plt"
        _write_volume(src)
        args = ["--point", "0.3,0.4,0.5", "--plane", "y=0.25", str(src)]
        assert tecstack([*args, "-o", str(tmp_path / "all.plt")]) == 0
        assert (
            tecstack([*args, "--memory", "1e-9", "-o", str(tmp_path / "one.plt")]) == 0
        )
        for a, b in zip(
            self._zones(tmp_path / "all.plt"),
            self._zones(tmp_path / "one.plt"),
            strict=True,
        ):
            for name in ("x", "y", "z", "p", "t"):
                np.testing.assert_array_equal(a[name], b[name])

    def test_moving_mesh_line(self, tmp_path: Path, capsys) -> None:
        """A line whose crossings change with time cannot stack; N points can.

        Points outside the block at first are NaN, which a .plt file cannot keep
        and is warned about.
        """
        src = tmp_path / "moving.szplt"
        _write_volume(src, moving=True)
        line = ["--line", "0.1,0.5,0.5", "1.9,0.5,0.5"]
        assert tecstack([*line, "-o", str(tmp_path / "a.szplt"), str(src)]) == 1
        assert "line 0.1,0.5,0.5 1.9,0.5,0.5" in capsys.readouterr().err
        line += ["--samples", "6"]
        assert tecstack([*line, "-o", str(tmp_path / "b.szplt"), str(src)]) == 0
        assert "NaN" not in capsys.readouterr().err
        (zone,) = self._zones(tmp_path / "b.szplt")
        p = np.asarray(zone["p"])
        assert np.isnan(p[-1, 0]) and np.isfinite(p[-1, -1])  # outside at first
        self._exact(zone)
        assert tecstack([*line, "-o", str(tmp_path / "c.plt"), str(src)]) == 0
        assert "5 value(s) are NaN" in capsys.readouterr().err

    def test_variables(self, tmp_path: Path) -> None:
        """-v keeps the variables named, the grid and the time."""
        src, dst = tmp_path / "flow.plt", tmp_path / "out.plt"
        _write_volume(src)
        assert (
            tecstack(["--point", "1,0.5,0.5", "-v", "p", "-o", str(dst), str(src)]) == 0
        )
        assert tecio.Dataset(str(dst)).variable_names == ["x", "y", "z", "p", "t"]
        assert (
            tecstack(["--point", "1,1,1", "-v", "q", "-f", "-o", str(dst), str(src)])
            == 1
        )

    @pytest.mark.parametrize(
        "bad",
        [
            ["--line", "0,0,0"],
            ["--line", "0,0,0", "1,1,1", "--samples", "1"],
            ["--point", "0,0,0", "--samples", "5"],
            ["--line", "0,0,0", "0,0,0"],
            ["--plane", "w=1"],
            ["--plane", "x=1,2"],
            ["--plane", "0,0,0"],
            ["--point", "a,b,c"],
            ["--memory", "0", "--point", "0,0,0"],
        ],
    )
    def test_bad_arguments(self, tmp_path: Path, bad: list[str]) -> None:
        """Extractions that cannot be read stop before the file is opened."""
        with pytest.raises(SystemExit):
            tecstack([*bad, str(tmp_path / "none.plt")])

    def test_coordinates_fit_grid(self, tmp_path: Path, capsys) -> None:
        """Points and planes are checked against the grid's dimension."""
        src = tmp_path / "flow.plt"
        _write_volume(src)
        for bad, text in [
            ("--point=0.5,0.5", "give 3 coordinates"),
            ("--plane=1,0", "give 3 or 4 coefficients"),
            ("--plane=0,0,0,1", "the normal is zero"),
        ]:
            assert tecstack([bad, "-o", str(tmp_path / "o.plt"), str(src)]) == 1
            assert text in capsys.readouterr().err

    def test_line_before_input(self, tmp_path: Path) -> None:
        """--line takes two points, so the input may follow it, as documented."""
        src = tmp_path / "flow.plt"
        _write_volume(src)
        line = ["--line", "0.1,0.5,0.5", "1.9,0.5,0.5"]
        assert tecstack(["-o", str(tmp_path / "a.plt"), *line, str(src)]) == 0
        assert (
            tecstack(["-o", str(tmp_path / "b.plt"), *line, "--samples", "7", str(src)])
            == 0
        )
        (zone,) = self._zones(tmp_path / "b.plt")
        assert zone.dimensions == (7, 4, 1)
        self._exact(zone)

    def test_metadata_kept(self, tmp_path: Path) -> None:
        """Stacked or extracted, the zones keep the file's metadata.

        Demonstrates:
        - A grid of x and z keeps z the third axis
        - Velocity and pressure variables, units and a normalized pressure
        """
        src = tmp_path / "xz.plt"
        ds = tecio.Dataset()
        x, z = np.meshgrid(np.linspace(0, 2, 5), np.linspace(0, 1, 3), indexing="ij")
        for t in _STEPS:
            ds.create_ordered_zone(
                data={"x": x, "z": z, "U": 1 + x, "W": 2 + z, "p": 100 + x + t},
                solution_time=t,
                strand_id=1,
            )
        ds.set_grid(x="x", z="z")
        ds.set_reference_variable(u="U", w="W", pressure="p")
        ds.set_reference_constant(pressure=100.0)
        ds.units.update({"x": "m", "p": "Pa"})
        ds.normalize(["p"])
        ds.write(src)
        for n, extra in enumerate([[], ["--point", "0.5,0.5"]]):
            dst = tmp_path / f"out{n}.plt"
            assert tecstack([*extra, "-o", str(dst), str(src)]) == 0
            out = tecio.Dataset(str(dst))
            assert out.grid == ("x", "z")
            assert out._grid_axes() == (0, 2)
            assert out.reference.variable == {"u": "U", "w": "W", "pressure": "p"}
            assert dict(out.units) == {"x": "m", "p": "Pa"}
            assert out.reference.normalized() == {"p": (100.0, "reference")}
            p = np.asarray(out.zones[0]["p"])
            assert out.denormalize() == ["p"]
            np.testing.assert_allclose(out.zones[0]["p"], 100 * p)

    def test_failure_keeps_output(self, tmp_path: Path) -> None:
        """An error with --force leaves an existing output file as it was."""
        src, dst = tmp_path / "wall.plt", tmp_path / "out.plt"
        _write_wall(src, strand_per_step=False)
        dst.write_bytes(b"results")
        assert tecstack(["-v", "nonexistent", "-f", "-o", str(dst), str(src)]) == 1
        assert dst.read_bytes() == b"results"
        assert tecstack(["--group", "strand", "-f", "-o", str(dst), str(src)]) == 0
        assert dst.read_bytes() != b"results"
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    def test_no_output_over_input(self, tmp_path: Path) -> None:
        """The output may not be the input, nor an existing file without -f."""
        src = tmp_path / "wall.plt"
        _write_wall(src, strand_per_step=False)
        assert tecstack(["-o", str(src), str(src)]) == 1
        assert tecstack([str(src)]) == 0
        assert (tmp_path / "wall_stacked.plt").exists()
        assert tecstack([str(src)]) == 1
        assert tecstack(["-f", str(src)]) == 0
