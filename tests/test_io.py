#!/usr/bin/env python3
"""pytest tests for :mod:`tecio._io` — the ``tecio.open()`` entry point.

Covers:
* The open modes ``'r'``, ``'w'`` and ``'x'``; the removed append modes raise.
* Writers releasing their file when ``close`` fails.
* Error paths (wrong extension, unknown mode, ``'x'`` on an existing file).
* Lightweight metadata queries.

These tests are format-agnostic at the ``tecio.open()`` level. All writes
use ``.szplt`` unless the test specifically targets PLT/DAT behaviour.
"""

# ruff: noqa: E501

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import open_descriptors

import tecio
from tecio import ZoneType, libtecio

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TESTS_DIR = Path(tecio.__file__).parent.parent / "tests"
_ONERA = {fmt: _TESTS_DIR / f"Onera.{fmt}" for fmt in ("szplt", "plt", "dat")}

_RTOL_F32 = 1e-5

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_simple_szplt(path: Path, n_zones: int = 1) -> dict:
    """Write a trivial SZL file with *n_zones* identical IJK zones.

    Returns:
        dict: ndarrays for keys ``x`` and ``c`` after writing to file.
    """
    x = np.linspace(0.0, 1.0, 10, dtype=np.float32)
    c = np.sin(2 * np.pi * x).astype(np.float32)

    with tecio.open(str(path), "w", variables=["x", "c"], title="test") as w:
        for i in range(n_zones):
            w.write_ordered_zone(
                data=[x, c],
                title=f"zone_{i + 1}",
                solution_time=float(i),
                strand_id=1 if n_zones > 1 else 0,
            )
    return {"x": x, "c": c}


def _write_simple_plt(path: Path, n_zones: int = 1) -> dict:
    """Write a trivial PLT file with *n_zones* identical IJK zones.

    Returns:
        dict: ndarrays for keys ``x`` and ``c`` after writing to file.
    """
    x = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    c = np.cos(2 * np.pi * x).astype(np.float32)

    with tecio.open(str(path), "w", variables=["x", "c"], title="test_plt") as w:
        for i in range(n_zones):
            w.write_ordered_zone(
                data=[x, c],
                title=f"zone_{i + 1}",
                solution_time=float(i),
                strand_id=1 if n_zones > 1 else 0,
            )
    return {"x": x, "c": c}


def _write_simple_dat(path: Path, n_zones: int = 1) -> dict:
    """Write a trivial DAT file with *n_zones* identical IJK zones.

    Returns:
        dict: ndarrays for keys ``x`` and ``c`` after writing to file.
    """
    x = np.linspace(0.0, 1.0, 6, dtype=np.float32)
    c = (x**2).astype(np.float32)

    with tecio.open(str(path), "w", variables=["x", "c"], title="test_dat") as w:
        for i in range(n_zones):
            w.write_ordered_zone(data=[x, c], title=f"zone_{i + 1}")
    return {"x": x, "c": c}


# ===========================================================================
# Mode 'r' — read
# ===========================================================================


class TestOpenRead:
    """Tests for ``tecio.open(path, 'r')``."""

    @pytest.mark.parametrize("fmt", ["szplt", "plt", "dat"])
    def test_open_onera(self, fmt: str) -> None:
        """Onera files open without error in all three formats."""
        with tecio.open(str(_ONERA[fmt]), "r") as r:
            assert r.num_vars == 18
            assert r.num_zones == 2

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        """Opening a non-existent file raises :exc:`FileNotFoundError`."""
        with pytest.raises(FileNotFoundError):
            tecio.open(str(tmp_path / "ghost.szplt"), "r")

    def test_unsupported_extension_raises(self, tmp_path: Path) -> None:
        """An unrecognised extension raises :exc:`ValueError`."""
        path = tmp_path / "data.nc"
        path.touch()
        with pytest.raises(ValueError, match="Unsupported"):
            tecio.open(str(path), "r")

    def test_default_mode_is_read(self, tmp_path: Path) -> None:
        """Omitting ``mode`` defaults to ``'r'``."""
        path = tmp_path / "simple.szplt"
        _write_simple_szplt(path)
        with tecio.open(str(path)) as r:
            assert r.num_vars == 2

    def test_context_manager_read(self, tmp_path: Path) -> None:
        """Reader works as a context manager (no error on ``__exit__``)."""
        path = tmp_path / "ctx.szplt"
        _write_simple_szplt(path)
        with tecio.open(str(path), "r") as r:
            zones = r.num_zones
        assert zones == 1


# ===========================================================================
# Mode 'w' — write (overwrite)
# ===========================================================================


class TestOpenWrite:
    """Tests for ``tecio.open(path, 'w')``."""

    def test_creates_new_file(self, tmp_path: Path) -> None:
        """Mode ``'w'`` creates a file that did not previously exist."""
        path = tmp_path / "new.szplt"
        assert not path.exists()
        with tecio.open(str(path), "w") as w:
            x = np.array([0.0, 1.0], dtype=np.float32)
            w.write_ordered_zone(data=[x], variables=["x"])
        assert path.exists()

    def test_overwrites_existing_file(self, tmp_path: Path) -> None:
        """Mode ``'w'`` silently replaces an existing file."""
        path = tmp_path / "overwrite.szplt"
        _write_simple_szplt(path, n_zones=3)

        with tecio.open(str(path), "w") as w:
            x = np.array([0.0, 1.0], dtype=np.float32)
            w.write_ordered_zone(data=[x], variables=["x"])

        with tecio.open(str(path), "r") as r:
            assert r.num_zones == 1  # not 3

    @pytest.mark.parametrize(
        "fmt,ext", [("szplt", ".szplt"), ("plt", ".plt"), ("dat", ".dat")]
    )
    def test_write_all_formats(self, fmt: str, ext: str, tmp_path: Path) -> None:
        """Mode ``'w'`` works for all supported extensions."""
        path = tmp_path / f"out{ext}"
        writer_fn = {
            "szplt": _write_simple_szplt,
            "plt": _write_simple_plt,
            "dat": _write_simple_dat,
        }[fmt]
        writer_fn(path)
        with tecio.open(str(path), "r") as r:
            assert r.num_vars == 2


# ===========================================================================
# Mode 'x' — exclusive creation
# ===========================================================================


class TestOpenExclusive:
    """Tests for ``tecio.open(path, 'x')``."""

    def test_creates_new_file(self, tmp_path: Path) -> None:
        """Mode ``'x'`` creates a file when it does not exist."""
        path = tmp_path / "exclusive.szplt"
        with tecio.open(str(path), "x") as w:
            x = np.array([0.0, 1.0], dtype=np.float32)
            w.write_ordered_zone(data=[x], variables=["x"])
        assert path.exists()

    def test_raises_if_file_exists(self, tmp_path: Path) -> None:
        """Mode ``'x'`` raises :exc:`FileExistsError` on an existing file."""
        path = tmp_path / "exists.szplt"
        _write_simple_szplt(path)
        with pytest.raises(FileExistsError):
            tecio.open(str(path), "x")

    def test_exclusive_content_is_correct(self, tmp_path: Path) -> None:
        """Data written via ``'x'`` reads back correctly."""
        path = tmp_path / "xwrite.szplt"
        x_in = np.linspace(0.0, 1.0, 5, dtype=np.float32)
        with tecio.open(str(path), "x") as w:
            w.write_ordered_zone(data=[x_in], variables=["x"])

        with tecio.open(str(path), "r") as r:
            np.testing.assert_allclose(
                r.zones[0].variables[0].values.ravel(), x_in, rtol=_RTOL_F32
            )


# ===========================================================================
# Writers release their file when close fails
# ===========================================================================


class _InjectedError(Exception):
    """The fault injected by a test; nothing in tecio raises it."""


def _boom(*args: object, **kwargs: object) -> None:
    raise _InjectedError


@pytest.mark.parametrize("ext", [".szplt", ".plt", ".dat"])
def test_writer_released_when_aux_flush_fails(
    ext: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed aux flush in ``close`` still closes the file.

    For PLT the file is TecIO's one global output: left open, it would make every later
    PLT write in the process fail.
    """
    directory = tmp_path / "files"
    directory.mkdir()
    before = open_descriptors(directory)
    x = np.linspace(0.0, 1.0, 4, dtype=np.float32)
    writer_cls = tecio._io._writer_for_ext(ext)
    monkeypatch.setattr(writer_cls, "_write_dataset_aux_item", _boom)
    with (
        pytest.raises(_InjectedError),  # noqa: PT012
        tecio.open(str(directory / f"failed{ext}"), "w", variables=["x", "c"]) as w,
    ):
        w.write_ordered_zone(data=[x, x], title="zone_1")
        handle = getattr(w, "handle", None)
        w.add_auxdataset_dict({"note": "flushed at close"})
    monkeypatch.undo()
    assert open_descriptors(directory) == before
    # SZPLT holds a TecIO handle rather than a descriptor. TecIO sets the handle
    # itself to NULL when it releases it: the writer dropping its reference is not
    # enough.
    if ext == ".szplt":
        assert handle is not None
        assert not handle.value
    assert getattr(w, "handle", None) is None
    assert getattr(w, "_fp", None) is None
    assert not getattr(w, "_opened", False)

    path = directory / f"retry{ext}"
    with tecio.open(str(path), "w", variables=["x", "c"]) as w:
        w.write_ordered_zone(data=[x, x], title="retry")
    with tecio.open(str(path)) as r:
        assert [z.title for z in r.zones] == ["retry"]


_NATIVE_CLOSE = {".szplt": "tec_file_writer_close", ".plt": "tecend142"}


def _flaky_close(monkeypatch: pytest.MonkeyPatch, ext: str, ran: bool) -> list[object]:
    """Make the first native close fail, before TecIO runs or after; count calls."""
    name = _NATIVE_CLOSE[ext]
    real = getattr(libtecio, name)
    calls: list[object] = []

    def flaky(*args: object) -> None:
        calls.append(args)
        if len(calls) > 1:
            return real(*args)
        if ran:
            real(*args)
            raise libtecio.TecioError("injected after TecIO ran")
        raise _InjectedError

    monkeypatch.setattr(libtecio, name, flaky)
    return calls


@pytest.mark.parametrize("ran", [False, True], ids=["before-tecio", "after-tecio"])
@pytest.mark.parametrize("ext", [".szplt", ".plt"])
def test_writer_released_when_native_close_fails(
    ext: str, ran: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed native close keeps the file owned until TecIO has released it.

    Failing before TecIO runs, the writer still holds a live resource, and a second
    ``close`` must release it. Failing after TecIO ran, the resource is gone, and a
    second ``close`` must not call TecIO again: for PLT that would end whichever file
    is current.
    """
    directory = tmp_path / "files"
    directory.mkdir()
    before = open_descriptors(directory)
    x = np.linspace(0.0, 1.0, 4, dtype=np.float32)
    calls = _flaky_close(monkeypatch, ext, ran)
    w = tecio.open(str(directory / f"failed{ext}"), "w", variables=["x"])
    w.write_ordered_zone(data=[x], title="zone_1")
    handle = getattr(w, "handle", None)
    with pytest.raises(libtecio.TecioError if ran else _InjectedError):
        w.close()
    if ext == ".szplt":
        assert handle is not None
        assert bool(handle.value) is not ran  # live until TecIO released it
    if ext == ".plt" and not ran:
        assert open_descriptors(directory) != before  # the PLT file is still open
    w.close()
    assert len(calls) == (1 if ran else 2)
    if handle is not None:
        assert not handle.value
    assert open_descriptors(directory) == before
    monkeypatch.undo()

    path = directory / f"retry{ext}"
    with tecio.open(str(path), "w", variables=["x"]) as w:
        w.write_ordered_zone(data=[x], title="retry")
    with tecio.open(str(path)) as r:
        assert [z.title for z in r.zones] == ["retry"]


@pytest.mark.parametrize("ext", [".szplt", ".plt"])
def test_dataset_write_releases_after_native_close_fails(
    ext: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Dataset.write`` closes again after a failed close, and leaves no file."""
    directory = tmp_path / "files"
    directory.mkdir()
    before = open_descriptors(directory)
    ds = tecio.Dataset()
    ds.create_ordered_zone(title="a", data={"x": np.linspace(0.0, 1.0, 4)})
    calls = _flaky_close(monkeypatch, ext, ran=False)
    with pytest.raises(_InjectedError):
        ds.write(directory / f"out{ext}")
    assert len(calls) == 2
    assert open_descriptors(directory) == before
    assert list(directory.iterdir()) == []


# ===========================================================================
# Dataset reads release their readers
# ===========================================================================


@pytest.fixture
def szl_readers(monkeypatch: pytest.MonkeyPatch):
    """Record every SZPLT reader opened; close any still open after the test."""
    cls = tecio.TecplotSzlReader
    original = cls.__init__
    owners: list[tecio.TecplotSzlReader] = []

    def remember(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        original(self, *args, **kwargs)
        owners.append(self)

    monkeypatch.setattr(cls, "__init__", remember)
    try:
        yield owners
    finally:
        for reader in owners:
            if reader._handle is not None:
                reader.close()


@pytest.mark.parametrize("ext", ["plt", "dat", "szplt"])
def test_dataset_io_releases_readers(
    tmp_path: Path, szl_readers: list, ext: str
) -> None:
    """``Dataset(path)`` closes its reader before returning, write after write.

    The box 0≤x≤4, 0≤y≤3, 0≤z≤2 with q = x + 2y + 3z integrates to 192, so the data
    read back is checked as well as the handles.
    """
    path = tmp_path / f"block.{ext}"
    x, y, z = np.indices((5, 4, 3), dtype=float)
    for _ in range(3):
        ds = tecio.Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z, "q": x + 2 * y + 3 * z})
        ds.set_grid("x", "y", "z")
        ds.write(path)
        back = tecio.Dataset(path)
        if ext == "szplt":
            assert szl_readers
            assert all(reader._handle is None for reader in szl_readers)
        assert back.integrate("q", zones=[0]) == pytest.approx(192.0)
    assert list(tmp_path.iterdir()) == [path]


# ===========================================================================
# Mode errors
# ===========================================================================


class TestOpenErrors:
    """Tests for invalid open() arguments."""

    def test_invalid_mode_raises(self, tmp_path: Path) -> None:
        """An unrecognised mode string raises :exc:`ValueError`."""
        path = tmp_path / "test.szplt"
        _write_simple_szplt(path)
        with pytest.raises(ValueError, match="[Mm]ode"):
            tecio.open(str(path), "z")

    @pytest.mark.parametrize("mode", ["a", "a+"])
    def test_append_modes_removed(self, tmp_path: Path, mode: str) -> None:
        """The append modes are gone; the error points to :class:`tecio.Dataset`."""
        path = tmp_path / "test.szplt"
        _write_simple_szplt(path)
        before = path.read_bytes()
        with pytest.raises(ValueError, match="Dataset"):
            tecio.open(str(path), mode)
        assert path.read_bytes() == before
        assert [f.name for f in tmp_path.iterdir()] == ["test.szplt"]

    def test_unsupported_extension_raises(self, tmp_path: Path) -> None:
        """An unrecognised extension raises :exc:`ValueError`."""
        with pytest.raises(ValueError, match="[Uu]nsupported"):
            tecio.open(str(tmp_path / "data.hdf5"), "w")


# ===========================================================================
# get_variable_list / get_zone_list
# ===========================================================================


class TestGetVariableAndZoneList:
    """Tests for ``tecio.get_variable_list``/``tecio.get_zone_list``."""

    @pytest.mark.parametrize("fmt", ["szplt", "plt", "dat"])
    def test_matches_full_open(self, fmt: str, tmp_path: Path) -> None:
        """Both functions agree with a full ``tecio.open()`` read, in every format."""
        path = tmp_path / f"simple.{fmt}"
        writer = {
            "szplt": _write_simple_szplt,
            "plt": _write_simple_plt,
            "dat": _write_simple_dat,
        }[fmt]
        writer(path, n_zones=3)

        assert tecio.get_variable_list(str(path)) == ["x", "c"]
        assert tecio.get_zone_list(str(path)) == ["zone_1", "zone_2", "zone_3"]

        with tecio.open(str(path), "r") as r:
            assert tecio.get_variable_list(str(path)) == list(r.variable_names)
            assert tecio.get_zone_list(str(path)) == [z.title for z in r.zones]

    def test_dat_unnamed_zone_returns_empty_string(self, tmp_path: Path) -> None:
        """A DAT zone with no ``T="..."`` contributes ``''``, not a placeholder."""
        path = tmp_path / "untitled.dat"
        path.write_text('TITLE="t"\nVARIABLES="x" "y"\nZONE I=2\n1.0 2.0\n3.0 4.0\n')
        assert tecio.get_zone_list(str(path)) == [""]

    def test_dat_multi_zone_no_ijk(self, tmp_path: Path) -> None:
        """The point-count-inference legacy format doesn't confuse zone scanning."""
        path = tmp_path / "no_ijk.dat"
        path.write_text(
            'TITLE="t"\nVARIABLES="x" "y"\n'
            'ZONE T="First", F=point\n1.0 10.0\n2.0 20.0\n'
            'ZONE T="Second", F=point\n100.0 1000.0\n200.0 2000.0\n'
        )
        assert tecio.get_zone_list(str(path)) == ["First", "Second"]
        assert tecio.get_variable_list(str(path)) == ["x", "y"]

    def test_dat_trailing_whitespace_line(self, tmp_path: Path) -> None:
        """A trailing whitespace-only line after the last zone doesn't break scanning."""
        path = tmp_path / "trailing.dat"
        path.write_text('Title="t"\nVariables="X" "Y"\nZONE F=point\n1 2\n3 4\n    \n')
        assert tecio.get_variable_list(str(path)) == ["X", "Y"]
        assert tecio.get_zone_list(str(path)) == [""]

    def test_unsupported_extension_raises(self, tmp_path: Path) -> None:
        """An unrecognised extension raises :exc:`ValueError` for both functions."""
        path = tmp_path / "data.nc"
        path.touch()
        with pytest.raises(ValueError, match="Unsupported"):
            tecio.get_variable_list(str(path))
        with pytest.raises(ValueError, match="Unsupported"):
            tecio.get_zone_list(str(path))

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        """A missing file raises :exc:`FileNotFoundError` for both functions."""
        with pytest.raises(FileNotFoundError):
            tecio.get_variable_list(str(tmp_path / "ghost.szplt"))
        with pytest.raises(FileNotFoundError):
            tecio.get_zone_list(str(tmp_path / "ghost.dat"))


# ---------------------------------------------------------------------------
# Direct execution
# ---------------------------------------------------------------------------

# ===========================================================================
# get_num_zones / get_num_variables / get_title / get_file_type / peek
# ===========================================================================


class TestPeekAndScalarQueries:
    """Tests for ``tecio.get_num_zones``/``get_num_variables``/``get_title``/
    ``get_file_type``/``peek``.
    """

    @pytest.mark.parametrize("fmt", ["szplt", "plt", "dat"])
    def test_scalar_queries_match_full_open(self, fmt: str, tmp_path: Path) -> None:
        """Every scalar query agrees with a full ``tecio.open()`` read."""
        path = tmp_path / f"simple.{fmt}"
        writer = {
            "szplt": _write_simple_szplt,
            "plt": _write_simple_plt,
            "dat": _write_simple_dat,
        }[fmt]
        writer(path, n_zones=3)

        assert tecio.get_num_zones(str(path)) == 3
        assert tecio.get_num_variables(str(path)) == 2

        with tecio.open(str(path), "r") as r:
            assert tecio.get_title(str(path)) == r.title
            assert tecio.get_file_type(str(path)) == r.file_type
            assert tecio.get_num_zones(str(path)) == r.num_zones
            assert tecio.get_num_variables(str(path)) == r.num_vars

    @pytest.mark.parametrize("fmt", ["szplt", "plt", "dat"])
    def test_peek_matches_full_open(self, fmt: str, tmp_path: Path) -> None:
        """``peek()`` agrees with a full ``tecio.open()`` read, every field."""
        path = tmp_path / f"simple.{fmt}"
        writer = {
            "szplt": _write_simple_szplt,
            "plt": _write_simple_plt,
            "dat": _write_simple_dat,
        }[fmt]
        writer(path, n_zones=2)

        summary = tecio.peek(str(path))
        with tecio.open(str(path), "r") as r:
            assert summary.title == r.title
            assert summary.file_type == r.file_type
            assert summary.variable_names == list(r.variable_names)
            assert [z.title for z in summary.zones] == [z.title for z in r.zones]
            assert [z.zone_type for z in summary.zones] == [
                z.zone_type for z in r.zones
            ]
            assert [z.num_nodes for z in summary.zones] == [
                z.num_nodes for z in r.zones
            ]
            assert [z.num_elements for z in summary.zones] == [
                z.num_elements for z in r.zones
            ]

    def test_peek_dat_fe_zone_dimensions(self, tmp_path: Path) -> None:
        """An FE zone's node/element counts come straight from the header."""
        path = tmp_path / "fe.dat"
        path.write_text(
            'TITLE="t"\nVARIABLES="x" "y"\n'
            'ZONE T="quad", ZONETYPE=FEQUADRILATERAL, NODES=4, ELEMENTS=1, '
            "DATAPACKING=POINT\n"
            "0.0 0.0\n1.0 0.0\n1.0 1.0\n0.0 1.0\n1 2 3 4\n"
        )
        summary = tecio.peek(str(path))
        assert len(summary.zones) == 1
        z = summary.zones[0]
        assert z.title == "quad"
        assert z.zone_type == ZoneType.FEQUADRILATERAL
        assert z.num_nodes == 4
        assert z.num_elements == 1

    def test_peek_dat_no_ijk_dimensions_are_none(self, tmp_path: Path) -> None:
        """An ordered zone with no I/J/K reports unknown dimensions, not a guess."""
        path = tmp_path / "no_ijk.dat"
        path.write_text(
            'TITLE="t"\nVARIABLES="x" "y"\nZONE T="z", F=point\n1.0 10.0\n2.0 20.0\n'
        )
        summary = tecio.peek(str(path))
        assert summary.zones[0].num_nodes is None
        assert summary.zones[0].num_elements is None

    def test_unsupported_extension_raises(self, tmp_path: Path) -> None:
        """An unrecognised extension raises :exc:`ValueError` for every query."""
        path = tmp_path / "data.nc"
        path.touch()
        for fn in (
            tecio.get_num_zones,
            tecio.get_num_variables,
            tecio.get_title,
            tecio.get_file_type,
            tecio.peek,
        ):
            with pytest.raises(ValueError, match="Unsupported"):
                fn(str(path))

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        """A missing file raises :exc:`FileNotFoundError` for every query."""
        ghost = tmp_path / "ghost.szplt"
        for fn in (
            tecio.get_num_zones,
            tecio.get_num_variables,
            tecio.get_title,
            tecio.get_file_type,
            tecio.peek,
        ):
            with pytest.raises(FileNotFoundError):
                fn(str(ghost))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"] + sys.argv[1:]))
