"""Entry point for tecio such that IO capability can be called from a single function.

Supported modes mirror Python's built-in :func:`open`:

    ======  ============================================================================
    Mode    Behaviour
    ======  ============================================================================
    ``r``   Open existing file for reading. Raises :exc:`FileNotFoundError` if the file
            does not exist.
    ``w``   Open file for writing. Overwrites any existing file.
    ``x``   Exclusive creation — open for writing only if the file does **not** already
            exist. Raises :exc:`FileExistsError` otherwise.
    ======  ============================================================================
"""

# ruff: noqa: A001 N806

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, NamedTuple, overload

from ._constants import FileType, ZoneType
from ._dat_read import TecplotDatReader, _peek_dat_metadata
from ._dat_write import TecplotDatWriter
from ._plt_read import TecplotPltReader
from ._plt_write import TecplotPltWriter
from ._reader import (
    TecplotReader,
)
from ._szl_read import TecplotSzlReader
from ._szl_write import TecplotSzlWriter
from ._writer import TecplotWriter

# --------------------------------------------------------------------------------------
# Dispatch table
# --------------------------------------------------------------------------------------

_HANDLERS: dict[str, dict[str, Any]] = {
    ".szplt": {
        "r": TecplotSzlReader,
        "w": TecplotSzlWriter,
        "x": None,
    },
    ".plt": {
        "r": TecplotPltReader,
        "w": TecplotPltWriter,
        "x": None,
    },
    ".bin": {
        "r": TecplotPltReader,
        "w": TecplotPltWriter,
        "x": None,
    },
    ".bbin": {
        "r": TecplotPltReader,
        "w": TecplotPltWriter,
        "x": None,
    },
    ".bbin8": {
        "r": TecplotPltReader,
        "w": TecplotPltWriter,
        "x": None,
    },
    ".dat": {
        "r": TecplotDatReader,
        "w": TecplotDatWriter,
        "x": None,
    },
    ".tec": {
        "r": TecplotDatReader,
        "w": TecplotDatWriter,
        "x": None,
    },
}

# --------------------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------------------


def _writer_for_ext(ext: str) -> type:
    """Return the Write class for *ext*."""
    return _HANDLERS[ext]["w"]


# --------------------------------------------------------------------------------------
# _open_exclusive — implementation for "x"
# --------------------------------------------------------------------------------------


def _open_exclusive(
    path: str | os.PathLike,
    ext: str,
    **writer_kwargs: Any,
) -> TecplotWriter:
    """Open *path* for writing only if it does not already exist.

    Args:
        path: Target file path.
        ext:  Lowercase file extension.
        **writer_kwargs: Forwarded to the ``Write`` constructor.

    Returns:
        A ``Write`` instance, identical to ``open(path, 'w')``.

    Raises:
        FileExistsError: If *path* already exists.
    """
    target = Path(path)
    if target.exists():
        raise FileExistsError(
            f"Cannot create '{target}': file already exists.  "
            "Use mode='w' to overwrite."
        )
    WriteCls = _writer_for_ext(ext)
    return WriteCls(str(target), **writer_kwargs)


# ======================================================================================
# Public open()
# ======================================================================================


# fmt: off
@overload
def open(
    path: str | os.PathLike,
    mode: Literal["r"],
    **kwargs: Any,
) -> TecplotReader: ...
@overload
def open(
    path: str | os.PathLike,
    mode: Literal["w"] | Literal["x"],
    **kwargs: Any,
) -> TecplotWriter: ...
# fmt: on


def open(
    path: str | os.PathLike,
    mode: str = "r",
    **kwargs: Any,
) -> TecplotReader | TecplotWriter:
    """Open a Tecplot file for reading or writing.

    Selects the correct format handler from the file extension and returns the
    appropriate reader or writer. All handles are context managers.

    Args:
        path (str | os.PathLike): File path. Extension determines the format handler:

            - ``.szplt`` → :mod:`tecio.szl`
            - ``.plt`` / ``.bin`` / ``.bbin`` / ``.bbin8`` → :mod:`tecio.plt`
            - ``.dat`` / ``.tec`` → :mod:`tecio.dat`

        mode (str): Access mode — mirrors Python's built-in :func:`open`:

            - ``'r'`` -- Open Tecplot file for reading.
            - ``'w'`` -- Open Tecplot file for writing, truncating the file first.
            - ``'x'`` -- Open Tecplot file for exclusive creation, failing if the file
              already exists.

            To add zones to an existing file, load it with :class:`tecio.Dataset`,
            add the zones and write it again.

        **kwargs: Forwarded to the underlying handler constructor. The accepted keyword
            arguments differ by mode — see the tables below.

    Keyword Args (modes ``'r'``, ``'w'``, ``'x'``):
        Forwarded directly to the format's ``Read`` or ``Write`` constructor.

        For **reading** — no keyword arguments are accepted; all metadata is read from
        the file.

        For **writing** (``'w'`` and ``'x'``):

        .. list-table::
           :header-rows: 1
           :widths: 20 15 65

           * - Keyword
             - Default
             - Description
           * - ``title``
             - ``""``
             - Dataset title string embedded in the file header.
           * - ``variables``
             - ``None``
             - Variable name list. For SZL and PLT this may be deferred to the first
               :meth:`~tecio.TecplotWriter.write_ordered_zone`,
               :meth:`~tecio.TecplotWriter.write_fe_zone`,
               :meth:`~tecio.TecplotWriter.write_femixed_zone`, or
               :meth:`~tecio.TecplotWriter.write_poly_zone` call. Required at open time
               for DAT.
           * - ``file_type``
             - ``FileType.FULL``
             - One of :attr:`~tecio.libtecio.FileType.FULL`,
               :attr:`~tecio.libtecio.FileType.GRID`, or
               :attr:`~tecio.libtecio.FileType.SOLUTION`.

    Returns:
        - ``'r'`` → :class:`~tecio.TecplotSzlReader`, :class:`~tecio.TecplotPltReader`,
          or :class:`~tecio.TecplotDatReader` (all share the
          :class:`~tecio.TecplotReader` interface)
        - ``'w'`` / ``'x'`` → :class:`~tecio.TecplotSzlWriter`,
          :class:`~tecio.TecplotPltWriter`, or :class:`~tecio.TecplotDatWriter` (all
          share the :class:`~tecio.TecplotWriter` interface)

    Raises:
        ValueError: Unsupported file extension or unrecognised mode.
        FileNotFoundError: ``'r'`` on a missing file.
        FileExistsError: ``'x'`` on an existing file.

    Examples:
        Read a file:

        >>> with tecio.open("flow.szplt") as tec:
        ...     x = tec.zones[0].variables["x"].values

        Write a new file, deferring variable names to the first zone:

        >>> with tecio.open("out.szplt", "w", title="Run 1") as tec:
        ...     tec.write_ordered_zone(data=[x, y, p], variables=["x", "y", "p"])

    """
    ext = Path(path).suffix.lower()

    if ext not in _HANDLERS:
        raise ValueError(
            f"Unsupported file extension: '{ext}'. Supported: {sorted(_HANDLERS)}"
        )

    if mode == "r":
        ReadCls = _HANDLERS[ext]["r"]
        return ReadCls(str(path), **kwargs)

    elif mode == "w":
        WriteCls = _HANDLERS[ext]["w"]
        return WriteCls(str(path), **kwargs)

    elif mode == "x":
        return _open_exclusive(path, ext, **kwargs)

    else:
        hint = (
            " To add zones to a file, load it with tecio.Dataset, add the zones and "
            "write it again."
            if mode in ("a", "a+")
            else ""
        )
        raise ValueError(
            f"Unrecognised mode '{mode}'. Supported modes: 'r', 'w', 'x'.{hint}"
        )


# --------------------------------------------------------------------------------------
# Lightweight metadata queries
# --------------------------------------------------------------------------------------


def _validated_ext(path: str | os.PathLike) -> str:
    """Return *path*'s lowercased extension, or raise if unsupported.

    Raises:
        ValueError: If the extension is not supported.

    Example:
        >>> _validated_ext("flow.szplt")
        '.szplt'
    """
    ext = Path(path).suffix.lower()
    if ext not in _HANDLERS:
        raise ValueError(
            f"Unsupported file extension: '{ext}'. Supported: {sorted(_HANDLERS)}"
        )
    return ext


class ZoneSummary(NamedTuple):
    """Per-zone metadata from a lightweight :func:`peek` query.

    ``num_nodes``/``num_elements`` are ``None`` only for a DAT ordered zone whose header
    omits I/J/K entirely (rare; relies on the reader inferring the point count from the
    data itself, which a lightweight query never does). Every other case, and every
    SZL/PLT zone, always has both.
    """

    title: str
    zone_type: ZoneType
    num_nodes: int | None
    num_elements: int | None


class FileSummary(NamedTuple):
    """Whole-file metadata from :func:`peek`, with no variable data touched."""

    title: str
    file_type: FileType
    variable_names: list[str]
    zones: list[ZoneSummary]


def get_variable_list(path: str | os.PathLike) -> list[str]:
    """Return a file's variable names without reading any variable data.

    For SZL and PLT this is already what a normal :func:`open` does, both formats
    resolve dataset-level metadata (including variable names) up front without touching
    data arrays, so this is a thin convenience wrapper for those two. DAT is different:
    opening it normally always reads and numerically converts every value in the file,
    so this function instead scans just the file's header text, several orders of
    magnitude cheaper for a file with large data blocks.

    Args:
        path: Path to a ``.szplt``, ``.plt``/``.bin``, or ``.dat``/``.tec`` file.

    Returns:
        Variable names, in file order.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file extension is not recognized.

    Example:
        >>> get_variable_list("flow.szplt")
        ['x', 'y', 'z', 'pressure']
    """
    ext = _validated_ext(path)
    if ext in (".dat", ".tec"):
        return _peek_dat_metadata(path).variable_names
    with _HANDLERS[ext]["r"](str(path)) as r:
        return list(r.variable_names)


def get_zone_list(path: str | os.PathLike) -> list[str]:
    """Return a file's zone titles without reading any variable data.

    Same rationale as :func:`get_variable_list`: already cheap for SZL and PLT
    (constructing a zone reader only resolves scalar metadata, never variable data),
    so this is a thin wrapper for those; for DAT, uses a dedicated scan that skips
    every data and connectivity block entirely.

    Args:
        path: Path to a ``.szplt``, ``.plt``/``.bin``, or ``.dat``/``.tec`` file.

    Returns:
        Zone titles, in file order. An unnamed zone contributes an empty string, not
        a placeholder like ``"Zone 1"``.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file extension is not recognized.

    Example:
        >>> get_zone_list("flow.szplt")
        ['FluidVolume', 'WingSurface']
    """
    ext = _validated_ext(path)
    if ext in (".dat", ".tec"):
        return [z.title for z in _peek_dat_metadata(path).zones]
    with _HANDLERS[ext]["r"](str(path)) as r:
        return [zone.title for zone in r.zones]


def get_num_zones(path: str | os.PathLike) -> int:
    """Return a file's zone count without reading any variable data.

    Cheaper still than :func:`get_zone_list`: for SZL, a single scalar C-library
    call with no zone objects constructed at all; for PLT and DAT, a count against
    already-parsed/scanned header metadata.

    Args:
        path: Path to a ``.szplt``, ``.plt``/``.bin``, or ``.dat``/``.tec`` file.

    Returns:
        Number of zones in the file.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file extension is not recognized.

    Example:
        >>> get_num_zones("flow.szplt")
        2
    """
    ext = _validated_ext(path)
    if ext in (".dat", ".tec"):
        return len(_peek_dat_metadata(path).zones)
    with _HANDLERS[ext]["r"](str(path)) as r:
        return r.num_zones


def get_num_variables(path: str | os.PathLike) -> int:
    """Return a file's variable count without reading any variable data.

    Cheaper still than :func:`get_variable_list`: for SZL, a single scalar
    C-library call.

    Args:
        path: Path to a ``.szplt``, ``.plt``/``.bin``, or ``.dat``/``.tec`` file.

    Returns:
        Number of variables in the dataset.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file extension is not recognized.

    Example:
        >>> get_num_variables("flow.szplt")
        4
    """
    ext = _validated_ext(path)
    if ext in (".dat", ".tec"):
        return len(_peek_dat_metadata(path).variable_names)
    with _HANDLERS[ext]["r"](str(path)) as r:
        return r.num_vars


def get_title(path: str | os.PathLike) -> str:
    """Return a file's dataset title without reading any variable data.

    Args:
        path: Path to a ``.szplt``, ``.plt``/``.bin``, or ``.dat``/``.tec`` file.

    Returns:
        Dataset title string.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file extension is not recognized.

    Example:
        >>> get_title("flow.szplt")
        'Onera M6 wing'
    """
    ext = _validated_ext(path)
    if ext in (".dat", ".tec"):
        return _peek_dat_metadata(path).title
    with _HANDLERS[ext]["r"](str(path)) as r:
        return r.title


def get_file_type(path: str | os.PathLike) -> FileType:
    """Return a file's :class:`~tecio.FileType` without reading any variable data.

    Args:
        path: Path to a ``.szplt``, ``.plt``/``.bin``, or ``.dat``/``.tec`` file.

    Returns:
        The file type (``FULL``, ``GRID``, or ``SOLUTION``).

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file extension is not recognized.

    Example:
        >>> get_file_type("flow.szplt")
        <FileType.FULL: 0>
    """
    ext = _validated_ext(path)
    if ext in (".dat", ".tec"):
        return _peek_dat_metadata(path).file_type
    with _HANDLERS[ext]["r"](str(path)) as r:
        return r.file_type


def peek(path: str | os.PathLike) -> FileSummary:
    """Return a file's title, file type, variable names, and per-zone summaries.

    A single combined query covering everything :func:`get_variable_list`,
    :func:`get_zone_list`, :func:`get_title`, and :func:`get_file_type` return, plus
    each zone's type and size. For DAT, calling several of those functions
    separately on the same file means scanning it that many times over, this
    function scans once no matter how much of the summary is needed.

    Args:
        path: Path to a ``.szplt``, ``.plt``/``.bin``, or ``.dat``/``.tec`` file.

    Returns:
        Whole-file and per-zone metadata. See :class:`FileSummary` and
        :class:`ZoneSummary`.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file extension is not recognized.

    Example:
        >>> summary = peek("flow.szplt")
        >>> [z.title for z in summary.zones]
        ['FluidVolume', 'WingSurface']
    """
    ext = _validated_ext(path)
    if ext in (".dat", ".tec"):
        meta = _peek_dat_metadata(path)
        zones = [
            ZoneSummary(z.title, z.zone_type, z.num_nodes, z.num_elements)
            for z in meta.zones
        ]
        return FileSummary(meta.title, meta.file_type, meta.variable_names, zones)
    with _HANDLERS[ext]["r"](str(path)) as r:
        zones = [
            ZoneSummary(zone.title, zone.zone_type, zone.num_nodes, zone.num_elements)
            for zone in r.zones
        ]
        return FileSummary(r.title, r.file_type, list(r.variable_names), zones)
