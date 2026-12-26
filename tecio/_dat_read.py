r"""Read Tecplot ASCII DAT files.

Supported ``DATAPACKING`` modes:
    * ``BLOCK``, one contiguous value block per variable (the default of a zone
      header with ``ZONETYPE``, or with a cell-centered variable in ``VARLOCATION``).
    * ``POINT``, one row of all variable values per node, followed by a separate
      row-per-cell section for any cell-centered variables. This is the format most
      commonly produced by third-party exporters and tools that treat the file like a
      CSV with a header. A zone header with none of ``DATAPACKING``, ``F`` and
      ``ZONETYPE``, such as a bare ``ZONE T="..."`` or one with only ``I=``, is in
      the legacy format, whose default is ``POINT``, as Tecplot 360 reads it,
      unless a variable is cell-centered: Tecplot writes those only in ``BLOCK``.

Opening a file reads its headers and finds where each numeric block starts and ends,
without converting a number. A block is parsed when its values are read, from that byte
range only, so like PLT a zone's data is in memory only while it is used. A block that
is not plain numbers (a comment inside it, for instance) is parsed at open instead.
"""

from __future__ import annotations

import contextlib
import os
import re
import warnings
from collections.abc import Callable
from functools import partial
from typing import IO, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ._constants import (
    DataPacking,
    DataType,
    FaceNeighborMode,
    FileType,
    ValueLocation,
    ZoneType,
)
from ._containers import ZoneList
from ._reader import (
    PolyArrayKey,
    TecplotAuxDataReader,
    TecplotFEZoneReader,
    TecplotOrderedZoneReader,
    TecplotPolyZoneReader,
    TecplotReader,
    TecplotVariableReader,
    TecplotZoneReader,
    convert_face_connections_to_zero_based,
)

# --------------------------------------------------------------------------------------
# Shared module-level constants
# --------------------------------------------------------------------------------------

# FE zone types fully supported for reading and writing
_FE_SIMPLE: frozenset[ZoneType] = frozenset({
    ZoneType.FELINESEG,
    ZoneType.FETRIANGLE,
    ZoneType.FEQUADRILATERAL,
    ZoneType.FETETRAHEDRON,
    ZoneType.FEBRICK,
})

# Zone types whose connectivity is face-based
_FE_POLY: frozenset[ZoneType] = frozenset({
    ZoneType.FEPOLYGON,
    ZoneType.FEPOLYHEDRON,
})

# Nodes per element for each supported simple FE type
_NODES_PER_ELEM: dict[ZoneType, int] = {
    ZoneType.FELINESEG: 2,
    ZoneType.FETRIANGLE: 3,
    ZoneType.FEQUADRILATERAL: 4,
    ZoneType.FETETRAHEDRON: 4,
    ZoneType.FEBRICK: 8,
}

# ASCII keyword to ZoneType
_STR_TO_ZONETYPE: dict[str, ZoneType] = {
    "ordered": ZoneType.ORDERED,
    "felineseg": ZoneType.FELINESEG,
    "fetriangle": ZoneType.FETRIANGLE,
    "fequadrilateral": ZoneType.FEQUADRILATERAL,
    "fetetrahedron": ZoneType.FETETRAHEDRON,
    "febrick": ZoneType.FEBRICK,
    "fepolygon": ZoneType.FEPOLYGON,
    "fepolyhedron": ZoneType.FEPOLYHEDRON,
}

# ASCII keyword to FileType
_STR_TO_FILETYPE: dict[str, FileType] = {
    "full": FileType.FULL,
    "grid": FileType.GRID,
    "solution": FileType.SOLUTION,
}

# ASCII keyword to DataPacking
_STR_TO_DATAPACKING: dict[str, DataPacking] = {
    "point": DataPacking.POINT,
    "block": DataPacking.BLOCK,
}

# ASCII keyword to FaceNeighborMode
_STR_TO_FACENEIGHBORMODE: dict[str, FaceNeighborMode] = {
    "localonetoone": FaceNeighborMode.LOCAL_ONE_TO_ONE,
    "localonetomany": FaceNeighborMode.LOCAL_ONE_TO_MANY,
    "globalonetoone": FaceNeighborMode.GLOBAL_ONE_TO_ONE,
    "globalonetomany": FaceNeighborMode.GLOBAL_ONE_TO_MANY,
}

# Legacy F= (format) keyword to (is_fe, DataPacking)
_STR_TO_LEGACY_FORMAT: dict[str, tuple[bool, DataPacking]] = {
    "POINT": (False, DataPacking.POINT),
    "BLOCK": (False, DataPacking.BLOCK),
    "FEPOINT": (True, DataPacking.POINT),
    "FEBLOCK": (True, DataPacking.BLOCK),
}

# Legacy ``ET=`` (element type) keyword to ZoneType
_STR_TO_ELEMENT_TYPE: dict[str, ZoneType] = {
    "LINESEG": ZoneType.FELINESEG,
    "TRIANGLE": ZoneType.FETRIANGLE,
    "QUADRILATERAL": ZoneType.FEQUADRILATERAL,
    "TETRAHEDRON": ZoneType.FETETRAHEDRON,
    "BRICK": ZoneType.FEBRICK,
}

# ZoneType to ASCII keyword
_ZONETYPE_STR: dict[ZoneType, str] = {
    ZoneType.ORDERED: "Ordered",
    ZoneType.FELINESEG: "FELineSeg",
    ZoneType.FETRIANGLE: "FETriangle",
    ZoneType.FEQUADRILATERAL: "FEQuadrilateral",
    ZoneType.FETETRAHEDRON: "FETetrahedron",
    ZoneType.FEBRICK: "FEBrick",
    ZoneType.FEPOLYGON: "FEPolygon",
    ZoneType.FEPOLYHEDRON: "FEPolyhedron",
}

# FileType to ASCII keyword
_FILETYPE_STR: dict[FileType, str] = {
    FileType.GRID: "GRID",
    FileType.SOLUTION: "SOLUTION",
}

# DataType to NumPy dtype string
_DT_TO_DTYPE: dict[DataType, str] = {
    DataType.FLOAT: "f4",
    DataType.DOUBLE: "f8",
    DataType.INT32: "i4",
    DataType.INT16: "i2",
    DataType.BYTE: "u1",
}

# ASCII DT= keyword (and common aliases) to DataType
_STR_TO_DATATYPE: dict[str, DataType] = {
    "single": DataType.FLOAT,
    "float": DataType.FLOAT,
    "double": DataType.DOUBLE,
    "longint": DataType.INT32,
    "shortint": DataType.INT16,
    "byte": DataType.BYTE,
}

#: Values per line for Write data blocks.
_VALUES_PER_LINE: int = 5

# Bytes read at a time when finding or parsing a numeric block, and for header lines
_PARSE_CHUNK: int = 1 << 24
_LINE_CHUNK: int = 1 << 16

# The bytes of a block of plain numbers; any other byte leaves the block to the
# tolerant line parser
_NUMBER_BYTES: bytes = b"0123456789+-.eE \t\r\n\x0b\x0c"


# ======================================================================================
# Shared internal helpers
# ======================================================================================


def _quote(s: str) -> str:
    """Wrap *s* in double-quotes, escaping embedded double-quotes.

    Returns:
        str: Stripped string.

    Example:
        >>> q = _quote("hello world")
    """
    return '"' + str(s).replace('"', '\\"') + '"'


def _unquote(s: str) -> str:
    r"""Remove surrounding double-quotes and unescape internal ``\\"``.

    Returns:
        str: String without the surrounding quotes.

    Example:
        >>> s = _unquote('"hello \\"world\\""')
    """
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].replace('\\"', '"')
    return s


def _strip_comment(line: str) -> str:
    """Remove a Tecplot ``#`` comment and trailing whitespace.

    Returns:
        str: The line without the comment and trailing whitespace.

    Example:
        >>> clean = _strip_comment(line)
    """
    idx = line.find("#")
    return line[:idx].rstrip() if idx >= 0 else line.rstrip()


def _is_float_block_boundary(line: str) -> bool:
    r"""Return ``True`` if a stripped *line* ends a float data block early.

    Shared by :meth:`TecplotDatReader._read_float_block_slow` (line-by-line) and
    :meth:`TecplotDatReader._read_float_block_fast` (bulk, on parse failure) so the two
    readers agree on exactly where a block stops.

    Example:
        >>> _is_float_block_boundary("ZONE T=\\"next\\"")
        True
    """
    upper = line.lstrip().upper()
    if not upper:
        return False
    if upper.split("=")[0].split()[0] == "ZONE":
        return True
    return (
        upper.startswith(("DATASETAUXDATA", "VARAUXDATA"))
        or upper.startswith("TITLE")
        and "=" in upper
        or upper.startswith("VARIABLES")
        and "=" in upper
    )


def _is_int_block_boundary(line: str) -> bool:
    r"""Return ``True`` if a stripped *line* ends an int (connectivity) block.

    Example:
        >>> _is_int_block_boundary("DATASETAUXDATA foo=\\"bar\\"")
        True
    """
    upper = line.lstrip().upper()
    return upper.startswith(("ZONE", "DATASETAUXDATA"))


def _infer_data_type(arr: npt.NDArray) -> DataType:
    """Return the most appropriate :class:`DataType` for *arr*'s dtype.

    Example:
        >>> dt = _infer_data_type(arr)
    """
    dtype = arr.dtype
    if dtype.kind == "f":
        return DataType.DOUBLE if dtype.itemsize >= 8 else DataType.FLOAT
    if dtype.kind in ("i", "u"):
        if dtype.itemsize >= 4:
            return DataType.INT32
        if dtype.itemsize == 2:
            return DataType.INT16
        return DataType.BYTE
    return DataType.FLOAT


# ======================================================================================
# Parsing helpers (used only by Read)
# ======================================================================================


def _extract_quoted_strings(text: str) -> list[str]:
    """Return all double-quoted strings found in *text* (content unescaped).

    Example:
        >>> names = _extract_quoted_strings('"X" "Y" "Pressure"')
    """
    return [
        m.group(1).replace('\\"', '"')
        for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', text)
    ]


def _next_token_is_value(text: str, i: int) -> bool:
    """Return ``True`` if the token at *i* is a value, not the next key.

    Supports the legacy whitespace-separated ``KEY VALUE`` form in zone headers
    (e.g. ``STRANDID 2``). A token is treated as the *next key* — and therefore not a
    value for the preceding key — when it is immediately followed (after optional
    whitespace) by ``=``. A quoted token is always a value.

    Example:
        >>> _next_token_is_value("STRANDID 2", 9)
        True

    Args:
        text: The full header string being parsed.
        i: Index of the first character of the candidate token.

    Returns:
        ``True`` if the token should be consumed as the current key's value.
    """
    n = len(text)
    if i < n and text[i] == '"':
        return True
    j = i
    while j < n and text[j] not in " \t,=":
        j += 1
    # Skip trailing whitespace and see whether the token is followed by '='.
    while j < n and text[j] in " \t":
        j += 1
    return not (j < n and text[j] == "=")


def _determine_zone_type(kv: dict[str, str]) -> ZoneType:
    """Determine a zone's type from its header key-value pairs.

    Shared by the full parser and the metadata-only scanner so both agree on the same
    modern/legacy keyword rules.

    Two header dialects are supported:
        * Modern: ``ZONETYPE=FEQuadrilateral, DATAPACKING=POINT``
        * Legacy: ``F=FEPOINT, ET=QUADRILATERAL``

    The FE-vs-ordered distinction comes from ``ZONETYPE`` (modern) or ``F``
    (legacy). ``ET`` (element type) only ever appears on finite-element zones, so it
    merely names the element *shape* once a zone is already known to be FE. Modern
    keywords win when present.

    Args:
        kv: Zone header key-value pairs (leading ``ZONE`` keyword already stripped), as
            returned by :func:`_kv_split`.

    Returns:
        The zone's type. Unlike the full parser, does not reject FEPOLYGON/FEPOLYHEDRON,
        those just aren't readable for data, the header itself is perfectly legible.

    Raises:
        ValueError: If a legacy FE header (``F=FEPOINT``/``FEBLOCK``) is
            missing the required ``ET`` keyword.

    Example:
        >>> _determine_zone_type({"T": '"z"', "I": "5"})
        <ZoneType.ORDERED: ...>
    """
    legacy_is_fe: bool | None = None
    if "F" in kv:
        legacy_is_fe, _ = _parse_legacy_format(kv["F"])

    if "ZONETYPE" in kv:
        zt_raw = kv["ZONETYPE"].rstrip(",").strip().lower()
        return _STR_TO_ZONETYPE.get(zt_raw, ZoneType.ORDERED)
    elif legacy_is_fe is False:
        return ZoneType.ORDERED
    elif legacy_is_fe or "ET" in kv:
        if "ET" not in kv:
            raise ValueError(
                "Legacy FE zone header specifies F=FEPOINT/FEBLOCK but is "
                "missing the required ET (element type) keyword."
            )
        return _parse_legacy_element_type(kv["ET"])
    else:
        return ZoneType.ORDERED


def _collect_zone_header_lines(tokens: _LineBuffer | _FileBuffer) -> list[str]:
    """Collect a ZONE block's header lines, stopping before data begins.

    Shared by the full parser and the metadata-only scanner (:func:`peek_dat_metadata`)
    so both agree on exactly where a zone's header ends and its data starts.

    Args:
        tokens: Positioned at the ``ZONE`` line itself (not yet consumed).

    Returns:
        Raw header lines, including the leading ``ZONE`` keyword line.

    Example:
        >>> lines = _collect_zone_header_lines(tokens)
    """
    header_lines: list[str] = [tokens.next_stripped()]  # ZONE T=...
    while tokens.has_more():
        nxt = tokens.peek_stripped()
        if not nxt:
            tokens.next_stripped()
            continue
        nxt_upper = nxt.lstrip().upper()
        # Stop at a new zone, top-level keyword, or the first data line.
        if nxt_upper.split("=")[0].split()[0] == "ZONE":
            break
        if nxt_upper.startswith(("DATASETAUXDATA", "VARAUXDATA")):
            break
        first_ch = nxt.lstrip()[0] if nxt.lstrip() else ""
        # A data line begins with a numeric token (covers leading-dot values such as
        # ``.5`` and signed values such as ``-1.2e3``).
        if first_ch in "0123456789+-.":
            break
        header_lines.append(tokens.next_stripped())
    return header_lines


def _kv_split(text: str) -> dict[str, str]:
    """Parse a loose ``KEY=VALUE`` string into an upper-cased-key dict.

    Handles quoted values, parenthesised blocks (VARLOCATION, VARSHARELIST), and
    bracketed lists (PASSIVEVARLIST).

    Returns:
        dict: Mapping of upper-cased keys to their raw string values.

    Example:
        >>> d = _kv_split("I=3, J=4, K=1")

    """
    result: dict[str, str] = {}
    text = text.replace("\n", " ").strip().rstrip(",")
    i, n = 0, len(text)

    while i < n:
        # Skip separators
        while i < n and text[i] in " \t,":
            i += 1
        if i >= n:
            break

        # Key
        key_start = i
        while i < n and text[i] not in "= \t,":
            i += 1
        key = text[key_start:i].strip().upper()
        if not key:
            i += 1
            continue

        # Determine the separator between key and value. The modern form is ``KEY =
        # VALUE``; some legacy files (and ``preplot``) also accept a bare whitespace
        # separator, e.g. ``STRANDID 2``.
        while i < n and text[i] in " \t":
            i += 1
        if i < n and text[i] == "=":
            # Standard ``KEY=VALUE``.
            i += 1
            while i < n and text[i] in " \t":
                i += 1
        elif i >= n or not _next_token_is_value(text, i):
            # Bare flag keyword with no value (e.g. at end of header or directly before
            # another ``KEY=`` pair).
            result[key] = ""
            continue
        # else: legacy ``KEY VALUE`` form — ``i`` already points at the value.

        # Value
        if i >= n:
            result[key] = ""
            continue

        if text[i] == '"':
            j = i + 1
            while j < n and not (text[j] == '"' and text[j - 1] != "\\"):
                j += 1
            value = text[i + 1 : j].replace('\\"', '"')
            i = j + 1
        elif text[i] == "(":
            depth, j = 0, i
            while j < n:
                if text[j] == "(":
                    depth += 1
                elif text[j] == ")":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            value = text[i:j]
            i = j
        elif text[i] == "[":
            j = text.find("]", i)
            value = text[i : j + 1] if j >= 0 else text[i:]
            i = j + 1 if j >= 0 else n
        else:
            j = i
            while j < n and text[j] not in " \t,":
                j += 1
            value = text[i:j]
            i = j

        result[key] = value.strip()

    return result


def _parse_legacy_format(text: str) -> tuple[bool, DataPacking]:
    """Parse a legacy ``F=`` value into ``(is_fe, DataPacking)``.

    The ``F`` keyword predates the modern ``ZONETYPE`` / ``DATAPACKING`` pair and
    encodes both pieces of information at once (``POINT``/``BLOCK`` for ordered zones,
    ``FEPOINT``/``FEBLOCK`` for finite-element zones).

    Example:
        >>> is_fe, packing = _parse_legacy_format("FEPOINT")

    Args:
        text: Raw ``F`` value string, e.g. ``"FEPOINT"`` (case-insensitive, any trailing
            comma is ignored).

    Returns:
        Tuple of ``(is_fe, packing)`` where *is_fe* is ``True`` for ``FEPOINT`` /
        ``FEBLOCK`` and *packing* is the corresponding :class:`DataPacking`.

    Raises:
        ValueError: If *text* is not one of the four recognised legacy formats.
    """
    raw = text.rstrip(",").strip().upper()
    try:
        return _STR_TO_LEGACY_FORMAT[raw]
    except KeyError:
        raise ValueError(
            f"Unrecognised legacy zone format F={text!r}; expected one of "
            "POINT, BLOCK, FEPOINT, FEBLOCK."
        ) from None


def _parse_legacy_element_type(text: str) -> ZoneType:
    """Parse a legacy ``ET=`` (element type) value into a :class:`ZoneType`.

    Recognises the canonical Tecplot element names (``TRIANGLE``, ``QUADRILATERAL``,
    ``TETRAHEDRON``, ``BRICK``, ``LINESEG``). A prefix-based fallback provides a little
    tolerance for the minor spelling variants some third-party exporters emit, keeping
    the reader as permissive as ``preplot``.

    Example:
        >>> zt = _parse_legacy_element_type("QUADRILATERAL")

    Args:
        text: Raw ``ET`` value string (case-insensitive, any trailing comma is
            ignored).

    Returns:
        The matching finite-element :class:`ZoneType`.

    Raises:
        ValueError: If *text* does not resemble any known element type.
    """
    raw = text.rstrip(",").strip().upper()
    if raw in _STR_TO_ELEMENT_TYPE:
        return _STR_TO_ELEMENT_TYPE[raw]
    # Prefix-based fallback for minor spelling variants.
    if raw.startswith("TRI"):
        return ZoneType.FETRIANGLE
    if raw.startswith("QUAD"):
        return ZoneType.FEQUADRILATERAL
    if raw.startswith("TET"):
        return ZoneType.FETETRAHEDRON
    if raw.startswith("BRICK"):
        return ZoneType.FEBRICK
    if raw.startswith("LINE"):
        return ZoneType.FELINESEG
    raise ValueError(f"Unrecognised legacy element type ET={text!r} in ZONE header.")


def _parse_index_list(text: str) -> list[int]:
    """Parse a bracketed index list (with optional range notation) into 0-based ints.

    Handles both comma-separated individuals and inclusive ranges::

        "[1,3,5]"    → [0, 2, 4]
        "[1-3,5]"    → [0, 1, 2, 4]
        "[2-4]"      → [1, 2, 3]

    Args:
        text: Raw value string including the surrounding brackets, e.g.
              ``"[1-3,5]"`` or ``"[2]"``.

    Returns:
        List of 0-based variable indices in the order they were listed.

    """
    text = text.strip().lstrip("[").rstrip("]")
    result: list[int] = []
    for tok in re.split(r"[,\s]+", text):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            # Range notation: "N-M" (both 1-based, inclusive).
            parts = tok.split("-", 1)
            with contextlib.suppress(ValueError):
                start_1 = int(parts[0])
                end_1 = int(parts[1])
                result.extend(range(start_1 - 1, end_1))  # → 0-based
        else:
            with contextlib.suppress(ValueError):
                result.append(int(tok) - 1)  # 1-based → 0-based
    return result


def _parse_varlocation(text: str) -> dict[int, ValueLocation]:
    """Parse ``VARLOCATION=([i-j,...]=CELLCENTERED)`` → ``{0-based: loc}``.

    Handles both individual indices and inclusive range notation::

        "([3,4]=CELLCENTERED)"   → {2: CELL_CENTERED, 3: CELL_CENTERED}
        "([3-5]=CELLCENTERED)"   → {2: CELL_CENTERED, 3: CELL_CENTERED,
                                    4: CELL_CENTERED}

    Args:
        text: Raw VARLOCATION value string, e.g.
              ``"([3-5]=CELLCENTERED)"``.

    Returns:
        Dict mapping 0-based variable index to :class:`ValueLocation`.

    """
    result: dict[int, ValueLocation] = {}
    for m in re.finditer(r"\[([^\]]+)\]\s*=\s*(\w+)", text):
        indices_str = m.group(1)
        loc_str = m.group(2).upper()
        loc = (
            ValueLocation.CELL_CENTERED
            if loc_str == "CELLCENTERED"
            else ValueLocation.NODAL
        )
        for idx_0based in _parse_index_list(f"[{indices_str}]"):
            result[idx_0based] = loc
    return result


def _parse_varsharelist(text: str) -> dict[int, int]:
    """Parse ``VARSHARELIST=([i-j]=z,...)`` → ``{0-based var: 1-based zone}``.

    Handles both individual indices and inclusive range notation::

        "([1]=2,[3]=2)"   → {0: 2, 2: 2}
        "([1-2]=1)"       → {0: 1, 1: 1}
        "([1-3,5]=2)"     → {0: 2, 1: 2, 2: 2, 4: 2}

    Note that the bracketed group may contain either a single integer or a
    hyphen-separated range. Mixed forms such as ``[1-3,5]`` are also produced by some
    writers.

    Args:
        text: Raw VARSHARELIST value string including its outer parentheses,
              e.g. ``"([1-2]=1,[4]=2)"``.

    Returns:
        Dict mapping 0-based variable index to 1-based source zone number.
    """
    result: dict[int, int] = {}
    # Each match captures one bracketed group and the zone it maps to.
    # Group 1: everything inside [...] — may be "N", "N-M", or "N-M,P,..."
    # Group 2: the zone number after "=".
    for m in re.finditer(r"\[([^\]]+)\]\s*=\s*(\d+)", text):
        zone_1based = int(m.group(2))
        indices_str = m.group(1)
        # Reuse _parse_index_list to handle ranges and comma lists uniformly.
        for idx_0based in _parse_index_list(f"[{indices_str}]"):
            result[idx_0based] = zone_1based
    return result


def _parse_dt(text: str) -> list[DataType]:
    """Parse ``DT=(SINGLE SINGLE ...)`` -> one :class:`DataType` per variable.

    Note:
        Tokens may be separated by whitespace, commas, or both.

    Args:
        text: Raw DT value string including its outer parentheses, e.g. ``"(SINGLE,
              SINGLE, DOUBLE)"``.

    Returns:
        One :class:`DataType` per variable, in dataset variable order.

    Raises:
        ValueError: If a token isn't a recognized Tecplot data type keyword.

    Example:
        >>> _parse_dt("(SINGLE SINGLE DOUBLE)")
        [DataType.FLOAT, DataType.FLOAT, DataType.DOUBLE]
    """
    inner = text.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    tokens = [tok for tok in re.split(r"[,\s]+", inner) if tok]
    result: list[DataType] = []
    for tok in tokens:
        dt = _STR_TO_DATATYPE.get(tok.strip().lower())
        if dt is None:
            raise ValueError(
                f"DT={text!r} contains unrecognized data type {tok!r}; expected one "
                "of SINGLE, DOUBLE, LONGINT, SHORTINT, BYTE."
            )
        result.append(dt)
    return result


def _parse_auxdata_line(line: str) -> tuple[str, str]:
    """Parse ``DATASETAUXDATA name="value"`` → ``(name, value)``.

    Returns:
        tuple: Tuple of the name and value, or empty strings if the line has no ``=``.

    Example:
        >>> name, val = _parse_auxdata_line('DATASETAUXDATA Solver="MyCFD"')
    """
    m = re.match(r"(?i)DATASETAUXDATA\s+", line)
    rest = line[m.end() :] if m else line
    eq = rest.find("=")
    if eq < 0:
        return "", ""
    return rest[:eq].strip(), _unquote(rest[eq + 1 :].strip())


def _apply_varauxdata(line: str, var_auxdata_list: list[dict[str, str]]) -> None:
    """Parse ``VARAUXDATA 1-based-idx name="value"`` and store in list.

    *var_auxdata_list* holds plain, mutable dicts, one per variable, 0-based,
    accumulated during parsing. Wrapped into an immutable TecplotDatAuxDataReader
    lazily, only once parsing is complete.

    Example:
        >>> _apply_varauxdata(line, var_auxdata_list)
    """
    m = re.match(r"(?i)VARAUXDATA\s+(\d+)\s+", line)
    if not m:
        return
    var_idx = int(m.group(1)) - 1  # 1-based in text, converted to 0-based
    rest = line[m.end() :]
    eq = rest.find("=")
    if eq < 0:
        return
    name = rest[:eq].strip()
    value = _unquote(rest[eq + 1 :].strip())
    if 0 <= var_idx < len(var_auxdata_list):
        var_auxdata_list[var_idx][name] = value


class _LineBuffer:
    """Peekable iterator over stripped, comment-free text lines.

    Used for the header text of :func:`_peek_dat_metadata`; files are read through
    :class:`_FileBuffer`, which has the same line interface.

    Example:
        >>> buf = _LineBuffer(lines)
    """

    __slots__ = ("_lines", "_peeked", "_peeked_pos", "_pos")

    def __init__(self, lines: list[str]) -> None:
        self._lines: list[str] = lines
        self._pos: int = 0
        # One-line lookahead cache so a peek_stripped() immediately followed by
        # next_stripped() strips comments/whitespace only once instead of twice.
        self._peeked: str | None = None
        self._peeked_pos: int = -1

    def has_more(self) -> bool:
        """Return ``True`` if there are unconsumed lines."""
        return self._peeked is not None or self._pos < len(self._lines)

    def peek_stripped(self) -> str:
        """Return the next non-blank stripped line without consuming it."""
        if self._peeked is not None:
            return self._peeked
        pos = self._pos
        n = len(self._lines)
        while pos < n:
            stripped = _strip_comment(self._lines[pos]).strip()
            pos += 1
            if stripped:
                self._peeked = stripped
                self._peeked_pos = pos
                return stripped
        self._peeked = ""
        self._peeked_pos = pos
        return ""

    def next_stripped(self) -> str:
        """Consume and return the next non-blank stripped line.

        Returns:
            str: The next non-blank line, or an empty string at the end of the file.
        """
        if self._peeked is None:
            self.peek_stripped()
        value = self._peeked or ""
        self._pos = self._peeked_pos
        self._peeked = None
        self._peeked_pos = -1
        return value


class _Range(NamedTuple):
    """Byte range of a file holding *count* whitespace-separated numbers."""

    start: int
    end: int
    count: int


class _Lazy(NamedTuple):
    """Values left in the file until read: what reads them, and what they will be."""

    load: Callable[[], npt.NDArray[Any]]
    size: int
    dtype: np.dtype[Any]


class _Kept:
    """What parses a block on its first read and keeps the values for later reads."""

    __slots__ = ("_load", "_values")

    def __init__(self, load: Callable[[], npt.NDArray[Any]]) -> None:
        self._load = load
        self._values: npt.NDArray[Any] | None = None

    def __call__(self) -> npt.NDArray[Any]:
        if self._values is None:
            self._values = self._load()
        return self._values


def _whitespace_end(data: bytes) -> int:
    """Return the length of *data* through its last whitespace byte, 0 if none."""
    size = len(data)
    start = max(0, size - 4096)
    while True:
        cut = max(data.rfind(c, start) for c in (b" ", b"\n", b"\t", b"\r")) + 1
        if cut or not start:
            return cut
        start = max(0, 2 * start - size)


def _numbers(data: bytes, parse: type[np.generic]) -> npt.NDArray[Any]:
    """Parse whitespace-separated numbers as *parse*, token by token if NumPy cannot.

    The token fallback reads integers written as floats (``1.0``) too.

    Raises:
        ValueError: If a token is not a number.

    Returns:
        NDArray: The numbers.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        try:
            return np.fromstring(data, dtype=parse, sep=" ")  # type: ignore[call-overload]
        except (ValueError, DeprecationWarning):
            pass
    try:
        return np.array([float(tok) for tok in data.split()]).astype(parse)
    except ValueError as exc:
        raise ValueError(
            f"DAT data holds a value that is not a number: {exc}"
        ) from None


def _read_range(
    fh: IO[bytes], rng: _Range, dtype: npt.DTypeLike, parse: type[np.generic]
) -> npt.NDArray[Any]:
    """Parse the numbers of *rng* from an open file into an array of *dtype*.

    The range is read in pieces cut at whitespace, so at most one piece of text is in
    memory beside the result.

    Raises:
        ValueError: If the range does not hold *count* numbers, which means the file
            changed after it was opened.

    Returns:
        NDArray: ``rng.count`` values.
    """
    out = np.empty(rng.count, dtype=dtype)
    have, pos = 0, rng.start
    while pos < rng.end and have < rng.count:
        fh.seek(pos)
        data = fh.read(min(_PARSE_CHUNK, rng.end - pos))
        if not data:
            break
        if pos + len(data) < rng.end:
            data = data[: _whitespace_end(data) or len(data)]
        pos += len(data)
        piece = _numbers(data, parse)
        take = min(piece.size, rng.count - have)
        out[have : have + take] = piece[:take]
        have += take
    if have != rng.count:
        raise ValueError(
            f"Expected {rng.count} values at byte {rng.start}, found {have}: the file "
            "changed after it was opened."
        )
    return out


class _FileBuffer:
    """Stripped lines of an open binary file, read in pieces and positioned by byte.

    Has the line interface of :class:`_LineBuffer`, for headers, and
    :meth:`skip_values`, which steps over a block of numbers without converting them
    and so finds the byte range to parse later.

    Example:
        >>> with open(path, "rb") as fh:
        ...     buf = _FileBuffer(fh)
    """

    __slots__ = ("_fh", "_size", "_pos", "_win", "_win_start", "_peeked", "_peeked_pos")

    def __init__(self, fh: IO[bytes]) -> None:
        self._fh = fh
        self._size: int = os.fstat(fh.fileno()).st_size
        self._pos: int = 0
        self._win: bytes = b""
        self._win_start: int = 0
        self._peeked: str | None = None
        self._peeked_pos: int = -1

    def _read(self, pos: int, size: int) -> bytes:
        self._fh.seek(pos)
        return self._fh.read(size)

    def _line(self, pos: int) -> tuple[bytes, int]:
        """Return the raw line starting at byte *pos* and the offset after it."""
        size = _LINE_CHUNK
        while True:
            win, base = self._win, self._win_start
            i = pos - base
            if 0 <= i <= len(win):
                end = win.find(b"\n", i)
                if end >= 0:
                    return win[i:end], base + end + 1
                if base + len(win) >= self._size:
                    return win[i:], base + len(win)
                size = max(size, 2 * (len(win) - i))  # a line longer than the window
            self._win = self._read(pos, size)
            self._win_start = pos

    def has_more(self) -> bool:
        """Return ``True`` if there are unconsumed lines."""
        return self._peeked is not None or self._pos < self._size

    def peek_stripped(self) -> str:
        """Return the next non-blank stripped line without consuming it."""
        if self._peeked is not None:
            return self._peeked
        pos = self._pos
        while pos < self._size:
            raw, pos = self._line(pos)
            stripped = _strip_comment(raw.decode("utf-8", "replace")).strip()
            if stripped:
                self._peeked = stripped
                self._peeked_pos = pos
                return stripped
        self._peeked = ""
        self._peeked_pos = pos
        return ""

    def next_stripped(self) -> str:
        """Consume and return the next non-blank stripped line.

        Returns:
            str: The next non-blank line, or an empty string at the end of the file.
        """
        if self._peeked is None:
            self.peek_stripped()
        value = self._peeked or ""
        self._pos = self._peeked_pos
        self._peeked = None
        self._peeked_pos = -1
        return value

    def skip_blank(self) -> None:
        """Advance past blank and comment-only lines."""
        self._peeked = None
        self._peeked_pos = -1
        pos = self._pos
        while pos < self._size:
            raw, after = self._line(pos)
            if _strip_comment(raw.decode("utf-8", "replace")).strip():
                break
            pos = after
        self._pos = pos

    def position(self) -> int:
        """Return the byte offset of the next unconsumed line or value."""
        return self._pos

    def seek(self, marker: int) -> None:
        """Return to a byte offset given by :meth:`position`."""
        self._pos = marker
        self._peeked = None
        self._peeked_pos = -1

    def skip_values(self, count: int) -> int | None:
        """Step over the next *count* numbers without converting them.

        Only plain numbers separated by whitespace qualify: a comment, keyword, or any
        other text before the last of them leaves the position unchanged.

        Returns:
            int | None: The byte offset just after the last number, which becomes the
                position, or ``None`` if the numbers are not all plain or run short.
        """
        self._peeked = None
        self._peeked_pos = -1
        pos, need = self._pos, count
        size = min(_PARSE_CHUNK, max(1 << 12, 32 * count))
        while need > 0 and pos < self._size:
            data = self._read(pos, size)
            size = _PARSE_CHUNK
            if pos + len(data) < self._size:
                cut = _whitespace_end(data)
                if not cut:
                    return None
                data = data[:cut]
            # Bytes up to 32 separate numbers: a number starts at a byte above 32
            # after one at most 32, or at the start of the piece
            space = np.frombuffer(data, dtype=np.uint8) <= 32
            begins = space[:-1] & ~space[1:]
            first = 0 if space[0] else 1
            found = first + int(np.count_nonzero(begins))
            if found < need:
                if data.translate(None, _NUMBER_BYTES):
                    return None
                need -= found
                pos += len(data)
                continue
            starts = np.flatnonzero(begins)
            last = 0 if need == 1 and first else int(starts[need - 1 - first]) + 1
            gap = int(np.argmax(space[last:]))
            end = last + gap if space[last + gap] else len(data)
            if data[:end].translate(None, _NUMBER_BYTES):
                return None
            self._pos = pos + end
            return self._pos
        return self._pos if need <= 0 else None

    def read_values(self, rng: _Range, parse: type[np.generic]) -> npt.NDArray[Any]:
        """Parse the numbers of *rng* as *parse*.

        Returns:
            NDArray: ``rng.count`` values.
        """
        return _read_range(self._fh, rng, parse, parse)


# ======================================================================================
# TecplotDatAuxDataReader
# ======================================================================================


class TecplotDatAuxDataReader(TecplotAuxDataReader):
    """Auxiliary data for DAT files.

    Dataset-, zone-, and variable-level aux data are all accumulated into plain dicts
    during parsing (see :class:`TecplotDatReader`), this just wraps one of them.
    """

    __slots__ = ("_raw",)
    _raw: dict[str, str]

    def __init__(self, data: dict[str, str]) -> None:
        super().__init__()
        object.__setattr__(self, "_raw", data)

    def _load_data(self) -> dict[str, str]:
        return self._raw


# ======================================================================================
# TecplotDatVariableReader
# ======================================================================================


# Connectivity parsed at open, or what parses it on first access
_Loader = npt.NDArray[Any] | Callable[[], npt.NDArray[Any] | None]


def _fit_shape(arr: npt.NDArray[Any], shape: tuple[int, ...]) -> npt.NDArray[Any]:
    """Return *arr* in the ordered zone *shape* if it has that many values.

    Returns:
        NDArray: *arr* itself if already shaped or of another size, else a view.
    """
    if arr.shape != shape and arr.size == np.prod(shape):
        return arr.reshape(shape, order="F")
    return arr


def _load_shaped(
    load: Callable[[], npt.NDArray[Any]], shape: tuple[int, ...]
) -> npt.NDArray[Any]:
    """Return the values *load* gives, in the ordered zone *shape*."""
    return _fit_shape(load(), shape)


class TecplotDatVariableReader(TecplotVariableReader):
    """Variable reader for ASCII DAT files.

    Values are parsed from the file each time they are read, and not kept, unless the
    block could not be located at open, see :class:`TecplotDatReader`. A shared
    variable reads the values of the variable it shares. ``is_enabled`` is not
    overridden here, DAT has no dataset-level enabled flag, so the base class default
    (``not is_passive()``) applies.
    """

    __slots__ = (
        "zone_index",
        "var_index",
        "_name",
        "_data",
        "_shape",
        "_value_location",
        "_passive",
        "_shared_zone",
    )
    zone_index: int
    var_index: int
    _name: str
    _data: npt.NDArray[Any] | _Lazy | TecplotVariableReader | None
    _shape: tuple[int, ...] | None
    _value_location: ValueLocation
    _passive: bool
    _shared_zone: int | None

    def __init__(
        self,
        zone_index: int,
        var_index: int,
        name: str,
        data: npt.NDArray[Any] | _Lazy | TecplotVariableReader | None,
        value_location: ValueLocation = ValueLocation.NODAL,
        is_passive: bool = False,
        shared_zone: int | None = None,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        object.__setattr__(self, "zone_index", zone_index)
        object.__setattr__(self, "var_index", var_index)
        object.__setattr__(self, "_name", name)
        if shape is not None and isinstance(data, np.ndarray):
            data = _fit_shape(data, shape)
        elif shape is not None and isinstance(data, _Lazy):
            data = data._replace(load=partial(_load_shaped, data.load, shape))
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_shape", shape)
        object.__setattr__(self, "_value_location", value_location)
        object.__setattr__(self, "_passive", is_passive)
        object.__setattr__(self, "_shared_zone", shared_zone)

    def _keep(self) -> None:
        """Keep the values once read, for a variable that other zones share.

        Shared variables read their source's values, so without this a grid shared by
        every time step would be parsed again for each one. The node map of shared
        connectivity is kept the same way, by the base class cache.
        """
        data = self._data
        if isinstance(data, TecplotDatVariableReader):
            data._keep()
        elif isinstance(data, _Lazy) and not isinstance(data.load, _Kept):
            object.__setattr__(self, "_data", data._replace(load=_Kept(data.load)))

    @property
    def name(self) -> str:
        """Variable name string."""
        return self._name

    @property
    def data_type(self) -> DataType:
        """Data type of the values, without reading them.

        A shared variable reports the source zone's data type. Only a passive variable
        (which has no data anywhere in the file) returns DataType.FLOAT as a
        placeholder.
        """
        data = self._data
        if isinstance(data, TecplotVariableReader):
            return data.data_type
        if data is None:
            return DataType.FLOAT
        dt = data.dtype
        if dt == np.float64:
            return DataType.DOUBLE
        if dt == np.float32:
            return DataType.FLOAT
        if dt == np.int32:
            return DataType.INT32
        if dt == np.int16:
            return DataType.INT16
        if dt == np.uint8:
            return DataType.BYTE
        return DataType.DOUBLE if dt.itemsize >= 8 else DataType.FLOAT

    @property
    def value_location(self) -> ValueLocation:
        """Value location (NODAL or CELL_CENTERED)."""
        return self._value_location

    def is_passive(self) -> bool:
        """True if this variable is passive (no data in this zone).

        Returns:
            bool: ``True`` for a passive variable.
        """
        return self._passive

    @property
    def shared_zone(self) -> int | None:
        """0-based source zone index if shared, else None."""
        return self._shared_zone

    @property
    def num_values(self) -> int:
        """Number of values stored for this variable."""
        data = self._data
        if isinstance(data, TecplotVariableReader):
            return data.num_values
        return 0 if data is None else int(data.size)

    def get_values(
        self,
        value_range: tuple[int | None, int | None] = (None, None),
    ) -> npt.NDArray[Any] | None:
        """Return a slice of the data array using a 1-based range.

        Args:
            value_range: 1-based ``(start, end)``. ``(None, None)`` reads all
                values.

        Returns:
            The array (or a slice of it), or None for a passive variable. A shared
            variable resolves to the source zone's values. Ordered zones give arrays
            of the zone's ``(I, J, K)`` shape.

        Raises:
            ValueError: If only one of start/end is given.
        """
        start, end = value_range
        if (start is None) != (end is None):
            raise ValueError("Both start and end indices must be specified.")
        data = self._data
        if isinstance(data, TecplotVariableReader):
            arr = data.get_values()
        elif isinstance(data, _Lazy):
            arr = data.load()
        else:
            arr = data
        if arr is None:
            return None
        if self._shape is not None:
            arr = _fit_shape(arr, self._shape)
        if start is None or end is None:
            return arr
        return arr[start - 1 : end - 1]


# ======================================================================================
# TecplotDatOrderedZoneReader / TecplotDatFEZoneReader
# ======================================================================================


class TecplotDatOrderedZoneReader(TecplotOrderedZoneReader):
    """Ordered (IJK) zone reader for ASCII DAT files.

    Variable values are parsed from the file when read, see
    :class:`TecplotDatVariableReader`. ``is_enabled`` is not overridden here, DAT has
    no concept of a disabled zone, so the base class default (always True) applies.
    """

    __slots__ = ("_variables", "_aux_raw")
    _variables: list[TecplotVariableReader]
    _aux_raw: dict[str, str]

    def __init__(
        self,
        zone_index: int,
        title: str,
        I: int,  # noqa: E741 N803
        J: int,  # noqa: N803
        K: int,  # noqa: N803
        solution_time: float,
        strand_id: int,
        variables: list[TecplotVariableReader],
        auxdata: dict[str, str],
        datapacking: DataPacking = DataPacking.BLOCK,
    ) -> None:
        super().__init__(
            zone_index=zone_index,
            title=title,
            solution_time=solution_time,
            strand_id=strand_id,
            datapacking=datapacking,
            i=I,
            j=J,
            k=K,
        )
        object.__setattr__(self, "_variables", variables)
        object.__setattr__(self, "_aux_raw", auxdata)

    def _load_variables(self) -> list[TecplotVariableReader]:
        return self._variables

    def _load_auxdata(self) -> TecplotAuxDataReader:
        return TecplotDatAuxDataReader(self._aux_raw)


class TecplotDatFEZoneReader(TecplotFEZoneReader):
    """Finite-element zone reader for ASCII DAT files.

    The node map and face connections are parsed from the file on first access, which
    the base class caches, as for SZL and PLT. ``is_enabled`` is not overridden here,
    DAT has no concept of a disabled zone, so the base class default (always True)
    applies.

    FEPOLYGON/FEPOLYHEDRON zones are read as :class:`TecplotDatPolyZoneReader`.
    """

    __slots__ = (
        "_variables",
        "_node_map",
        "_aux_raw",
        "_face_neighbor_mode",
        "_num_face_connections",
        "_face_connections",
        "_face_neighbors_complete",
    )
    _variables: list[TecplotVariableReader]
    _node_map: _Loader | None
    _aux_raw: dict[str, str]
    _face_neighbor_mode: FaceNeighborMode | None
    _num_face_connections: int | None
    _face_connections: _Loader | None
    _face_neighbors_complete: bool | None

    def __init__(
        self,
        zone_index: int,
        title: str,
        zone_type: ZoneType,
        num_nodes: int,
        num_elements: int,
        solution_time: float,
        strand_id: int,
        variables: list[TecplotVariableReader],
        auxdata: dict[str, str],
        node_map: _Loader | None = None,
        datapacking: DataPacking = DataPacking.BLOCK,
        shared_connectivity: int | None = None,
        face_neighbor_mode: FaceNeighborMode | None = None,
        num_face_connections: int | None = None,
        face_connections: _Loader | None = None,
        face_neighbors_complete: bool | None = None,
    ) -> None:
        super().__init__(
            zone_index=zone_index,
            title=title,
            zone_type=zone_type,
            solution_time=solution_time,
            strand_id=strand_id,
            datapacking=datapacking,
            num_nodes=num_nodes,
            num_elements=num_elements,
            shared_connectivity=shared_connectivity,
        )
        object.__setattr__(self, "_variables", variables)
        object.__setattr__(self, "_node_map", node_map)
        object.__setattr__(self, "_aux_raw", auxdata)
        object.__setattr__(self, "_face_neighbor_mode", face_neighbor_mode)
        object.__setattr__(self, "_num_face_connections", num_face_connections)
        object.__setattr__(self, "_face_connections", face_connections)
        object.__setattr__(self, "_face_neighbors_complete", face_neighbors_complete)

    def _load_variables(self) -> list[TecplotVariableReader]:
        return self._variables

    def _load_node_map(self) -> npt.NDArray[Any] | None:
        node_map = self._node_map
        if node_map is None or isinstance(node_map, np.ndarray):
            return node_map
        return node_map()

    def _load_face_neighbor_meta(
        self,
    ) -> tuple[FaceNeighborMode, int, bool | None] | None:
        if self._face_neighbor_mode is None or self._num_face_connections is None:
            return None
        return (
            self._face_neighbor_mode,
            self._num_face_connections,
            self._face_neighbors_complete,
        )

    def _load_face_connections(self) -> npt.NDArray[np.int64]:
        connections = self._face_connections
        assert connections is not None  # narrowed: meta already confirmed
        if isinstance(connections, np.ndarray):
            return connections
        loaded = connections()
        assert loaded is not None  # narrowed: face connections always load
        return loaded

    def _load_auxdata(self) -> TecplotAuxDataReader:
        return TecplotDatAuxDataReader(self._aux_raw)


class TecplotDatPolyZoneReader(TecplotPolyZoneReader):
    """Poly (FEPOLYGON / FEPOLYHEDRON) zone reader for ASCII DAT files.

    The face map is parsed when the file is opened, already converted to the public
    0-based convention; variable values are parsed when read.
    """

    __slots__ = ("_variables", "_aux_raw", "_face_map")
    _variables: list[TecplotVariableReader]
    _aux_raw: dict[str, str]
    _face_map: dict[str, npt.NDArray[np.int64]]

    def __init__(
        self,
        zone_index: int,
        title: str,
        zone_type: ZoneType,
        num_nodes: int,
        num_elements: int,
        num_faces: int,
        num_boundary_faces: int,
        num_boundary_connections: int,
        solution_time: float,
        strand_id: int,
        variables: list[TecplotVariableReader],
        auxdata: dict[str, str],
        face_map: dict[str, npt.NDArray[np.int64]],
        datapacking: DataPacking = DataPacking.BLOCK,
        shared_connectivity: int | None = None,
    ) -> None:
        super().__init__(
            zone_index=zone_index,
            title=title,
            zone_type=zone_type,
            solution_time=solution_time,
            strand_id=strand_id,
            datapacking=datapacking,
            num_nodes=num_nodes,
            num_elements=num_elements,
            num_faces=num_faces,
            num_boundary_faces=num_boundary_faces,
            num_boundary_connections=num_boundary_connections,
            shared_connectivity=shared_connectivity,
        )
        object.__setattr__(self, "_variables", variables)
        object.__setattr__(self, "_aux_raw", auxdata)
        object.__setattr__(self, "_face_map", face_map)

    def _load_variables(self) -> list[TecplotVariableReader]:
        return self._variables

    def _load_array(self, key: PolyArrayKey) -> npt.NDArray[np.int64]:
        return self._face_map[key]

    def _load_auxdata(self) -> TecplotAuxDataReader:
        return TecplotDatAuxDataReader(self._aux_raw)


class _DatZoneInfo(NamedTuple):
    """Per-zone metadata from a cheap header-only scan."""

    title: str
    zone_type: ZoneType
    num_nodes: int | None
    num_elements: int | None


class _DatMetadata(NamedTuple):
    """Result of :func:`_peek_dat_metadata`."""

    title: str
    file_type: FileType
    variable_names: list[str]
    zones: list[_DatZoneInfo]


_ZONE_LINE_RE = re.compile(r"^[ \t]*ZONE\b", re.IGNORECASE | re.MULTILINE)
_ZONE_DATA_START_RE = re.compile(r"^[ \t]*[0-9+\-.]", re.MULTILINE)


def _peek_dat_metadata(path: str | os.PathLike) -> _DatMetadata:
    """Scan a DAT file's title, variable names, and per-zone metadata only.

    Unlike opening the file normally, never converts a single data value to a number. A
    single bulk regex pass across the whole file finds every zone header's starting
    line; each zone's metadata is then extracted from just the handful of lines between
    that start and the next one (or EOF), reusing the same header-parsing logic the real
    parser uses, so a zone header can still span multiple lines correctly. The data and
    connectivity blocks in between are never read at all. A line-by-line Python scan
    over the whole file (rather than this bulk approach) was tried first and measured
    slower than a full parse for large files, string-heavy per-line loops in Python
    don't beat NumPy's bulk numeric parsing, even when doing less work; a single C-level
    regex pass over the whole file does.

    A zone's ``num_nodes``/``num_elements`` are ``None`` only for the one case they
    genuinely can't be determined without reading data: an ordered zone whose header
    omits I/J/K entirely, relying on the reader to infer the point count from the data
    itself (see :meth:`TecplotDatReader._infer_ordered_point_count`). Every other case,
    including FE zones, always states its node/element counts directly in the header
    text.

    Args:
        path: Path to a ``.dat``/``.tec`` file.

    Returns:
        Title, file type, variable names, and per-zone metadata (in file order).

    Raises:
        FileNotFoundError: If *path* does not exist.

    Example:
        >>> meta = _peek_dat_metadata("flow.dat")
        >>> [z.title for z in meta.zones]
        ['FluidVolume', 'WingSurface']
    """
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    zone_starts = [m.start() for m in _ZONE_LINE_RE.finditer(text)]

    # File header: everything before the first zone (or the whole file, if it somehow
    # has none). Mirrors TecplotDatReader._parse_file_header, kept separate rather than
    # shared with it since that method also populates dataset aux data, which this
    # function deliberately doesn't scan for. Just a handful of lines regardless of file
    # size, so no bulk-regex treatment needed here.
    header_end = zone_starts[0] if zone_starts else len(text)
    tokens = _LineBuffer(text[:header_end].splitlines(keepends=True))

    title = ""
    file_type = FileType.FULL
    variable_names: list[str] = []
    while tokens.has_more():
        line = tokens.peek_stripped()
        if not line:
            tokens.next_stripped()
            continue
        upper_key = (
            line.split("=")[0].strip().upper() if "=" in line else line.strip().upper()
        )
        tokens.next_stripped()

        if upper_key == "TITLE":
            rhs = line.split("=", 1)[1].strip() if "=" in line else ""
            title = _unquote(rhs)
        elif upper_key == "FILETYPE":
            rhs = line.split("=", 1)[1].strip() if "=" in line else ""
            file_type = _STR_TO_FILETYPE.get(rhs.strip().lower(), FileType.FULL)
        elif upper_key == "VARIABLES":
            rhs = line.split("=", 1)[1].strip() if "=" in line else ""
            names = _extract_quoted_strings(rhs)
            while tokens.has_more():
                nxt = tokens.peek_stripped()
                if not nxt:
                    tokens.next_stripped()
                    continue
                if nxt.lstrip().startswith('"'):
                    names.extend(_extract_quoted_strings(tokens.next_stripped()))
                elif "=" not in nxt.split("#")[0]:
                    tokens.next_stripped()
                else:
                    break
            variable_names = names

    # Zones: each zone's header lives in the small window between its start and the next
    # zone's start (or EOF); _collect_zone_header_lines only ever looks at the first
    # handful of lines in that window before hitting what looks like data, so this stays
    # cheap regardless of how much data actually follows.
    zones: list[_DatZoneInfo] = []
    for i, start in enumerate(zone_starts):
        end = zone_starts[i + 1] if i + 1 < len(zone_starts) else len(text)
        # Bounded search directly on the original string
        data_match = _ZONE_DATA_START_RE.search(text, start, end)
        header_end = data_match.start() if data_match else end
        window_tokens = _LineBuffer(text[start:header_end].splitlines(keepends=True))
        header_lines = _collect_zone_header_lines(window_tokens)
        header_text = " ".join(header_lines)
        m_zone = re.match(r"(?i)^ZONE\s*", header_text)
        if m_zone:
            header_text = header_text[m_zone.end() :]
        kv = _kv_split(header_text)
        zone_title = _unquote(kv.get("T", ""))

        try:
            zone_type = _determine_zone_type(kv)
        except ValueError:
            # A legacy header F=FEPOINT with no ET reports as unknown
            zones.append(_DatZoneInfo(zone_title, ZoneType.ORDERED, None, None))
            continue

        num_nodes: int | None
        num_elements: int | None
        if zone_type == ZoneType.ORDERED:
            if "I" not in kv and "J" not in kv and "K" not in kv:
                # Point count only knowable by reading data -> report unknown
                num_nodes = None
                num_elements = None
            else:
                zi = int(kv.get("I", "1") or "1")
                zj = int(kv.get("J", "1") or "1")
                zk = int(kv.get("K", "1") or "1")
                num_nodes = zi * zj * zk
                num_elements = max(zi - 1, 1) * max(zj - 1, 1) * max(zk - 1, 1)
        else:
            # FE and poly zones always state counts directly.
            num_nodes = int(kv.get("NODES", kv.get("N", "0")) or "0")
            num_elements = int(kv.get("ELEMENTS", kv.get("E", "0")) or "0")

        zones.append(_DatZoneInfo(zone_title, zone_type, num_nodes, num_elements))

    return _DatMetadata(title, file_type, variable_names, zones)


def _face_map_of(zone: TecplotPolyZoneReader) -> dict[str, npt.NDArray[np.int64]]:
    """Return the face-map arrays of an already parsed poly zone."""
    face_map = {
        "face_nodes": zone.face_nodes,
        "face_left_elements": zone.face_left_elements,
        "face_right_elements": zone.face_right_elements,
    }
    if zone.zone_type is ZoneType.FEPOLYHEDRON:
        face_map["face_node_counts"] = zone.face_node_counts
    if zone.num_boundary_faces:
        face_map["boundary_connection_counts"] = zone.boundary_connection_counts
        face_map["boundary_connection_elements"] = zone.boundary_connection_elements
        face_map["boundary_connection_zones"] = zone.boundary_connection_zones
    return face_map


class TecplotDatReader(TecplotReader):
    """Reader for Tecplot ASCII DAT files.

    Opening reads the headers and the byte range of every numeric block; values are
    parsed from their range when read. Holds no open file handle between accesses,
    :meth:`close` only drops the cached POINT section, same as PLT.

    Args:
        path: Path to the ``.dat`` file.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: On unsupported format features.
    """

    __slots__ = (
        "_path",
        "_title",
        "_file_type",
        "_variable_names",
        "_zones",
        "_zone_list",
        "_dataset_auxdata_raw",
        "_dataset_auxdata",
        "_var_auxdata_raw",
        "_deferred_var_aux_lines",
        "_point_cache",
    )

    def __init__(self, path: str) -> None:
        self._path: str = str(path)
        self._title: str = ""
        self._file_type: FileType = FileType.FULL
        self._variable_names: list[str] = []
        self._zones: list[TecplotZoneReader] = []
        self._zone_list: ZoneList[TecplotZoneReader] | None = None
        # Accumulated as plain dicts during parsing (aux lines can appear anywhere in
        # the file, interleaved with zones), wrapped into an immutable
        # TecplotDatAuxDataReader lazily, only once fully parsed.
        self._dataset_auxdata_raw: dict[str, str] = {}
        self._dataset_auxdata: TecplotAuxDataReader | None = None
        # 0-based, one dict per variable; populated once num_vars is known, see
        # _parse().
        self._var_auxdata_raw: list[dict[str, str]] = []
        # Raw VARAUXDATA lines seen before the first zone, buffered by
        # _parse_file_header() and applied once _var_auxdata_raw is allocated with the
        # correct length (num_vars isn't known until the header finishes parsing).
        self._deferred_var_aux_lines: list[str] = []
        # The last POINT-packed section parsed, by byte range, for its other columns
        self._point_cache: tuple[_Range, npt.NDArray[np.float64]] | None = None
        self._parse()

    @property
    def path(self) -> str:
        """Source file path."""
        return self._path

    @property
    def file_type(self) -> FileType:
        """Return :class:`FileType` enum for this file."""
        return self._file_type

    @property
    def title(self) -> str:
        """Return the dataset title string."""
        return self._title

    @property
    def num_vars(self) -> int:
        """Return the number of variables in the dataset."""
        return len(self._variable_names)

    @property
    def variable_names(self) -> list[str]:
        """Return the ordered list of variable name strings."""
        return list(self._variable_names)

    @property
    def num_zones(self) -> int:
        """Return the number of zones in the file."""
        return len(self._zones)

    @property
    def zones(self) -> ZoneList[TecplotZoneReader]:
        """Zones in this file, by index or slice."""
        if self._zone_list is None:
            self._zone_list = ZoneList(self._zones)
        return self._zone_list

    @property
    def auxdata(self) -> TecplotAuxDataReader:
        """Return the dataset-level auxiliary data."""
        if self._dataset_auxdata is None:
            self._dataset_auxdata = TecplotDatAuxDataReader(self._dataset_auxdata_raw)
        return self._dataset_auxdata

    def _var_auxdata_at(self, var_index: int) -> TecplotAuxDataReader:
        return TecplotDatAuxDataReader(self._var_auxdata_raw[var_index])

    def close(self) -> None:
        """Drop the cached POINT section; the file is not held open."""
        self._point_cache = None

    # -- values ------------------------------------------------------------------------

    def _parse_range(
        self,
        rng: _Range,
        dtype: npt.DTypeLike,
        parse: type[np.generic] = np.float64,
    ) -> npt.NDArray[Any]:
        """Parse the numbers in *rng* of the file into an array of *dtype*.

        Returns:
            NDArray: ``rng.count`` values.
        """
        with open(self._path, "rb") as fh:
            return _read_range(fh, rng, dtype, parse)

    def _point_column(
        self, rng: _Range, num_columns: int, column: int, dtype: npt.DTypeLike
    ) -> npt.NDArray[Any]:
        """Return one variable of a POINT-packed section, parsing it once for all.

        Returns:
            NDArray: The column as a contiguous array of *dtype*.
        """
        cached = self._point_cache
        if cached is None or cached[0] != rng:
            matrix = self._parse_range(rng, np.float64).reshape(-1, num_columns)
            self._point_cache = cached = (rng, matrix)
        return np.ascontiguousarray(cached[1][:, column], dtype=dtype)

    def _node_map_loader(
        self, rng: _Range, num_cells: int, nodes_per_cell: int
    ) -> Callable[[], npt.NDArray[np.int64]]:
        """Return what parses a node map block into 0-based ``(cells, nodes)``."""

        def load() -> npt.NDArray[np.int64]:
            node_map = self._parse_range(rng, np.int64, np.int64)
            node_map -= 1
            return node_map.reshape(num_cells, nodes_per_cell)

        return load

    # -- parser ------------------------------------------------------------------------

    def _parse(self) -> None:
        """Read and parse the entire DAT file.

        Example:
            >>> self._parse()
        """
        with open(self._path, "rb") as fh:
            self._parse_tokens(_FileBuffer(fh))

    def _parse_tokens(self, tokens: _FileBuffer) -> None:
        """Parse the file header and every zone from *tokens*."""
        self._parse_file_header(tokens)

        # Build per-variable aux data slots now that num_vars is known.
        self._var_auxdata_raw = [{} for _ in range(self.num_vars)]

        # Now that _var_auxdata exists, apply any VARAUXDATA lines that appeared before
        # the first zone
        for raw in self._deferred_var_aux_lines:
            _apply_varauxdata(raw, self._var_auxdata_raw)
        self._deferred_var_aux_lines.clear()

        while tokens.has_more():
            line = tokens.peek_stripped()
            if not line:
                tokens.next_stripped()
                continue
            upper = line.upper()
            if upper.lstrip().split("=")[0].split()[0] == "ZONE":
                self._parse_zone(tokens)
            elif upper.startswith("DATASETAUXDATA"):
                raw = tokens.next_stripped()
                name, value = _parse_auxdata_line(raw)
                if name:
                    self._dataset_auxdata_raw[name] = value
            elif upper.startswith("VARAUXDATA"):
                raw = tokens.next_stripped()
                _apply_varauxdata(raw, self._var_auxdata_raw)
            else:
                tokens.next_stripped()  # skip unrecognised lines

    def _parse_file_header(self, tokens: _FileBuffer) -> None:
        """Parse TITLE, FILETYPE, VARIABLES, and dataset-level aux data.

        Stops (without consuming) when a ZONE keyword is seen.

        Example:
            >>> self._parse_file_header(tokens)
        """
        while tokens.has_more():
            line = tokens.peek_stripped()
            upper_key = (
                line.split("=")[0].strip().upper()
                if "=" in line
                else line.strip().upper()
            )

            if upper_key.startswith("ZONE"):
                break

            tokens.next_stripped()  # consume

            if upper_key == "TITLE":
                rhs = line.split("=", 1)[1].strip() if "=" in line else ""
                self._title = _unquote(rhs)

            elif upper_key == "FILETYPE":
                rhs = line.split("=", 1)[1].strip() if "=" in line else ""
                self._file_type = _STR_TO_FILETYPE.get(
                    rhs.strip().lower(), FileType.FULL
                )

            elif upper_key == "VARIABLES":
                # Names may be on the same line or on subsequent quoted lines.
                rhs = line.split("=", 1)[1].strip() if "=" in line else ""
                names = _extract_quoted_strings(rhs)

                while tokens.has_more():
                    nxt = tokens.peek_stripped()
                    if not nxt:
                        tokens.next_stripped()
                        continue
                    nxt_upper = nxt.lstrip().upper()
                    # A continuation line is a bare quoted string with no '=' keyword.
                    if nxt.lstrip().startswith('"'):
                        more = _extract_quoted_strings(tokens.next_stripped())
                        names.extend(more)
                    elif (
                        "=" not in nxt.split("#")[0]
                        and not nxt_upper.startswith("ZONE")
                        and not nxt_upper.startswith("DATASETAUXDATA")
                        and not nxt_upper.startswith("VARAUXDATA")
                    ):
                        # Non-quoted, non-keyword line — could be a bare name, skip.
                        tokens.next_stripped()
                    else:
                        break

                self._variable_names = names

            elif upper_key.startswith("DATASETAUXDATA"):
                name, value = _parse_auxdata_line(line)
                if name:
                    self._dataset_auxdata_raw[name] = value

            elif upper_key.startswith("VARAUXDATA"):
                # Can't process this without num_vars, and therefore _var_auxdata, isn't
                # known until this header finishes parsing. Buffer the raw line;
                # _parse() applies these once _var_auxdata is allocated.
                self._deferred_var_aux_lines.append(line)

    @staticmethod
    def _infer_ordered_point_count(tokens: _FileBuffer, active_count: int) -> int:
        """Infer an ordered zone's point count when I/J/K are all omitted.

        Some legacy exporters write a bare ``ZONE F=POINT`` header with no dimensions at
        all, relying on the reader to count data rows itself.  Peeks ahead (never
        consuming) counting numeric tokens up to the next zone/keyword boundary or end
        of file, using the same boundary rule :meth:`_parse_zone` already uses to know
        where a header ends and data begins, then restores the original position so the
        real read (later, driven by the now-known count) starts from the same place.

        Args:
            tokens: Positioned at the first data line.
            active_count: Number of active (non-passive, non-shared) variables in
                dataset order; each data row has exactly this many values.

        Returns:
            The inferred point count.

        Raises:
            ValueError: If the total token count isn't evenly divisible by
                *active_count*, a malformed or truncated data block.

        Example:
            >>> n = TecplotDatReader._infer_ordered_point_count(tokens, 3)
        """
        marker = tokens.position()
        total = 0
        while tokens.has_more():
            line = tokens.peek_stripped()
            if not line:
                tokens.next_stripped()
                continue
            upper = line.lstrip().upper()
            if upper.split("=")[0].split()[0] == "ZONE":
                break
            if upper.startswith(("DATASETAUXDATA", "VARAUXDATA")):
                break
            total += len(tokens.next_stripped().split())
        tokens.seek(marker)

        if active_count <= 0 or total % active_count != 0:
            raise ValueError(
                "Could not infer point count for an ordered zone with no "
                f"I/J/K: found {total} values, not evenly divisible by "
                f"{active_count} active variables."
            )
        return total // active_count

    def _parse_zone(self, tokens: _FileBuffer) -> None:
        """Parse one ZONE block (header + data blocks + connectivity).

        Raises:
            ValueError: If the data packing is unsupported, a poly zone is not BLOCK
                packed, or ``DT=`` does not give one type per variable.

        Example:
            >>> self._parse_zone(tokens)
        """
        # -- Collect header lines ------------------------------------------------------

        header_lines = _collect_zone_header_lines(tokens)

        header_text = " ".join(header_lines)

        # Strip the leading ZONE keyword from the header text.
        m_zone = re.match(r"(?i)^ZONE\s*", header_text)
        if m_zone:
            header_text = header_text[m_zone.end() :]

        # -- Parse header key=value pairs ----------------------------------------------

        kv = _kv_split(header_text)

        zone_title = _unquote(kv.get("T", ""))
        strand_id = int(kv.get("STRANDID", "0") or "0")
        solution_time = float(kv.get("SOLUTIONTIME", "0.0") or "0.0")

        # -- Determine zone type and data packing --------------------------------------
        #
        # See _determine_zone_type for the modern/legacy keyword rules this shares with
        # the metadata-only scanner (peek_dat_metadata).
        legacy_packing: DataPacking | None = None
        if "F" in kv:
            _, legacy_packing = _parse_legacy_format(kv["F"])

        zone_type = _determine_zone_type(kv)

        # Passive/shared variables are parsed here (ahead of var_locs/var_types below,
        # which don't need this ordering) because the point-count inference just below
        # needs active_count first.
        passive_set: set[int] = set()
        if "PASSIVEVARLIST" in kv:
            passive_set = set(_parse_index_list(kv["PASSIVEVARLIST"]))

        share_map: dict[int, int] = {}
        if "VARSHARELIST" in kv:
            share_map = _parse_varsharelist(kv["VARSHARELIST"])

        if zone_type == ZoneType.ORDERED:
            if "I" not in kv and "J" not in kv and "K" not in kv:
                # Infer point count
                active_count = self.num_vars - len(passive_set) - len(share_map)
                num_nodes = self._infer_ordered_point_count(tokens, active_count)
                I = num_nodes  # noqa E741
                J = K = 1  # noqa: N806
            else:
                I = int(kv.get("I", "1") or "1")  # noqa: E741 N806
                J = int(kv.get("J", "1") or "1")  # noqa: N806
                K = int(kv.get("K", "1") or "1")  # noqa: N806
                num_nodes = I * J * K
            num_cells = max(I - 1, 1) * max(J - 1, 1) * max(K - 1, 1)
        else:
            # FE zones accept both the modern (NODES/ELEMENTS) and legacy (N/E)
            # spellings for the node and element counts.
            num_nodes = int(kv.get("NODES", kv.get("N", "0")) or "0")
            num_cells = int(kv.get("ELEMENTS", kv.get("E", "0")) or "0")
            I, J, K = num_nodes, num_cells, 0  # noqa E741
        num_faces = int(kv.get("FACES", "0") or "0")
        total_face_nodes = int(kv.get("TOTALNUMFACENODES", "0") or "0")
        num_boundary_faces = int(kv.get("NUMCONNECTEDBOUNDARYFACES", "0") or "0")
        num_boundary_connections = int(
            kv.get("TOTALNUMBOUNDARYCONNECTIONS", "0") or "0"
        )

        # Variable locations (0-based index → ValueLocation)
        var_locs: dict[int, ValueLocation] = {}
        if "VARLOCATION" in kv:
            var_locs = _parse_varlocation(kv["VARLOCATION"])

        # Packing: DATAPACKING wins, then legacy F. Without either, a header with
        # ZONETYPE is of the modern format, BLOCK by default, and so is one with a
        # cell-centered variable, which Tecplot writes only in BLOCK; any other is
        # of the legacy format, POINT by default, as Tecplot 360 reads a bare
        # ZONE T="..." or one with I= only.
        if "DATAPACKING" in kv:
            packing_raw = kv["DATAPACKING"].strip().lower()
            packing = _STR_TO_DATAPACKING.get(packing_raw)
            if packing is None:
                raise ValueError(
                    f"DATAPACKING={packing_raw!r} is not supported; "
                    "only BLOCK and POINT are implemented in the ASCII reader."
                )
        elif legacy_packing is not None:
            packing = legacy_packing
        elif "ZONETYPE" in kv or ValueLocation.CELL_CENTERED in var_locs.values():
            packing = DataPacking.BLOCK
        else:
            packing = DataPacking.POINT

        # Tecplot refuses POINT for face-based zones, so match it.
        if zone_type in _FE_POLY and packing != DataPacking.BLOCK:
            raise ValueError(
                "Polygon and polyhedron zones must use BLOCK data packing."
            )

        # Face-neighbor connections (finite-element zones only; ordered zones
        # don't need them, adjacency is already implicit in the I/J/K
        # structure). FACENEIGHBORCONNECTIONS is authoritative for how many
        # values to expect; FEFACENEIGHBORSCOMPLETE says whether that's the
        # entire adjacency picture or a supplement to Tecplot's own
        # auto-detection, read below for face_neighbors_complete.
        declared_face_connections = 0
        face_neighbor_mode: FaceNeighborMode | None = None
        face_neighbors_complete: bool | None = None
        if zone_type != ZoneType.ORDERED and "FACENEIGHBORCONNECTIONS" in kv:
            declared_face_connections = int(kv["FACENEIGHBORCONNECTIONS"] or "0")
            if declared_face_connections > 0:
                mode_raw = kv.get("FACENEIGHBORMODE", "LOCALONETOONE").strip().lower()
                face_neighbor_mode = _STR_TO_FACENEIGHBORMODE.get(
                    mode_raw, FaceNeighborMode.LOCAL_ONE_TO_ONE
                )
                if "FEFACENEIGHBORSCOMPLETE" in kv:
                    complete_raw = kv["FEFACENEIGHBORSCOMPLETE"].strip().upper()
                    face_neighbors_complete = complete_raw == "YES"

        # Per-variable data types. Tecplot default when DT= is omitted is SINGLE for
        # every variable.
        if "DT" in kv:
            var_types = _parse_dt(kv["DT"])
            if len(var_types) != len(self._variable_names):
                raise ValueError(
                    f"DT={kv['DT']!r} declares {len(var_types)} data types, but "
                    f"the dataset has {len(self._variable_names)} variables."
                )
        else:
            var_types = [DataType.FLOAT] * len(self._variable_names)

        # Connectivity sharing
        con_share_zone = int(kv.get("CONNECTIVITYSHAREZONE", "0") or "0")

        # Zone-level aux data (AUXDATA key="value" lines inside the header)
        zone_aux: dict[str, str] = {}
        for m in re.finditer(
            r"(?i)AUXDATA\s+(\S+)\s*=\s*(\"[^\"]*\"|[^\s,\"]+)", header_text
        ):
            zone_aux[m.group(1)] = _unquote(m.group(2))

        # -- Read variable data blocks -------------------------------------------------

        if packing == DataPacking.POINT:
            var_arrays = self._read_point_var_data(
                tokens,
                self.num_vars,
                num_nodes,
                num_cells,
                var_locs,
                passive_set,
                share_map,
                var_types,
            )
        else:
            var_arrays = self._read_block_var_data(
                tokens,
                self.num_vars,
                num_nodes,
                num_cells,
                var_locs,
                passive_set,
                share_map,
                var_types,
            )

        # -- Read connectivity (FE zones only) -----------------------------------------

        node_map: _Loader | None = None
        face_map: dict[str, npt.NDArray[np.int64]] = {}

        if zone_type in _FE_POLY:
            if con_share_zone and self._zones:
                source_zone = self._zones[con_share_zone - 1]
                if isinstance(source_zone, TecplotPolyZoneReader):
                    face_map = _face_map_of(source_zone)
                    num_faces = source_zone.num_faces
                    num_boundary_faces = source_zone.num_boundary_faces
                    num_boundary_connections = source_zone.num_boundary_connections
            else:
                face_map = self._read_poly_face_map(
                    tokens,
                    zone_type,
                    num_faces,
                    total_face_nodes,
                    num_boundary_faces,
                    num_boundary_connections,
                )
        elif zone_type != ZoneType.ORDERED:
            if con_share_zone and self._zones:
                source_zone = self._zones[con_share_zone - 1]
                if isinstance(source_zone, TecplotFEZoneReader):
                    # Read through the source zone, so both hold the same array
                    node_map = partial(getattr, source_zone, "node_map")
                # else: malformed file referencing a non-FE zone for shared
                # connectivity; leave node_map as None rather than crashing on an
                # otherwise-recoverable read.
            else:
                nodes_per_cell = _NODES_PER_ELEM[zone_type]
                block = self._block(tokens, num_cells * nodes_per_cell, np.int64)
                # Node numbers are 1-based in ASCII; convert to 0-based indices
                # that point directly into the corresponding coordinate array.
                if isinstance(block, _Range):
                    node_map = self._node_map_loader(block, num_cells, nodes_per_cell)
                else:
                    node_map = block.reshape(num_cells, nodes_per_cell) - 1

        # -- Read face-neighbor connections (FE zones only, if declared) ---------------
        #
        # Immediately follows connectivity in the file. Values are 1-based in ASCII;
        # cell references, remote-zone references, and the face ordinal are all
        # converted to 0-based below.

        face_connections: _Loader | None = None
        one_to_one = (
            FaceNeighborMode.LOCAL_ONE_TO_ONE,
            FaceNeighborMode.GLOBAL_ONE_TO_ONE,
        )
        if face_neighbor_mode in one_to_one:
            values_per = (
                3 if face_neighbor_mode is FaceNeighborMode.LOCAL_ONE_TO_ONE else 4
            )
            block = self._block(
                tokens, declared_face_connections * values_per, np.int64
            )
            mode = face_neighbor_mode

            def connections(
                block: _Range | npt.NDArray = block,
            ) -> npt.NDArray[np.int64]:
                raw = (
                    self._parse_range(block, np.int64, np.int64)
                    if isinstance(block, _Range)
                    else block
                )
                return convert_face_connections_to_zero_based(raw, mode)

            face_connections = (
                connections if isinstance(block, _Range) else connections()
            )
        elif face_neighbor_mode is not None:
            # "Many" modes: ragged, each record's own 4th value (nz) gives the
            # count of additional neighbor references that follow it.
            is_global = face_neighbor_mode is FaceNeighborMode.GLOBAL_ONE_TO_MANY
            pieces: list[npt.NDArray] = []
            for _ in range(declared_face_connections):
                header = self._read_int_block(tokens, 4)
                nz = int(header[3])
                rest_count = 2 * nz if is_global else nz
                rest = self._read_int_block(tokens, rest_count)
                pieces.append(header)
                pieces.append(rest)
            face_connections = convert_face_connections_to_zero_based(
                np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64),
                face_neighbor_mode,
            )

        # -- Build ReadVariable and ReadZone objects -----------------------------------

        # Ordered zones give each variable array as (I, J, K) for nodal variables or
        # (I-1, J-1, K-1) for cell-centered so that zone dimensions can be inferred
        # from array shape downstream.
        def _shape(loc: ValueLocation) -> tuple[int, ...] | None:
            if zone_type != ZoneType.ORDERED:
                return None
            if loc == ValueLocation.CELL_CENTERED:
                return (max(I - 1, 1), max(J - 1, 1), max(K - 1, 1))
            return (I, J, K)

        # Resolve variable data shared from an earlier zone (VARSHARELIST). Sharing is
        # only valid against a zone that has already been parsed (DAT files reference
        # zones by position, forward-only); an out-of-range reference is left as
        # ``None`` rather than raising, since malformed input shouldn't crash a read
        # that's otherwise recoverable.
        var_data: list[npt.NDArray[Any] | _Lazy | TecplotVariableReader | None] = list(
            var_arrays
        )
        for var_idx, src_zone_1based in share_map.items():
            if 1 <= src_zone_1based <= len(self._zones):
                source = self._zones[src_zone_1based - 1].variables[var_idx]
                if isinstance(source, TecplotDatVariableReader):
                    source._keep()
                var_data[var_idx] = source

        # This zone's own 0-based index
        zone_index = len(self._zones)

        read_vars: list[TecplotVariableReader] = [
            TecplotDatVariableReader(
                zone_index=zone_index,
                var_index=idx,
                name=name,
                data=var_data[idx],
                value_location=var_locs.get(idx, ValueLocation.NODAL),
                is_passive=(idx in passive_set),
                shared_zone=(share_map[idx] - 1 if idx in share_map else None),
                shape=_shape(var_locs.get(idx, ValueLocation.NODAL)),
            )
            for idx, name in enumerate(self._variable_names)
        ]

        if zone_type in _FE_POLY:
            self._zones.append(
                TecplotDatPolyZoneReader(
                    zone_index=zone_index,
                    title=zone_title,
                    zone_type=zone_type,
                    num_nodes=num_nodes,
                    num_elements=num_cells,
                    num_faces=num_faces,
                    num_boundary_faces=num_boundary_faces,
                    num_boundary_connections=num_boundary_connections,
                    solution_time=solution_time,
                    strand_id=strand_id,
                    variables=read_vars,
                    auxdata=zone_aux,
                    face_map=face_map,
                    datapacking=packing,
                    shared_connectivity=(con_share_zone - 1)
                    if con_share_zone
                    else None,
                )
            )
            return

        self._zones.append(
            self._build_zone(
                zone_index=zone_index,
                title=zone_title,
                zone_type=zone_type,
                I=I,
                J=J,
                K=K,
                solution_time=solution_time,
                strand_id=strand_id,
                variables=read_vars,
                auxdata=zone_aux,
                node_map=node_map,
                datapacking=packing,
                shared_connectivity=(con_share_zone - 1) if con_share_zone else None,
                face_neighbor_mode=face_neighbor_mode,
                num_face_connections=declared_face_connections or None,
                face_connections=face_connections,
                face_neighbors_complete=face_neighbors_complete,
            )
        )

    @staticmethod
    def _build_zone(
        zone_index: int,
        title: str,
        zone_type: ZoneType,
        I: int,  # noqa: E741 N803
        J: int,  # noqa: N803
        K: int,  # noqa: N803
        solution_time: float,
        strand_id: int,
        variables: list[TecplotVariableReader],
        auxdata: dict[str, str],
        node_map: _Loader | None,
        datapacking: DataPacking,
        shared_connectivity: int | None,
        face_neighbor_mode: FaceNeighborMode | None = None,
        num_face_connections: int | None = None,
        face_connections: _Loader | None = None,
        face_neighbors_complete: bool | None = None,
    ) -> TecplotZoneReader:
        """Construct the right concrete zone reader for one parsed zone.

        Returns:
            TecplotZoneReader: The reader class that matches *zone_type*.
        """
        if zone_type == ZoneType.ORDERED:
            return TecplotDatOrderedZoneReader(
                zone_index=zone_index,
                title=title,
                I=I,
                J=J,
                K=K,
                solution_time=solution_time,
                strand_id=strand_id,
                variables=variables,
                auxdata=auxdata,
                datapacking=datapacking,
            )
        return TecplotDatFEZoneReader(
            zone_index=zone_index,
            title=title,
            zone_type=zone_type,
            num_nodes=I,
            num_elements=J,
            solution_time=solution_time,
            strand_id=strand_id,
            variables=variables,
            auxdata=auxdata,
            node_map=node_map,
            datapacking=datapacking,
            shared_connectivity=shared_connectivity,
            face_neighbor_mode=face_neighbor_mode,
            num_face_connections=num_face_connections,
            face_connections=face_connections,
            face_neighbors_complete=face_neighbors_complete,
        )

    def _read_poly_face_map(
        self,
        tokens: _FileBuffer,
        zone_type: ZoneType,
        num_faces: int,
        total_face_nodes: int,
        num_boundary_faces: int,
        num_boundary_connections: int,
    ) -> dict[str, npt.NDArray[np.int64]]:
        """Read the integer face-map sections that follow a poly zone's variables.

        The sections are introduced by ``#`` comments, which are skipped. All indices
        are 1-based in ASCII (0 for no element, ``-k`` for the k-th boundary face), so
        every array is shifted down by one to the public convention.

        Returns:
            dict: Face map arrays by name, with 0-based indices.

        Raises:
            ValueError: If a section is shorter than the header declares.
        """

        def section(name: str, count: int, shift: int = 0) -> npt.NDArray[np.int64]:
            tokens.skip_blank()
            arr = self._read_int_block(tokens, count)
            if arr.size != count:
                raise ValueError(
                    f"Poly zone section '{name}' has {arr.size} values, expected "
                    f"{count}."
                )
            return arr - shift if shift else arr

        face_map: dict[str, npt.NDArray[np.int64]] = {}
        if zone_type is ZoneType.FEPOLYHEDRON:
            counts = section("node count per face", num_faces)
            if int(counts.sum()) != total_face_nodes:
                raise ValueError(
                    f"Poly zone node counts sum to {int(counts.sum())}, but "
                    f"TotalNumFaceNodes is {total_face_nodes}."
                )
            face_map["face_node_counts"] = counts
            face_map["face_nodes"] = section("face nodes", total_face_nodes, 1)
        else:
            face_map["face_nodes"] = section("face nodes", 2 * num_faces, 1)
        face_map["face_left_elements"] = section("left elements", num_faces, 1)
        face_map["face_right_elements"] = section("right elements", num_faces, 1)
        if num_boundary_faces:
            face_map["boundary_connection_counts"] = section(
                "boundary connection counts", num_boundary_faces
            )
            face_map["boundary_connection_elements"] = section(
                "boundary connection elements", num_boundary_connections, 1
            )
            face_map["boundary_connection_zones"] = section(
                "boundary connection zones", num_boundary_connections, 1
            )
        return face_map

    # -- Block readers -----------------------------------------------------------------

    @staticmethod
    def _block(
        tokens: _FileBuffer, n_values: int, parse: type[np.generic]
    ) -> _Range | npt.NDArray:
        """Locate the next *n_values* numbers, or parse them now if they are not plain.

        A block of plain numbers is only located, by :meth:`_FileBuffer.skip_values`,
        and parsed when its values are read. Anything else (a comment or a keyword
        inside the block, a block that ends early) goes to the tolerant line parser,
        which reads what it can now.

        Returns:
            _Range | NDArray: The byte range, or the values read, possibly fewer than
                *n_values* if the block ends early.
        """
        start = tokens.position()
        if tokens.skip_values(n_values) is not None:
            return _Range(start, tokens.position(), n_values)
        tokens.seek(start)
        if parse is np.float64:
            return TecplotDatReader._read_float_block_slow(tokens, n_values)
        return TecplotDatReader._read_int_block_slow(tokens, n_values)

    def _float_data(
        self, tokens: _FileBuffer, n_values: int, dtype: np.dtype[Any]
    ) -> npt.NDArray[Any] | _Lazy:
        """Locate one variable block, parsed as *dtype* when read.

        Returns:
            NDArray | _Lazy: The values, or what reads them.
        """
        if n_values <= 0:
            return np.empty(0, dtype=dtype)
        block = self._block(tokens, n_values, np.float64)
        if isinstance(block, _Range):
            return _Lazy(partial(self._parse_range, block, dtype), n_values, dtype)
        return block.astype(dtype)

    def _read_int_block(self, tokens: _FileBuffer, n_values: int) -> npt.NDArray:
        """Read exactly *n_values* integers from *tokens* into an int64 array now.

        Returns:
            NDArray: Int64 array of *n_values* values, or fewer if the data block ends
                early.

        Examples:
            >>> arr = self._read_int_block(tokens, 24)
        """
        if n_values <= 0:
            return np.empty(0, dtype=np.int64)
        block = self._block(tokens, n_values, np.int64)
        if isinstance(block, _Range):
            return tokens.read_values(block, np.int64)
        return block

    @staticmethod
    def _read_float_block_slow(tokens: _FileBuffer, n_values: int) -> npt.NDArray:
        """Tolerant, line-by-line parser for a float block that is not plain numbers.

        Reads one stripped line at a time, converting tokens one at a time and silently
        skipping any that aren't valid floats, stopping at a block boundary (see
        :func:`_is_float_block_boundary`) even if *n_values* hasn't been reached
        yet. Slow by design, but guarantees a result either way.

        Returns:
            NDArray: Float64 array of up to *n_values* values.

        Example:
            >>> arr = TecplotDatReader._read_float_block_slow(tokens, 100)

        """
        values: list[float] = []
        while len(values) < n_values and tokens.has_more():
            nxt = tokens.peek_stripped()
            if _is_float_block_boundary(nxt):
                break
            line = tokens.next_stripped()
            for tok in line.split():
                try:
                    values.append(float(tok))
                    if len(values) == n_values:
                        break
                except ValueError:
                    pass
        return np.array(values[:n_values], dtype=np.float64)

    def _read_block_var_data(
        self,
        tokens: _FileBuffer,
        num_vars: int,
        num_nodes: int,
        num_cells: int,
        var_locs: dict[int, ValueLocation],
        passive_set: set[int],
        share_map: dict[int, int],
        var_types: list[DataType],
    ) -> list[npt.NDArray | _Lazy | None]:
        """Locate ``DATAPACKING=BLOCK`` variable data for one zone.

        One contiguous block of values per active variable, in dataset variable order.
        Each is parsed as text when read, then cast to the variable's declared dtype
        (from ``DT=``, or the spec's documented SINGLE default).

        Returns:
            list: One entry per variable, ``None`` for passive and shared variables.

        Note:
            Passive and shared variables contribute a ``None`` placeholder to the
            returned list. The caller resolves shared variables against the zones parsed
            so far afterward.
        """
        var_arrays: list[npt.NDArray | _Lazy | None] = [None] * num_vars
        for var_idx in range(num_vars):
            if var_idx in passive_set or var_idx in share_map:
                continue  # no data block for passive/shared variables
            loc = var_locs.get(var_idx, ValueLocation.NODAL)
            n_vals = num_cells if loc == ValueLocation.CELL_CENTERED else num_nodes
            dtype = np.dtype(_DT_TO_DTYPE[var_types[var_idx]])
            var_arrays[var_idx] = self._float_data(tokens, n_vals, dtype)
        return var_arrays

    def _read_point_var_data(
        self,
        tokens: _FileBuffer,
        num_vars: int,
        num_nodes: int,
        num_cells: int,
        var_locs: dict[int, ValueLocation],
        passive_set: set[int],
        share_map: dict[int, int],
        var_types: list[DataType],
    ) -> list[npt.NDArray | _Lazy | None]:
        """Locate ``DATAPACKING=POINT`` variable data for one zone.

        The spec writes two interleaved sections:

            * **Nodal section** — ``num_nodes`` rows, one per node. Each row contains
              the values of all active nodal variables in dataset order.
            * **Cell-centered section** — ``num_cells`` rows, one per element. Each row
              contains the values of all active CC variables in dataset order.

        When all variables are nodal the cell-centered section is empty and is skipped
        automatically. Passive and shared variables are excluded from both sections and
        contribute a ``None`` placeholder to the returned list. A section is parsed
        once when one of its variables is read and kept for the others, see
        :meth:`_point_column`; each column is cast to its variable's declared dtype.

        Returns:
            list: One entry per variable, ``None`` for passive and shared variables.

        See Also:
            :meth:`_read_block_var_data`
        """
        var_arrays: list[npt.NDArray | _Lazy | None] = [None] * num_vars
        sections = (
            (ValueLocation.NODAL, num_nodes),
            (ValueLocation.CELL_CENTERED, num_cells),
        )
        for location, rows in sections:
            # Active variable indices of this section, preserving dataset order.
            active = [
                i
                for i in range(num_vars)
                if i not in passive_set
                and i not in share_map
                and var_locs.get(i, ValueLocation.NODAL) == location
            ]
            if not active or rows <= 0:
                continue
            block = self._block(tokens, rows * len(active), np.float64)
            for col, var_idx in enumerate(active):
                dtype = np.dtype(_DT_TO_DTYPE[var_types[var_idx]])
                if isinstance(block, _Range):
                    load = partial(self._point_column, block, len(active), col, dtype)
                    var_arrays[var_idx] = _Lazy(load, rows, dtype)
                else:
                    # Row-major: flat[row * n_active + col] = value for that variable.
                    matrix = block.reshape(rows, len(active))
                    var_arrays[var_idx] = np.ascontiguousarray(
                        matrix[:, col], dtype=dtype
                    )
        return var_arrays

    @staticmethod
    def _read_int_block_slow(tokens: _FileBuffer, n_values: int) -> npt.NDArray:
        """Tolerant, line-by-line parser for an int block that is not plain numbers.

        Returns:
            NDArray: Int64 array of up to *n_values* values.

        Example:
            >>> arr = TecplotDatReader._read_int_block_slow(tokens, 24)
        """
        values: list[int] = []
        while len(values) < n_values and tokens.has_more():
            nxt = tokens.peek_stripped()
            if _is_int_block_boundary(nxt):
                break
            line = tokens.next_stripped()
            for tok in line.split():
                try:
                    values.append(int(tok))
                    if len(values) == n_values:
                        break
                except ValueError:
                    pass
        return np.array(values[:n_values], dtype=np.int64)
