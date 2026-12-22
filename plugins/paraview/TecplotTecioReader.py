"""ParaView reader plugin for Tecplot 360 data files, built on ``tecio``.

This plugin closes three gaps in ParaView's built-in Tecplot reader: it cannot read
``.szplt``, it errors out on some ASCII zone header fields, and does not read auxiliary
data as VTK :class:`~vtkmodules.vtkCommonDataModel. vtkFieldData`. The zones of each
time step are read into a :class:`tecio.Dataset`, which joins a GRID file with its
SOLUTION files and resolves the grid and vector variables a file names.

Output structure
    Each time step is read into one ``vtkMultiBlockDataSet``, one block per zone, named
    after the zone's title (or ``"Zone <n>"`` if untitled):

    * ``ORDERED`` zones become ``vtkStructuredGrid`` blocks.
    * Classic finite-element zones (line, triangle, quadrilateral, tetrahedron, brick)
      become ``vtkUnstructuredGrid`` blocks.
    * ``FEMIXED`` zones become ``vtkUnstructuredGrid`` blocks with the cells of every
      section, in section order: lines, triangles, quadrilaterals, tetrahedra,
      pyramids, wedges (Tecplot prisms) and hexahedra.
    * ``FEPOLYGON`` zones become ``vtkUnstructuredGrid`` blocks of ``VTK_POLYGON``
      cells, and ``FEPOLYHEDRON`` zones become blocks of ``VTK_POLYHEDRON`` cells. The
      face-based connectivity is converted per element: polygon edges are chained into
      the element's node loop, and polyhedron faces are listed for each of the two
      elements that share them (reversed for the right element) so every face points
      out of its cell. Faces whose neighbor is another zone (boundary connections) are
      treated as plain boundary faces.
    * A zone whose aux data marks it a non-``Wall`` boundary (see "Zone visibility"
      below) still becomes a block, but its entry in the ``Zones`` property defaults
      to unchecked, matching Tecplot's own default display convention.

    Auxiliary data has no first-class equivalent in VTK, so it is mapped onto the
    nearest matching :class:`vtkFieldData`, each item as a one-element array named after
    the aux-data key -- numeric (int64/float64) when the value parses cleanly as a
    number, else a :class:`vtkStringArray`. Tecplot itself treats aux data as usable
    scalars in its own equations, and a numeric VTK array is the equivalent for
    ParaView: it works directly in the Python Calculator, Calculator filter, and
    numeric-oriented annotation filters, not just as inert display text.

    * Dataset-level aux data -> the root ``vtkMultiBlockDataSet``'s field data.
    * Variable-level aux data -> also the root field data, keyed ``"<variable
      name>::<aux key>"`` (there is no per-array metadata slot that ParaView's UI
      surfaces to users). The items that make a variable a vector or tensor
      component are left out, the arrays show them.
    * Zone-level aux data -> that zone's own block's field data.

Grids shared between zones
    The points and cells of a zone are converted to VTK once for the zone of the file
    that holds them, and every block that shares them, at this time step or a later
    one, uses the same VTK objects. A transient dataset whose grid does not move
    therefore holds one copy of it in ParaView. The arrays are still read at every
    time step.

Files
    ``FileName`` takes one file or a series of files, as ParaView groups them in its
    file dialog. The variables and zones of the first file fill the ``Arrays`` and
    ``Zones`` properties, the zone selection applying by zone number to every file.
    ``GridFileName`` names a GRID file whose grid the files (SOLUTION files) are read
    with, zone by zone.

Time
    The time steps are the solution times of the zones with a strand, across all files.
    A zone without a strand (``STRANDID`` 0) is shown at every time. When no zone of any
    file has a strand and there are several files, each file is one time step,
    numbered from 0.

Coordinates
    Tecplot data files do not always tag which variables are spatial coordinates (that
    is ordinarily a plot/frame setting, not a file-format concept), so this reader
    resolves each axis in priority order:

    1. The ``XArray``/``YArray``/``ZArray`` properties, if set to a real variable name.
    2. The grid the file names, the dataset aux data items ``Common.XVar``/``YVar``/
       ``ZVar`` (see :attr:`tecio.Dataset.grid`). A file that names a 2-D grid has
       all-zero Z, and steps 3 and 4 are skipped.
    3. A name match against some spelling of ``x``/``y``/``z`` (case-insensitively,
       e.g. ``"X"``, ``"x-coordinate"``).
    4. For X and Y only, positional fallback to the first and second dataset variables,
       since almost every Tecplot CFD file leads with its coordinates. Z has no
       positional fallback beyond the third variable and defaults to all-zero (2-D
       data) when nothing is found by steps 1-3.

Vectors and tensors
    Each vector and tensor of the file (:attr:`tecio.Dataset.vectors` and
    :attr:`~tecio.Dataset.tensors`, the variable aux data items ``VectorName``/
    ``VectorComponent`` and ``TensorName``/``TensorComponent``) becomes one
    multi-component array named after it, in place of the scalar arrays of its
    components. The component names of the array are the variable names, which the
    ``TecplotTecioWriter`` gives the variables again. A vector has 3 components and a
    tensor 6 (symmetric, in VTK's order XX, YY, ZZ, XY, YZ, XZ) or 9 (row by row); a
    2-D one is padded with zero components that have no name. The array is built when
    any of its components is checked in ``Arrays``; in a zone where a component is
    passive, or the components are at different locations, the components are given
    as scalar arrays instead.

Vector components
    If the file names ``u``/``v``/``w`` reference variables (the dataset aux data items
    ``Common.UVar``/``VVar``/``WVar``), or the ``UArray``/``VArray``/``WArray``
    properties are set, this reader assembles those component variables into one
    3-component array per zone so glyphs, streamlines, and vector-magnitude coloring
    work without a separate Calculator step, and makes it the active vectors. When the
    components are those of a vector of the file, that vector's array is used. Unlike
    coordinates, there's no name-based guessing here (solver vector naming varies too
    much to guess reliably), so nothing
    is built at all unless at least one of U/V/W actually resolves; a
    resolved-but-missing component (2-D flow, or passive in a particular zone) is
    treated as zero rather than blocking the other components. The array is named
    ``"Velocity"`` if the file says the vector is velocity
    (``Common.VectorVarsAreVelocity``), else ``"Momentum"``.

Options
    * ``Redimensionalize`` multiplies the variables a solver wrote nondimensional by
      the scale it gives for them, see :meth:`tecio.Dataset.redimensionalize`.
    * ``CellDataToPointData`` gives cell-centered variables as point data, the average
      of the cells around each point, see :meth:`tecio.Located.as_nodal`.
    * ``ReportValidation`` prints what :meth:`tecio.Dataset.validate` finds wrong with
      the data of each time step.

Zone visibility
    Tecplot sets default visiblilty for zones with auxdata that marks them a boundary
    that isn't a wall (``Common.IsBoundaryZone`` true and ``Common.BoundaryCondition``
    not ``"Wall"``).

Known limitations
    * A polygon element is assumed to have its left face neighbors on the left of each
      directed edge (counterclockwise). If an element's edges do not chain into one
      closed loop, the loop is rebuilt without relying on edge direction.
    * Boundary connections between zones, custom labels, geometry/text annotations,
      and Tecplot's classic-PLT auxiliary record types outside dataset/zone/variable
      aux data are not handled by ``tecio`` data readers.

Indexing
    ``tecio``'s Python API is 0-based, so zone titles that are missing fall back to
    ``"Zone <zone_index>"`` counting from 0, and the ``Zones`` property keys are
    ``"<zone_index>: <title>"``. File-level values that Tecplot defines as 1-based
    (the ``Common.XVar``/``YVar``/``ZVar``/``UVar``/``VVar``/``WVar`` aux items) are
    still read as 1-based variable numbers.

Requirements
    The ``tecio`` package must be importable from the same Python interpreter ParaView
    uses to run this plugin.
"""

from __future__ import annotations

import math
import os
import sys
import weakref
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from paraview.util.vtkAlgorithm import smdomain, smhint, smproperty, smproxy
from vtkmodules.util import numpy_support
from vtkmodules.util.vtkAlgorithm import VTKPythonAlgorithmBase
from vtkmodules.vtkCommonCore import (
    vtkDataArraySelection,
    vtkPoints,
    vtkStringArray,
    vtkUnsignedCharArray,
)
from vtkmodules.vtkCommonDataModel import (
    VTK_EMPTY_CELL,
    VTK_HEXAHEDRON,
    VTK_LINE,
    VTK_POLYGON,
    VTK_POLYHEDRON,
    VTK_PYRAMID,
    VTK_QUAD,
    VTK_TETRA,
    VTK_TRIANGLE,
    VTK_WEDGE,
    vtkCellArray,
    vtkCompositeDataSet,
    vtkFieldData,
    vtkMultiBlockDataSet,
    vtkStructuredGrid,
    vtkUnstructuredGrid,
    vtkWedge,
)

# Because ParaView's bundled Python (vtkpython) has its own write-protected
# site-packages tecio cannot directly be installed into the pvpython environment,
# create a TECIO_PYTHONPATH environment variable to point to the local install
# (e.g. "/Users/you/tecio-for-paraview").
_TECIO_FALLBACK_PATH = os.environ.get("TECIO_PYTHONPATH", "")
if _TECIO_FALLBACK_PATH and _TECIO_FALLBACK_PATH not in sys.path:
    sys.path.insert(0, _TECIO_FALLBACK_PATH)

try:
    import tecio
    from tecio import FeCellShape, FileType, ValueLocation, ZoneType

    _TECIO_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - environment-dependent  # noqa: BLE001
    tecio = None  # ty: ignore[invalid-assignment]
    FeCellShape = FileType = ValueLocation = ZoneType = None  # ty: ignore[invalid-assignment]
    _TECIO_IMPORT_ERROR = exc

if TYPE_CHECKING:
    from tecio import Dataset as _TecioDataset
    from tecio import TecplotReader as _TecioReader
    from tecio import Zone as _TecioZone

# --------------------------------------------------------------------------------------
# Module-level constants and small helpers
# --------------------------------------------------------------------------------------

# --------------------------------------------------------------------------------------
# Module-level constants and small helpers
# --------------------------------------------------------------------------------------

_EXTENSIONS = "szplt plt bin dat tec"
_FILE_DESCRIPTION = "Tecplot 360 Data Files"

# Maps a supported classic finite-element ZoneType to its VTK cell type
_VTK_CELL_TYPE: dict[Any, int] = (
    {
        ZoneType.FELINESEG: VTK_LINE,
        ZoneType.FETRIANGLE: VTK_TRIANGLE,
        ZoneType.FEQUADRILATERAL: VTK_QUAD,
        ZoneType.FETETRAHEDRON: VTK_TETRA,
        ZoneType.FEBRICK: VTK_HEXAHEDRON,
    }
    if tecio is not None
    else {}
)


def _wedge_order() -> tuple[int, ...] | None:
    """Return how this VTK numbers the nodes of a Tecplot prism, ``None`` if as Tecplot.

    Tecplot numbers a prism with its first triangle counterclockwise as seen from the
    second, node ``i + 3`` above node ``i``. VTK 9.7 numbers a wedge the same way;
    earlier VTK, as its ``vtkWedge`` documentation still says, with the first triangle
    the other way around (VTK merge request 12988). Asking VTK whether the faces of a
    wedge in Tecplot's order point out works for development builds too.

    Returns:
        ``(0, 2, 1, 3, 5, 4)``, which turns either order into the other, or ``None``.
    """
    wedge = vtkWedge()
    corners = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1))
    for i, corner in enumerate(corners):
        wedge.GetPointIds().SetId(i, i)
        wedge.GetPoints().InsertPoint(i, corner)
    center = np.mean(corners, axis=0)
    face = wedge.GetFace(0)
    p = np.array([corners[face.GetPointId(k)] for k in range(3)], dtype=float)
    normal = np.cross(p[1] - p[0], p[2] - p[0])
    outward = float(np.dot(normal, p.mean(axis=0) - center)) > 0
    return None if outward else (0, 2, 1, 3, 5, 4)


#: Node order of a Tecplot prism as a VTK wedge of this VTK, ``None`` if the same
_WEDGE_ORDER = _wedge_order()


# Maps a FEMIXED cell shape to its VTK cell type. Tecplot and VTK number the nodes of
# every one of these shapes the same way, but a prism (a VTK wedge) before VTK 9.7,
# see _WEDGE_ORDER.
_VTK_SHAPE_TYPE: dict[Any, int] = (
    {
        FeCellShape.BAR: VTK_LINE,
        FeCellShape.TRIANGLE: VTK_TRIANGLE,
        FeCellShape.QUADRILATERAL: VTK_QUAD,
        FeCellShape.TETRAHEDRON: VTK_TETRA,
        FeCellShape.HEXAHEDRON: VTK_HEXAHEDRON,
        FeCellShape.PYRAMID: VTK_PYRAMID,
        FeCellShape.PRISM: VTK_WEDGE,
    }
    if tecio is not None
    else {}
)

# Exact-match (case-insensitive, trimmed) spellings of each coordinate axis
_AXIS_SYNONYMS: dict[str, frozenset[str]] = {
    "x": frozenset({
        "x",
        "x-coordinate",
        "x coordinate",
        "coordinate x",
        "coord-x",
        "coordx",
        "xcoord",
        "x_coord",
        "xgrid",
        "x-grid",
        "x_grid",
    }),
    "y": frozenset({
        "y",
        "y-coordinate",
        "y coordinate",
        "coordinate y",
        "coord-y",
        "coordy",
        "ycoord",
        "y_coord",
        "ygrid",
        "y-grid",
        "y_grid",
    }),
    "z": frozenset({
        "z",
        "z-coordinate",
        "z coordinate",
        "coordinate z",
        "coord-z",
        "coordz",
        "zcoord",
        "z_coord",
        "zgrid",
        "z-grid",
        "z_grid",
    }),
}


# Case-insensitive truthy spellings Tecplot recognizes for Common.IsBoundaryZone
_BOUNDARY_ZONE_TRUE_VALUES = frozenset({"yes", "y", "true", "t", "on"})


def _is_deactivated_boundary_zone(zone: Any) -> bool:
    """Return True if *zone* should default to hidden, per Tecplot's own convention.

    Mirrors Tecplot 360's documented behavior for the ``Common.IsBoundaryZone`` /
    ``Common.BoundaryCondition`` zone aux data pair: a zone marked a boundary is
    deactivated (hidden) by default unless its boundary condition is exactly
    ``"Wall"``. Only the default *initial* state is affected -- the zone still loads
    as a block either way, and its checkbox in the ``Zones`` property can always be
    re-enabled.
    """
    aux = zone.auxdata
    is_boundary = aux.get("Common.IsBoundaryZone", "").strip().lower()
    if is_boundary not in _BOUNDARY_ZONE_TRUE_VALUES:
        return False
    return aux.get("Common.BoundaryCondition", "") != "Wall"


class _UnsupportedZoneError(Exception):
    """Raised internally when a zone's geometry can't be represented in VTK.

    Caught by :meth:`TecplotReader.RequestData`, which prints a warning and skips the
    offending zone rather than failing the whole read.
    """


# Variable aux data items of vector and tensor components, see tecio.Dataset.set_vector
_GROUP_AUX_KEYS = frozenset({
    "VectorName",
    "VectorComponent",
    "VectorSize",
    "TensorName",
    "TensorComponent",
    "TensorSize",
})

# Where each component of a 2-D group goes in the 3-D VTK array, by number of
# components: a vector gets a zero Z, a tensor the zero components of a 3-D one in
# VTK's order (XX, YY, ZZ, XY, YZ, XZ symmetric, row by row otherwise)
_GROUP_SLOTS: dict[tuple[str, int], tuple[int, tuple[int, ...]]] = {
    ("vector", 2): (3, (0, 1)),
    ("vector", 3): (3, (0, 1, 2)),
    ("tensor", 3): (6, (0, 1, 3)),
    ("tensor", 4): (9, (0, 1, 3, 4)),
    ("tensor", 6): (6, (0, 1, 2, 3, 4, 5)),
    ("tensor", 9): (9, tuple(range(9))),
}


def _groups(header: Any) -> list[tuple[str, str, tuple[str, ...]]]:
    """Return ``(name, kind, components)`` of each vector and tensor of *header*."""
    return [(name, "vector", names) for name, names in header.vectors.items()] + [
        (name, "tensor", names) for name, names in header.tensors.items()
    ]


def _modified_callback(target: VTKPythonAlgorithmBase):
    """Return a callback that calls ``target.Modified()`` while it's alive.

    Wires a :class:`vtkDataArraySelection`'s ``ModifiedEvent`` back to the owning reader
    so that toggling an array/zone checkbox in the ParaView UI correctly marks the
    pipeline as needing re-execution. A weak reference avoids keeping the reader alive
    solely because the observer closure refers to it.
    """
    ref = weakref.ref(target)

    def _callback(*_args: Any) -> None:
        obj = ref()
        if obj is not None:
            obj.Modified()

    return _callback


def _autodetect_axis(names: list[str], axis: str) -> str | None:
    """Return the variable name in *names* that looks like *axis*, or ``None``."""
    synonyms = _AXIS_SYNONYMS[axis]
    for name in names:
        if name.strip().lower() in synonyms:
            return name
    return None


def _coerce_aux_value(value: str) -> int | float | str:
    """Best-effort convert an aux-data string to ``int`` or ``float``.

    Tecplot itself treats aux data as usable scalars in its own equations, so a value
    that parses cleanly as a number is returned as that type; anything else is left as
    the original string. ``int()`` is tried before ``float()`` so an integer-looking
    value (e.g. the variable number in ``Common.XVar``) becomes a integer rather than a
    ``1.0``-style float.

    Returns:
        str: The value as an ``int`` or ``float`` if it parses as one, else the string.
    """
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _add_aux_field_data(
    field_data: vtkFieldData,
    items: Any,
    key_fn: Any = None,
) -> None:
    """Attach each ``(name, value)`` pair in *items* to *field_data*.

    Each pair becomes a one-element array on *field_data*: a numeric int64/float64
    array (see :func:`_coerce_aux_value`) when the value parses cleanly as a number,
    else a :class:`vtkStringArray`. This is the closest practical VTK equivalent to
    Tecplot's auxiliary data -- there is no first-class "aux data" concept in VTK, but
    field data is visible in ParaView's Information panel and Spreadsheet View, and a
    numeric array additionally works directly with numeric-oriented tools such as the
    Python Calculator and Annotate Attribute Data filter.

    Args:
        field_data: Target field data (root dataset, block, etc.).
        items: Iterable of ``(key, value)`` string pairs, e.g. a dict's ``.items()``.
        key_fn: Optional ``key -> array name`` transform, e.g. to prefix variable-level
            aux data with the variable name.
    """
    for key, value in items:
        name = key_fn(key) if key_fn is not None else key
        coerced = _coerce_aux_value(value)

        if isinstance(coerced, str):
            arr = vtkStringArray()
            arr.SetName(name)
            arr.SetNumberOfValues(1)
            arr.SetValue(0, coerced)
        else:
            dtype = np.int64 if isinstance(coerced, int) else np.float64
            arr = numpy_support.numpy_to_vtk(
                np.array([coerced], dtype=dtype), deep=True
            )
            arr.SetName(name)

        field_data.AddArray(arr)


# --------------------------------------------------------------------------------------
# Face-based connectivity (FEPOLYGON / FEPOLYHEDRON) -> VTK cells
# --------------------------------------------------------------------------------------
#
# A poly zone stores faces, each with a left and right element index (all 0-based,
# -1 for none, <= -2 for a connection to another zone). VTK instead wants every cell to
# list its own nodes (polygon) or faces (polyhedron), so the face map is inverted below
# with array operations only, no per-element Python loops.


def _vtk_id_array(values: npt.ArrayLike) -> Any:
    return numpy_support.numpy_to_vtkIdTypeArray(
        np.ascontiguousarray(values, dtype=np.int64), deep=True
    )


def _vtk_cell_array(
    offsets: npt.ArrayLike, connectivity: npt.ArrayLike
) -> vtkCellArray:
    cells = vtkCellArray()
    cells.SetData(_vtk_id_array(offsets), _vtk_id_array(connectivity))
    return cells


def _cell_types(counts: npt.NDArray[np.int64], cell_type: int) -> Any:
    """Per-cell type array: *cell_type*, or an empty cell for an element with no faces.

    Returns:
        VTK array holding one cell type per element.
    """
    types = np.where(counts > 0, cell_type, VTK_EMPTY_CELL).astype(np.uint8)
    vtk_types = vtkUnsignedCharArray()
    vtk_types.DeepCopy(numpy_support.numpy_to_vtk(types, deep=True))
    return vtk_types


def _chain_undirected(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray[np.int64]:
    """Order the edges ``(a[i], b[i])`` of one polygon into a node loop.

    Used only for the rare element whose edges do not chain by direction. Falls back
    to the edges' own order if they do not form one simple loop.

    Returns:
        NDArray: Node indices of the loop, in order.
    """
    ends = list(zip(a.tolist(), b.tolist(), strict=True))
    at_node: dict[int, list[int]] = {}
    for i, (u, v) in enumerate(ends):
        at_node.setdefault(u, []).append(i)
        at_node.setdefault(v, []).append(i)
    used = [False] * len(ends)
    loop: list[int] = []
    node = ends[0][0]
    for _ in ends:
        edge = next((i for i in at_node.get(node, ()) if not used[i]), None)
        if edge is None:
            break
        used[edge] = True
        loop.append(node)
        u, v = ends[edge]
        node = v if u == node else u
    if len(loop) != len(ends):
        return np.asarray(a, dtype=np.int64).copy()
    return np.asarray(loop, dtype=np.int64)


def _polygon_loops(
    face_nodes: npt.ArrayLike,
    face_left: npt.ArrayLike,
    face_right: npt.ArrayLike,
    num_elements: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
    """Chain a polygon zone's edges into one node loop per element.

    The left element sees an edge in its stored direction (node 0 to node 1) and the
    right element sees it reversed, so each element's edges link head to tail. Elements
    are handled together: step ``k`` places the ``k``-th node of every element still
    unfinished.

    Args:
        face_nodes: Two nodes per face, flat or shaped ``(num_faces, 2)``.
        face_left: Left element per face (``< 0`` for none).
        face_right: Right element per face (``< 0`` for none or another zone).
        num_elements: Number of elements in the zone.

    Returns:
        ``(offsets, nodes, num_rebuilt)``: CSR offsets (length ``num_elements + 1``)
        and the concatenated loops, plus how many elements needed the direction-free
        rebuild.
    """
    edges = np.asarray(face_nodes, dtype=np.int64).reshape(-1, 2)
    left = np.asarray(face_left, dtype=np.int64)
    right = np.asarray(face_right, dtype=np.int64)
    use_left, use_right = left >= 0, right >= 0
    src = np.concatenate((edges[use_left, 0], edges[use_right, 1]))
    dst = np.concatenate((edges[use_left, 1], edges[use_right, 0]))
    elem = np.concatenate((left[use_left], right[use_right]))
    order = np.argsort(elem, kind="stable")
    src, dst, elem = src[order], dst[order], elem[order]

    counts = np.bincount(elem, minlength=num_elements)
    offsets = np.zeros(num_elements + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    if not src.size:
        return offsets, src, 0

    # Edge i is followed by the edge of the same element that starts where i ends.
    width = int(max(src.max(), dst.max())) + 1
    sort_key = np.argsort(elem * width + src, kind="stable")
    sorted_keys = (elem * width + src)[sort_key]
    wanted = elem * width + dst
    pos = np.minimum(np.searchsorted(sorted_keys, wanted), len(sorted_keys) - 1)
    linked = sorted_keys[pos] == wanted
    following = sort_key[pos]

    nodes = np.empty_like(src)
    bad = np.zeros(num_elements, dtype=bool)
    ids = np.flatnonzero(counts > 0)
    first = offsets[ids]
    cur = first.copy()
    k = 0
    while ids.size:
        nodes[offsets[ids] + k] = src[cur]
        bad[ids[~linked[cur]]] = True
        cur = following[cur]
        k += 1
        done = counts[ids] == k
        closed = cur == first
        bad[ids[done != closed]] = True  # closed too early, or never closed
        keep = ~done
        ids, cur, first = ids[keep], cur[keep], first[keep]

    rebuilt = np.flatnonzero(bad)
    for e in rebuilt:
        lo, hi = offsets[e], offsets[e + 1]
        nodes[lo:hi] = _chain_undirected(src[lo:hi], dst[lo:hi])
    return offsets, nodes, len(rebuilt)


def _element_faces(
    face_nodes: npt.ArrayLike,
    face_node_counts: npt.ArrayLike,
    face_left: npt.ArrayLike,
    face_right: npt.ArrayLike,
    num_elements: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """List the faces of every polyhedral element, each pointing out of its element.

    A face is outward for its left element as stored and for its right element
    reversed, so a shared face appears twice, once per element.

    Returns:
        ``(faces_per_element, node_counts, nodes)``: the face count of each element,
        the node count of each listed face, and all listed faces' nodes concatenated,
        in element order.
    """
    nodes = np.asarray(face_nodes, dtype=np.int64)
    counts = np.asarray(face_node_counts, dtype=np.int64)
    left = np.asarray(face_left, dtype=np.int64)
    right = np.asarray(face_right, dtype=np.int64)
    starts = np.zeros(len(counts), dtype=np.int64)
    np.cumsum(counts[:-1], out=starts[1:])

    use_left, use_right = left >= 0, right >= 0
    face = np.concatenate((np.flatnonzero(use_left), np.flatnonzero(use_right)))
    elem = np.concatenate((left[use_left], right[use_right]))
    reverse = np.concatenate((
        np.zeros(use_left.sum(), dtype=bool),
        np.ones(use_right.sum(), dtype=bool),
    ))
    order = np.argsort(elem, kind="stable")
    face, elem, reverse = face[order], elem[order], reverse[order]

    node_counts = counts[face]
    owner = np.repeat(np.arange(len(face)), node_counts)
    local = np.arange(owner.size) - np.repeat(
        np.cumsum(node_counts) - node_counts, node_counts
    )
    source = np.where(
        reverse[owner],
        starts[face][owner] + node_counts[owner] - 1 - local,
        starts[face][owner] + local,
    )
    faces_per_element = np.bincount(elem, minlength=num_elements)
    return faces_per_element, node_counts, nodes[source]


def _set_polyhedral_cells(
    grid: vtkUnstructuredGrid,
    face_nodes: npt.ArrayLike,
    face_node_counts: npt.ArrayLike,
    face_left: npt.ArrayLike,
    face_right: npt.ArrayLike,
    num_elements: int,
    *,
    legacy_face_stream: bool = False,
) -> None:
    """Fill *grid* with one ``VTK_POLYHEDRON`` cell per element of a face map.

    VTK 9.2+ takes the faces as ``vtkCellArray`` objects; older versions take a
    ``vtkIdTypeArray`` face stream (``[nfaces, n0, ids..., n1, ids..., ...]`` per cell).
    The first form is tried unless *legacy_face_stream* is set (used by tests).
    Elements without faces become empty cells so cell data stays aligned.
    """
    per_element, node_counts, nodes = _element_faces(
        face_nodes, face_node_counts, face_left, face_right, num_elements
    )
    cell_types = _cell_types(per_element, VTK_POLYHEDRON)

    # Unique points of each cell, which VTK stores alongside the faces.
    owner = np.repeat(np.repeat(np.arange(num_elements), per_element), node_counts)
    width = int(nodes.max()) + 1 if nodes.size else 1
    unique = np.unique(owner * width + nodes)
    point_counts = np.bincount(unique // width, minlength=num_elements)
    point_offsets = np.zeros(num_elements + 1, dtype=np.int64)
    np.cumsum(point_counts, out=point_offsets[1:])
    cells = _vtk_cell_array(point_offsets, unique % width)

    face_offsets = np.zeros(len(node_counts) + 1, dtype=np.int64)
    np.cumsum(node_counts, out=face_offsets[1:])
    cell_face_offsets = np.zeros(num_elements + 1, dtype=np.int64)
    np.cumsum(per_element, out=cell_face_offsets[1:])

    if not legacy_face_stream and hasattr(grid, "SetPolyhedralCells"):
        try:
            grid.SetPolyhedralCells(
                cell_types,
                cells,
                _vtk_cell_array(cell_face_offsets, np.arange(len(node_counts))),
                _vtk_cell_array(face_offsets, nodes),
            )
        except TypeError:
            pass
        else:
            return

    # Face stream: per cell [nfaces], then per face [count, ids...].
    face_cell = np.repeat(np.arange(num_elements), per_element)
    token_end = np.zeros(len(node_counts) + 1, dtype=np.int64)
    np.cumsum(node_counts + 1, out=token_end[1:])
    cell_len = 1 + np.diff(token_end[cell_face_offsets])
    cell_start = np.cumsum(cell_len) - cell_len
    stream = np.empty(int(cell_len.sum()), dtype=np.int64)
    stream[cell_start] = per_element
    face_pos = (
        cell_start[face_cell]
        + 1
        + token_end[:-1]
        - token_end[cell_face_offsets[:-1]][face_cell]
    )
    stream[face_pos] = node_counts
    node_face = np.repeat(np.arange(len(node_counts)), node_counts)
    node_pos = (
        face_pos[node_face] + 1 + np.arange(nodes.size) - face_offsets[:-1][node_face]
    )
    stream[node_pos] = nodes
    locations = np.where(per_element > 0, cell_start, -1)
    grid.SetCells(cell_types, cells, _vtk_id_array(locations), _vtk_id_array(stream))


# --------------------------------------------------------------------------------------
# Files and shared grids
# --------------------------------------------------------------------------------------


class _OpenFile:
    """An open ``tecio`` reader with the modification time of its file."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.mtime = os.path.getmtime(path)
        self.reader: _TecioReader = tecio.open(path, "r")

    def current(self) -> bool:
        """Return whether the file is unchanged since it was opened.

        Returns:
            bool: ``False`` if it was modified or removed.
        """
        try:
            return os.path.getmtime(self.path) == self.mtime
        except OSError:
            return False

    def close(self) -> None:
        try:
            self.reader.close()
        except Exception:  # noqa: BLE001 - closing must not fail the pipeline
            pass


def _variable_owner(reader: _TecioReader, zone: int, name: str | None) -> int | None:
    """Return the zone of *reader* that holds variable *name* of *zone*, by sharing.

    Returns:
        The 0-based zone index, ``None`` if *name* is ``None`` or not in the file.
    """
    if name is None or name not in reader.variable_names:
        return None
    zones = reader.zones
    owner = zone
    for _ in range(len(zones)):
        source = zones[owner].variables[name].shared_zone
        if source is None or source == owner or not 0 <= source < len(zones):
            break
        owner = source
    return owner


def _connectivity_owner(reader: _TecioReader, zone: int) -> int:
    """Return the zone of *reader* that holds the connectivity of *zone*."""
    zones = reader.zones
    owner = zone
    for _ in range(len(zones)):
        source = getattr(zones[owner], "shared_connectivity", None)
        if source is None or source == owner or not 0 <= source < len(zones):
            break
        owner = source
    return owner


def _flat(values: npt.NDArray) -> npt.NDArray:
    """Return *values* flat in VTK's order, I fastest."""
    return np.ravel(values, order="F")


def _cells_template(zone: _TecioZone, label: str) -> vtkUnstructuredGrid:
    """Return a ``vtkUnstructuredGrid`` with the cells of a finite-element *zone*.

    Blocks copy its structure, so blocks with the same cells share the VTK arrays.

    Raises:
        _UnsupportedZoneError: If the zone has no connectivity.
    """
    grid = vtkUnstructuredGrid()
    zone_type = zone.zone_type
    if zone_type in (ZoneType.FEPOLYGON, ZoneType.FEPOLYHEDRON):
        face_nodes = zone.face_nodes
        if face_nodes is None or len(face_nodes) == 0:
            raise _UnsupportedZoneError("zone has no face connectivity")
        num_elements = int(zone.num_elements)
        if zone_type is ZoneType.FEPOLYGON:
            offsets, nodes, rebuilt = _polygon_loops(
                face_nodes,
                zone.face_left_elements,
                zone.face_right_elements,
                num_elements,
            )
            if rebuilt:
                print(
                    f"[TecplotTecioReader] Zone {label}: {rebuilt} polygon(s) did not "
                    "chain by edge direction and were rebuilt without it."
                )
            grid.SetCells(
                _cell_types(np.diff(offsets), VTK_POLYGON),
                _vtk_cell_array(offsets, nodes),
            )
        else:
            _set_polyhedral_cells(
                grid,
                face_nodes,
                zone.face_node_counts,
                zone.face_left_elements,
                zone.face_right_elements,
                num_elements,
            )
        return grid

    if zone_type is ZoneType.FEMIXED:
        maps = zone.node_maps
        if not maps:
            raise _UnsupportedZoneError("zone has no connectivity (no sections)")
        widths = [m.shape[1] for m in maps]
        counts = [m.shape[0] for m in maps]
        types = np.repeat(
            [_VTK_SHAPE_TYPE[shape] for shape in zone.section_shapes], counts
        )
        sizes = np.repeat(widths, counts)
        sections = zip(zone.section_shapes or (), maps, strict=True)
        connectivity = np.concatenate([
            (
                m[:, list(_WEDGE_ORDER)]
                if _WEDGE_ORDER and _VTK_SHAPE_TYPE[shape] == VTK_WEDGE
                else m
            )
            .astype(np.int64)
            .ravel()
            for shape, m in sections
        ])
    else:
        cell_type = _VTK_CELL_TYPE.get(zone_type)
        if cell_type is None:
            raise _UnsupportedZoneError(
                f"zone type {zone_type.name} is not supported by this reader"
            )
        node_map = zone.node_map
        if node_map is None or node_map.size == 0:
            raise _UnsupportedZoneError("zone has no connectivity (empty node map)")
        n_cells, width = node_map.shape
        types = np.full(n_cells, cell_type)
        sizes = np.full(n_cells, width)
        # tecio node maps are 0-based, same as VTK point ids.
        connectivity = node_map.astype(np.int64, copy=False).ravel()

    offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    vtk_types = vtkUnsignedCharArray()
    vtk_types.DeepCopy(numpy_support.numpy_to_vtk(types.astype(np.uint8), deep=True))
    grid.SetCells(vtk_types, _vtk_cell_array(offsets, connectivity))
    return grid


# ======================================================================================
# Reader
# ======================================================================================


@smproxy.reader(
    name="TecplotTecioReader",
    label="Tecplot 360 Reader (TecIO)",
    extensions=_EXTENSIONS,
    file_description=_FILE_DESCRIPTION,
)
class TecplotReader(VTKPythonAlgorithmBase):
    """Reads Tecplot SZL/PLT/DAT files into a ``vtkMultiBlockDataSet``.

    One block per zone; see the module docstring for the full mapping, including how
    auxiliary data becomes field data and how coordinate variables are chosen.
    """

    def __init__(self) -> None:
        """Initialize from VTK object."""
        super().__init__(
            nInputPorts=0, nOutputPorts=1, outputType="vtkMultiBlockDataSet"
        )

        self._filenames: list[str] = []
        self._grid_filename: str | None = None
        self._files: dict[str, _OpenFile] = {}
        self._synced: tuple[str, float] | None = None
        self._header: _TecioDataset | None = None

        self._x_override: str | None = None
        self._y_override: str | None = None
        self._z_override: str | None = None
        self._u_override: str | None = None
        self._v_override: str | None = None
        self._w_override: str | None = None

        self._redimensionalize = False
        self._cell_to_point = False
        self._report_validation = False

        # VTK points and cells of the zones that hold them, see _points and _cells
        self._vtk_cache: dict[tuple[Any, ...], Any] = {}

        self._array_selection = vtkDataArraySelection()
        self._array_selection.AddObserver("ModifiedEvent", _modified_callback(self))

        # Keyed "<0-based zone index>: <title>" -> whether that zone/block loads.
        self._zone_selection = vtkDataArraySelection()
        self._zone_selection.AddObserver("ModifiedEvent", _modified_callback(self))
        self._zone_keys: dict[int, str] = {}

    def __del__(self) -> None:  # pragma: no cover
        """Best-effort cleanup."""
        try:
            self._close_readers()
        except Exception:  # noqa: BLE001 - never raise from __del__
            pass

    # -- File handle management -------------------------------------------------------

    def _close_readers(self) -> None:
        """Release every cached reader handle and the VTK objects made from them."""
        for item in self._files.values():
            item.close()
        self._files.clear()
        self._vtk_cache.clear()
        self._header = None

    def _open(self, path: str) -> _OpenFile:
        """Return a cached, open ``tecio`` reader for *path*, reopened if it changed.

        Raises:
            FileNotFoundError: If the file can't be found/read.
        """
        item = self._files.get(path)
        if item is not None and item.current():
            return item
        if item is not None:
            item.close()
            # Converted grids of the old file must not be used for the new one
            self._vtk_cache = {k: v for k, v in self._vtk_cache.items() if k[1] != path}
            self._header = None
        if not os.path.exists(path):
            raise FileNotFoundError(f"Cannot read Tecplot file: {path}")
        item = self._files[path] = _OpenFile(path)
        return item

    def _get_readers(self) -> tuple[list[_OpenFile], _OpenFile | None]:
        """Return the open files and the open GRID file, if one is set.

        Reopens a file only when its path or on-disk modification time changes, so
        the frequent, metadata-only pipeline callbacks ParaView issues (array lists,
        time values, ...) don't repeatedly pay the cost of reopening it.

        Raises:
            RuntimeError: If the ``tecio`` package could not be imported.
        """
        if not self._filenames:
            return [], None
        if tecio is None:
            raise RuntimeError(
                "The 'tecio' package is not importable in ParaView's Python "
                f"environment ({_TECIO_IMPORT_ERROR!r}). Install tecio (and "
                "make sure the TecIO shared library can be located, e.g. via "
                "the TECIO_LIB environment variable) in the Python "
                "interpreter ParaView uses, then reload this plugin."
            )
        files = [self._open(path) for path in self._filenames]
        grid = self._open(self._grid_filename) if self._grid_filename else None
        wanted = set(self._filenames) | ({self._grid_filename} - {None})
        for path in [p for p in self._files if p not in wanted]:
            self._files.pop(path).close()

        first = files[0]
        if self._synced != (first.path, first.mtime):
            self._sync_selections(first.reader)
            self._synced = (first.path, first.mtime)
        if self._header is None:
            sources = [first.reader] if grid is None else [grid.reader, first.reader]
            # No zone is read, only the variable names and the reference items
            self._header = tecio.Dataset(sources, zones=[])
            if grid is None and first.reader.file_type is FileType.SOLUTION:
                print(
                    f"[TecplotTecioReader] {first.path} is a SOLUTION file, set "
                    "GridFileName to the GRID file that holds its grid."
                )
        return files, grid

    def _sync_selections(self, reader: _TecioReader) -> None:
        """(Re)populate the array and zone selections for a newly opened file."""
        self._array_selection.RemoveAllArrays()
        for name in reader.variable_names:
            self._array_selection.AddArray(name)

        self._zone_selection.RemoveAllArrays()
        self._zone_keys.clear()
        for zone in reader.zones:
            title = zone.title or f"Zone {zone.zone_index}"
            key = f"{zone.zone_index}: {title}"
            self._zone_keys[zone.zone_index] = key
            default_enabled = not _is_deactivated_boundary_zone(zone)
            self._zone_selection.AddArray(key, default_enabled)

    # -- Files ------------------------------------------------------------------------

    @smproperty.xml("""
        <StringVectorProperty name="FileName"
                              command="AddFileName"
                              clean_command="RemoveAllFileNames"
                              number_of_elements="1"
                              repeat_command="1"
                              number_of_elements_per_command="1"
                              animateable="0">
          <FileListDomain name="files"/>
          <Documentation>
            The Tecplot file, or a series of files read as time steps.
          </Documentation>
          <Hints>
            <FileChooser extensions="szplt plt bin dat tec"
                         file_description="Tecplot 360 Data Files"/>
          </Hints>
        </StringVectorProperty>
    """)
    def AddFileName(self, name: str | None) -> None:
        """Add a file to read, after the files already set."""
        if name and name not in self._filenames:
            self._filenames.append(name)
            self._header = None
            self.Modified()

    def RemoveAllFileNames(self) -> None:
        """Forget the files to read."""
        if self._filenames:
            self._filenames = []
            self._header = None
            self.Modified()

    def SetFileName(self, name: str | None) -> None:
        """Read the one file *name*.

        Accepts ``.szplt``/``.plt``/``.bin``/``.dat``/``.tec``.
        """
        names = [name] if name else []
        if self._filenames != names:
            self._filenames = names
            self._header = None
            self.Modified()

    @smproperty.stringvector(name="GridFileName", default_values=[""])
    @smdomain.filelist()
    @smhint.filechooser(extensions=_EXTENSIONS, file_description=_FILE_DESCRIPTION)
    def SetGridFileName(self, name: str | None) -> None:
        """Read the files as SOLUTION files of this GRID file, zone by zone."""
        name = name or None
        if self._grid_filename != name:
            self._grid_filename = name
            self._header = None
            self.Modified()

    # -- Array / zone selection --------------------------------------------------------

    @smproperty.dataarrayselection(name="Arrays")
    def GetDataArraySelection(self) -> vtkDataArraySelection:
        """Which dataset variables load as point/cell data arrays.

        Returns:
            vtkDataArraySelection: Selection object for the dataset variables.
        """
        return self._array_selection

    @smproperty.dataarrayselection(name="Zones")
    def GetZoneSelection(self) -> vtkDataArraySelection:
        """Which zones load as blocks -- useful to skip zones in large files.

        Returns:
            vtkDataArraySelection: Selection object for the zones.
        """
        return self._zone_selection

    # -- Options ----------------------------------------------------------------------

    @smproperty.xml("""
        <IntVectorProperty name="Redimensionalize" command="SetRedimensionalize"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
          <Documentation>
            Multiply the variables the file holds nondimensional by the scale it
            gives for them.
          </Documentation>
        </IntVectorProperty>
    """)
    def SetRedimensionalize(self, value: int) -> None:
        """Give nondimensional variables in the units of the scale they came with."""
        if self._redimensionalize != bool(value):
            self._redimensionalize = bool(value)
            self._vtk_cache.clear()  # the coordinates may change
            self.Modified()

    @smproperty.xml("""
        <IntVectorProperty name="CellDataToPointData" command="SetCellDataToPointData"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
          <Documentation>
            Give cell-centered variables as point data, the average of the cells
            around each point.
          </Documentation>
        </IntVectorProperty>
    """)
    def SetCellDataToPointData(self, value: int) -> None:
        """Give cell-centered variables as point data."""
        if self._cell_to_point != bool(value):
            self._cell_to_point = bool(value)
            self.Modified()

    @smproperty.xml("""
        <IntVectorProperty name="ReportValidation" command="SetReportValidation"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
          <Documentation>
            Print the problems found in the data of each time step read.
          </Documentation>
        </IntVectorProperty>
    """)
    def SetReportValidation(self, value: int) -> None:
        """Print the problems found in the data read."""
        if self._report_validation != bool(value):
            self._report_validation = bool(value)
            self.Modified()

    # -- Coordinate variable overrides ------------------------------------------------

    @smproperty.stringvector(name="VariableInfo", information_only="1")
    def GetVariableInfo(self) -> list[str]:
        """Choices offered by the X/Y/Z array dropdowns.

        Eg ``"(auto)"`` plus every variable.

        Returns:
            list: ``"(auto)"`` followed by the dataset variable names.
        """
        try:
            self._get_readers()
        except Exception:  # noqa: BLE001 - domain refresh must not raise into the UI
            return ["(auto)"]
        names = list(self._header.variable_names) if self._header is not None else []
        return ["(auto)", *names]

    def _set_axis_override(self, axis: str, value: str) -> None:
        resolved = None if value in ("", "(auto)") else value
        attr = f"_{axis}_override"
        if getattr(self, attr) != resolved:
            setattr(self, attr, resolved)
            self.Modified()

    @smproperty.stringvector(
        name="XArray", number_of_elements="1", default_values=["(auto)"]
    )
    @smdomain.xml("""
        <StringListDomain name="list">
          <RequiredProperties>
            <Property name="VariableInfo" function="StringInfo"/>
          </RequiredProperties>
        </StringListDomain>
    """)
    def SetXArray(self, value: str) -> None:
        """Override auto-detection of the X-coordinate variable."""
        self._set_axis_override("x", value)

    @smproperty.stringvector(
        name="YArray", number_of_elements="1", default_values=["(auto)"]
    )
    @smdomain.xml("""
        <StringListDomain name="list">
          <RequiredProperties>
            <Property name="VariableInfo" function="StringInfo"/>
          </RequiredProperties>
        </StringListDomain>
    """)
    def SetYArray(self, value: str) -> None:
        """Override auto-detection of the Y-coordinate variable."""
        self._set_axis_override("y", value)

    @smproperty.stringvector(
        name="ZArray", number_of_elements="1", default_values=["(auto)"]
    )
    @smdomain.xml("""
        <StringListDomain name="list">
          <RequiredProperties>
            <Property name="VariableInfo" function="StringInfo"/>
          </RequiredProperties>
        </StringListDomain>
    """)
    def SetZArray(self, value: str) -> None:
        """Override auto-detection of the Z-coordinate variable (else 2-D: Z=0)."""
        self._set_axis_override("z", value)

    @smproperty.stringvector(
        name="UArray", number_of_elements="1", default_values=["(auto)"]
    )
    @smdomain.xml("""
        <StringListDomain name="list">
          <RequiredProperties>
            <Property name="VariableInfo" function="StringInfo"/>
          </RequiredProperties>
        </StringListDomain>
    """)
    def SetUArray(self, value: str) -> None:
        """Override the vector-array U component (else ``Common.UVar``, if set)."""
        self._set_axis_override("u", value)

    @smproperty.stringvector(
        name="VArray", number_of_elements="1", default_values=["(auto)"]
    )
    @smdomain.xml("""
        <StringListDomain name="list">
          <RequiredProperties>
            <Property name="VariableInfo" function="StringInfo"/>
          </RequiredProperties>
        </StringListDomain>
    """)
    def SetVArray(self, value: str) -> None:
        """Override the vector-array V component (else ``Common.VVar``, if set)."""
        self._set_axis_override("v", value)

    @smproperty.stringvector(
        name="WArray", number_of_elements="1", default_values=["(auto)"]
    )
    @smdomain.xml("""
        <StringListDomain name="list">
          <RequiredProperties>
            <Property name="VariableInfo" function="StringInfo"/>
          </RequiredProperties>
        </StringListDomain>
    """)
    def SetWArray(self, value: str) -> None:
        """Override the vector-array W component (else ``Common.WVar``, if set)."""
        self._set_axis_override("w", value)

    def _override(self, axis: str, names: list[str]) -> str | None:
        value = getattr(self, f"_{axis}_override")
        return value if value in names else None

    def _resolve_vector_component_names(
        self, header: _TecioDataset
    ) -> tuple[str | None, str | None, str | None]:
        """Pick the dataset variables to use as the U, V, W vector components.

        Unlike coordinates, there's no name-based or positional fallback here. Tecplot
        vector-variable names (velocity or momentum components) vary too much across
        solvers to guess reliably. A component resolves only via a manual override
        (``UArray``/``VArray``/``WArray``) or the reference variables the file names
        (``Common.UVar``/``VVar``/``WVar``); anything left unresolved stays ``None``
        and is treated as zero when the vector is assembled, so a 2-D (U, V only) flow
        still gets a valid, glyph-able vector.

        Returns:
            tuple: Tuple of variable names for ``(u, v, w)``, with ``None`` for an
                unresolved component.
        """
        names = list(header.variable_names)
        reference = dict(header.reference.variable)
        u = self._override("u", names) or reference.get("u")
        v = self._override("v", names) or reference.get("v")
        w = self._override("w", names) or reference.get("w")
        return u, v, w

    @staticmethod
    def _resolve_vector_array_name(header: _TecioDataset) -> str:
        """Return "Velocity" or "Momentum" per Common.VectorVarsAreVelocity.

        Per the Tecplot data format guide: if the file says the vector is velocity it
        is; otherwise Tecplot's own documented default is to assume momentum, which
        this mirrors.
        """
        is_velocity = dict(header.reference.property).get("vector_vars_are_velocity")
        return "Velocity" if is_velocity else "Momentum"

    def _resolve_coordinate_names(
        self, header: _TecioDataset
    ) -> tuple[str | None, str | None, str | None]:
        """Pick the dataset variables to use as X, Y, and Z point coordinates.

        Priority order: manual override, then the grid the file names
        (``Common.XVar``/``YVar``/``ZVar``, and nothing else when it names one), then
        a name match (see
        :func:`_autodetect_axis`), then -- for X and Y only -- positional fallback to
        the first and second dataset variables, since almost every Tecplot CFD file
        leads with its coordinates. Z has no positional fallback beyond the third
        variable and defaults to all-zero (2-D data) when nothing is found.

        Returns:
            tuple: Tuple of variable names for ``(x, y, z)``, with ``None`` for an
                unresolved axis.
        """
        names = list(header.variable_names)
        if header.grid:
            # The file names its grid, in X, Y, Z order: a 2-D grid has no Z
            grid = dict(zip(("x", "y", "z"), header.grid, strict=False))
            x, y, z = (
                self._override(axis, names) or grid.get(axis)
                for axis in ("x", "y", "z")
            )
            return x, y, z

        x, y, z = (
            self._override(axis, names) or _autodetect_axis(names, axis)
            for axis in ("x", "y", "z")
        )
        if x is None and names:
            x = names[0]
        if y is None and len(names) > 1:
            y = names[1]
        if z is None and len(names) > 2 and names[2] not in (x, y):
            z = names[2]

        return x, y, z

    # -- Time -----------------------------------------------------------------------

    def _by_file(self, files: list[_OpenFile]) -> bool:
        """Return whether each file is one time step.

        Returns:
            bool: ``True`` for several files of which no zone has a strand.
        """
        return len(files) > 1 and not any(
            zone.strand_id != 0 for item in files for zone in item.reader.zones
        )

    def _compute_timesteps(self, files: list[_OpenFile]) -> list[float]:
        """Sorted, distinct solution times across all non-static zones.

        Zones with ``strand_id == 0`` are the standard Tecplot convention for
        static/always-present geometry, so they're excluded from the time axis and
        instead included at every requested time (see :meth:`RequestData`). Files
        without any strand are numbered instead, when there are several.

        Returns:
            list: Sorted list of solution times in ascending order.
        """
        if self._by_file(files):
            return [float(i) for i in range(len(files))]
        times = {
            zone.solution_time
            for item in files
            for zone in item.reader.zones
            if zone.strand_id != 0
        }
        return sorted(times)

    @smproperty.doublevector(
        name="TimestepValues", information_only="1", si_class="vtkSITimeStepsProperty"
    )
    def GetTimestepValues(self) -> list[float]:
        """Publish the dataset's discrete solution times to ParaView's time UI.

        Returns:
            list: Solution times, or an empty list if no file is loaded.
        """
        try:
            files, _ = self._get_readers()
        except Exception:  # noqa: BLE001 - domain refresh must not raise into the UI
            return []
        return self._compute_timesteps(files)

    def _get_update_time(self, out_info: Any, timesteps: list[float]) -> float | None:
        """Resolve the pipeline's requested time to one of the dataset's own times.

        Returns:
            float: The matching dataset time, or ``None`` if there are no time steps.
        """
        if not timesteps:
            return None

        executive = self.GetExecutive()
        if out_info.Has(executive.UPDATE_TIME_STEP()):
            requested = out_info.Get(executive.UPDATE_TIME_STEP())
            result = timesteps[0]
            for t in timesteps:
                if t <= requested + 1e-9:
                    result = t
                else:
                    break
            return result
        return timesteps[0]

    # -- Pipeline: RequestInformation --------------------------------------------------

    def RequestInformation(self, request, inInfoVec, outInfoVec) -> int:
        """Publish the dataset's time steps, if any, before ``RequestData`` runs.

        Returns:
            int: ``1``, the VTK pipeline value for success.
        """
        try:
            files, _ = self._get_readers()
        except Exception as exc:  # noqa: BLE001 - report and produce empty output
            print(f"[TecplotTecioReader] {exc}")
            return 1

        executive = self.GetExecutive()
        out_info = outInfoVec.GetInformationObject(0)
        out_info.Remove(executive.TIME_STEPS())
        out_info.Remove(executive.TIME_RANGE())

        timesteps = self._compute_timesteps(files)
        if timesteps:
            for t in timesteps:
                out_info.Append(executive.TIME_STEPS(), t)
            out_info.Append(executive.TIME_RANGE(), timesteps[0])
            out_info.Append(executive.TIME_RANGE(), timesteps[-1])
        return 1

    # -- Pipeline: RequestData ---------------------------------------------------------

    def _zones_at(
        self, files: list[_OpenFile], time: float | None
    ) -> list[tuple[_OpenFile, list[int]]]:
        """Return the selected zones of each file at *time*, by file."""
        if time is not None and self._by_file(files):
            files = [files[round(time)]]
            time = None
        selected = []
        for item in files:
            indices = []
            for zone in item.reader.zones:
                key = self._zone_keys.get(zone.zone_index)
                if key is not None and not self._zone_selection.ArrayIsEnabled(key):
                    continue
                if (
                    time is not None
                    and zone.strand_id != 0
                    and not math.isclose(zone.solution_time, time, abs_tol=1e-9)
                ):
                    continue
                indices.append(zone.zone_index)
            if indices:
                selected.append((item, indices))
        return selected

    def RequestData(self, request, inInfoVec, outInfoVec) -> int:
        """Build the ``vtkMultiBlockDataSet`` output for the requested time step.

        Returns:
            int: ``1``, the VTK pipeline value for success.
        """
        output = vtkMultiBlockDataSet.GetData(outInfoVec, 0)

        try:
            files, grid = self._get_readers()
        except Exception as exc:  # noqa: BLE001 - report and produce empty output
            print(f"[TecplotTecioReader] {exc}")
            return 1
        if not files or self._header is None:
            return 1

        header = self._header
        timesteps = self._compute_timesteps(files)
        requested_time = self._get_update_time(
            outInfoVec.GetInformationObject(0), timesteps
        )
        coords = self._resolve_coordinate_names(header)
        vector = self._resolve_vector_component_names(header)
        vector_array_name = self._resolve_vector_array_name(header)
        groups = self._selected_groups(header)
        given = tuple(name for name in vector if name is not None)
        for group, kind, names in groups:
            if kind == "vector" and names == given:
                vector_array_name = group  # the file's vector is that array
                break

        first = files[0].reader
        _add_aux_field_data(output.GetFieldData(), first.auxdata.items())
        self._add_variable_aux_field_data(output.GetFieldData(), first)

        used: set[tuple[Any, ...]] = set()
        block_index = 0
        for item, indices in self._zones_at(files, requested_time):
            try:
                ds = self._load(item, grid, indices, coords, vector, groups, used)
            except Exception as exc:  # noqa: BLE001 - one bad file shouldn't fail all
                print(f"[TecplotTecioReader] Error reading {item.path}: {exc}")
                continue
            for index, zone in zip(indices, ds.zones, strict=True):
                label = f"{index} ({zone.title!r})"
                try:
                    dataset = self._build_zone_dataset(
                        item,
                        grid,
                        index,
                        zone,
                        coords,
                        (vector, vector_array_name),
                        groups,
                        used,
                    )
                except _UnsupportedZoneError as exc:
                    print(f"[TecplotTecioReader] Skipping zone {label}: {exc}")
                    continue
                except Exception as exc:  # noqa: BLE001 - one bad zone shouldn't fail
                    print(
                        f"[TecplotTecioReader] Error reading zone {label}, "
                        f"skipping: {exc}"
                    )
                    continue

                output.SetBlock(block_index, dataset)
                name = zone.title or f"Zone {index}"
                output.GetMetaData(block_index).Set(vtkCompositeDataSet.NAME(), name)
                block_index += 1

        # Keep the VTK objects of this time step only, a grid that moves would
        # otherwise pile up
        self._vtk_cache = {k: v for k, v in self._vtk_cache.items() if k in used}
        if requested_time is not None:
            output.GetInformation().Set(output.DATA_TIME_STEP(), requested_time)
        return 1

    def _grid_holder(self, item: _OpenFile, grid: _OpenFile | None) -> _OpenFile:
        """Return the file that holds the grid of the zones of *item*.

        Returns:
            The GRID file if one is set, else *item*.
        """
        return grid if grid is not None else item

    def _points_key(
        self,
        item: _OpenFile,
        grid: _OpenFile | None,
        index: int,
        coords: tuple[str | None, ...],
    ) -> tuple[Any, ...]:
        """Return the cache key of the VTK points of zone *index* of *item*.

        Returns:
            tuple: The file and the zones that hold the coordinates.
        """
        holder = self._grid_holder(item, grid)
        owners = tuple(_variable_owner(holder.reader, index, name) for name in coords)
        return ("points", holder.path, holder.mtime, owners, coords)

    def _cells_key(
        self, item: _OpenFile, grid: _OpenFile | None, index: int
    ) -> tuple[Any, ...]:
        """Return the cache key of the VTK cells of zone *index* of *item*.

        Returns:
            tuple: The file and the zone that holds the connectivity.
        """
        holder = self._grid_holder(item, grid)
        owner = _connectivity_owner(holder.reader, index)
        return ("cells", holder.path, holder.mtime, owner)

    def _load(
        self,
        item: _OpenFile,
        grid: _OpenFile | None,
        indices: list[int],
        coords: tuple[str | None, ...],
        vector: tuple[str | None, ...],
        groups: list[tuple[str, str, tuple[str, ...]]],
        used: set[tuple[Any, ...]],
    ) -> _TecioDataset:
        """Read zones *indices* of *item* into a dataset, with the variables needed.

        The grid variables are left out when the points of every zone are already
        converted and no grid variable is asked for as an array.

        Returns:
            The dataset of the zones, in the order of *indices*.
        """
        names = set(item.reader.variable_names)
        if grid is not None:
            names |= set(grid.reader.variable_names)
        wanted = {
            name
            for name in self._header.variable_names
            if self._array_selection.ArrayIsEnabled(name)
        }
        wanted |= {name for name in vector if name is not None}
        for _, _, components in groups:
            wanted |= set(components)
        cached = all(
            self._points_key(item, grid, index, coords) in self._vtk_cache
            for index in indices
        )
        if not cached or self._redimensionalize:
            wanted |= {name for name in coords if name is not None}
        variables = [name for name in self._header.variable_names if name in wanted]
        variables = [name for name in variables if name in names]

        sources = [item.reader] if grid is None else [grid.reader, item.reader]
        ds = tecio.Dataset(sources, zones=indices, variables=variables)
        if self._redimensionalize:
            ds.redimensionalize()
        if self._report_validation:
            for problem in ds.validate(raise_errors=False):
                print(f"[TecplotTecioReader] {item.path}: {problem}")
        return ds

    def _selected_groups(self, header: Any) -> list[tuple[str, str, tuple[str, ...]]]:
        """Return the vectors and tensors with a component checked in ``Arrays``.

        Returns:
            list: ``(name, kind, component variables)`` of each.
        """
        return [
            group
            for group in _groups(header)
            if any(self._array_selection.ArrayIsEnabled(name) for name in group[2])
        ]

    def _add_variable_aux_field_data(
        self, field_data: vtkFieldData, reader: _TecioReader
    ) -> None:
        """Attach variable-level aux data to *field_data*, prefixed by variable name."""
        names = reader.variable_names
        for i in range(reader.num_vars):
            items = [
                (key, value)
                for key, value in reader.get_var_auxdata(i).items()
                if key not in _GROUP_AUX_KEYS
            ]
            if not items:
                continue
            var_name = names[i]
            _add_aux_field_data(
                field_data, items, key_fn=lambda k, v=var_name: f"{v}::{k}"
            )

    # -- Zone -> VTK dataset conversion ------------------------------------------------

    def _build_zone_dataset(
        self,
        item: _OpenFile,
        grid: _OpenFile | None,
        index: int,
        zone: _TecioZone,
        coords: tuple[str | None, str | None, str | None],
        vector: tuple[tuple[str | None, ...], str],
        groups: list[tuple[str, str, tuple[str, ...]]],
        used: set[tuple[Any, ...]],
    ) -> vtkStructuredGrid | vtkUnstructuredGrid:
        """Convert zone *index* of *item*, read into *zone*, into a VTK dataset.

        ORDERED zones become a ``vtkStructuredGrid``. Finite-element, FEMIXED,
        polygon, and polyhedron zones become a ``vtkUnstructuredGrid``.

        Returns:
            The structured or unstructured grid for the zone.

        Raises:
            _UnsupportedZoneError: If the zone cannot be represented in VTK.
        """
        label = f"{index} ({zone.title!r})"
        points_key = self._points_key(item, grid, index, coords)
        points = self._vtk_cache.get(points_key)
        if points is None:
            points = self._vtk_cache[points_key] = self._build_points(zone, coords)
        used.add(points_key)

        if zone.zone_type is ZoneType.ORDERED:
            dataset: vtkStructuredGrid | vtkUnstructuredGrid = vtkStructuredGrid()
            dataset.SetDimensions(*zone.dimensions)
        else:
            cells_key = self._cells_key(item, grid, index)
            template = self._vtk_cache.get(cells_key)
            if template is None:
                template = self._vtk_cache[cells_key] = _cells_template(zone, label)
            used.add(cells_key)
            dataset = vtkUnstructuredGrid()
            dataset.CopyStructure(template)  # shares the cell arrays
        dataset.SetPoints(points)

        _add_aux_field_data(
            dataset.GetFieldData(), item.reader.zones[index].auxdata.items()
        )
        components, vector_array_name = vector
        grouped: set[str] = set()
        made: set[str] = set()
        for name, kind, names in groups:
            if self._add_group_array(dataset, zone, label, name, kind, names):
                grouped |= set(names)
                made.add(name)
        self._add_variable_arrays(dataset, zone, label, grouped)
        if vector_array_name not in made:
            self._add_vector_array(dataset, zone, label, vector_array_name, *components)
        for attributes in (dataset.GetPointData(), dataset.GetCellData()):
            if attributes.GetArray(vector_array_name) is not None:
                attributes.SetActiveVectors(vector_array_name)
        return dataset

    @staticmethod
    def _build_points(zone: _TecioZone, coords: tuple[str | None, ...]) -> vtkPoints:
        """Return the VTK points of *zone*.

        Raises:
            _UnsupportedZoneError: If a coordinate variable is passive or not nodal.
        """
        n_nodes = zone.num_nodes
        points = np.zeros((n_nodes, 3), dtype=np.float64)
        for axis, name in enumerate(coords):
            if name is None:
                continue
            values = zone.get_array(name) if name in zone else None
            if values is None:
                raise _UnsupportedZoneError(
                    f"coordinate variable '{name}' has no data in this zone (it is "
                    "passive)"
                )
            if values.size != n_nodes:
                raise _UnsupportedZoneError(
                    f"coordinate variable '{name}' has {values.size} values, expected "
                    f"{n_nodes} nodal values -- is it cell-centered?"
                )
            # Tecplot's IJK arrays are Fortran-ordered (I fastest), as VTK's points
            points[:, axis] = _flat(values)
        vtk_points = vtkPoints()
        vtk_points.SetData(numpy_support.numpy_to_vtk(points, deep=True))
        return vtk_points

    def _values(
        self, zone: _TecioZone, name: str, label: str
    ) -> tuple[npt.NDArray, Any] | None:
        """Return the flat values of *name* in *zone* and their location.

        With ``CellDataToPointData``, cell-centered values are averaged to the points.

        Returns:
            ``(values, location)``, or ``None`` if the variable is passive.
        """
        if name not in zone:
            return None
        var = zone.variables[name]
        values = zone.get_array(name)
        if values is None or values.size == 0:
            return None
        location = var.value_location
        if self._cell_to_point and location is ValueLocation.CELL_CENTERED:
            try:
                values = np.asarray(zone[name].as_nodal())
                location = ValueLocation.NODAL
            except Exception as exc:  # noqa: BLE001 - keep the cell data instead
                print(
                    f"[TecplotTecioReader] Zone {label}: '{name}' is kept as cell "
                    f"data: {exc}"
                )
        return _flat(values), location

    def _add_variable_arrays(
        self,
        dataset: vtkStructuredGrid | vtkUnstructuredGrid,
        zone: _TecioZone,
        label: str,
        grouped: set[str] = frozenset(),  # type: ignore[assignment]
    ) -> None:
        """Attach every selected, active variable to point or cell data.

        Node-located (``NODAL``) variables become point data; cell-located
        (``CELL_CENTERED``) variables become cell data. A variable whose array length
        doesn't match the dataset's point/cell count is skipped rather than raising, so
        one bad variable doesn't take an otherwise-good zone down with it.
        """
        n_points = dataset.GetNumberOfPoints()
        n_cells = dataset.GetNumberOfCells()

        for name in zone.dataset.variable_names:
            if name in grouped or not self._array_selection.ArrayIsEnabled(name):
                continue
            found = self._values(zone, name, label)
            if found is None:
                continue
            flat, location = found
            vtk_array = numpy_support.numpy_to_vtk(
                np.ascontiguousarray(flat), deep=True
            )
            vtk_array.SetName(name)

            if location is ValueLocation.NODAL:
                if flat.size == n_points:
                    dataset.GetPointData().AddArray(vtk_array)
            elif flat.size == n_cells:
                dataset.GetCellData().AddArray(vtk_array)

    def _add_group_array(
        self,
        dataset: vtkStructuredGrid | vtkUnstructuredGrid,
        zone: _TecioZone,
        label: str,
        name: str,
        kind: str,
        components: tuple[str, ...],
    ) -> bool:
        """Add the vector or tensor *name* as one multi-component array.

        The component names of the array are the variable names; a 2-D group is
        padded with zero components that have no name, see the module docstring.

        Returns:
            bool: Whether the array was added; not if a component is passive in
                *zone*, or the components differ in location or length.
        """
        found = [self._values(zone, component, label) for component in components]
        if any(item is None for item in found):
            return False
        locations = {item[1] for item in found if item is not None}
        sizes = {item[0].size for item in found if item is not None}
        if len(locations) > 1 or len(sizes) > 1:
            print(
                f"[TecplotTecioReader] Zone {label}: the components of {kind} '{name}' "
                "differ in location; they are given as scalar arrays."
            )
            return False
        location = locations.pop()
        width, slots = _GROUP_SLOTS[kind, len(components)]
        dtype = np.result_type(*(item[0] for item in found if item is not None))
        if dtype.kind != "f":
            dtype = np.dtype(np.float64)
        values = np.zeros((sizes.pop(), width), dtype=dtype)
        for slot, item in zip(slots, found, strict=True):
            if item is not None:
                values[:, slot] = item[0]
        vtk_array = numpy_support.numpy_to_vtk(values, deep=True)
        vtk_array.SetName(name)
        for slot, component in zip(slots, components, strict=True):
            vtk_array.SetComponentName(slot, component)
        expected = (
            dataset.GetNumberOfPoints()
            if location is ValueLocation.NODAL
            else dataset.GetNumberOfCells()
        )
        if values.shape[0] != expected:
            return False
        if location is ValueLocation.NODAL:
            dataset.GetPointData().AddArray(vtk_array)
        else:
            dataset.GetCellData().AddArray(vtk_array)
        return True

    def _add_vector_array(
        self,
        dataset: vtkStructuredGrid | vtkUnstructuredGrid,
        zone: _TecioZone,
        label: str,
        array_name: str,
        u_name: str | None,
        v_name: str | None,
        w_name: str | None,
    ) -> None:
        """Assemble the U/V/W components into one 3-component vector array.

        Skipped entirely if none of U/V/W resolved for the dataset. A component that did
        resolve for the dataset but is passive or absent in *this specific* zone is
        treated as zero for that zone, same as an axis that never resolved at all. All
        contributing components must share one value location (``NODAL`` or
        ``CELL_CENTERED``) and array length; a mismatch skips vector assembly for this
        zone with a printed warning, since the rest of the zone is still good.
        """
        if u_name is None and v_name is None and w_name is None:
            return

        location = None
        flat_components: list[npt.NDArray | None] = []
        for name in (u_name, v_name, w_name):
            found = None if name is None else self._values(zone, name, label)
            if found is None:  # unresolved, passive, or absent in this zone
                flat_components.append(None)
                continue
            flat, var_location = found
            if location is None:
                location = var_location
            elif var_location != location:
                print(
                    f"[TecplotTecioReader] Zone {label}: '{name}' has a different "
                    "value location than the other vector components; skipping the "
                    "vector for this zone."
                )
                return
            flat_components.append(flat)

        if location is None:
            return  # every resolved component was passive/absent in this zone

        n_tuples = (
            dataset.GetNumberOfPoints()
            if location is ValueLocation.NODAL
            else dataset.GetNumberOfCells()
        )
        zeros = np.zeros(n_tuples, dtype=np.float64)
        columns = []
        for flat in flat_components:
            if flat is None:
                columns.append(zeros)
            elif flat.size != n_tuples:
                print(
                    f"[TecplotTecioReader] Zone {label}: a vector component has "
                    f"{flat.size} values, expected {n_tuples}; skipping the vector "
                    "for this zone."
                )
                return
            else:
                columns.append(flat.astype(np.float64, copy=False))

        vector = np.ascontiguousarray(np.column_stack(columns))
        vtk_array = numpy_support.numpy_to_vtk(vector, deep=True)
        vtk_array.SetName(array_name)

        if location is ValueLocation.NODAL:
            dataset.GetPointData().AddArray(vtk_array)
        else:
            dataset.GetCellData().AddArray(vtk_array)
