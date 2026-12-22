"""ParaView writer plugin for Tecplot 360 data files, built on ``tecio``.

The counterpart to ``TecplotTecioReader``: writes whatever is on the input port out as
a Tecplot SZL/PLT/DAT file, so a pipeline (or a filter's output) can be exported without
going through ParaView's own, more limited Tecplot writer. As with the reader, the
output format is chosen by the saved file's extension. The zones are collected in a
:class:`tecio.Dataset`, which checks them against the format and writes the file.

Output structure
    The input may be a single ``vtkDataSet`` or a ``vtkMultiBlockDataSet``; every leaf
    block becomes one Tecplot zone, named after the block's composite-data name (or
    ``"Zone <n>"``, counting from 0, if unnamed). Geometry is mapped per block:

    * ``vtkStructuredGrid``, ``vtkRectilinearGrid``, and ``vtkImageData`` become
      ``ORDERED`` (IJK) zones.
    * ``vtkPolyData`` and ``vtkUnstructuredGrid`` (and any other dataset exposing
      explicit points and cells) become finite-element zones, one per cell dimension:

      - Cells of one classic type become a classic zone: line, triangle,
        quadrilateral, tetrahedron, and hexahedron cells give ``FELINESEG``/
        ``FETRIANGLE``/``FEQUADRILATERAL``/``FETETRAHEDRON``/``FEBRICK`` zones.
      - Surface cells of both types, or volume cells of several types or wedges and
        pyramids (tetrahedron, hexahedron, wedge, pyramid), become one ``FEMIXED``
        zone in ``.szplt`` files, one section per cell shape. The cells are grouped
        by shape in the zone, and the cell data follows them. Other formats cannot
        hold ``FEMIXED`` zones, so there they become one ``FEQUADRILATERAL`` or
        ``FEBRICK`` zone in the order of the cells, the smaller cells stored as
        bricks or quadrilaterals with repeated nodes as Tecplot does.
      - ``VTK_POLYGON`` cells give an ``FEPOLYGON`` zone and ``VTK_POLYHEDRON``
        cells an ``FEPOLYHEDRON`` zone.

      A block that gives several zones (e.g. a surface with both triangles and
      polygons) has the Tecplot zone type added to the title of each, and each zone
      keeps only the points its own cells reference.
    * Any other cell type (triangle strip, vertex, pixel, voxel, ...) is skipped
      with a printed warning, the rest of the block is still written.
    * Polygon and polyhedron zones are stored face by face, each face with the one or
      two elements on its sides, so the faces are matched up between neighboring
      cells. Polyhedron faces are turned to point out of their cell (using the sign of
      its volume), and polygons are turned counterclockwise when all the points have
      the same ``z``. Polygon and polyhedron zones can be saved to ``.plt`` and
      ``.dat`` files, not yet ``.szplt``.

Coordinates
    The first three dataset variables are always named ``x``, ``y``, ``z`` and
    carry each zone's point coordinates (``z`` is all-zero for 2-D geometry). They
    are the grid of the dataset, written as the dataset aux items
    ``Common.XVar``/``YVar``/``ZVar``, so this plugin's own reader (and Tecplot 360
    itself) detect them on reopen.

Sharing
    With ``MergeGrids`` (the default), zones with the same grid share it in the file
    instead of storing it again: the coordinates and the connectivity, and zones whose
    points move but whose cells do not share the connectivity alone. A grid is
    compared with the earlier zones of its type and size, the range of each
    coordinate first, so different grids cost little to tell apart.

Time steps
    By default the writer writes the input at the current time. With
    ``WriteAllTimeSteps``, it steps the pipeline through every time step of its
    input and writes them all to one file: each zone has its solution time, and the
    zones of one block at every time form one strand (the n-th zone of each time step
    has strand ID n). The grid of each zone is compared with that of the first zone
    of its strand as each step is added, so a grid that does not move is kept once.
    The data of every time step is held in memory until the file is written.

Variables
    Every point-data and cell-data array across every block contributes to one
    dataset-wide variable list (in first-seen order, after the three coordinates); a
    block missing a given array has that variable marked passive for its own zone(s).
    A multi-component array (a vector or tensor) has no scalar equivalent in classic
    Tecplot zones, so each component becomes its own scalar variable, named by the
    array's component name if it has one, else ``"<name>_X"``/``"_Y"``/``"_Z"`` for
    2 and 3 components and ``"<name>_XX"``, ``"_YY"``, ... for 6 (a symmetric tensor,
    in VTK's order) and 9. The components of such an array are made a vector or
    tensor of the dataset (:meth:`tecio.Dataset.set_vector`), written as variable
    auxiliary data that ``TecplotTecioReader`` assembles into one array again. Other
    widths are numbered ``"<name>_0"``, ``"<name>_1"``, ... An array named exactly
    ``"Velocity"`` or ``"Momentum"`` additionally gets ``Common.UVar``/``VVar``/
    ``WVar`` (and, for ``"Velocity"``, ``Common.VectorVarsAreVelocity``) pointing at
    its components, unless the input names a vector already.

Auxiliary data
    The input's field data has no first-class Tecplot equivalent, so it is mapped the
    same way ``TecplotTecioReader`` reads it back, in reverse: the root dataset's
    field data becomes dataset-level aux data (a ``"<variable name>::<key>"`` array
    name is split back into variable-level aux for that variable, if the name
    resolves), and each block's own field data becomes that zone's aux data. Only the
    first value of a multi-valued field-data array is kept, since Tecplot aux items
    are single strings. Items such as ``Common.PressureVar`` that name a variable by
    its number in another file are left out, the numbers do not hold in this one.

Other options
    ``GridFileName`` writes the coordinates to a separate GRID file and the other
    variables to the chosen file as a SOLUTION file. ``Precision`` chooses single or
    double precision for floating-point data, and ``Strict`` refuses to write a file
    that would emit a warning.

Known limitations
    * Triangle-strip, vertex, pixel, and voxel cells are skipped rather than
      converted. A polygon edge or polyhedron face shared by more than two cells
      cannot be stored, and the cells of that type in that block are skipped.
    * Points not referenced by any kept cell are dropped from their zone rather than
      written as isolated, cell-less nodes (classic Tecplot FE zones have no concept
      of an unused node).

Indexing
    ``tecio``'s Python API is 0-based, so an unnamed block is titled ``"Zone <n>"``
    counting from 0. Values that Tecplot defines as 1-based in the file
    (``Common.XVar``/``YVar``/``ZVar``/``UVar``/``VVar``/``WVar``) are still written
    as 1-based variable numbers.

Requirements
    The ``tecio`` package must be importable from the same Python interpreter ParaView
    uses to run this plugin.
"""

from __future__ import annotations

import functools
import os
import re
import sys
from typing import Any

import numpy as np
import numpy.typing as npt
from paraview.util.vtkAlgorithm import smdomain, smhint, smproperty, smproxy
from vtkmodules.util import numpy_support
from vtkmodules.util.vtkAlgorithm import VTKPythonAlgorithmBase
from vtkmodules.vtkCommonCore import vtkDataArray, vtkIdList, vtkStringArray
from vtkmodules.vtkCommonDataModel import (
    VTK_HEXAHEDRON,
    VTK_LINE,
    VTK_POLYGON,
    VTK_POLYHEDRON,
    VTK_PYRAMID,
    VTK_QUAD,
    VTK_TETRA,
    VTK_TRIANGLE,
    VTK_WEDGE,
    vtkCompositeDataSet,
    vtkDataObject,
    vtkDataSet,
    vtkFieldData,
    vtkImageData,
    vtkMultiBlockDataSet,
    vtkPointSet,
    vtkRectilinearGrid,
    vtkStructuredGrid,
    vtkUnstructuredGrid,
    vtkWedge,
)
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline
from vtkmodules.vtkFiltersCore import vtkAppendFilter

# Same escape hatch as TecplotTecioReader: ParaView's bundled Python can't have tecio
# installed into its own write-protected site-packages, so point at a local install
# via TECIO_PYTHONPATH (e.g. "/Users/you/tecio-for-paraview") if needed.
_TECIO_FALLBACK_PATH = os.environ.get("TECIO_PYTHONPATH", "")
if _TECIO_FALLBACK_PATH and _TECIO_FALLBACK_PATH not in sys.path:
    sys.path.insert(0, _TECIO_FALLBACK_PATH)

try:
    import tecio
    from tecio import FeCellShape, ValueLocation, ZoneType

    _TECIO_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - environment-dependent  # noqa: BLE001
    tecio = None  # ty: ignore[invalid-assignment]
    FeCellShape = ValueLocation = ZoneType = None  # ty: ignore[invalid-assignment]
    _TECIO_IMPORT_ERROR = exc

# --------------------------------------------------------------------------------------
# Module-level constants and small helpers
# --------------------------------------------------------------------------------------

_EXTENSIONS = "szplt plt bin dat tec"
_FILE_DESCRIPTION = "Tecplot 360 Data Files"


@functools.cache
def _wedge_order() -> tuple[int, ...] | None:
    """Return how this VTK numbers the nodes of a Tecplot prism, ``None`` if as Tecplot.

    Tecplot numbers a prism with its first triangle counterclockwise as seen from the
    second, node ``i + 3`` above node ``i``. VTK 9.7 numbers a wedge the same way;
    earlier VTK, as its ``vtkWedge`` documentation still says, with the first triangle
    the other way around (VTK merge request 12988). Asking VTK whether the faces of a
    wedge in Tecplot's order point out works for development builds too. Asked on
    first use: the documentation imports the module without VTK.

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


# The classic cells: cell dimension, nodes per cell, and the Tecplot zone type and
# FEMIXED cell shape they become. Wedges and pyramids have no classic zone type. The
# node order of every one of them is the same in VTK and Tecplot, but a wedge before
# VTK 9.7, see _wedge_order and _cell_nodes.
_CELLS: dict[int, tuple[int, int, Any, Any]] = (
    {
        VTK_LINE: (1, 2, ZoneType.FELINESEG, FeCellShape.BAR),
        VTK_TRIANGLE: (2, 3, ZoneType.FETRIANGLE, FeCellShape.TRIANGLE),
        VTK_QUAD: (2, 4, ZoneType.FEQUADRILATERAL, FeCellShape.QUADRILATERAL),
        VTK_TETRA: (3, 4, ZoneType.FETETRAHEDRON, FeCellShape.TETRAHEDRON),
        VTK_PYRAMID: (3, 5, None, FeCellShape.PYRAMID),
        VTK_WEDGE: (3, 6, None, FeCellShape.PRISM),
        VTK_HEXAHEDRON: (3, 8, ZoneType.FEBRICK, FeCellShape.HEXAHEDRON),
    }
    if tecio is not None
    else {}
)

# Order of the sections of a FEMIXED zone
_SECTION_ORDER = (
    VTK_LINE,
    VTK_TRIANGLE,
    VTK_QUAD,
    VTK_TETRA,
    VTK_PYRAMID,
    VTK_WEDGE,
    VTK_HEXAHEDRON,
)

# Where formats without FEMIXED zones keep mixed cells: the zone type of each cell
# dimension, and the node positions that make each cell one of that type by repeating
# nodes (the degenerate cells Tecplot itself writes, see tecio.classify_cells).
_DEGENERATE: dict[int, tuple[Any, dict[int, tuple[int, ...]]]] = (
    {
        2: (
            ZoneType.FEQUADRILATERAL,
            {VTK_TRIANGLE: (0, 1, 2, 2), VTK_QUAD: (0, 1, 2, 3)},
        ),
        3: (
            ZoneType.FEBRICK,
            {
                VTK_TETRA: (0, 1, 2, 2, 3, 3, 3, 3),
                VTK_PYRAMID: (0, 1, 2, 3, 4, 4, 4, 4),
                VTK_WEDGE: (0, 1, 2, 2, 3, 4, 5, 5),
                VTK_HEXAHEDRON: (0, 1, 2, 3, 4, 5, 6, 7),
            },
        ),
    }
    if tecio is not None
    else {}
)

# Component labels of a multi-component VTK array: a vector, or a tensor in VTK's
# order, symmetric (6) or row by row (9)
_ARRAY_LABELS: dict[int, tuple[str, str, tuple[str, ...]]] = (
    {
        2: ("vector", "Vector", tecio.VECTOR_LABELS[2]),
        3: ("vector", "Vector", tecio.VECTOR_LABELS[3]),
        6: ("tensor", "Tensor", tecio.TENSOR_LABELS[6]),
        9: ("tensor", "Tensor", tecio.TENSOR_LABELS[9]),
    }
    if tecio is not None
    else {}
)

# Arrays with one of these names are additionally advertised as a Common.*Var vector,
# matching how TecplotTecioReader names the vector it assembles on read. The first one
# found wins.
_VECTOR_ARRAY_NAMES = ("Velocity", "Momentum")

# Dataset aux items that name a variable by its number in a file, e.g. Common.XVar
_VARIABLE_NUMBER_AUX = re.compile(r"^Common\.\w+Var$")

_PRECISIONS = {1: "single", 2: "double"}

_GRID = ("x", "y", "z")


def _array_components(arr: Any) -> tuple[str | None, list[tuple[int, str, str]]]:
    """Return the kind of a VTK array and the variable of each component it gives.

    Classic Tecplot zones only carry scalar variables, so each component of a vector
    or tensor array becomes its own variable, named by the array's component name
    when it has one (this plugin's reader sets them to the variable names), else
    ``<name>_<label>``: ``_X``/``_Y``/``_Z`` for 2 and 3 components, ``_XX``,
    ``_YY``, ... for 6 (a symmetric tensor, in VTK's order) and 9. Other widths are
    numbered ``_0``, ``_1``, ... and are no vector or tensor. A component without a
    name in an array whose other components are named is padding, the zero Z of a
    2-D vector the reader gave three components, and is left out.

    Returns:
        The kind, ``"vector"``, ``"tensor"`` or ``None``, and ``(index, label,
        variable name)`` of each component kept.
    """
    name = arr.GetName()
    count = arr.GetNumberOfComponents()
    if count == 1:
        return None, [(0, "", name)]
    kind, _, labels = _ARRAY_LABELS.get(count, (None, "", ()))
    given = [arr.GetComponentName(c) or "" for c in range(count)]
    named = any(given)
    out = []
    for c in range(count):
        label = labels[c] if labels else str(c)
        if named and not given[c]:
            continue
        out.append((c, label, given[c] or f"{name}_{label}"))
    return kind, out


def _define_groups(ds: Any, dataset: vtkDataSet) -> None:
    """Make the components of each vector and tensor array of *dataset* a group.

    A group is set once, from the first block that has the array, and left alone if
    its variables do not make a whole vector or tensor or belong to another group.
    """
    known = {**ds.vectors, **ds.tensors}
    names = set(ds.variable_names)
    for attributes in (dataset.GetPointData(), dataset.GetCellData()):
        for i in range(attributes.GetNumberOfArrays()):
            arr = attributes.GetArray(i)
            if arr is None or not arr.GetName() or arr.GetName() in known:
                continue
            kind, components = _array_components(arr)
            mapping = {label: var for _, label, var in components}
            if kind is None or not set(mapping.values()) <= names:
                continue
            setter = ds.set_vector if kind == "vector" else ds.set_tensor
            try:
                setter(arr.GetName(), mapping)
            except (ValueError, KeyError) as exc:
                print(
                    f"[TecplotTecioWriter] '{arr.GetName()}' is written as scalars: "
                    f"{exc}"
                )
                continue
            known[arr.GetName()] = tuple(mapping.values())


def _coerce_field_value(arr: Any) -> str | None:
    """Return the first value of a one-column field-data array, as a string.

    Mirrors ``TecplotTecioReader``'s ``_coerce_aux_value`` in reverse: a
    :class:`vtkStringArray` yields its own string, a numeric array yields ``int`` or
    ``float`` formatting depending on its dtype. Returns ``None`` for an empty array.
    """
    if isinstance(arr, vtkStringArray):
        return arr.GetValue(0) if arr.GetNumberOfValues() >= 1 else None

    values = numpy_support.vtk_to_numpy(arr)
    if values.size == 0:
        return None
    value = values.reshape(values.shape[0], -1)[0, 0]
    if np.issubdtype(values.dtype, np.integer):
        return str(int(value))
    return str(float(value))


def _field_data_to_aux(field_data: vtkFieldData) -> dict[str, str]:
    """Convert a ``vtkFieldData``'s arrays into a Tecplot-style ``{name: value}`` dict.

    Only the first value of each array is kept, since Tecplot aux items are single
    strings; an unnamed array is skipped.

    Returns:
        dict: Mapping of array name to its first value as a string.
    """
    aux: dict[str, str] = {}
    for i in range(field_data.GetNumberOfArrays()):
        arr = field_data.GetAbstractArray(i)
        name = arr.GetName()
        if not name:
            continue
        value = _coerce_field_value(arr)
        if value is not None:
            aux[name] = value
    return aux


def _split_variable_aux(
    root_aux: dict[str, str], var_names: list[str]
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Split root field data's aux dict into dataset-level and per-variable aux.

    ``TecplotTecioReader`` writes variable-level aux back to the root field data as
    ``"<variable name>::<key>"``; this reverses that only for names whose prefix
    matches a real variable, so ordinary dataset aux (which may happen to contain
    "::") is left alone. Dataset items that name a variable by its number, such as
    ``Common.XVar``, are left out: the numbers belong to another file.

    Returns:
        tuple: Tuple of the dataset-level aux dict and the per-variable aux dicts, keyed by
            variable name.
    """
    dataset_aux: dict[str, str] = {}
    var_aux: dict[str, dict[str, str]] = {}
    var_name_set = set(var_names)
    for key, value in root_aux.items():
        prefix, sep, rest = key.partition("::")
        if sep and prefix in var_name_set:
            var_aux.setdefault(prefix, {})[rest] = value
        elif not _VARIABLE_NUMBER_AUX.match(key):
            dataset_aux[key] = value
    return dataset_aux, var_aux


def _own(values: npt.NDArray) -> npt.NDArray:
    """Return *values* as an array of its own, not a view of VTK's memory.

    Upstream filters may reuse their output arrays when the pipeline runs again, so
    arrays kept from one time step to the next must not be views of them.
    """
    return values if values.flags.owndata else values.copy()


# --------------------------------------------------------------------------------------
# Zone data
# --------------------------------------------------------------------------------------


class _ZoneData:
    """The variables of one zone being built: ``{name: values}`` and their locations.

    A plain class rather than a dataclass: ParaView executes a plugin file before
    registering it in ``sys.modules``, and ``dataclasses`` looks the defining module up
    there, so a ``@dataclass`` makes the whole plugin fail to load.
    """

    def __init__(self, copy: bool) -> None:
        self.data: dict[str, npt.NDArray] = {}
        self.locations: dict[str, Any] = {}
        self._copy = copy

    def add(self, name: str, values: npt.NDArray, location: Any) -> None:
        self.data[name] = _own(values) if self._copy else values
        self.locations[name] = location

    def add_points(self, points: npt.NDArray) -> None:
        """Add the ``x``, ``y``, ``z`` coordinates of *points*, ``(n, 3)`` or IJK."""
        for axis, name in enumerate(_GRID):
            self.add(name, points[..., axis], ValueLocation.NODAL)

    def add_arrays(self, attributes: Any, flatten: Any, location: Any) -> None:
        """Add every named array of point or cell *attributes*, one per component.

        *flatten* turns VTK's flat layout into the one the zone needs: an IJK reshape
        for structured data, a selection of points or cells for unstructured data.
        """
        for i in range(attributes.GetNumberOfArrays()):
            arr = attributes.GetArray(i)
            if arr is None or not arr.GetName():
                continue  # not a numeric array, or unnamed
            values = numpy_support.vtk_to_numpy(arr)
            for c, _, name in _array_components(arr)[1]:
                component = values if values.ndim == 1 else values[:, c]
                self.add(name, flatten(component), location)


def _structured_points(
    dataset: vtkImageData | vtkRectilinearGrid | vtkStructuredGrid,
    dims: tuple[int, int, int],
) -> npt.NDArray[np.float64]:
    """Return the ``(ni, nj, nk, 3)`` point coordinates of a structured block."""
    ni, nj, nk = dims

    if isinstance(dataset, vtkStructuredGrid):
        points = numpy_support.vtk_to_numpy(dataset.GetPoints().GetData())
        return points.astype(np.float64, copy=False).reshape((*dims, 3), order="F")

    if isinstance(dataset, vtkRectilinearGrid):
        xs = numpy_support.vtk_to_numpy(dataset.GetXCoordinates())
        ys = numpy_support.vtk_to_numpy(dataset.GetYCoordinates())
        zs = numpy_support.vtk_to_numpy(dataset.GetZCoordinates())
    else:  # vtkImageData
        ox, oy, oz = dataset.GetOrigin()
        sx, sy, sz = dataset.GetSpacing()
        xs = ox + sx * np.arange(ni, dtype=np.float64)
        ys = oy + sy * np.arange(nj, dtype=np.float64)
        zs = oz + sz * np.arange(nk, dtype=np.float64)

    grids = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack(grids, axis=-1).astype(np.float64, copy=False)


def _structured_dims(
    dataset: vtkImageData | vtkRectilinearGrid | vtkStructuredGrid,
) -> tuple[int, int, int]:
    """Return ``(imax, jmax, kmax)``, via the output-argument overload.

    Some VTK Python binding versions only expose ``GetDimensions(dims: list)`` (no
    zero-argument, tuple-returning overload) for these classes, so the output-argument
    form is used unconditionally for portability.
    """
    dims = [0, 0, 0]
    dataset.GetDimensions(dims)
    return (dims[0], dims[1], dims[2])


def _add_ordered_zone(
    ds: Any,
    title: str,
    dataset: vtkImageData | vtkRectilinearGrid | vtkStructuredGrid,
    time: dict[str, Any],
    copy: bool,
) -> int:
    """Add an ORDERED zone for a structured VTK block to *ds*.

    Returns:
        int: The number of zones added, 1.
    """
    dims = _structured_dims(dataset)
    cell_dims = tuple(max(n - 1, 1) for n in dims)

    zone = _ZoneData(copy)
    zone.add_points(_structured_points(dataset, dims))
    zone.add_arrays(
        dataset.GetPointData(),
        lambda values: values.reshape(dims, order="F"),
        ValueLocation.NODAL,
    )
    zone.add_arrays(
        dataset.GetCellData(),
        lambda values: values.reshape(cell_dims, order="F"),
        ValueLocation.CELL_CENTERED,
    )
    ds.create_ordered_zone(
        title=title,
        dimensions=dims,
        data=zone.data,
        locations=zone.locations,
        aux=_field_data_to_aux(dataset.GetFieldData()),
        **time,
    )
    return 1


# --------------------------------------------------------------------------------------
# Unstructured blocks
# --------------------------------------------------------------------------------------


def _as_unstructured_grid(dataset: vtkPointSet) -> vtkUnstructuredGrid:
    """Return *dataset* as a ``vtkUnstructuredGrid`` (converted if it is not one)."""
    if isinstance(dataset, vtkUnstructuredGrid):
        return dataset
    append = vtkAppendFilter()  # keeps every point and the cell order
    append.AddInputData(dataset)
    append.Update()
    return append.GetOutput()


def _cell_type_array(grid: vtkUnstructuredGrid) -> npt.NDArray[np.int64]:
    """Return the VTK cell type of every cell of *grid*."""
    types: Any = None
    get_types = getattr(grid, "GetCellTypes", None)  # VTK 9.6+, no arguments
    if get_types is not None:
        try:
            types = get_types()
        except TypeError:
            types = None
    if not isinstance(types, vtkDataArray):
        types = grid.GetCellTypesArray()
    if types is None:  # pragma: no cover - defensive, depends on VTK version
        return np.array(
            [grid.GetCellType(i) for i in range(grid.GetNumberOfCells())],
            dtype=np.int64,
        )
    return numpy_support.vtk_to_numpy(types).astype(np.int64, copy=False)


def _cell_connectivity(
    grid: vtkUnstructuredGrid,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the CSR ``(offsets, point_ids)`` of *grid*'s cells."""
    cells = grid.GetCells()
    offsets = numpy_support.vtk_to_numpy(cells.GetOffsetsArray())
    connectivity = numpy_support.vtk_to_numpy(cells.GetConnectivityArray())
    return offsets.astype(np.int64, copy=False), connectivity.astype(
        np.int64, copy=False
    )


def _gather_ranges(
    starts: npt.NDArray[np.int64], counts: npt.NDArray[np.int64]
) -> npt.NDArray[np.int64]:
    """Return ``concat(arange(s, s + c) for s, c in zip(starts, counts))``."""
    total = int(counts.sum())
    first = np.cumsum(counts) - counts
    return np.arange(total) - np.repeat(first - starts, counts)


def _reverse_ranges(
    starts: npt.NDArray[np.int64], counts: npt.NDArray[np.int64]
) -> npt.NDArray[np.int64]:
    """Return ``concat(arange(s + c - 1, s - 1, -1))`` for each ``(s, c)``."""
    total = int(counts.sum())
    first = np.cumsum(counts) - counts
    return np.repeat(starts + counts - 1 + first, counts) - np.arange(total)


def _csr_offsets(counts: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return offsets


def _next_in_loop(offsets: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Return, for each node of CSR loops, the position of the next node in its loop.

    Returns:
        NDArray: Position of the next node in the loop for every node.
    """
    following = np.arange(offsets[-1]) + 1
    nonempty = offsets[1:] > offsets[:-1]
    following[offsets[1:][nonempty] - 1] = offsets[:-1][nonempty]
    return following


def _polygon_face_map(
    offsets: npt.NDArray[np.int64],
    nodes: npt.NDArray[np.int64],
    points: npt.NDArray[np.float64],
) -> dict[str, npt.NDArray[np.int64]]:
    """Build the edge-based face map of a polygon zone from its node loops.

    Every polygon edge shared by two cells becomes one face whose left element is the
    first cell that uses it and whose right element is the other cell. When all points
    share one ``z`` the loops are first turned counterclockwise, which makes the left
    element really lie on the left of the edge's direction; otherwise each loop keeps
    the winding it has.

    Args:
        offsets: CSR offsets of each cell's loop in *nodes*.
        nodes: Concatenated 0-based node loops.
        points: ``(n, 3)`` coordinates indexed by node.

    Returns:
        dict:``face_nodes`` (flat, two per face), ``face_left_elements``, and
            ``face_right_elements`` (``-1`` for none), in terms of the node ids in
            *nodes*.

    Raises:
        ValueError: If an edge is used by more than two cells.
    """
    counts = np.diff(offsets)
    cell = np.repeat(np.arange(len(counts)), counts)
    if len(points) and np.ptp(points[:, 2]) == 0.0:
        x, y = points[nodes, 0], points[nodes, 1]
        following = _next_in_loop(offsets)
        area = np.bincount(cell, weights=x * y[following] - x[following] * y)
        flip = (area < 0)[cell]
        index = np.where(
            flip, _reverse_ranges(offsets[:-1], counts), np.arange(nodes.size)
        )
        nodes = nodes[index]

    following = _next_in_loop(offsets)
    a, b = nodes, nodes[following]
    width = int(nodes.max()) + 1 if nodes.size else 1
    key = np.minimum(a, b) * width + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    starts = np.flatnonzero(np.r_[True, sorted_key[1:] != sorted_key[:-1]])
    sizes = np.diff(np.r_[starts, len(order)])
    if sizes.size and sizes.max() > 2:
        raise ValueError("a polygon edge is shared by more than two cells")

    left_edge = order[starts]
    right_edge = np.where(sizes == 2, order[np.minimum(starts + 1, len(order) - 1)], -1)
    arrange = np.argsort(left_edge, kind="stable")
    left_edge, right_edge = left_edge[arrange], right_edge[arrange]
    return {
        "face_nodes": np.column_stack((a[left_edge], b[left_edge])).ravel(),
        "face_left_elements": cell[left_edge],
        "face_right_elements": np.where(
            right_edge >= 0, cell[np.maximum(right_edge, 0)], -1
        ),
    }


def _polyhedron_cell_faces(
    grid: vtkUnstructuredGrid, cell_ids: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the faces of the polyhedral cells *cell_ids* of *grid*.

    Returns:
        ``(faces_per_cell, nodes_per_face, nodes)`` with the faces of each cell listed
        in cell order and each face's nodes concatenated in ``nodes``.
    """
    faces = getattr(grid, "GetPolyhedronFaces", lambda: None)()
    locations = getattr(grid, "GetPolyhedronFaceLocations", lambda: None)()
    if faces is not None and locations is not None and locations.GetNumberOfCells():
        face_off = numpy_support.vtk_to_numpy(faces.GetOffsetsArray()).astype(np.int64)
        face_conn = numpy_support.vtk_to_numpy(faces.GetConnectivityArray()).astype(
            np.int64
        )
        loc_off = numpy_support.vtk_to_numpy(locations.GetOffsetsArray()).astype(
            np.int64
        )
        loc_conn = numpy_support.vtk_to_numpy(locations.GetConnectivityArray()).astype(
            np.int64
        )
        per_cell = loc_off[cell_ids + 1] - loc_off[cell_ids]
        face_ids = loc_conn[_gather_ranges(loc_off[cell_ids], per_cell)]
        per_face = face_off[face_ids + 1] - face_off[face_ids]
        return (
            per_cell,
            per_face,
            face_conn[_gather_ranges(face_off[face_ids], per_face)],
        )

    # Older VTK: one face stream, [nfaces, n0, ids..., n1, ids..., ...], per cell.
    per_cell = np.zeros(len(cell_ids), dtype=np.int64)
    per_face_list: list[int] = []
    node_list: list[int] = []
    stream = vtkIdList()
    for i, cell_id in enumerate(cell_ids.tolist()):
        grid.GetFaceStream(cell_id, stream)
        ids = [stream.GetId(j) for j in range(stream.GetNumberOfIds())]
        per_cell[i] = ids[0]
        pos = 1
        for _ in range(ids[0]):
            n = ids[pos]
            per_face_list.append(n)
            node_list.extend(ids[pos + 1 : pos + 1 + n])
            pos += n + 1
    return (
        per_cell,
        np.asarray(per_face_list, dtype=np.int64),
        np.asarray(node_list, dtype=np.int64),
    )


def _polyhedron_face_map(
    per_cell: npt.NDArray[np.int64],
    per_face: npt.NDArray[np.int64],
    nodes: npt.NDArray[np.int64],
    points: npt.NDArray[np.float64],
) -> dict[str, npt.NDArray[np.int64]]:
    """Build the face map of a polyhedron zone from each cell's own face list.

    A face listed by two cells is stored once, with the first cell as its left element
    (the face's right-hand-rule normal points out of the left element) and the second
    as its right element. A cell whose faces enclose a negative volume is listed
    inside out in VTK, and is turned around first so every face points outward.

    Args:
        per_cell: Number of faces of each cell.
        per_face: Number of nodes of each listed face.
        nodes: Concatenated 0-based nodes of the listed faces.
        points: ``(n, 3)`` coordinates indexed by node.

    Returns:
        dict: ``face_nodes`` (flat), ``face_node_counts``, ``face_left_elements`` and
            ``face_right_elements`` (``-1`` for none), in terms of the node ids in
            *nodes*.

    Raises:
        ValueError: If a face is listed by more than two cells.
    """
    cell = np.repeat(np.arange(len(per_cell)), per_cell)
    face_start = _csr_offsets(per_face)[:-1]

    # Signed volume of each cell from its faces, by the divergence theorem.
    owner = np.repeat(np.arange(len(per_face)), per_face)
    following = _next_in_loop(_csr_offsets(per_face))
    p = points[nodes] - points[nodes].mean(axis=0)
    area = 0.5 * np.add.reduceat(np.cross(p, p[following]), face_start, axis=0)
    volume = np.bincount(cell, weights=np.einsum("ij,ij->i", p[face_start], area) / 3.0)
    flip = (volume < 0)[cell]
    if flip.any():
        index = np.where(
            flip[owner],
            _reverse_ranges(face_start, per_face),
            np.arange(nodes.size),
        )
        nodes = nodes[index]

    # Match each face with the same node set listed by another cell.
    left = np.empty(0, dtype=np.int64)
    right = np.empty(0, dtype=np.int64)
    for size in np.unique(per_face):
        listed = np.flatnonzero(per_face == size)
        rows = nodes[face_start[listed][:, None] + np.arange(size)]
        rows.sort(axis=1)
        keys = (
            np
            .ascontiguousarray(rows)
            .view(np.dtype((np.void, rows.dtype.itemsize * int(size))))
            .ravel()
        )
        _, inverse, repeats = np.unique(keys, return_inverse=True, return_counts=True)
        if repeats.max() > 2:
            raise ValueError("a polyhedron face is shared by more than two cells")
        order = np.argsort(inverse, kind="stable")
        group = np.flatnonzero(np.r_[True, np.diff(inverse[order]) != 0])
        first = order[group]
        second = np.where(
            repeats == 2, order[np.minimum(group + 1, len(order) - 1)], -1
        )
        left = np.concatenate((left, listed[first]))
        right = np.concatenate((
            right,
            np.where(second >= 0, listed[np.maximum(second, 0)], -1),
        ))

    arrange = np.argsort(left, kind="stable")
    left, right = left[arrange], right[arrange]
    counts = per_face[left]
    return {
        "face_nodes": nodes[_gather_ranges(face_start[left], counts)],
        "face_node_counts": counts,
        "face_left_elements": cell[left],
        "face_right_elements": np.where(right >= 0, cell[np.maximum(right, 0)], -1),
    }


class _CellGroup:
    """The cells of one block that become one zone.

    Attributes:
        key: The cell dimension (1, 2 or 3) for classic cells, or the VTK type of
            polygons and polyhedra.
        cells: The cell ids of the block, in the order of the zone.
        types: The VTK cell types in the group.
    """

    def __init__(self, key: int, cells: npt.NDArray[np.int64], types: list[int]):
        self.key = key
        self.cells = cells
        self.types = types


def _group_cells(
    types: npt.NDArray[np.int64], femixed: bool
) -> tuple[list[_CellGroup], list[int]]:
    """Split the cells of a block into the zones they become.

    Classic cells are grouped by dimension, polygons and polyhedra each form their own
    group. In a FEMIXED zone the cells are put in section order, otherwise they keep
    the order of the block.

    Returns:
        The groups, in order of the first cell of each, and the VTK types that are not
        supported.
    """
    present, first_seen = np.unique(types, return_index=True)
    present = [int(t) for t in present[np.argsort(first_seen)]]
    unsupported = [
        t for t in present if t not in _CELLS and t not in (VTK_POLYGON, VTK_POLYHEDRON)
    ]

    keys: list[int] = []
    members: dict[int, list[int]] = {}
    for vtk_type in present:
        if vtk_type in unsupported:
            continue
        key = _CELLS[vtk_type][0] if vtk_type in _CELLS else vtk_type
        if key not in members:
            keys.append(key)
        members.setdefault(key, []).append(vtk_type)

    groups: list[_CellGroup] = []
    for key in keys:
        group_types = members[key]
        if femixed and len(group_types) > 1:
            ordered = [t for t in _SECTION_ORDER if t in group_types]
            cells = np.concatenate([np.flatnonzero(types == t) for t in ordered])
            group_types = ordered
        else:
            cells = np.flatnonzero(np.isin(types, group_types))
        groups.append(_CellGroup(key, cells, group_types))
    return groups, unsupported


def _cell_nodes(
    connectivity: npt.NDArray[np.int64],
    offsets: npt.NDArray[np.int64],
    cells: npt.NDArray[np.int64],
    width: int,
    vtk_type: int | None = None,
) -> npt.NDArray[np.int64]:
    """Return the ``(len(cells), width)`` point ids of cells of one size.

    The nodes of wedges, *vtk_type* ``VTK_WEDGE``, are put in Tecplot's prism order.
    """
    nodes = connectivity[offsets[cells][:, None] + np.arange(width)]
    if vtk_type == VTK_WEDGE and (order := _wedge_order()):
        nodes = nodes[:, list(order)]
    return nodes


def _add_fe_zones(
    ds: Any,
    title: str,
    dataset: vtkPointSet,
    time: dict[str, Any],
    copy: bool,
    femixed: bool,
) -> int:
    """Add the finite-element or face-based zones of an unstructured block to *ds*.

    One zone per cell dimension, and one each for polygons and polyhedra, see the
    module docstring. Unsupported cell types (triangle strip, vertex, ...) are skipped
    with a printed warning.

    Args:
        ds: The dataset being built.
        title: Title of the block.
        dataset: The block.
        time: ``solution_time`` and ``strand_id`` keywords for the zones.
        copy: Copy arrays that are views of VTK memory.
        femixed: Mixed classic cells become FEMIXED zones, else degenerate cells.

    Returns:
        int: The number of zones added.
    """
    grid = _as_unstructured_grid(dataset)
    types = _cell_type_array(grid)
    offsets, connectivity = _cell_connectivity(grid)
    points = numpy_support.vtk_to_numpy(grid.GetPoints().GetData())
    point_data, cell_data = grid.GetPointData(), grid.GetCellData()
    field_aux = _field_data_to_aux(dataset.GetFieldData())

    groups, unsupported = _group_cells(types, femixed)
    for vtk_type in sorted(unsupported):
        print(
            f"[TecplotTecioWriter] '{title}': skipping {int((types == vtk_type).sum())} "
            f"cell(s) of unsupported VTK cell type {vtk_type} (only line, triangle, "
            "quadrilateral, tetrahedron, hexahedron, wedge, pyramid, polygon, and "
            "polyhedron cells become Tecplot zones)."
        )

    added = 0
    for group in groups:
        cells = group.cells
        kwargs: dict[str, Any] = {}
        try:
            if group.key == VTK_POLYHEDRON:
                zone_type = ZoneType.FEPOLYHEDRON
                per_cell, per_face, face_nodes = _polyhedron_cell_faces(grid, cells)
                used = np.unique(face_nodes)
                kwargs = _polyhedron_face_map(per_cell, per_face, face_nodes, points)
            elif group.key == VTK_POLYGON:
                zone_type = ZoneType.FEPOLYGON
                starts = offsets[cells]
                sizes = offsets[cells + 1] - starts
                loops = connectivity[_gather_ranges(starts, sizes)]
                used = np.unique(loops)
                kwargs = _polygon_face_map(_csr_offsets(sizes), loops, points)
            elif len(group.types) == 1 and _CELLS[group.types[0]][2] is not None:
                _, width, zone_type, _ = _CELLS[group.types[0]]
                node_map = _cell_nodes(connectivity, offsets, cells, width)
                used = np.unique(node_map)
                kwargs = {"node_map": np.searchsorted(used, node_map)}
            elif femixed:
                zone_type = ZoneType.FEMIXED
                maps = [
                    _cell_nodes(
                        connectivity,
                        offsets,
                        cells[types[cells] == vtk_type],
                        _CELLS[vtk_type][1],
                        vtk_type,
                    )
                    for vtk_type in group.types
                ]
                used = np.unique(np.concatenate([m.ravel() for m in maps]))
                kwargs = {
                    "cell_shapes": [_CELLS[t][3] for t in group.types],
                    "node_maps": [np.searchsorted(used, m) for m in maps],
                }
            else:
                zone_type, columns = _DEGENERATE[group.key]
                node_map = np.empty(
                    (len(cells), len(columns[group.types[0]])), np.int64
                )
                for vtk_type in group.types:
                    rows = types[cells] == vtk_type
                    nodes = _cell_nodes(
                        connectivity,
                        offsets,
                        cells[rows],
                        _CELLS[vtk_type][1],
                        vtk_type,
                    )
                    node_map[rows] = nodes[:, list(columns[vtk_type])]
                used = np.unique(node_map)
                kwargs = {"node_map": np.searchsorted(used, node_map)}
        except ValueError as exc:
            print(
                f"[TecplotTecioWriter] '{title}': skipping "
                f"{', '.join(str(t) for t in group.types)} cells: {exc}."
            )
            continue
        if "face_nodes" in kwargs:
            kwargs["face_nodes"] = np.searchsorted(used, kwargs["face_nodes"])

        zone = _ZoneData(copy)
        zone.add_points(points[used].astype(np.float64, copy=False))
        zone.add_arrays(
            point_data, lambda values, ids=used: values[ids], ValueLocation.NODAL
        )
        zone.add_arrays(
            cell_data,
            lambda values, ids=cells: values[ids],
            ValueLocation.CELL_CENTERED,
        )
        zone_title = f"{title} ({zone_type.name})" if len(groups) > 1 else title
        common: dict[str, Any] = {
            "title": zone_title,
            "data": zone.data,
            "locations": zone.locations,
            "aux": dict(field_aux),
            "num_nodes": len(used),
            **time,
        }
        if zone_type is ZoneType.FEMIXED:
            ds.create_femixed_zone(**kwargs, **common)
        elif "node_map" in kwargs:
            ds.create_fe_zone(zone_type=zone_type, **kwargs, **common)
        else:
            ds.create_poly_zone(
                zone_type=zone_type, num_elements=len(cells), **kwargs, **common
            )
        added += 1
    return added


def _add_zones(
    ds: Any,
    name: str,
    dataset: vtkDataSet,
    time: dict[str, Any],
    copy: bool,
    femixed: bool,
) -> int:
    """Add the Tecplot zone(s) for one input block to *ds*.

    Returns:
        int: The number of zones added, 0 if the dataset type is unsupported.
    """
    if isinstance(dataset, (vtkImageData, vtkRectilinearGrid, vtkStructuredGrid)):
        return _add_ordered_zone(ds, name, dataset, time, copy)
    if isinstance(dataset, vtkPointSet):
        return _add_fe_zones(ds, name, dataset, time, copy, femixed)
    print(
        f"[TecplotTecioWriter] '{name}': dataset type {type(dataset).__name__} is not "
        "supported (expected a structured grid, polydata, or unstructured grid); "
        "skipping."
    )
    return 0


def _iter_blocks(data: vtkDataObject) -> list[tuple[str, vtkDataSet]]:
    """Return ``(title, dataset)`` for every non-empty leaf block of *data*.

    *data* may be a plain ``vtkDataSet`` (treated as a single block) or a
    (possibly nested) ``vtkMultiBlockDataSet``, whose leaves are visited via a
    composite-data iterator and named after their composite-data name, or
    ``"Zone <n>"`` (``n`` counting leaves from 0) if unnamed.
    """
    if isinstance(data, vtkMultiBlockDataSet):
        blocks: list[tuple[str, vtkDataSet]] = []
        it = data.NewIterator()
        it.UnRegister(None)
        it.VisitOnlyLeavesOn()
        it.InitTraversal()
        n = 0
        while not it.IsDoneWithTraversal():
            block = it.GetCurrentDataObject()
            if isinstance(block, vtkDataSet) and block.GetNumberOfPoints() > 0:
                meta = it.GetCurrentMetaData()
                name = (
                    meta.Get(vtkCompositeDataSet.NAME())
                    if meta is not None and meta.Has(vtkCompositeDataSet.NAME())
                    else f"Zone {n}"
                )
                blocks.append((name, block))
            n += 1
            it.GoToNextItem()
        return blocks
    if isinstance(data, vtkDataSet) and data.GetNumberOfPoints() > 0:
        return [("Zone 0", data)]
    return []


def _set_vector(ds: Any) -> None:
    """Advertise ``Common.UVar``/``VVar``/``WVar`` for a ``Velocity``/``Momentum`` array.

    Lets Tecplot 360 use the components of the vector array as its vector. Does
    nothing if the file names a vector already, or no array with a recognized name
    was decomposed.
    """
    if any(k in ds.reference.variable for k in ("u", "v", "w")):
        return
    vectors = ds.vectors
    for array_name in _VECTOR_ARRAY_NAMES:
        components = vectors.get(array_name)
        if components is None:
            continue
        ds.set_reference_variable(
            **dict(zip(("u", "v", "w"), components, strict=False))
        )
        if array_name == "Velocity":
            ds.set_reference_property(vector_vars_are_velocity=True)
        return


# ======================================================================================
# Writer
# ======================================================================================


@smproxy.writer(
    name="TecplotTecioWriter",
    label="Tecplot 360 Writer (TecIO)",
    extensions=_EXTENSIONS,
    file_description=_FILE_DESCRIPTION,
    support_reload=False,
)
@smproperty.input(name="Input", port_index=0)
@smdomain.datatype(
    dataTypes=["vtkDataSet", "vtkMultiBlockDataSet"], composite_data_supported=True
)
class TecplotWriter(VTKPythonAlgorithmBase):
    """Writes the input's current data as one Tecplot SZL/PLT/DAT file.

    One zone per leaf block (or a single zone for a non-composite input); see the
    module docstring for the full mapping, including variable decomposition, sharing,
    time steps and auxiliary data.
    """

    def __init__(self) -> None:
        """Initialize from VTK object."""
        super().__init__(nInputPorts=1, nOutputPorts=0, inputType="vtkDataObject")
        self._filename: str | None = None
        self._grid_filename: str | None = None
        self._merge_grids = True
        self._write_all_time_steps = False
        self._precision = 0
        self._strict = False

        # State of a write over all time steps
        self._time_steps: list[float] = []
        self._step = 0
        self._dataset: Any = None
        self._strands: dict[int, int] = {}

    # -- Properties -------------------------------------------------------------------

    @smproperty.stringvector(name="FileName", panel_visibility="never")
    @smdomain.filelist()
    def SetFileName(self, name: str | None) -> None:
        """Set the output path. Accepts ``.szplt``/``.plt``/``.bin``/``.dat``/``.tec``."""
        name = name or None
        if self._filename != name:
            self._filename = name
            self.Modified()

    @smproperty.stringvector(name="GridFileName", default_values=[""])
    @smdomain.filelist()
    @smhint.filechooser(extensions=_EXTENSIONS, file_description=_FILE_DESCRIPTION)
    def SetGridFileName(self, name: str | None) -> None:
        """Write the coordinates to this GRID file, the rest as a SOLUTION file.

        Leave empty to write one file with everything. Both files must have the same
        extension.
        """
        name = name or None
        if self._grid_filename != name:
            self._grid_filename = name
            self.Modified()

    @smproperty.xml("""
        <IntVectorProperty name="MergeGrids" command="SetMergeGrids"
                           number_of_elements="1" default_values="1">
          <BooleanDomain name="bool"/>
          <Documentation>
            Zones with the same grid share it in the file instead of storing it
            again: the coordinates and the connectivity.
          </Documentation>
        </IntVectorProperty>
    """)
    def SetMergeGrids(self, value: int) -> None:
        """Share the grid of zones that have the same one."""
        if self._merge_grids != bool(value):
            self._merge_grids = bool(value)
            self.Modified()

    @smproperty.xml("""
        <IntVectorProperty name="WriteAllTimeSteps" command="SetWriteAllTimeSteps"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
          <Documentation>
            Write every time step of the input to one file, each zone with its
            solution time, the zones of one block forming one strand.
          </Documentation>
        </IntVectorProperty>
    """)
    def SetWriteAllTimeSteps(self, value: int) -> None:
        """Write every time step of the input instead of the current one."""
        if self._write_all_time_steps != bool(value):
            self._write_all_time_steps = bool(value)
            self.Modified()

    @smproperty.xml("""
        <IntVectorProperty name="Precision" command="SetPrecision"
                           number_of_elements="1" default_values="0">
          <EnumerationDomain name="enum">
            <Entry value="0" text="Default"/>
            <Entry value="1" text="Single"/>
            <Entry value="2" text="Double"/>
          </EnumerationDomain>
          <Documentation>
            Precision of floating-point data in the file. Default keeps the precision
            of each array in SZPLT files, and for PLT and DAT files takes the
            narrowest that holds every array exactly.
          </Documentation>
        </IntVectorProperty>
    """)
    def SetPrecision(self, value: int) -> None:
        """Choose the precision of floating-point data, 0 for the format's default."""
        if self._precision != int(value):
            self._precision = int(value)
            self.Modified()

    @smproperty.xml("""
        <IntVectorProperty name="Strict" command="SetStrict"
                           number_of_elements="1" default_values="0">
          <BooleanDomain name="bool"/>
          <Documentation>
            Refuse to write a file that would emit a warning, for example data that
            departs from Tecplot conventions.
          </Documentation>
        </IntVectorProperty>
    """)
    def SetStrict(self, value: int) -> None:
        """Treat warnings while writing as errors."""
        if self._strict != bool(value):
            self._strict = bool(value)
            self.Modified()

    # -- Pipeline ---------------------------------------------------------------------

    def Write(self) -> None:
        """Run the pipeline so :meth:`RequestData` writes the file.

        ParaView's writer proxy calls this method when "Save Data" is used. A writer
        written with ``VTKPythonAlgorithmBase`` has no output port to pull on, so
        without it nothing is ever executed.
        """
        self.Modified()
        self.Update()

    def RequestInformation(self, request: Any, inInfoVec: Any, outInfoVec: Any) -> int:
        """Note the time steps of the input, for ``WriteAllTimeSteps``.

        Returns:
            int: ``1``, the VTK pipeline value for success.
        """
        info = inInfoVec[0].GetInformationObject(0)
        key = vtkStreamingDemandDrivenPipeline.TIME_STEPS()
        steps = info.Get(key) if info.Has(key) else None
        self._time_steps = (
            list(steps) if self._write_all_time_steps and steps is not None else []
        )
        return 1

    def RequestUpdateExtent(self, request: Any, inInfoVec: Any, outInfoVec: Any) -> int:
        """Ask the input for the time step being written.

        Returns:
            int: ``1``, the VTK pipeline value for success.
        """
        if self._time_steps:
            info = inInfoVec[0].GetInformationObject(0)
            info.Set(
                vtkStreamingDemandDrivenPipeline.UPDATE_TIME_STEP(),
                self._time_steps[self._step],
            )
        return 1

    def RequestData(self, request: Any, inInfoVec: Any, outInfoVec: Any) -> int:
        """Write the current input to :attr:`_filename`.

        With ``WriteAllTimeSteps`` each call adds one time step of the input, and the
        pipeline is asked to run again until the last one, when the file is written.

        Returns:
            int: ``1`` on success, ``0`` if nothing was written (the reason is printed).
        """
        if tecio is None:
            print(
                "[TecplotTecioWriter] The 'tecio' package is not importable in "
                f"ParaView's Python environment ({_TECIO_IMPORT_ERROR!r}). Install "
                "tecio (and make sure the TecIO shared library can be located, e.g. "
                "via the TECIO_LIB environment variable) in the Python interpreter "
                "ParaView uses, then reload this plugin."
            )
            return 0
        if not self._filename:
            print("[TecplotTecioWriter] No output FileName set; nothing written.")
            return 0

        transient = bool(self._time_steps)
        if self._step == 0:
            self._dataset = tecio.Dataset(title="ParaView export")
            self._strands = {}
        ds = self._dataset
        input0 = self.GetInputData(inInfoVec, 0, 0)
        try:
            self._add_input(ds, input0, transient)
        except Exception as exc:  # noqa: BLE001 - report instead of failing the GUI
            print(f"[TecplotTecioWriter] Error converting the input: {exc}")
            self._finish(request)
            return 0

        if transient and self._step < len(self._time_steps) - 1:
            self._step += 1
            request.Set(vtkStreamingDemandDrivenPipeline.CONTINUE_EXECUTING(), 1)
            return 1

        self._finish(request)
        return self._write(ds, input0)

    def _finish(self, request: Any) -> None:
        """End a write over all time steps, if one is going on."""
        self._step = 0
        self._dataset = None
        request.Remove(vtkStreamingDemandDrivenPipeline.CONTINUE_EXECUTING())

    def _add_input(self, ds: Any, data: vtkDataObject, transient: bool) -> None:
        """Add the zones of the current input to *ds*.

        Zones of a time step get its solution time, and the n-th zone of every step
        strand ID n. Their grids are compared with the first zone of their strand.
        """
        femixed = (self._filename or "").lower().endswith(".szplt")
        first = ds.num_zones
        for name, dataset in _iter_blocks(data):
            time: dict[str, Any] = {}
            if transient:
                time = {
                    "solution_time": float(self._time_steps[self._step]),
                    "strand_id": ds.num_zones - first + 1,
                }
            if _add_zones(ds, name, dataset, time, transient, femixed):
                _define_groups(ds, dataset)
        if ds.num_zones == first:
            return

        if not ds.grid:
            ds.set_grid(*_GRID)
        if transient and self._merge_grids:
            for index in range(first, ds.num_zones):
                strand = ds.zones[index].strand_id
                source = self._strands.setdefault(strand, index)
                if source != index:
                    ds.merge_grids(zones=[source, index])
                    ds.merge_connectivity(zones=[source, index])

    def _write(self, ds: Any, data: vtkDataObject) -> int:
        """Write *ds* to the output file, with the field data of the input *data*.

        Returns:
            int: ``1`` on success, ``0`` if nothing was written (the reason is printed).
        """
        if ds.num_zones == 0:
            print(
                f"[TecplotTecioWriter] '{self._filename}': no zone could be built from "
                "the input (see warnings above)."
            )
            return 0

        dataset_aux, var_aux = _split_variable_aux(
            _field_data_to_aux(data.GetFieldData()), list(ds.variable_names)
        )
        ds.auxdata.update(dataset_aux)
        for name, items in var_aux.items():
            ds.get_var_auxdata(name).update(items)

        options: dict[str, Any] = {}
        if self._precision in _PRECISIONS:
            options["precision"] = _PRECISIONS[self._precision]
        try:
            _set_vector(ds)
            if self._merge_grids and not self._time_steps:
                ds.merge_grids()
                ds.merge_connectivity()
            ds.write(
                self._filename,
                grid=self._grid_filename or "auto",
                strict=self._strict,
                skip_empty_zones=True,
                **options,
            )
        except Exception as exc:  # noqa: BLE001 - report; no partial file is left
            print(f"[TecplotTecioWriter] Error writing '{self._filename}': {exc}")
            return 0
        return 1
