"""Python interface for reading and writing Tecplot data files.

Wraps the TecIO C library for ``.szplt``, ``.plt``, and ``.dat`` formats.
Requires Python 3.10+, NumPy, and a Tecplot 360 installation.
"""

# ruff: noqa: A004

from importlib import metadata

try:
    __version__ = metadata.version("tecio")
except metadata.PackageNotFoundError:
    __version__ = "0.5.2"

from . import cli, libtecio
from ._aliases import ALIAS_FILE_NAME, find_alias_file, read_alias_file
from ._auxdata import AuxData
from ._constants import (
    Boolean,
    DataPacking,
    DataType,
    Debug,
    FaceNeighborMode,
    FeCellShape,
    FileFormat,
    FileType,
    ValueLocation,
    VarStatus,
    ZoneType,
)
from ._containers import VariableList, ZoneList
from ._criteria import Criterion, var
from ._dat_read import TecplotDatReader
from ._dat_write import TecplotDatWriter
from ._dataset import Dataset
from ._elements import (
    UNKNOWN_SHAPE,
    cell_face_neighbors,
    classify_cells,
    collapse_cells,
    collapsed_zone_type,
    degenerate_edges,
    expand_cells,
    match_cells,
    match_nodes,
    shape_counts,
    split_cells_by_shape,
)
from ._io import (
    AppendReadWrite,
    AppendWrite,
    FileSummary,
    ZoneSummary,
    get_file_type,
    get_num_variables,
    get_num_zones,
    get_title,
    get_variable_list,
    get_zone_list,
    open,
    peek,
)
from ._lines import LineBatch
from ._load import load_tecplot
from ._located import (
    Located,
    PassiveVariable,
    SharingWarning,
    ignore_divide_by_zero,
)
from ._plt_read import TecplotPltReader
from ._plt_write import TecplotPltWriter
from ._reader import (
    TecplotAuxDataReader,
    TecplotFEMixedZoneReader,
    TecplotFEZoneReader,
    TecplotOrderedZoneReader,
    TecplotPolyZoneReader,
    TecplotReader,
    TecplotVariableReader,
    TecplotZoneReader,
)
from ._reference import ReferenceWarning
from ._szl_read import TecplotSzlReader
from ._szl_write import TecplotSzlWriter
from ._variable import Sharing, Variable
from ._vectors import (
    TENSOR_LABELS,
    VECTOR_LABELS,
    ComponentWarning,
    Tensor,
    Vector,
    euler_matrix,
    rotation_matrix,
)
from ._writer import EmptyZoneWarning, TecplotWriter
from ._zone import Zone
from .plotting import plot

# Ensure these display as their canonical public name in docs and help(),
# rather than the private module they're actually defined in.
open.__module__ = "tecio"
for _func in (
    cell_face_neighbors,
    classify_cells,
    collapse_cells,
    collapsed_zone_type,
    degenerate_edges,
    expand_cells,
    find_alias_file,
    ignore_divide_by_zero,
    load_tecplot,
    match_cells,
    euler_matrix,
    rotation_matrix,
    match_nodes,
    read_alias_file,
    shape_counts,
    split_cells_by_shape,
):
    _func.__module__ = "tecio"
del _func
for _cls in (
    Dataset,
    LineBatch,
    Zone,
    Variable,
    AuxData,
    AppendWrite,
    AppendReadWrite,
    ZoneList,
    VariableList,
    TecplotReader,
    TecplotZoneReader,
    TecplotOrderedZoneReader,
    TecplotFEZoneReader,
    TecplotFEMixedZoneReader,
    TecplotPolyZoneReader,
    TecplotVariableReader,
    TecplotAuxDataReader,
    TecplotSzlReader,
    TecplotPltReader,
    TecplotDatReader,
    TecplotWriter,
    TecplotSzlWriter,
    TecplotPltWriter,
    TecplotDatWriter,
    EmptyZoneWarning,
    SharingWarning,
    ReferenceWarning,
    ComponentWarning,
    Located,
    PassiveVariable,
    Sharing,
    Vector,
    Tensor,
    Boolean,
    DataPacking,
    DataType,
    Debug,
    FaceNeighborMode,
    FeCellShape,
    FileFormat,
    FileType,
    ValueLocation,
    VarStatus,
    ZoneType,
):
    _cls.__module__ = "tecio"
del _cls

__all__ = [
    "libtecio",
    "open",
    "peek",
    "get_variable_list",
    "get_zone_list",
    "get_num_zones",
    "get_num_variables",
    "get_title",
    "get_file_type",
    "FileSummary",
    "ZoneSummary",
    "cli",
    "Dataset",
    "LineBatch",
    "Zone",
    "Variable",
    "AuxData",
    "AppendWrite",
    "AppendReadWrite",
    "ZoneList",
    "VariableList",
    "TecplotReader",
    "TecplotZoneReader",
    "TecplotOrderedZoneReader",
    "TecplotFEZoneReader",
    "TecplotFEMixedZoneReader",
    "TecplotPolyZoneReader",
    "TecplotVariableReader",
    "TecplotAuxDataReader",
    "TecplotSzlReader",
    "TecplotPltReader",
    "TecplotDatReader",
    "TecplotWriter",
    "TecplotSzlWriter",
    "TecplotPltWriter",
    "TecplotDatWriter",
    "EmptyZoneWarning",
    "SharingWarning",
    "ReferenceWarning",
    "ComponentWarning",
    "Located",
    "PassiveVariable",
    "Sharing",
    "Vector",
    "Tensor",
    "Criterion",
    "var",
    "plot",
    "VECTOR_LABELS",
    "TENSOR_LABELS",
    "rotation_matrix",
    "euler_matrix",
    "ignore_divide_by_zero",
    "load_tecplot",
    "ALIAS_FILE_NAME",
    "find_alias_file",
    "read_alias_file",
    "UNKNOWN_SHAPE",
    "cell_face_neighbors",
    "classify_cells",
    "collapse_cells",
    "collapsed_zone_type",
    "degenerate_edges",
    "expand_cells",
    "match_cells",
    "match_nodes",
    "shape_counts",
    "split_cells_by_shape",
    "Boolean",
    "DataPacking",
    "DataType",
    "Debug",
    "FaceNeighborMode",
    "FeCellShape",
    "FileFormat",
    "FileType",
    "ValueLocation",
    "VarStatus",
    "ZoneType",
]

_STANDARD_MODULE_ATTRIBUTES = (
    "__name__",
    "__file__",
    "__path__",
    "__doc__",
    "__all__",
    "__package__",
    "__version__",
    "__cached__",
    "__spec__",
)


# Only public API visible to user
def __dir__() -> list:  # pragma: no cover
    return sorted((*_STANDARD_MODULE_ATTRIBUTES, *__all__))
