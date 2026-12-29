"""In-memory Tecplot dataset.

A :class:`Dataset` holds a complete dataset in memory: title, variables, zones, and
auxiliary data. It can start empty and be filled, be read from one or more files of
any supported format, or be combined from other datasets and zones, and it can be
written to a file at any point. It is the mutable counterpart of
:class:`~tecio.TecplotReader` and exposes the same interface (``title``,
``variables``, ``zones``, ``auxdata``, ...), so code written against a reader also
works on a dataset.

Access model::

    ds = tecio.Dataset("flow.szplt")
    ds.variable_names  # variable names, in order
    ds.zones[0]  # Zone, by 0-based index or title
    ds.zones[0].variables["p"]  # Variable (.values, .value_location, .auxdata)
    ds.zones[0]["p"]  # ndarray | None

Rules a dataset maintains:

    * Every zone holds every variable of the dataset. A variable created in one zone
      is created passive in all other zones, and a zone that is added brings its
      variables along, passive in the zones already there.
    * Zones share variable data and connectivity by holding the same array objects.
      Which zone writes an array and which zones share it is worked out when the
      dataset is written, from the zones and variables being written. Removing a
      zone, reordering zones, combining datasets, or writing a subset therefore
      branches or keeps sharing automatically.
    * The grid and the reference state that Tecplot 360 looks for are kept apart from
      the auxiliary data, as variable names and typed values, see :attr:`reference`.
      They are read from and written to the ``Common.*`` dataset auxiliary data,
      where a file numbers its variables from 1.

Example:
    Combine two files, share the grid of matching zones, and write a subset::

        ds = tecio.Dataset("step_1.plt", grid=["X", "Y", "Z"])
        ds.merge("step_2.plt", merge_grids=True)
        ds.zones[0]["Q"] = q  # passive in every other zone
        ds.write("out.szplt", variables=["X", "Y", "Z", "Q"])
"""

from __future__ import annotations

import builtins
import math
import os
import uuid
import warnings
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast, overload

import numpy as np
import numpy.typing as npt

from ._aliases import Aliases, alias_groups
from ._auxdata import AuxData
from ._constants import (
    DataType,
    FaceNeighborMode,
    FeCellShape,
    FileType,
    ValueLocation,
    ZoneType,
)
from ._containers import ZoneList
from ._criteria import CellRule
from ._elements import match_cells, match_nodes
from ._io import _validated_ext
from ._io import open as tecio_open
from ._located import PassiveVariable, SharingWarning, ZoneView, clamp_division
from ._nondim import (
    METHODS,
    PAIRS,
    VELOCITY,
    NondimState,
    carry_state,
    check_scale,
    get_state,
    set_state,
    statistic,
    velocity_scale,
)
from ._reader import (
    TecplotFEMixedZoneReader,
    TecplotFEZoneReader,
    TecplotOrderedZoneReader,
    TecplotPolyZoneReader,
    TecplotReader,
    TecplotZoneReader,
)
from ._reference import (
    CONSTANT_AUX,
    CONSTANTS,
    DENSITY_INCOMPRESSIBLE,
    DENSITY_REFERENCE,
    NONDIM_METHOD,
    NONDIM_SCALE,
    PROPERTIES,
    PROPERTY_AUX,
    REFERENCE_VARIABLES,
    ZONE_PROPERTIES,
    DatasetReference,
    ReferenceValue,
    ReferenceWarning,
    coerce_value,
    format_value,
    has_compressible,
    parse_value,
    plan_variables,
    read_rules,
    warn_incompressible,
)
from ._subset import Condition, fe_to_ordered, ordered_to_fe, where_zone
from ._szl_write import TecplotSzlWriter
from ._utils import public_dir
from ._validate import check_format, check_precision, file_precision, finish
from ._variable import Variable, as_value_location, check_name
from ._varmeta import LABEL_KEY, UNITS_KEY, VariableMeta
from ._vectors import (
    KINDS,
    ComponentWarning,
    Tensor,
    Vector,
    component_order,
    find_groups,
    group_labels,
    name_candidates,
    partial_groups,
    plane_axes,
    restrict_rotation,
    space_rotation,
    strip_unit,
)
from ._writer import EmptyZoneWarning, TecplotWriter, poly_face_kwargs
from ._zone import (
    CLASSIC_FE_TYPES,
    GLOBAL_MODES,
    POLY_TYPES,
    Connectivity,
    FaceMap,
    NodeMap,
    SectionMaps,
    Zone,
    _as_sizes,
    _cell_dims,
    _free_strand,
    _Plan,
    _strand,
    as_zone_type,
    remap_face_neighbor_zones,
)

if TYPE_CHECKING:
    from ._lines import LineBatch
    from .plotting import PlotAccessor

__all__ = ["Dataset"]

# Keyword to dataset auxiliary data name of the variables Tecplot 360 looks for. A
# file holds each as a 1-based variable number.
GRID_VARIABLES: dict[str, str] = {
    "x": "Common.XVar",
    "y": "Common.YVar",
    "z": "Common.ZVar",
}
_VARIABLE_NAMES: dict[str, str] = {**GRID_VARIABLES, **REFERENCE_VARIABLES}
_VARIABLE_KEYWORDS: dict[str, str] = {
    name: keyword for keyword, name in _VARIABLE_NAMES.items()
}

# Grids stored in the same order are equal when no coordinate differs by more than
# this fraction of the largest absolute value of the variable. Text files round their
# values.
GRID_RTOL = 0.0

JOINS: tuple[str, ...] = ("outer", "inner", "left")

# Variable names taken for a grid coordinate when none is assigned, per axis.
_AXIS_NAME_FORMATS: tuple[str, ...] = (
    "{0}",
    "{0}-coordinate",
    "{0} coordinate",
    "coordinate {0}",
    "coord-{0}",
    "coord{0}",
    "{0}coord",
    "{0}_coord",
    "{0}grid",
    "{0}-grid",
    "{0}_grid",
    "{0} grid",
    "{0}-coord",
    "{0}_coordinate",
    "coordinate{0}",
    "coordinate_{0}",
    "coord_{0}",
    "grid{0}",
    "grid_{0}",
    "grid-{0}",
    "grid {0}",
)

ZoneKeys = Iterable[int | str] | int | str | None
VariableKeys = Iterable[int | str] | int | str | None


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _as_index(key: object, count: int, kind: str) -> int:
    """Return *key* as a 0-based index into *count* items, negative from the end.

    Raises:
        TypeError: If *key* is not an integer.
        IndexError: If the index is out of range.
    """
    if isinstance(key, bool) or not isinstance(key, (int, np.integer)):
        raise TypeError(
            f"A {kind} key must be a name (str) or 0-based index (int), got {key!r}"
        )
    index = int(key)
    if not -count <= index < count:
        raise IndexError(f"{kind.capitalize()} index {index} out of range [0, {count})")
    return index % count


def _select(
    keys: Iterable[int | str] | int | str | None,
    names: Sequence[str],
    kind: str,
    *,
    all_matches: bool = False,
    missing_ok: bool = False,
) -> list[int]:
    """Return the 0-based indices that *keys* select among *names*.

    Args:
        keys: ``None`` for everything, one key, or an iterable of keys. A key is a
            0-based index or an exact name.
        names: Names of the items, in order.
        kind: ``"variable"`` or ``"zone"``, for error messages.
        all_matches: A name selects every item of that name instead of the first,
            and each item is selected once, where it is first selected.
        missing_ok: Skip a name that is not in *names* instead of raising.

    Raises:
        KeyError: If a name is not in *names*.
    """
    if keys is None:
        return list(range(len(names)))
    listed = [keys] if isinstance(keys, (str, int, np.integer)) else list(keys)
    indices: list[int] = []
    # The items of each name, found once for all keys
    by_name: dict[str, list[int]] | None = None
    if any(isinstance(key, str) for key in listed):
        by_name = {}
        for i, name in enumerate(names):
            by_name.setdefault(name, []).append(i)
    done: set[str] = set()
    for key in listed:
        if isinstance(key, str):
            assert by_name is not None
            matches = by_name.get(key, [])
            if not matches and not missing_ok:
                raise KeyError(f"No {kind} named {key!r}. Available: {list(names)}")
            if all_matches:
                if key not in done:
                    done.add(key)
                    indices += matches
            else:
                indices += matches[:1]
        else:
            indices.append(_as_index(key, len(names), kind))
    return list(dict.fromkeys(indices)) if all_matches else indices


def _unique_names(names: Sequence[str]) -> list[str]:
    """Return *names* with repeated names numbered, a dataset needs distinct ones."""
    seen: dict[str, int] = {}
    unique: list[str] = []
    for name in names:
        count = seen.get(name, 0) + 1
        seen[name] = count
        unique.append(name if count == 1 else f"{name} ({count})")
    if len(seen) != len(names):
        warnings.warn(
            "Repeated variable names were numbered to tell them apart: "
            f"{[name for name, count in seen.items() if count > 1]}",
            stacklevel=4,
        )
    return unique


def _grid_candidates(names: Sequence[str]) -> list[dict[str, str]]:
    """Return the ways *names* name coordinates, ``{axis: variable}``, best first.

    Each is the variables of one spelling of :data:`_AXIS_NAME_FORMATS` (``x``,
    ``xgrid``, ``CoordinateX``, ...), in any case and with a unit in brackets at the
    end left out. The spellings that name more axes come first.
    """
    plain = {strip_unit(n).lower(): n for n in reversed(names)}
    found: list[dict[str, str]] = []
    for fmt in _AXIS_NAME_FORMATS:
        axes = {a: plain[fmt.format(a)] for a in "xyz" if fmt.format(a) in plain}
        if axes and axes not in found:
            found.append(axes)
    return sorted(found, key=lambda axes: -len(axes))


def _guess_axes(names: Sequence[str]) -> dict[str, str]:
    """Return the variables of *names* that look like coordinates, ``{axis: name}``.

    The spelling that names the most axes is taken, and an axis it does not name is
    taken from the next spelling that does, so ``X, Y, z_grid`` is a 3-D grid.
    """
    found = _grid_candidates(names)
    grid: dict[str, str] = {}
    for axis in "xyz":
        name = next((axes[axis] for axes in found if axis in axes), None)
        if name is not None and name not in grid.values():
            grid[axis] = name
    return grid


def _guess_grid(names: Sequence[str]) -> list[str]:
    """Return the variables of *names* that look like X, Y, and Z coordinates."""
    return list(_guess_axes(names).values())


def _merge_aux(target: AuxData, source: Mapping[str, str]) -> None:
    """Add the items of *source* that *target* does not have yet."""
    for key, value in source.items():
        target.setdefault(key, value)


def _same_values(a: npt.NDArray[Any], b: npt.NDArray[Any], atol: float) -> bool:
    """Return whether two arrays of one dtype hold the same values to within *atol*."""
    if a is b:
        return True
    if a.size != b.size:
        return False
    if a.shape != b.shape:
        b = b.reshape(a.shape)
    if atol == 0.0 or a.size == 0:
        return bool(np.array_equal(a, b))
    return bool(np.allclose(a, b, rtol=0.0, atol=atol))


def _is_frame(source: object) -> bool:
    """Return whether *source* looks like a pandas or polars data frame."""
    return hasattr(source, "columns") and hasattr(source, "__getitem__")


def _frame_columns(frame: Any) -> dict[str, npt.NDArray[Any]]:
    """Return the numeric columns of a data frame as ``{name: array}``."""
    data: dict[str, npt.NDArray[Any]] = {}
    skipped: list[str] = []
    for column in frame.columns:
        series = frame[column]
        values = np.asarray(
            series.to_numpy() if hasattr(series, "to_numpy") else series
        )
        if values.dtype.kind in "fiub":
            data[str(column)] = values
        else:
            skipped.append(str(column))
    if skipped:
        warnings.warn(
            f"Columns that are not numeric were left out: {skipped}", stacklevel=4
        )
    return data


# --------------------------------------------------------------------------------------
# Reading zones
# --------------------------------------------------------------------------------------


def _connectivity_owner(zones: ZoneList[TecplotZoneReader], index: int) -> int:
    """Return the index of the zone that holds the connectivity of zone *index*."""
    owner = index
    for _ in range(len(zones)):
        source = getattr(zones[owner], "shared_connectivity", None)
        if source is None or source == owner or not 0 <= source < len(zones):
            break
        owner = source
    return owner


def _variable_owner(zones: ZoneList[TecplotZoneReader], index: int, var: int) -> int:
    """Return the index of the zone that holds variable *var* of zone *index*."""
    owner = index
    for _ in range(len(zones)):
        source = zones[owner].variables[var].shared_zone
        if source is None or source == owner or not 0 <= source < len(zones):
            break
        owner = source
    return owner


def _read_connectivity(zone: TecplotZoneReader) -> Connectivity:
    """Return the connectivity of a finite-element zone, read from its file.

    Raises:
        ValueError: If the connectivity cannot be resolved.
        NotImplementedError: If the zone is of an unknown kind.
    """
    if isinstance(zone, TecplotFEZoneReader):
        node_map = zone.node_map
        if node_map is None:
            raise ValueError(f"Cannot resolve the connectivity of zone {zone.title!r}.")
        mode = zone.face_neighbor_mode
        neighbors = None if mode is None else zone.get_face_connections()
        return NodeMap(node_map, zone.num_nodes, neighbors, mode)
    if isinstance(zone, TecplotFEMixedZoneReader):
        return SectionMaps(zone.section_shapes, zone.node_maps, zone.num_nodes)
    if isinstance(zone, TecplotPolyZoneReader):
        boundary = zone.num_boundary_faces > 0
        return FaceMap(
            zone.face_nodes,
            zone.face_node_counts if zone.zone_type is ZoneType.FEPOLYHEDRON else None,
            zone.face_left_elements,
            zone.face_right_elements,
            zone.num_nodes,
            zone.num_elements,
            zone.boundary_connection_counts if boundary else None,
            zone.boundary_connection_elements if boundary else None,
            zone.boundary_connection_zones if boundary else None,
        )
    raise NotImplementedError(
        f"Zone {zone.title!r} is not an ordered, FE, FEMIXED or poly zone."
    )


def _read_zones(
    zones: ZoneList[TecplotZoneReader],
    zone_indices: Sequence[int],
    var_indices: Sequence[int],
    names: Sequence[str],
    connectivity: bool = True,
) -> list[Zone]:
    """Return the selected zones of a file, read into memory.

    Shared variables and connectivity are read once and referenced by every zone
    sharing them, also when the zone they are shared from is not selected. Without
    *connectivity*, as for a SOLUTION file, whose GRID file holds it, the zones only
    get their sizes.
    """
    arrays: dict[tuple[int, int], npt.NDArray[Any]] = {}
    read: dict[int, Connectivity] = {}
    uids: list[object | None] = [None] * len(zones)
    loaded: list[Zone] = []
    for index in zone_indices:
        source = zones[index]
        zone = object.__new__(Zone)
        zone._init_base(
            source.title,
            source.zone_type,
            source.solution_time,
            source.strand_id,
            source.auxdata,
        )
        if isinstance(source, TecplotOrderedZoneReader):
            zone._dims = source.dimensions
        elif not connectivity:
            sized = cast(
                "TecplotFEZoneReader | TecplotFEMixedZoneReader | TecplotPolyZoneReader",
                source,
            )
            zone._sizes = _as_sizes(
                sized.zone_type,
                sized.num_nodes,
                sized.num_elements,
                getattr(sized, "num_faces", None),
            )
        else:
            owner = _connectivity_owner(zones, index)
            conn = read.get(owner)
            if conn is None:
                conn = read[owner] = _read_connectivity(zones[owner])
            zone._conn = conn

        ref = weakref.ref(zone)
        readers = source.variables
        for var_index, name in zip(var_indices, names, strict=True):
            var = Variable._passive(name, ref)
            reader = readers[var_index]
            if not reader.is_passive():
                key = (_variable_owner(zones, index, var_index), var_index)
                values = arrays.get(key)
                if values is None:
                    values = reader.values
                if values is not None and values.size:
                    var._values, var._location = zone._fit_to(
                        zone._dims, values, reader.value_location, name
                    )
                    arrays.setdefault(key, cast("npt.NDArray[Any]", var._values))
            zone._vars.append(var)
        uids[index] = zone._uid
        loaded.append(zone)

    # Zones named by cross-zone connectivity are positions in this file
    frame = tuple(uids)
    for conn in read.values():
        if (isinstance(conn, NodeMap) and conn.face_neighbor_mode in GLOBAL_MODES) or (
            isinstance(conn, FaceMap) and conn.boundary_connection_zones is not None
        ):
            conn.zone_frame = frame
    return loaded


# --------------------------------------------------------------------------------------
# Containers
# --------------------------------------------------------------------------------------


class _DatasetZones(ZoneList[Zone]):
    """Zones of a dataset: a :class:`~tecio.ZoneList` that can also be modified.

    Indexing takes a 0-based index, a slice, or a zone title (the first zone with
    that title). Zones are added, replaced, and removed as in a ``list``::

        ds.zones.append(zone)
        ds.zones[2] = zone
        del ds.zones[0]
        zone = ds.zones.pop()
    """

    __slots__ = ("_dataset",)

    def __init__(self, dataset: Dataset) -> None:
        super().__init__(dataset._zones)
        self._dataset = dataset

    @overload
    def __getitem__(self, key: int | str) -> Zone: ...
    @overload
    def __getitem__(self, key: slice) -> ZoneList[Zone]: ...

    def __getitem__(self, key: int | str | slice) -> Zone | ZoneList[Zone]:
        """Return a zone by index or title, or a :class:`~tecio.ZoneList` for a slice.

        Returns:
            The zone, or the zones of a slice.

        Raises:
            KeyError: If no zone has the title *key*.
        """
        if isinstance(key, slice):
            return ZoneList(self._items[key])
        if isinstance(key, str):
            for zone in self._items:
                if zone._title == key:
                    return zone
            raise KeyError(f"No zone titled {key!r}.")
        return self._items[key]

    def __setitem__(self, index: int, zone: Zone) -> None:
        """Replace the zone at *index*, the replaced zone leaves the dataset."""
        position = _as_index(index, len(self._items), "zone")
        self._dataset._check_new_zone(zone, replacing=position)
        self._dataset._replace_zone(position, zone)

    def __delitem__(self, key: int | str | slice) -> None:
        """Remove the zone at an index, the zones of a slice, or of a title."""
        if isinstance(key, slice):
            self._dataset.delete_zones(range(*key.indices(len(self._items))))
        else:
            self._dataset.delete_zones(key)

    def append(self, zone: Zone) -> None:
        """Add *zone* after the last zone."""
        self._dataset.add_zone(zone)

    def insert(self, index: int, zone: Zone) -> None:
        """Add *zone* before the zone at *index*."""
        self._dataset.add_zone(zone, index)

    def extend(self, zones: Iterable[Zone]) -> None:
        """Add every zone of *zones* after the last zone."""
        for zone in list(zones):
            self._dataset.add_zone(zone)

    def pop(self, key: int | str = -1) -> Zone:
        """Remove and return the zone at *key*, by default the last one.

        Returns:
            The removed zone, which belongs to no dataset.
        """
        return self._dataset.pop_zone(key)

    def remove(self, zone: Zone) -> None:
        """Remove *zone* from the dataset."""
        self._dataset.pop_zone(self._items.index(zone))

    def index(self, zone: Zone) -> int:
        """Return the 0-based index of *zone*."""
        return self._items.index(zone)

    def clear(self) -> None:
        """Remove every zone."""
        self._dataset.delete_zones(range(len(self._items)))

    def sort(
        self, *, key: Callable[[Zone], Any] | None = None, reverse: bool = False
    ) -> None:
        """Sort the zones in place, for example by ``lambda z: z.solution_time``.

        Raises:
            TypeError: If *key* is omitted, zones have no order of their own.
        """
        if key is None:
            raise TypeError("sort() needs a key, e.g. key=lambda z: z.solution_time")
        self._items.sort(key=key, reverse=reverse)


class _DatasetVariables(Sequence[str]):
    """Variable names of a dataset, in order.

    Compares equal to a list of the same names. Variables are removed with
    ``del ds.variable_names["p"]`` or ``ds.variable_names.pop("p")``.
    """

    __slots__ = ("_dataset",)

    def __init__(self, dataset: Dataset) -> None:
        self._dataset = dataset

    @overload
    def __getitem__(self, index: int) -> str: ...
    @overload
    def __getitem__(self, index: slice) -> list[str]: ...

    def __getitem__(self, index: int | slice) -> str | list[str]:
        return self._dataset._var_names[index]

    def __len__(self) -> int:
        return len(self._dataset._var_names)

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._dataset._var_names))

    def __contains__(self, name: object) -> bool:
        return name in self._dataset._var_pos

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _DatasetVariables):
            return self._dataset._var_names == other._dataset._var_names
        if isinstance(other, (list, tuple)):
            return self._dataset._var_names == list(other)
        return NotImplemented

    __hash__ = None

    def __repr__(self) -> str:  # pragma: no cover
        return repr(self._dataset._var_names)

    def __delitem__(self, key: int | str) -> None:
        """Remove a variable from every zone."""
        self._dataset.delete_variables(key)

    def pop(self, key: int | str = -1) -> list[Variable]:
        """Remove a variable and return it, see :meth:`Dataset.pop_variable`.

        Returns:
            The removed variable of every zone, in zone order.
        """
        return self._dataset.pop_variable(key)

    def append(self, name: str) -> None:
        """Add a variable, passive in every zone."""
        self._dataset.add_variable(name)

    def names(self) -> list[str]:
        """Return the variable names as a new list."""
        return list(self._dataset._var_names)


@dataclass(slots=True)
class _Share:
    """The variables that hold one array, which makes the zones sharing it.

    Attributes:
        members: The variables, by ``id``.
        first: The variable of the earliest zone, which owns the array, if known.
        epoch: The zone order that *first* was found for.
    """

    members: dict[int, Variable] = field(default_factory=dict)
    first: Variable | None = None
    epoch: int = -1


@dataclass(slots=True)
class _ZonePlan:
    """How one zone is written: what it writes itself and what it shares.

    Variables are positions in the written variable list, zones are positions in
    the written file.
    """

    zone: Zone
    own: list[int]
    passive: list[int]
    sharing: dict[int, int]
    con_sharing: int | None
    neighbors: NodeMap | None = None


@dataclass(slots=True)
class _LoadOptions:
    """How a source is combined with the dataset.

    Attributes:
        join: ``"outer"``, ``"inner"`` or ``"left"``, see :meth:`Dataset.merge`.
        variable_map: ``{name in the source: name in the dataset}``.
        aliases: ``{name: names that mean the same variable}``.
        reference: Take the grid and reference variables and constants of the source.
        memo: Copy the arrays of the source, once per distinct array, if not ``None``.
        found: Names asked for that a source has, and the names they took.
        join_zones: Zones of this dataset that the zones of a source are added to,
            one each, instead of becoming zones of their own.
    """

    join: str = "outer"
    variable_map: Mapping[str, str] | None = None
    aliases: Mapping[str, tuple[str, ...]] | None = None
    reference: bool = True
    memo: dict[int, Any] | None = None
    found: dict[str, str] = field(default_factory=dict)
    join_zones: Sequence[Zone] | None = None

    @property
    def plain(self) -> bool:
        """Whether a source is added as it is, with all its variables by name."""
        return (
            self.join == "outer"
            and not self.variable_map
            and not self.aliases
            and self.memo is None
        )


Orders = tuple[npt.NDArray[np.intp] | None, npt.NDArray[np.intp] | None]


def _unless_identity(order: npt.NDArray[np.intp] | None) -> npt.NDArray[np.intp] | None:
    """Return *order*, or ``None`` if it leaves everything where it is."""
    if order is None or np.array_equal(order, np.arange(len(order))):
        return None
    return order


def _cell_node_maps(
    ref: Connectivity | None, conn: Connectivity | None
) -> tuple[list[npt.NDArray[np.integer]], list[npt.NDArray[np.integer]]] | None:
    """Return the node maps of two zones whose cells can be matched, else ``None``.

    Face neighbors read from a file refer to the cells of their zone, which rules
    out putting the cells in another order.
    """
    if isinstance(ref, NodeMap) and isinstance(conn, NodeMap):
        if ref.given_neighbors is not None or conn.given_neighbors is not None:
            return None
        return [ref.node_map], [conn.node_map]
    if isinstance(ref, SectionMaps) and isinstance(conn, SectionMaps):
        if ref.section_shapes != conn.section_shapes:
            return None
        return list(ref.node_maps), list(conn.node_maps)
    return None


class _GridMatcher:
    """Compare the grids of zones for :meth:`Dataset.merge_grids`.

    Results are kept by the arrays they were found for, so zones holding the same
    arrays are compared once and data they share is reordered once and stays shared.

    Args:
        grid: 0-based indices of the grid variables.
        rtol: Tolerance for grid values stored in the same order.
        reorder: Also match grids stored in another order.
    """

    __slots__ = ("_grid", "_rtol", "_reorder", "_ranges", "_matches", "_reordered")

    def __init__(self, grid: Sequence[int], rtol: float, reorder: bool) -> None:
        self._grid = tuple(grid)
        self._rtol = rtol
        self._reorder = reorder
        # Each entry holds the objects whose ids it is keyed by, which keeps the ids
        # from being reused
        self._ranges: dict[int, tuple[Any, tuple[float, float] | None]] = {}
        self._matches: dict[tuple[Any, ...], tuple[Any, Orders | None]] = {}
        self._reordered: dict[tuple[int, int], tuple[Any, npt.NDArray[Any]]] = {}

    def _range(self, values: npt.NDArray[Any]) -> tuple[float, float] | None:
        """Return the smallest and largest of *values*, ``None`` if there are none."""
        hit = self._ranges.get(id(values))
        if hit is None:
            limits = (float(values.min()), float(values.max())) if values.size else None
            hit = self._ranges[id(values)] = (values, limits)
        return hit[1]

    def _tolerance(
        self,
        ref: Sequence[npt.NDArray[Any] | None],
        ranges: Sequence[tuple[tuple[float, float], tuple[float, float]] | None],
    ) -> float:
        """Return the largest difference of grid values taken as equal.

        Grids must be equal unless *rtol* is set. Then it is *rtol* times the largest
        extent of the grid in any direction, but not below a few steps of the data
        type at the largest coordinate. A grid of one point, with no extent, must
        match exactly.
        """
        if self._rtol == 0.0:
            return 0.0
        extent = max((hi - lo for (lo, hi), _ in filter(None, ranges)), default=0.0)
        if extent == 0.0:
            return 0.0
        floor = 0.0
        for values, pair in zip(ref, ranges, strict=True):
            if pair is not None and values is not None and values.dtype.kind == "f":
                reach = max(abs(pair[0][0]), abs(pair[0][1]))
                floor = max(floor, 4.0 * float(np.finfo(values.dtype).eps) * reach)
        return max(self._rtol * extent, floor)

    def __call__(self, source: Zone, zone: Zone) -> Orders | None:
        """Check that *zone* has the grid of *source*, a zone of its type and size.

        Returns:
            The order of the nodes and of the cells of *source* in *zone*, each
            ``None`` if it is the same, so that ``values[order]`` puts data of
            *zone* in the order of *source*. ``None`` if the grids differ.
        """
        source._require_connectivity()
        zone._require_connectivity()
        got = [zone._vars[i]._values for i in self._grid]
        conn = zone._conn
        key = (id(source), *map(id, got), None if conn is None else conn.key())
        hit = self._matches.get(key)
        if hit is None:
            ref = [source._vars[i]._values for i in self._grid]
            hit = self._matches[key] = (
                (got, conn),
                self._compare(source, zone, ref, got),
            )
        return hit[1]

    def _compare(
        self,
        source: Zone,
        zone: Zone,
        ref: Sequence[npt.NDArray[Any] | None],
        got: Sequence[npt.NDArray[Any] | None],
    ) -> Orders | None:
        """Return the orders that make *zone* match *source*, cheapest check first."""
        ref_conn, conn = source._conn, zone._conn
        same_cells = ref_conn is conn or (
            ref_conn is not None and ref_conn.same_as(conn)
        )
        if same_cells and all(a is b for a, b in zip(ref, got, strict=True)):
            return (None, None)

        # The range of each grid variable, compared to within a fraction of the size
        # of the grid, so the origin of the coordinates does not matter
        ranges: list[tuple[tuple[float, float], tuple[float, float]] | None] = []
        for a, b in zip(ref, got, strict=True):
            if a is None or b is None or a.dtype != b.dtype:
                return None
            ref_range, got_range = self._range(a), self._range(b)
            if ref_range is None or got_range is None:
                if ref_range != got_range:
                    return None
                ranges.append(None)
            else:
                ranges.append((ref_range, got_range))
        atol = self._tolerance(ref, ranges)
        pairs: list[tuple[npt.NDArray[Any], npt.NDArray[Any], float]] = []
        for (a, b), pair in zip(zip(ref, got, strict=True), ranges, strict=True):
            assert a is not None and b is not None  # checked above
            if pair is not None and any(
                abs(r - g) > atol for r, g in zip(*pair, strict=True)
            ):
                return None
            pairs.append((a, b, 0.0 if pair is None else atol))

        # The values in the order they are stored
        same_nodes = all(_same_values(a, b, atol) for a, b, atol in pairs)
        if same_nodes and same_cells:
            return (None, None)
        if not self._reorder:
            return None

        # The nodes and cells in any order
        maps = _cell_node_maps(ref_conn, conn)
        if maps is None:
            return None
        node_order = None
        if not same_nodes:
            node_order = match_nodes([a for a, _, _ in pairs], [b for _, b, _ in pairs])
            if node_order is None:
                return None
        cell_order = match_cells(*maps, node_order)
        if cell_order is None:
            return None
        return (_unless_identity(node_order), _unless_identity(cell_order))

    def reorder_data(
        self,
        zone: Zone,
        node_order: npt.NDArray[np.intp] | None,
        cell_order: npt.NDArray[np.intp] | None,
    ) -> None:
        """Put the variables of *zone*, other than its grid, in the given order."""
        if node_order is None and cell_order is None:
            return
        for index, var in enumerate(zone._vars):
            values = var._values
            if values is None or index in self._grid:
                continue
            order = node_order if var._location is ValueLocation.NODAL else cell_order
            if order is None:
                continue
            key = (id(values), id(order))
            hit = self._reordered.get(key)
            if hit is None:
                reordered = values[order]
                carry_state(values, reordered)
                hit = self._reordered[key] = ((values, order), reordered)
            var._values = hit[1]


# ======================================================================================
# Dataset
# ======================================================================================


def _zone_aux(zone: Zone, aux: bool, reference: bool) -> dict[str, str]:
    """Return the zone auxiliary data of a file: the data, and the boundary items."""
    items: dict[str, str] = dict(zone._auxdata) if aux else {}
    if reference:
        for keyword, value in zone._ref_props.items():
            items[ZONE_PROPERTIES[keyword][0]] = format_value(value)
    return items


def _nondim_state(aux: Mapping[str, str]) -> tuple[float, str] | None:
    """Return the normalized scale and method held in variable aux data."""
    text = aux.get(NONDIM_SCALE)
    if text is None:
        return None
    try:
        scale = float(text)
    except ValueError:
        return None
    method = aux.get(NONDIM_METHOD, "value")
    return scale, method if method in METHODS else "value"


def _describe_state(state: tuple[float, str] | None) -> str:
    if state is None:
        return "not normalized"
    return f"normalized (scale {state[0]!r}, {state[1]})"


def _per_zone(value: Any, count: int, what: str, single: tuple[type, ...]) -> list[Any]:
    """Return *value* as a list with one entry per zone.

    A single value (a name, enum member, or type) is repeated, a sequence must have
    one entry per zone.

    Raises:
        ValueError: If a sequence does not have one entry per zone.
    """
    if value is None or isinstance(value, single):
        return [value] * count
    entries = list(value)
    if len(entries) != count:
        raise ValueError(f"{what} has {len(entries)} entries for {count} zones.")
    return entries


class Dataset:
    """A Tecplot dataset held in memory.

    Args:
        source: What to fill the dataset from. ``None`` gives an empty dataset.
            Otherwise a file path, an open :class:`~tecio.TecplotReader`, another
            :class:`Dataset`, a :class:`~tecio.Zone`, a ``{name: values}`` mapping or
            a data frame (one ordered zone), or a list of these, which are combined
            in order. Variables missing from a source are passive in its zones.
        zones: Zones to take from each file, reader, or dataset: 0-based indices or
            titles. A title selects every zone of that title. Defaults to all.
        variables: Variables to take from each file, reader, or dataset: 0-based
            indices or names, kept in the order given. Defaults to all.
        grid: The X, Y, and Z grid variables, names or 0-based indices in the
            dataset, see :meth:`set_grid`.
        title: Dataset title. Defaults to the title of the first source that has one.
        reference: Take the grid and reference variables and constants (the
            ``Common.*`` auxiliary data) of the sources. ``False`` ignores them.
        aliases: Variable names that mean the same variable, used when sources are
            combined, see :meth:`merge`.

    Raises:
        KeyError: If a name in *zones*, *variables*, or *grid* is not found.
        IndexError: If an index in *zones*, *variables*, or *grid* is out of range.
        FileNotFoundError: If a file does not exist.

    Example:
        >>> ds = tecio.Dataset()
        >>> zone = ds.create_ordered_zone(title="plate", data={"x": x, "y": y, "p": p})
        >>> ds.set_grid(x="x", y="y")
        >>> ds.write("plate.szplt")

        >>> ds = tecio.Dataset("flow.szplt", zones=[0, 2], grid=["X", "Y", "Z"])
        >>> ds = tecio.Dataset(["step_1.plt", "step_2.plt"])
    """

    __slots__ = (
        "_title",
        "_file_type",
        "_var_names",
        "_var_pos",
        "_var_aux",
        "_zones",
        "_ref_vars",
        "_ref_consts",
        "_ref_props",
        "_auxdata",
        "_shares",
        "_order_map",
        "_zone_epoch",
        "__weakref__",
    )

    def __init__(
        self,
        source: Any = None,
        *,
        zones: ZoneKeys = None,
        variables: VariableKeys = None,
        grid: Sequence[int | str] | None = None,
        title: str | None = None,
        reference: bool = True,
        aliases: Aliases = True,
    ) -> None:
        self._title: str = ""
        self._file_type: FileType = FileType.FULL
        self._var_names: list[str] = []
        self._var_pos: dict[str, int] = {}
        self._var_aux: dict[str, AuxData] = {}
        self._zones: list[Zone] = []
        # The variables of the zones that hold each array, see _share_group
        self._shares: dict[tuple[int, str], _Share] = {}
        self._order_map: dict[int, int] | None = None
        self._zone_epoch = 0
        # Grid and reference variables by keyword, as variable names
        self._ref_vars: dict[str, str] = {}
        self._ref_consts: dict[str, float] = {}
        self._ref_props: dict[str, ReferenceValue] = {}
        self._auxdata: AuxData = AuxData()

        if source is not None:
            options = _LoadOptions(aliases=alias_groups(aliases), reference=reference)
            sources = list(source) if isinstance(source, (list, tuple)) else [source]
            self._load_sources(sources, zones, variables, options)
            if variables is not None and not isinstance(variables, (int, np.integer)):
                keys = [variables] if isinstance(variables, str) else list(variables)
                names = [key for key in keys if isinstance(key, str)]
                taken = [options.found.get(name, name) for name in names]
                missing = [
                    name
                    for name, target in zip(names, taken, strict=True)
                    if target not in self._var_pos
                ]
                if missing:
                    raise KeyError(f"No variable named {missing} in any source.")
                if len(names) == len(keys):
                    # Sources add their variables in turn, restore the order asked for
                    self.reorder_variables(dict.fromkeys(taken))
        if title is not None:
            self.title = title
        if grid is not None:
            self.set_grid(*grid)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, npt.ArrayLike],
        *,
        title: str = "",
        zone_title: str = "Zone 1",
        **zone_options: Any,
    ) -> Dataset:
        """Create a dataset with one zone from ``{name: values}``.

        Args:
            data: Variables of the zone. Arrays of one shape give an ordered zone of
                that shape, for example equal length 1D arrays an I-ordered zone.
            title: Dataset title.
            zone_title: Title of the zone.
            **zone_options: Further arguments of :class:`~tecio.Zone`, such as
                ``zone_type`` and ``node_map`` for a finite-element zone.

        Returns:
            The new dataset.
        """
        dataset = cls(title=title)
        kind = as_zone_type(zone_options.pop("zone_type", ZoneType.ORDERED))
        dataset._create_zone(zone_title, kind, data, **zone_options)
        return dataset

    @classmethod
    def from_dataframe(
        cls,
        frame: Any,
        *,
        title: str = "",
        zone_title: str = "Zone 1",
        **zone_options: Any,
    ) -> Dataset:
        """Create a dataset with one zone from the numeric columns of a data frame.

        Works with pandas and polars data frames, neither needs to be installed.
        Columns that are not numeric are left out with a warning.

        Args:
            frame: The data frame, one variable per column and one point per row.
            title: Dataset title.
            zone_title: Title of the zone.
            **zone_options: Further arguments of :class:`~tecio.Zone`.

        Returns:
            The new dataset.
        """
        return cls.from_dict(
            _frame_columns(frame), title=title, zone_title=zone_title, **zone_options
        )

    def __dir__(self) -> list[str]:  # pragma: no cover
        """List only the public attributes and methods.

        Returns:
            list[str]: Names of the public attributes and methods, and the dunder names.
        """
        return public_dir(self)

    def __repr__(self) -> str:
        parts = []
        title = self._title
        if title:
            if len(title) > 40:
                title = title[:25] + "\u2026"
            parts.append(f"title={title!r}")
        parts += [
            f"file_type={self._file_type.name}",
            f"zones={len(self._zones)}",
            f"variables={len(self._var_names)}",
        ]
        uninitialized = sum(not zone.is_initialized for zone in self._zones)
        if uninitialized:
            parts.append(f"uninitialized={uninitialized}")
        unconnected = sum(zone._conn_missing() for zone in self._zones)
        if unconnected:
            parts.append(f"no_connectivity={unconnected}")
        if len(self._auxdata):
            parts.append(f"aux={len(self._auxdata)}")
        return f"Dataset({', '.join(parts)})"

    # -- Loading -----------------------------------------------------------------------

    def _load_sources(
        self,
        sources: Sequence[Any],
        zones: ZoneKeys,
        variables: VariableKeys,
        options: _LoadOptions,
    ) -> None:
        """Add each of the *sources*, a SOLUTION file joining the GRID file before it.

        A SOLUTION file holds the other variables of the zones of a GRID file, so its
        zones are added to those of the GRID file, one for one. Several SOLUTION files
        after one GRID file each get a zone for each zone of the GRID file, sharing its
        grid. Where a GRID file holds the same grid in several zones, they share it.
        The grid and connectivity come from the GRID file. The solution time, strand
        and zone properties come from the SOLUTION file, and so does auxiliary data
        where both files have the same name.

        Raises:
            ValueError: If a SOLUTION file does not have the zones of its GRID file.
        """
        grid_zones: list[Zone] = []
        grid_names: list[str] = []
        joined = False
        for item in sources:
            with ExitStack() as stack:
                if isinstance(item, (str, os.PathLike)):
                    item = stack.enter_context(tecio_open(item, "r"))
                kind = (
                    item.file_type
                    if isinstance(item, (TecplotReader, Dataset))
                    else None
                )
                start = len(self._zones)
                if kind is FileType.SOLUTION and grid_zones:
                    targets = grid_zones
                    if joined:
                        targets = [zone._copy(None, grid_names) for zone in grid_zones]
                        for zone in targets:
                            self._attach(zone)
                    self._load(
                        item, zones, variables, replace(options, join_zones=targets)
                    )
                    joined = True
                    # Grid and solution together are a whole dataset
                    self._file_type = FileType.FULL
                    continue
                self._load(item, zones, variables, options)
            grid_zones, joined = [], False
            if kind is FileType.GRID and len(self._zones) > start:
                grid_zones = list(self._zones[start:])
                grid_names = [
                    v._name for v in grid_zones[0]._vars if v._values is not None
                ]
                if len(grid_zones) > 1:
                    self.merge_grids(
                        zones=list(range(start, len(self._zones))), variables=grid_names
                    )

    def _attach_all(
        self,
        zones: Sequence[Zone],
        options: _LoadOptions,
        states: Mapping[str, NondimState | None] | None = None,
    ) -> None:
        """Add *zones* to the dataset, or their data to the zones of a GRID file.

        The arrays become normalized with the *states* of their variables.

        Raises:
            ValueError: If they do not match the zones of the GRID file in number,
                or hold a variable that the GRID file has.
        """
        targets = options.join_zones
        if targets is None:
            for zone in zones:
                for var in zone._vars:
                    if states and states.get(var._name) is not None:
                        set_state(var._values, states[var._name])
                self._attach(zone)
            return
        if len(zones) != len(targets):
            raise ValueError(
                f"A SOLUTION file needs the zones of its GRID file: it has "
                f"{len(zones)} zones, the GRID file {len(targets)}."
            )
        for target, zone in zip(targets, zones, strict=True):
            # The GRID file gives the grid, the SOLUTION file the time and the rest
            target._solution_time = zone._solution_time
            target._strand_id = zone._strand_id
            target._auxdata.update(zone._auxdata)
            target._ref_props.update(zone._ref_props)
            for var in zone._vars:
                if var._values is None:
                    continue
                mine = target._vars[self._var_pos[var._name]]
                if mine._values is not None:
                    raise ValueError(
                        f"Variable {var._name!r} is in the GRID file and in the "
                        "SOLUTION file."
                    )
                target._set_values(mine, var._values, var._location, check_group=False)
                if states and states.get(var._name) is not None:
                    set_state(mine._values, states[var._name])

    def _load(
        self,
        source: Any,
        zones: ZoneKeys,
        variables: VariableKeys,
        options: _LoadOptions,
    ) -> None:
        """Add the content of one *source*, see the class arguments.

        Raises:
            TypeError: If *source* is of a kind that cannot be loaded.
        """
        if isinstance(source, (str, os.PathLike)):
            with tecio_open(source, "r") as reader:
                self._load_reader(reader, zones, variables, options)
            return
        if isinstance(source, TecplotReader):
            self._load_reader(source, zones, variables, options)
            return
        if isinstance(source, Dataset):
            self._load_dataset(source, zones, variables, options)
            return

        title = f"Zone {len(self._zones) + 1}"
        if isinstance(source, Zone):
            zone = source if options.plain else source.copy()
        elif isinstance(source, Mapping):
            zone = Zone(title, data=source)
        elif _is_frame(source):
            zone = Zone(title, data=_frame_columns(source))
        else:
            raise TypeError(
                "A Dataset is created from a file path, reader, Dataset, Zone, "
                f"mapping, data frame, or a list of these, got {type(source).__name__}"
            )
        if options.plain:
            self._attach(zone)
        else:
            # Combine the variables as for a dataset
            holder = Dataset()
            holder._attach(zone)
            self._load_dataset(holder, None, None, options)

    def _target_names(
        self, source_names: Sequence[str], options: _LoadOptions
    ) -> list[str]:
        """Return the name each variable of a source takes in this dataset.

        The variable map decides first. A name the dataset has is kept. Any other
        name becomes the first dataset variable it is an alias of, if that is not a
        name of the source itself.

        Raises:
            ValueError: If the variable map gives two variables of the source one name.
        """
        explicit = options.variable_map or {}
        targets = [check_name(explicit.get(name, name)) for name in source_names]
        if len(set(targets)) != len(targets):
            raise ValueError(
                f"variable_map gives two variables of a source the same name: "
                f"{dict(zip(source_names, targets, strict=True))}"
            )
        aliases = options.aliases
        if aliases:
            taken = set(targets)
            for i, name in enumerate(source_names):
                if name in explicit or name in self._var_pos:
                    continue
                present = [
                    alias
                    for alias in aliases.get(name, ())
                    if alias in self._var_pos and alias not in taken
                ]
                if present:
                    targets[i] = min(present, key=self._var_pos.__getitem__)
                    taken.add(targets[i])
        return targets

    def _combine(
        self,
        source_names: Sequence[str],
        variables: VariableKeys,
        options: _LoadOptions,
    ) -> tuple[list[int], list[str]]:
        """Decide which variables of a source are taken and what they are named.

        An inner join also removes the dataset variables that the source lacks.

        Args:
            source_names: Variable names of the source, in order.
            variables: Variables asked for, by 0-based index in the source or by
                name: that of the source, the one it takes in the dataset, or an
                alias of it.
            options: How the source is combined.

        Returns:
            The 0-based indices of the source variables to take, and their names in
            this dataset.
        """
        targets = self._target_names(source_names, options)
        aliases = options.aliases or {}
        if variables is None:
            indices = list(range(len(source_names)))
        else:
            single = isinstance(variables, (str, int, np.integer))
            indices = []
            for key in [variables] if single else list(variables):
                if not isinstance(key, str):
                    indices.append(_as_index(key, len(source_names), "variable"))
                    continue
                for i, name in enumerate(source_names):
                    if key in (targets[i], name) or key in aliases.get(name, ()):
                        indices.append(i)
                        options.found[key] = targets[i]
                        break
            indices = list(dict.fromkeys(indices))
        if options.join != "outer" and self._var_names:
            indices = [i for i in indices if targets[i] in self._var_pos]
            if options.join == "inner":
                common = {targets[i] for i in indices}
                self.delete_variables([n for n in self._var_names if n not in common])
        return indices, [targets[i] for i in indices]

    def _load_aux(
        self,
        aux: Mapping[str, str],
        loaded: Mapping[int, str],
        num_vars: int,
        reference: bool,
    ) -> None:
        """Take the dataset auxiliary data of a file.

        Items that name a grid or reference variable or a reference constant become
        typed values, unless the dataset has them already. All else is plain
        auxiliary data, including such an item that cannot be interpreted.

        Args:
            aux: Dataset auxiliary data of the file.
            loaded: Name in this dataset of each loaded variable, by its 0-based
                position in the file.
            num_vars: Number of variables in the file.
            reference: Take the variables and constants, ``False`` skips them.
        """
        density: float | None = None
        reference_density: float | None = None
        constants: dict[str, float] = {}
        properties: dict[str, ReferenceValue] = {}
        for key, value in aux.items():
            keyword = _VARIABLE_KEYWORDS.get(key)
            if keyword is not None:
                if not reference:
                    continue
                # A file numbers its variables from 1
                try:
                    position = int(value) - 1
                except ValueError:
                    position = -1
                if 0 <= position < num_vars:
                    if position in loaded:
                        self._ref_vars.setdefault(keyword, loaded[position])
                    continue
            elif key in CONSTANT_AUX or key == DENSITY_INCOMPRESSIBLE:
                if not reference:
                    continue
                parsed = parse_value(float, value)
                if parsed is not None:
                    number = float(parsed)
                    if key == DENSITY_INCOMPRESSIBLE:
                        density = number
                    elif key == DENSITY_REFERENCE:
                        reference_density = number
                    else:
                        constants.setdefault(CONSTANT_AUX[key], number)
                    continue
            elif key in PROPERTY_AUX:
                if not reference:
                    continue
                keyword = PROPERTY_AUX[key]
                parsed = parse_value(PROPERTIES[keyword][1], value)
                if parsed is not None:
                    properties.setdefault(keyword, parsed)
                    continue
            self._auxdata.setdefault(key, value)
        if reference:
            for keyword, number in constants.items():
                self._ref_consts.setdefault(keyword, number)
            for keyword, item in properties.items():
                self._ref_props.setdefault(keyword, item)
            read_rules(
                self._ref_vars,
                self._ref_consts,
                self._ref_props,
                density,
                reference_density,
                stacklevel=6,
            )

    def _load_reader(
        self,
        reader: TecplotReader,
        zones: ZoneKeys,
        variables: VariableKeys,
        options: _LoadOptions,
    ) -> None:
        """Read the selected zones and variables of an open file."""
        file_names = _unique_names(reader.variable_names)
        file_zones = reader.zones
        zone_indices = _select(
            zones, [zone.title for zone in file_zones], "zone", all_matches=True
        )
        if not self._zones and not self._var_names:
            self._file_type = reader.file_type
        var_indices, names = self._combine(file_names, variables, options)

        if not self._title:
            self._title = reader.title
        states = {
            name: _nondim_state(reader.get_var_auxdata(index))
            for index, name in zip(var_indices, names, strict=True)
        }
        if options.reference:
            self._check_nondim({
                name: (
                    states[name],
                    any(
                        not file_zones[z].variables[index].is_passive()
                        for z in zone_indices
                    ),
                )
                for index, name in zip(var_indices, names, strict=True)
            })
        for index, name in zip(var_indices, names, strict=True):
            self._ensure_variable(name)
            aux = reader.get_var_auxdata(index)
            if len(aux):
                _merge_aux(self._var_auxdata(name), aux)
                if options.reference and states[name] is not None:
                    for key in (NONDIM_SCALE, NONDIM_METHOD):
                        self._var_aux[name].pop(key, None)
        self._load_aux(
            reader.auxdata,
            dict(zip(var_indices, names, strict=True)),
            len(file_names),
            options.reference,
        )
        read = list(
            _read_zones(
                file_zones,
                zone_indices,
                var_indices,
                names,
                connectivity=reader.file_type is not FileType.SOLUTION,
            )
        )
        self._attach_all(read, options, states if options.reference else None)

    def _load_dataset(
        self,
        other: Dataset,
        zones: ZoneKeys,
        variables: VariableKeys,
        options: _LoadOptions,
    ) -> None:
        """Add copies of the selected zones and variables of another dataset.

        The copies reference the arrays of *other*, or copies of them when the
        options hold a memo.
        """
        # Fix what is taken before anything changes, other may be this dataset
        source_names = list(other._var_names)
        zone_indices = other._zone_indices(zones)
        if not self._zones and not self._var_names:
            self._file_type = other._file_type
        var_indices, names = self._combine(source_names, variables, options)
        taken = [source_names[i] for i in var_indices]
        subset = None if taken == source_names else taken
        copies = [other._zones[i]._copy(options.memo, subset) for i in zone_indices]
        renames = {
            old: new for old, new in zip(taken, names, strict=True) if old != new
        }
        for zone in copies:
            zone._rename_variables(renames)

        self._check_nondim({
            name: other._nondim_info(old, [other._zones[i] for i in zone_indices])
            for old, name in zip(taken, names, strict=True)
        })
        if not self._title:
            self._title = other._title
        for old, name in zip(taken, names, strict=True):
            self._ensure_variable(name)
            aux = other._var_aux.get(old)
            if aux:
                _merge_aux(self._var_auxdata(name), aux)
        _merge_aux(self._auxdata, other._auxdata)
        if options.reference:
            target = dict(zip(taken, names, strict=True))
            for keyword, name in other._ref_vars.items():
                if name in target:
                    self._ref_vars.setdefault(keyword, target[name])
            for keyword, value in other._ref_consts.items():
                self._ref_consts.setdefault(keyword, value)
            for keyword, item in other._ref_props.items():
                self._ref_props.setdefault(keyword, item)
            warn_incompressible(self._ref_vars, self._ref_consts, self._ref_props, 4)
        self._attach_all(copies, options)

    # -- Dataset metadata --------------------------------------------------------------

    @property
    def title(self) -> str:
        """Dataset title string."""
        return self._title

    @title.setter
    def title(self, title: str) -> None:
        if not isinstance(title, str):
            raise TypeError(f"Dataset title must be a string, got {title!r}")
        self._title = title

    @property
    def file_type(self) -> FileType:
        """FULL, GRID, or SOLUTION, the file type the dataset is written as."""
        return self._file_type

    @file_type.setter
    def file_type(self, file_type: FileType | str) -> None:
        if not isinstance(file_type, FileType):
            file_type = FileType[str(file_type).upper()]
        self._file_type = file_type

    @property
    def auxdata(self) -> AuxData:
        """Dataset-level auxiliary data.

        The ``Common.*`` items that Tecplot 360 interprets are not kept here. They
        are the grid (:attr:`grid`) and the reference state (:attr:`reference`),
        and are written as auxiliary data.
        """
        return self._auxdata

    @property
    def num_auxdata_items(self) -> int:
        """Number of dataset-level auxiliary data items."""
        return len(self._auxdata)

    # -- Zones -------------------------------------------------------------------------

    @property
    def zones(self) -> _DatasetZones:
        """Zones of the dataset, by 0-based index, slice, or title."""
        return _DatasetZones(self)

    @property
    def num_zones(self) -> int:
        """Number of zones in the dataset."""
        return len(self._zones)

    @property
    def plot(self) -> PlotAccessor:
        """Plots of the dataset: ``ds.plot()`` or ``ds.plot.line(...)``.

        See :class:`tecio.plotting.PlotAccessor`. matplotlib draws them by default.
        """
        from .plotting import PlotAccessor

        return PlotAccessor(self)

    @property
    def solution_times(self) -> tuple[float, ...]:
        """The distinct solution times of the transient zones, in increasing order.

        Only zones with a strand ID other than 0 are transient, a static zone's
        solution time is not listed. Empty if no zone is transient.

        Example:
            >>> for t in ds.solution_times:
            ...     pressure = [z["p"] for z in ds.zones if z.solution_time == t]
        """
        return tuple(sorted({z.solution_time for z in self._zones if z.strand_id > 0}))

    def set_strand(self, strand_id: int | None = None, zones: ZoneKeys = None) -> int:
        """Put zones on one strand, a time series of one zone per solution time.

        For files that write each time step on a strand of its own: with the zones
        on one strand, :meth:`stack_time`, :meth:`time_series` and :meth:`slice`
        take them as one series with the default ``group="strand"``, and Tecplot
        360 shows them as one transient zone in a file written from the dataset.
        Zones on the strand already, and not named, stay on it. Strand 0 makes the
        zones static.

        Args:
            strand_id: The strand, by default one no zone is on yet.
            zones: Zones by 0-based index or title, all zones by default.

        Returns:
            The strand.

        Raises:
            TypeError: If *strand_id* is not an integer.
            ValueError: If no zone is selected, *strand_id* is out of the range
                files hold, 0 to 2**31 - 1, or the strand would hold two zones at
                one solution time or one at a time that is not finite; nothing is
                changed then.

        Example:
            >>> walls = [
            ...     i for i, z in enumerate(ds.zones) if z.title.startswith("wall")
            ... ]
            >>> ds.set_strand(1, zones=walls)
            1
            >>> stacked = ds.stack_time(zones=walls)  # one series
        """
        picked = self._zone_indices(zones)
        if not picked:
            raise ValueError("No zones are selected.")
        if strand_id is None:
            strand_id = _free_strand({z.strand_id for z in self._zones})
        strand_id = _strand(strand_id)
        if strand_id > 0:
            chosen = set(picked)
            members = sorted(
                chosen
                | {i for i, z in enumerate(self._zones) if z.strand_id == strand_id}
            )
            seen: dict[float, int] = {}
            for i in members:
                time = self._zones[i].solution_time
                if not math.isfinite(time):
                    raise ValueError(
                        f"Strand {strand_id} would hold zone "
                        f"{self._zones[i].title!r} at solution time {time}: a "
                        "strand's times must be finite. Set its solution_time first."
                    )
                if time in seen:
                    first, second = self._zones[seen[time]], self._zones[i]
                    raise ValueError(
                        f"Strand {strand_id} would hold zones {first.title!r} and "
                        f"{second.title!r}, both at solution time {time}: a strand "
                        "has one zone per time. Set the zones' solution_time first, "
                        "or put them on strands of their own."
                    )
                seen[time] = i
        for i in picked:
            self._zones[i].strand_id = strand_id
        return strand_id

    def _zone_indices(self, zones: ZoneKeys) -> list[int]:
        """Return the 0-based indices of the zones selected by *zones*."""
        if zones is None:
            return list(range(len(self._zones)))
        titles = [zone._title for zone in self._zones]
        return _select(zones, titles, "zone", all_matches=True)

    def get_zone_auxdata(self, zone_index: int) -> AuxData:
        """Return auxiliary data for zone *zone_index*."""
        return self._zones[_as_index(zone_index, len(self._zones), "zone")]._auxdata

    def _attach(self, zone: Zone, index: int | None = None) -> Zone:
        """Return *zone* after making it a zone of this dataset.

        A zone that belongs to a dataset is not moved, a copy referencing the same
        arrays is added instead.

        Raises:
            TypeError: If *zone* is not a :class:`~tecio.Zone`.
        """
        if not isinstance(zone, Zone):
            raise TypeError(f"Expected a Zone, got {type(zone).__name__}")
        if zone.dataset is not None:
            zone = zone._copy(None)
        for var in zone._vars:
            if var._values is not None and var._name not in self._var_pos:
                self._append_variable(var._name)
        zone._conform(self._var_names)
        for name, aux in zone._var_aux.items():
            if name in self._var_pos:
                _merge_aux(self._var_auxdata(name), aux)
        zone._var_aux = {}
        zone._dataset = weakref.ref(self)
        if index is None:
            self._zones.append(zone)
            if self._order_map is not None:
                self._order_map[id(zone)] = len(self._zones) - 1
        else:
            self._zones.insert(index, zone)
            self._zones_changed()
        for var in zone._vars:
            if var._data is not None:
                self._share_add(var, appended=index is None)
        return zone

    def _release(self, zone: Zone) -> None:
        """Detach *zone*, which keeps a copy of the variable auxiliary data."""
        zone._var_aux = {name: aux.copy() for name, aux in self._var_aux.items() if aux}
        for var in zone._vars:
            if var._data is not None:
                self._share_remove(var, var._data)
        zone._dataset = None
        self._zones_changed()

    # -- Which zones hold the same array -----------------------------------------------
    #
    # Zones share an array by holding the same object, so the dataset keeps, for each
    # array and variable name, the variables that hold it. That answers whether and
    # how a variable is shared without looking at every zone. The entries follow
    # every assignment of an array (Variable._values) and the attaching and releasing
    # of zones, and are made again after a variable is renamed or removed.

    def _zones_changed(self) -> None:
        """Forget the order of the zones, which a change of the zone list alters."""
        self._order_map = None
        self._zone_epoch += 1

    def _order(self) -> dict[int, int]:
        """Return the index of each zone of the dataset, by ``id``."""
        order = self._order_map
        if order is None:
            order = self._order_map = {id(z): i for i, z in enumerate(self._zones)}
        return order

    def _share_add(self, var: Variable, appended: bool = False) -> None:
        """Record that *var*, of a zone of this dataset, holds its array.

        *appended* says the zone is the last one, so it cannot be a first holder.
        """
        key = (id(var._data), var._name)
        group = self._shares.get(key)
        if group is None:
            group = self._shares[key] = _Share()
            group.first, group.epoch = var, self._zone_epoch
        else:
            first = group.first
            if first is not None and group.epoch == self._zone_epoch and not appended:
                zone, first_zone = var.zone, first.zone
                order = self._order()
                if (
                    zone is not None
                    and first_zone is not None
                    and order.get(id(zone), -1) < order.get(id(first_zone), -1)
                ):
                    group.first = var
            elif first is None or group.epoch != self._zone_epoch:
                group.first = None
        group.members[id(var)] = var

    def _share_remove(self, var: Variable, values: npt.NDArray[Any]) -> None:
        """Record that *var* no longer holds the array *values*."""
        key = (id(values), var._name)
        group = self._shares.get(key)
        if group is None:
            return
        group.members.pop(id(var), None)
        if not group.members:
            del self._shares[key]
        elif group.first is var:
            group.first = None

    def _share_move(
        self,
        var: Variable,
        old: npt.NDArray[Any] | None,
        new: npt.NDArray[Any] | None,
    ) -> None:
        """Record that *var* holds *new* instead of *old*."""
        if old is not None:
            self._share_remove(var, old)
        if new is not None:
            self._share_add(var)

    def _share_rebuild(self) -> None:
        """Work out again which zones hold which arrays."""
        self._shares = {}
        self._zones_changed()
        for zone in self._zones:
            for var in zone._vars:
                if var._data is None:
                    continue
                key = (id(var._data), var._name)
                group = self._shares.get(key)
                if group is None:
                    group = self._shares[key] = _Share()
                group.members[id(var)] = var

    def _share_group(self, var: Variable) -> _Share | None:
        """Return the holders of the array of *var*, ``None`` if no other zone has it."""
        values = var._data
        if values is None:
            return None
        key = (id(values), var._name)
        group = self._shares.get(key)
        if group is None or id(var) not in group.members:
            # Not recorded, so something changed that was not followed
            self._share_rebuild()
            group = self._shares.get(key)
            if group is None:
                return None
        return group if len(group.members) > 1 else None

    def _share_role(self, var: Variable) -> str | None:
        """Return the role of *var* in the sharing of its array.

        ``"source"`` is the first zone holding the array, ``"sharer"`` a later one,
        and ``None`` means that the array is not shared.
        """
        group = self._share_group(var)
        if group is None:
            return None
        first = group.first
        if first is None or group.epoch != self._zone_epoch:
            order = self._order()
            values = var._data
            best, best_index = None, len(order)
            for member in group.members.values():
                ref = member._zone
                zone = ref() if ref is not None else None
                index = order.get(id(zone)) if zone is not None else None
                if index is not None and index < best_index and member._data is values:
                    best, best_index = member, index
            first = group.first = best
            group.epoch = self._zone_epoch
        return "source" if first is var else "sharer"

    def _share_zones(self, var: Variable) -> list[Zone]:
        """Return the zones holding the array of *var*, in order, if it is shared."""
        group = self._share_group(var)
        if group is None:
            return []
        order = self._order()
        found = [
            (order[id(z)], z)
            for v in group.members.values()
            if (z := v.zone) is not None and id(z) in order and v._data is var._data
        ]
        found.sort(key=lambda item: item[0])
        return [z for _, z in found] if len(found) > 1 else []

    def _replace_zone(self, index: int, zone: Zone) -> None:
        """Put *zone* in place of the zone at *index*."""
        old = self._zones[index]
        self._attach(zone, index)
        del self._zones[index + 1]
        self._release(old)

    def add_zone(
        self, zone: Zone, index: int | None = None, *, copy: bool = False
    ) -> Zone:
        """Add an existing zone to the dataset.

        Variables that hold data in the zone and are new to the dataset are created
        passive in the other zones, and variables the zone lacks are passive in it.
        A passive variable of the zone that the dataset does not have is left
        behind. A zone that belongs to a dataset stays there, a copy referencing the
        same arrays is added, so zones of several datasets can be combined without
        copying data.

        Args:
            zone: The zone to add.
            index: 0-based position to insert at. Defaults to the end.
            copy: Add a copy that owns its arrays and leave *zone* as it is.

        Returns:
            The zone of this dataset, *zone* itself unless it was copied or belonged
            to a dataset.

        Raises:
            ValueError: If the zone holds the components of a vector or tensor of the
                dataset at different value locations.
        """
        if copy and isinstance(zone, Zone):
            zone = zone.copy(deep=True)
        if index is not None:
            # Inserting at the end is allowed, as for a list
            count = len(self._zones)
            index = count if index == count else _as_index(index, count, "zone")
        self._check_new_zone(zone)
        return self._attach(zone, index)

    def _create_zone(
        self,
        title: str | None,
        zone_type: ZoneType,
        data: Mapping[str, npt.ArrayLike | Variable | None] | None,
        **options: Any,
    ) -> Zone:
        """Build a zone with a default title and add it to the dataset.

        Returns:
            The new zone.
        """
        if title is None:
            title = f"Zone {len(self._zones) + 1}"
        zone = Zone(title, zone_type, data, **options)
        self._check_new_zone(zone)
        return self._attach(zone)

    @staticmethod
    def _creation_type(
        zone_type: ZoneType | str, allowed: frozenset[ZoneType], method: str
    ) -> ZoneType:
        """Return *zone_type* if *method* creates it.

        Raises:
            ValueError: If the type is unknown, or another method creates it.
        """
        kind = as_zone_type(zone_type)
        if kind in allowed:
            return kind
        if kind is ZoneType.ORDERED:
            use = "create_ordered_zone"
        elif kind in CLASSIC_FE_TYPES:
            use = "create_fe_zone"
        elif kind is ZoneType.FEMIXED:
            use = "create_femixed_zone"
        else:
            use = "create_poly_zone"
        raise ValueError(f"{kind.name} zones are created with {use}, not {method}.")

    def create_ordered_zone(
        self,
        *,
        title: str | None = None,
        data: Mapping[str, npt.ArrayLike | Variable | None] | None = None,
        dimensions: Sequence[int] | None = None,
        locations: Mapping[str, ValueLocation | str] | None = None,
        solution_time: float = 0.0,
        strand_id: int = 0,
        aux: Mapping[str, Any] | None = None,
    ) -> Zone:
        """Create an ordered (I, J, K) zone in the dataset.

        The zone is uninitialized when neither *dimensions* nor a nodal array is
        given. The first nodal array or :meth:`~tecio.Zone.initialize` then sets the
        dimensions.

        Args:
            title: Zone title. Defaults to ``"Zone {n}"``, counting from 1.
            data: Variables as ``{name: values}``. A name the dataset does not have is
                added to it.
            dimensions: Nodal dimensions, 1 to 3 positive integers.
            locations: Value location of the variables named, ``"nodal"`` or
                ``"cell_centered"``. The others are inferred from their shape.
            solution_time: Solution time of the zone.
            strand_id: Strand ID of the zone, 0 for a static zone.
            aux: Auxiliary data of the zone.

        Returns:
            The new zone.

        Raises:
            ValueError: If *dimensions* are malformed, or an array does not fit them.
        """
        return self._create_zone(
            title,
            ZoneType.ORDERED,
            data,
            locations=locations,
            dimensions=dimensions,
            solution_time=solution_time,
            strand_id=strand_id,
            aux=aux,
        )

    def create_fe_zone(
        self,
        *,
        zone_type: ZoneType | str,
        node_map: npt.ArrayLike | None = None,
        num_nodes: int | None = None,
        num_elements: int | None = None,
        title: str | None = None,
        data: Mapping[str, npt.ArrayLike | Variable | None] | None = None,
        locations: Mapping[str, ValueLocation | str] | None = None,
        face_neighbors: npt.ArrayLike | None = None,
        face_neighbor_mode: FaceNeighborMode | None = None,
        solution_time: float = 0.0,
        strand_id: int = 0,
        aux: Mapping[str, Any] | None = None,
    ) -> Zone:
        """Create a finite-element zone of one cell type in the dataset.

        Give the *node_map*, or the counts *num_nodes* and *num_elements* to assign
        it later with ``zone.node_map = ...``. The counts fix the shape of every
        array, so the arrays are checked on assignment, and a node map assigned later
        is checked against them. Without a node map the zone has no connectivity
        yet, and can not be converted or written until it has.

        Args:
            zone_type: FELINESEG, FETRIANGLE, FEQUADRILATERAL, FETETRAHEDRON or
                FEBRICK.
            node_map: 0-based node indices ``(num_elements, nodes_per_cell)``.
            num_nodes: Number of nodes. Defaults to one more than the largest index
                in *node_map*.
            num_elements: Number of cells. Must match *node_map* when both are given.
            title: Zone title. Defaults to ``"Zone {n}"``, counting from 1.
            data: Variables as ``{name: values}``.
            locations: Value location of the variables named, ``"nodal"`` or
                ``"cell_centered"``. The others are inferred from their shape.
            face_neighbors: Flat 0-based face-neighbor connections, needs *node_map*.
            face_neighbor_mode: Mode of *face_neighbors*, LOCAL_ONE_TO_ONE if omitted.
            solution_time: Solution time of the zone.
            strand_id: Strand ID of the zone, 0 for a static zone.
            aux: Auxiliary data of the zone.

        Returns:
            The new zone.

        Raises:
            ValueError: If *zone_type* is not a classic finite-element type, neither
                the node map nor the counts are given, or they disagree.
        """
        kind = self._creation_type(zone_type, CLASSIC_FE_TYPES, "create_fe_zone")
        return self._create_zone(
            title,
            kind,
            data,
            locations=locations,
            node_map=node_map,
            num_nodes=num_nodes,
            num_elements=num_elements,
            face_neighbors=face_neighbors,
            face_neighbor_mode=face_neighbor_mode,
            solution_time=solution_time,
            strand_id=strand_id,
            aux=aux,
        )

    def create_femixed_zone(
        self,
        *,
        cell_shapes: Sequence[FeCellShape | int | str] | None = None,
        node_maps: Sequence[npt.ArrayLike] | None = None,
        num_nodes: int | None = None,
        num_elements: int | None = None,
        title: str | None = None,
        data: Mapping[str, npt.ArrayLike | Variable | None] | None = None,
        locations: Mapping[str, ValueLocation | str] | None = None,
        solution_time: float = 0.0,
        strand_id: int = 0,
        aux: Mapping[str, Any] | None = None,
    ) -> Zone:
        """Create a FEMIXED zone of up to 16 sections of one cell shape each.

        Give the sections, *cell_shapes* with *node_maps*, or the counts *num_nodes*
        and *num_elements* (over all sections) to assign them later with
        :meth:`~tecio.Zone.set_sections`. See :meth:`create_fe_zone`.

        Args:
            cell_shapes: A cell shape for each section, all of the same dimension.
            node_maps: 0-based node indices ``(cells, nodes_per_cell)`` of each
                section.
            num_nodes: Number of nodes. Defaults to one more than the largest index.
            num_elements: Number of cells over all sections. Must match the sections
                when they are given.
            title: Zone title. Defaults to ``"Zone {n}"``, counting from 1.
            data: Variables as ``{name: values}``.
            locations: Value location of the variables named, ``"nodal"`` or
                ``"cell_centered"``. The others are inferred from their shape.
            solution_time: Solution time of the zone.
            strand_id: Strand ID of the zone, 0 for a static zone.
            aux: Auxiliary data of the zone.

        Returns:
            The new zone.

        Raises:
            ValueError: If neither the sections nor the counts are given, or the
                sections are malformed or disagree with the counts.
        """
        return self._create_zone(
            title,
            ZoneType.FEMIXED,
            data,
            locations=locations,
            cell_shapes=cell_shapes,
            node_maps=node_maps,
            num_nodes=num_nodes,
            num_elements=num_elements,
            solution_time=solution_time,
            strand_id=strand_id,
            aux=aux,
        )

    def create_poly_zone(
        self,
        *,
        zone_type: ZoneType | str,
        face_nodes: npt.ArrayLike | None = None,
        face_node_counts: npt.ArrayLike | None = None,
        face_left_elements: npt.ArrayLike | None = None,
        face_right_elements: npt.ArrayLike | None = None,
        num_nodes: int | None = None,
        num_elements: int | None = None,
        num_faces: int | None = None,
        boundary_connection_counts: npt.ArrayLike | None = None,
        boundary_connection_elements: npt.ArrayLike | None = None,
        boundary_connection_zones: npt.ArrayLike | None = None,
        title: str | None = None,
        data: Mapping[str, npt.ArrayLike | Variable | None] | None = None,
        locations: Mapping[str, ValueLocation | str] | None = None,
        solution_time: float = 0.0,
        strand_id: int = 0,
        aux: Mapping[str, Any] | None = None,
    ) -> Zone:
        """Create a FEPOLYGON or FEPOLYHEDRON zone in the dataset.

        Give the faces, or the counts *num_nodes*, *num_elements* and *num_faces* to
        assign them later with :meth:`~tecio.Zone.set_faces`. See
        :meth:`create_fe_zone`.

        Args:
            zone_type: FEPOLYGON or FEPOLYHEDRON.
            face_nodes: Flat 0-based node indices of all faces, in face order.
            face_node_counts: Number of nodes of each face. Required for
                FEPOLYHEDRON when the faces are given.
            face_left_elements: Element on the left of each face.
            face_right_elements: Element on the right of each face, -1 for none.
            num_nodes: Number of nodes. Defaults to one more than the largest index.
            num_elements: Number of cells. Defaults to one more than the largest
                element index.
            num_faces: Number of faces. Must match the faces when they are given.
            boundary_connection_counts: Connections of each boundary face.
            boundary_connection_elements: Neighbor element of every connection.
            boundary_connection_zones: Zone of every connection.
            title: Zone title. Defaults to ``"Zone {n}"``, counting from 1.
            data: Variables as ``{name: values}``.
            locations: Value location of the variables named, ``"nodal"`` or
                ``"cell_centered"``. The others are inferred from their shape.
            solution_time: Solution time of the zone.
            strand_id: Strand ID of the zone, 0 for a static zone.
            aux: Auxiliary data of the zone.

        Returns:
            The new zone.

        Raises:
            ValueError: If *zone_type* is not a poly type, neither the faces nor the
                counts are given, or they disagree.
        """
        kind = self._creation_type(zone_type, POLY_TYPES, "create_poly_zone")
        return self._create_zone(
            title,
            kind,
            data,
            locations=locations,
            num_nodes=num_nodes,
            num_elements=num_elements,
            num_faces=num_faces,
            face_nodes=face_nodes,
            face_node_counts=face_node_counts,
            face_left_elements=face_left_elements,
            face_right_elements=face_right_elements,
            boundary_connection_counts=boundary_connection_counts,
            boundary_connection_elements=boundary_connection_elements,
            boundary_connection_zones=boundary_connection_zones,
            solution_time=solution_time,
            strand_id=strand_id,
            aux=aux,
        )

    def pop_zone(self, zone: int | str = -1) -> Zone:
        """Remove and return a zone, by default the last one.

        Zones that shared data or connectivity with it keep theirs.

        Args:
            zone: 0-based index or title (the first zone with that title).

        Returns:
            The removed zone, which belongs to no dataset and can be added to one.

        Raises:
            KeyError: If no zone has the title *zone*.
        """
        if isinstance(zone, str):
            index = next(
                (i for i, z in enumerate(self._zones) if z._title == zone), None
            )
            if index is None:
                raise KeyError(f"No zone titled {zone!r}.")
        else:
            index = _as_index(zone, len(self._zones), "zone")
        popped = self._zones.pop(index)
        self._release(popped)
        return popped

    def delete_zones(self, zones: Iterable[int | str] | int | str) -> None:
        """Remove zones from the dataset.

        Zones that shared data or connectivity with a removed zone keep theirs.

        Args:
            zones: 0-based indices or titles, a title removes every zone of that
                title.

        Raises:
            TypeError: If *zones* is ``None``.
        """
        if zones is None:
            raise TypeError("delete_zones() needs the zones to remove.")
        for index in sorted(set(self._zone_indices(zones)), reverse=True):
            self._release(self._zones.pop(index))

    # -- Variables ---------------------------------------------------------------------

    @property
    def variable_names(self) -> _DatasetVariables:
        """Variable names of the dataset, in order."""
        return _DatasetVariables(self)

    @property
    def num_vars(self) -> int:
        """Number of variables in the dataset."""
        return len(self._var_names)

    def _var_index(self, key: int | str) -> int:
        """Return the 0-based index of the variable *key*, a name or an index.

        Raises:
            KeyError: If no variable has the name *key*.
        """
        if isinstance(key, str):
            try:
                return self._var_pos[key]
            except KeyError:
                raise KeyError(
                    f"No variable named {key!r}. Available: {self._var_names}"
                ) from None
        return _as_index(key, len(self._var_names), "variable")

    def _var_indices(self, variables: VariableKeys) -> list[int]:
        """Return the 0-based indices of the variables selected by *variables*."""
        if variables is None:
            return list(range(len(self._var_names)))
        if isinstance(variables, (str, int)):
            return [self._var_index(variables)]
        if isinstance(variables, np.integer):
            return [self._var_index(int(variables))]
        return [self._var_index(key) for key in variables]

    def _reindex(self) -> None:
        """Rebuild the name to index table after the variable names changed."""
        self._var_pos.clear()
        self._var_pos.update((name, i) for i, name in enumerate(self._var_names))

    def _append_variable(self, name: str) -> None:
        """Add variable *name*, passive in every zone."""
        self._var_pos[name] = len(self._var_names)
        self._var_names.append(name)
        for zone in self._zones:
            zone._vars = [*zone._vars, Variable._passive(name, weakref.ref(zone))]
            zone._varlist = None

    def _ensure_variable(self, name: str) -> None:
        """Add variable *name* unless the dataset has it."""
        if name not in self._var_pos:
            self._append_variable(name)

    def _var_auxdata(self, name: str) -> AuxData:
        """Return the auxiliary data of variable *name*, created on first use."""
        aux = self._var_aux.get(name)
        if aux is None:
            aux = self._var_aux[name] = AuxData()
        return aux

    @property
    def var_auxdata(self) -> list[AuxData]:
        """Per-variable auxiliary data, 0-based."""
        return [self._var_auxdata(name) for name in self._var_names]

    def get_var_auxdata(self, variable: int | str) -> AuxData:
        """Return auxiliary data for a variable, by 0-based index or name."""
        return self._var_auxdata(self._var_names[self._var_index(variable)])

    def add_variable(
        self,
        name: str,
        values: Any = None,
        func: Callable[[Any], Any] | None = None,
        *,
        location: ValueLocation
        | str
        | Sequence[ValueLocation | str | None]
        | None = None,
        dtype: npt.DTypeLike | Sequence[npt.DTypeLike] | None = None,
        zones: ZoneKeys = None,
        aux: Mapping[str, Any] | None = None,
        ignore_divide_by_zero: bool | None = None,
    ) -> None:
        """Add a variable, from values or computed from the other variables.

        Without *values* and *func* the variable is passive in every zone, assign
        its data zone by zone with ``ds.zones[i][name] = values``. Data is never
        overwritten: the variable must be new, or passive in every zone chosen with
        *zones*. All zones are computed before any is changed, so a failure leaves
        the dataset as it was.

        Args:
            name: Name of the variable.
            values: A number or array, given to every zone. An array must fit each
                zone. A list or tuple holds one entry per zone, an array, a number
                or a passive variable. A callable is taken as *func*.
            func: Called as ``func(zone)`` for every zone and returns the values of
                the zone: an array, a number, or a passive variable. With
                *location*, the zone it gets converts the variables it reads to
                that location, as the mean of the nodes or the cells around.
                Passive variables make the result passive.
            location: ``"nodal"`` or ``"cell"``, one for all zones or a sequence with
                one per zone. By default the location comes from the values.
            dtype: Data type, one for all zones or a sequence with one per zone. By
                default a number gives ``float32`` and an array keeps its type.
            zones: Zones to fill, 0-based indices or titles. Defaults to all.
            aux: Variable-level auxiliary data.
            ignore_divide_by_zero: Clamp divisions by zero in *func*, see
                :func:`~tecio.ignore_divide_by_zero`. ``None`` is ``False``.

        Raises:
            ValueError: If the variable has data in a zone chosen, if both *values*
                and *func* are given, if a result does not fit its zone, or would put
                a component of a vector or tensor at another location than the
                others.
            TypeError: If *func* returns ``None``.

        Example:
            >>> ds.add_variable("speed", lambda z: np.hypot(z["u"], z["v"]))
            >>> ds.add_variable(
            ...     "cell_p", lambda z: z["p"] * 2, location="cell", zones=["wing"]
            ... )
        """
        if callable(values):
            if func is not None:
                raise ValueError("Pass values or func, not both.")
            values, func = None, values
        if values is not None and func is not None:
            raise ValueError("Pass values or func, not both.")
        check_name(name)
        exists = name in self._var_pos
        if values is None and func is None:
            if exists:
                raise ValueError(f"Variable {name!r} already exists.")
            self._append_variable(name)
            self._set_aux(name, aux)
            return

        targets = [self._zones[i] for i in self._zone_indices(zones)]
        count = len(targets)
        if exists:
            position = self._var_pos[name]
            have = [z._title for z in targets if z._vars[position]._values is not None]
            if have:
                raise ValueError(
                    f"Variable {name!r} has data in zone(s) {', '.join(map(repr, have))}"
                    ", which add_variable does not overwrite. Choose other zones, or "
                    "assign with ds.zones[i][name] = values."
                )
        if isinstance(values, (list, tuple)) and len(values) != count:
            raise ValueError(
                f"values has {len(values)} entries for {count} zones. Pass an array "
                "for one array given to every zone."
            )
        locations = _per_zone(location, count, "location", (str, ValueLocation))
        dtypes = _per_zone(dtype, count, "dtype", (str, type, np.dtype))

        plans: list[_Plan | None] = []
        held: dict[int, tuple[tuple[int, int, int], str]] = {}
        clamp = bool(ignore_divide_by_zero)
        grid = set(self.grid)
        for i, zone in enumerate(targets):
            where = None if locations[i] is None else as_value_location(locations[i])
            if func is not None:
                source = zone if where is None else ZoneView(zone, where, "average")
                if clamp:
                    with clamp_division(dtypes[i]):
                        result = func(source)
                else:
                    result = func(source)
            else:
                result = values[i] if isinstance(values, (list, tuple)) else values
            if result is None:
                raise TypeError(f"func returned None for zone {zone._title!r}.")
            if isinstance(result, PassiveVariable) or (
                isinstance(result, Variable) and result._values is None
            ):
                plans.append(None)
                continue
            item = zone._prepare(name, result, where, dtypes[i])
            plan = zone._plan_values({name: item})
            array, kind = plan.values[name]
            if kind is ValueLocation.CELL_CENTERED and name in grid:
                raise ValueError(f"Grid variable {name!r} must stay nodal.")
            if exists:
                mismatch = self._component_mismatch(zone, name, kind)
                if mismatch:
                    raise ValueError(mismatch)
            # One array given to several zones is shared, so they need one shape
            dims = plan.dims or zone._dims
            if dims is not None and array.ndim:
                first = held.setdefault(id(array), (dims, zone._title))
                if first[0] != dims:
                    raise ValueError(
                        f"One array was given to zones {first[1]!r} and "
                        f"{zone._title!r}, which have dimensions {first[0]} and "
                        f"{dims}. Shared variables need identical dimensions."
                    )
            plans.append(plan)

        if not exists:
            self._append_variable(name)
        position = self._var_pos[name]
        for zone, plan in zip(targets, plans, strict=True):
            if plan is not None:
                zone._commit(plan)
        self._set_aux(name, aux)

    def _set_aux(self, name: str, aux: Mapping[str, Any] | None) -> None:
        if aux:
            self._var_auxdata(name).update(aux)

    def set_passive(self, variables: VariableKeys, zones: ZoneKeys = None) -> None:
        """Make variables passive, the only way to drop the data of a variable.

        Zones that share the data keep it, and a variable that is passive already is
        left as it is.

        Args:
            variables: Variables to make passive, names or 0-based indices.
            zones: Zones to change, 0-based indices or titles. Defaults to all.

        Example:
            >>> ds.set_passive(["p", "t"], zones=["inlet"])
        """
        indices = self._var_indices(variables)
        for zone_index in self._zone_indices(zones):
            zone = self._zones[zone_index]
            for index in indices:
                zone._vars[index].set_passive()

    def rename_variable(self, variable: int | str, name: str) -> None:
        """Rename a variable in every zone.

        Args:
            variable: 0-based index or current name.
            name: New name.

        Raises:
            ValueError: If another variable has the new name.
        """
        index = self._var_index(variable)
        old = self._var_names[index]
        if check_name(name) == old:
            return
        if name in self._var_pos:
            raise ValueError(f"Variable {name!r} already exists.")
        self._var_names[index] = name
        self._reindex()
        aux = self._var_aux.pop(old, None)
        if aux is not None:
            self._var_aux[name] = aux
        for keyword, ref in self._ref_vars.items():
            if ref == old:
                self._ref_vars[keyword] = name
        for zone in self._zones:
            zone._vars[index]._name = name
            zone._varlist = None
        self._share_rebuild()

    def pop_variable(self, variable: int | str = -1) -> list[Variable]:
        """Remove a variable from every zone and return it.

        Args:
            variable: 0-based index or name. Defaults to the last variable.

        Returns:
            The removed variable of every zone, in zone order. They belong to no
            zone and share the auxiliary data of the variable.
        """
        index = self._var_index(variable)
        name = self._var_names.pop(index)
        self._reindex()
        aux = self._var_aux.pop(name, None)
        for keyword in [k for k, ref in self._ref_vars.items() if ref == name]:
            del self._ref_vars[keyword]
        popped: list[Variable] = []
        for zone in self._zones:
            variables = list(zone._vars)
            var = variables.pop(index)
            zone._vars = variables
            zone._varlist = None
            var._zone = None
            var._aux = aux
            popped.append(var)
        self._share_rebuild()
        return popped

    def delete_variables(self, variables: Iterable[int | str] | int | str) -> None:
        """Remove variables from every zone.

        The grid and the reference variables forget a removed variable.

        Args:
            variables: 0-based indices or names.

        Raises:
            TypeError: If *variables* is ``None``.
        """
        if variables is None:
            raise TypeError("delete_variables() needs the variables to remove.")
        for index in sorted(set(self._var_indices(variables)), reverse=True):
            self.pop_variable(index)

    def reorder_variables(self, order: Iterable[int | str]) -> None:
        """Put the variables in a new order.

        Args:
            order: 0-based indices or names. Variables that are not listed follow
                in their current order.

        Raises:
            ValueError: If a variable is listed twice.
        """
        listed = self._var_indices(list(order))
        if len(set(listed)) != len(listed):
            raise ValueError("A variable is listed more than once.")
        chosen = set(listed)
        permutation = listed + [
            i for i in range(len(self._var_names)) if i not in chosen
        ]
        self._var_names[:] = [self._var_names[i] for i in permutation]
        self._reindex()
        for zone in self._zones:
            zone._vars = [zone._vars[i] for i in permutation]
            zone._varlist = None

    # -- Grid, reference variables and reference constants -----------------------------

    def _set_reference_variables(
        self, variables: Mapping[str, int | str | None]
    ) -> None:
        """Assign variables by keyword, ``None`` unsets one."""
        # Resolve everything first, so a bad key changes nothing
        self._update_reference(
            variables={
                keyword: None if var is None else self._var_names[self._var_index(var)]
                for keyword, var in variables.items()
            }
        )

    def set_grid(
        self,
        x: int | str | None = None,
        y: int | str | None = None,
        z: int | str | None = None,
    ) -> None:
        """Set the grid coordinate variables, which also sets the dimension.

        Written as the ``Common.XVar``, ``Common.YVar`` and ``Common.ZVar`` dataset
        auxiliary data, which Tecplot 360 uses to assign the axes. The assignment
        replaces the previous one, an omitted coordinate is unset.

        Args:
            x: Name or 0-based index of the X variable.
            y: Name or 0-based index of the Y variable.
            z: Name or 0-based index of the Z variable.

        Example:
            >>> ds.set_grid(x="X", y="Y")
            >>> ds.grid
            ('X', 'Y')
        """
        self._set_reference_variables({"x": x, "y": y, "z": z})

    def _grid_axes(self) -> tuple[int, ...]:
        """Return the axes of the grid variables, 0-based: ``(0, 2)`` for x and z."""
        return tuple(i for i, k in enumerate(GRID_VARIABLES) if k in self._ref_vars)

    @property
    def grid(self) -> tuple[str, ...]:
        """Names of the grid variables set with :meth:`set_grid`, in X, Y, Z order."""
        return tuple(self._ref_vars[k] for k in GRID_VARIABLES if k in self._ref_vars)

    @property
    def dimension(self) -> int:
        """Number of grid variables set with :meth:`set_grid`, 0 if none."""
        return len(self.grid)

    @property
    def units(self) -> VariableMeta:
        """Units of the variables, a mutable mapping of name or index to a string.

        Metadata only, nothing converts or checks the strings and no operation
        changes them. They are variable auxiliary data under ``Units``, and are
        written with the file. ``repr(ds.units)`` is a table with the Tecplot
        dynamic text string of each, ``&(AUXVAR[n]:Units)``.

        Example:
            >>> ds.units["p"] = "Pa"
            >>> ds.units.update({"x": "m", 3: "K"})
        """
        return VariableMeta(self, UNITS_KEY)

    @property
    def labels(self) -> VariableMeta:
        """Labels of the variables, a mutable mapping of name or index to a string.

        Like :attr:`units`, stored under the variable auxiliary data ``Label``.

        Example:
            >>> ds.labels["p"] = "Static pressure"
        """
        return VariableMeta(self, LABEL_KEY)

    # -- Vectors and tensors -----------------------------------------------------------

    @property
    def vectors(self) -> dict[str, tuple[str, ...]]:
        """The vectors of the dataset, ``{name: component variable names}``.

        Components are in X, Y, Z order. Set with :meth:`set_vector`, or read from a
        file, where they are the variable auxiliary data ``VectorName`` and
        ``VectorComponent`` of each component. A vector that misses a component, a
        variable deleted or left out of a load, is not listed, its variables are
        plain scalars. Get the values of one zone with :meth:`Zone.vector
        <tecio.Zone.vector>`.

        Example:
            >>> ds.set_vector("Velocity", ["u", "v", "w"])
            >>> ds.vectors
            {'Velocity': ('u', 'v', 'w')}
        """
        return find_groups("vector", self._var_names, self._var_aux)[0]

    @property
    def tensors(self) -> dict[str, tuple[str, ...]]:
        """The tensors of the dataset, ``{name: component variable names}``.

        Components are in the order of :data:`tecio.TENSOR_LABELS`. Set with
        :meth:`set_tensor`, or read from a file, as for :attr:`vectors`, with the
        variable auxiliary data ``TensorName`` and ``TensorComponent``.
        """
        return find_groups("tensor", self._var_names, self._var_aux)[0]

    def set_vector(
        self,
        name: str,
        components: Sequence[int | str] | Mapping[str, int | str] | None,
    ) -> None:
        """Make variables the components of a vector, or ``None`` to unset it.

        The variables keep their names and data, the vector is the variable
        auxiliary data ``VectorName`` and ``VectorComponent`` of each, written with
        the file. Tecplot 360 keeps them when it saves the file, and a vector
        survives renaming or reordering its variables.

        Args:
            name: Name of the vector.
            components: Two or three variables, names or 0-based indices, in X, Y, Z
                order, or a mapping of ``"X"``, ``"Y"``, ``"Z"`` to them. ``None``
                unsets the vector and keeps its variables.

        Raises:
            ValueError: If the number of components is not 2 or 3, a variable is
                listed twice, or is a component of another vector or tensor, or the
                variables are at different value locations in a zone.
            KeyError: If a variable is not in the dataset.

        Example:
            >>> ds.set_vector("Velocity", ["u", "v", "w"])
            >>> ds.set_vector("WallShear", {"X": "tau_x", "Y": "tau_y"})
        """
        self._set_group("vector", name, components)

    def set_tensor(
        self,
        name: str,
        components: Sequence[int | str] | Mapping[str, int | str] | None,
    ) -> None:
        """Make variables the components of a tensor, or ``None`` to unset it.

        Like :meth:`set_vector`, kept as the variable auxiliary data ``TensorName``
        and ``TensorComponent``.

        Args:
            name: Name of the tensor.
            components: Variables in the order of :data:`tecio.TENSOR_LABELS`: 3 for
                a symmetric 2-D tensor (XX, YY, XY), 4 for a 2-D one (XX, XY, YX, YY),
                6 for a symmetric 3-D one (XX, YY, ZZ, XY, YZ, XZ), 9 for a 3-D one
                row by row. Or a mapping of labels to variables. ``None`` unsets it.

        Raises:
            ValueError: As :meth:`set_vector`, for a number of components that is
                not 3, 4, 6 or 9.
            KeyError: If a variable is not in the dataset.

        Example:
            >>> ds.set_tensor("Stress", ["sxx", "syy", "szz", "sxy", "syz", "sxz"])
        """
        self._set_group("tensor", name, components)

    def guess_grid(self) -> tuple[str, ...]:
        """Find the grid variables by name, set them, and return them.

        Names like ``x``, ``X [m]``, ``xgrid``, ``x_coord`` or ``CoordinateX`` are
        coordinates, the spelling that names the most axes is taken. A variable
        that is cell-centered in a zone is not a coordinate, nor one passive in every
        zone. The grid is left as it is if nothing is found.

        Returns:
            The grid variables found, in X, Y, Z order, or ``()``.

        Example:
            >>> ds = tecio.Dataset("mesh.dat")
            >>> ds.grid
            ()
            >>> ds.guess_grid()
            ('X [m]', 'Y [m]')
        """
        candidates = _grid_candidates(self._var_names)
        # The axes of mixed spellings, X, Y, z_grid, first
        mixed = _guess_axes(self._var_names)
        for axes in [mixed, *candidates] if mixed not in candidates else candidates:
            if all(
                self._component_problem([n], nodal=True) is None for n in axes.values()
            ):
                self.set_grid(**axes)
                return self.grid
        return ()

    def guess_vectors(self) -> dict[str, tuple[str, ...]]:
        """Find vectors by the names of their components and set them.

        Variables whose names differ only in a component label make a vector named
        after the rest: ``Velocity_X``, ``Velocity_Y``, ``Velocity_Z`` (also with
        ``-``, ``.`` or a space), ``X Velocity``, ``Vx`` or ``xvel``, a 2-D or 3-D
        vector, labels in any case, a unit in brackets at the end of a name left
        out. The reference variables ``u``, ``v``, ``w`` (``Common.UVar``...) and
        variables named ``u``, ``v``, ``w`` make one if no name does: named
        ``Velocity`` for variables named so, and for reference variables
        ``Velocity`` if ``Common.VectorVarsAreVelocity`` says so, else ``Momentum``,
        Tecplot's default. The grid, the components of
        vectors and tensors already set, and variables that complete a tensor by
        name are left out.

        A vector whose components are not all passive or all with data in a zone,
        or at different value locations, is not set, with a
        :class:`~tecio.ComponentWarning`.

        Returns:
            The vectors set, ``{name: component variables}``.

        Example:
            >>> ds.guess_vectors()
            {'Velocity': ('Velocity_X', 'Velocity_Y', 'Velocity_Z')}
        """
        taken = self._grouped() | set(self.grid or _guess_grid(self._var_names))
        free = [n for n in self._var_names if n not in taken]
        for _, labels in name_candidates("tensor", free):
            taken |= set(labels.values())
        free = [n for n in self._var_names if n not in taken]
        candidates = name_candidates("vector", free)
        reference = [self._ref_vars.get(k) for k in ("u", "v", "w")]
        if reference[0] and reference[1]:
            is_velocity = dict(self.reference.property).get("vector_vars_are_velocity")
            named = "Velocity" if is_velocity else "Momentum"
            parts = [n for n in reference if n]
            candidates.append((named, dict(zip("XYZ", parts, strict=False))))
        plain = {n.strip().lower(): n for n in free}
        if "u" in plain and "v" in plain:
            parts = [plain[k] for k in ("u", "v", "w") if k in plain]
            candidates.append(("Velocity", dict(zip("XYZ", parts, strict=False))))
        return self._guess_groups("vector", candidates, taken)

    def guess_tensors(self) -> dict[str, tuple[str, ...]]:
        """Find tensors by the names of their components and set them.

        Like :meth:`guess_vectors`, with two-letter labels: ``tau_xx``, ``tau_xy``,
        ... or ``sxx``, ``syy``, ``szz``, ``sxy``, ``syz``, ``sxz``, every component of
        one of the shapes of :data:`tecio.TENSOR_LABELS`.

        Returns:
            The tensors set, ``{name: component variables}``.
        """
        taken = self._grouped() | set(self.grid or _guess_grid(self._var_names))
        free = [n for n in self._var_names if n not in taken]
        return self._guess_groups("tensor", name_candidates("tensor", free), taken)

    def _grouped(self) -> set[str]:
        """Return the variables that are a component of a vector or tensor."""
        names: set[str] = set()
        for kind in KINDS:
            for components in find_groups(kind, self._var_names, self._var_aux)[
                0
            ].values():
                names |= set(components)
        return names

    def _guess_groups(
        self,
        kind: str,
        candidates: list[tuple[str, dict[str, str]]],
        taken: set[str],
    ) -> dict[str, tuple[str, ...]]:
        """Set the *kind* groups of *candidates* whose variables are free and agree.

        Returns:
            The groups set.
        """
        existing = set(self.vectors) | set(self.tensors)
        found: dict[str, tuple[str, ...]] = {}
        for name, labels in candidates:
            names = list(labels.values())
            if taken & set(names) or name in existing or name in found:
                continue
            problem = self._component_problem(names)
            if problem is not None:
                warnings.warn(
                    f"{names} look like the {kind} {name!r} but {problem}, it is not "
                    "set.",
                    ComponentWarning,
                    stacklevel=3,
                )
                continue
            self._set_group(kind, name, labels)
            order = component_order(kind, labels)
            assert order is not None  # narrowed: candidates are whole groups
            found[name] = tuple(labels[label] for label in order)
            taken |= set(names)
        return found

    def _component_problem(
        self, names: Sequence[str], *, nodal: bool = False
    ) -> str | None:
        """Return why variables *names* cannot be one vector, ``None`` if they can.

        In every zone they must all be passive or all hold data, at one value
        location (nodal with *nodal*), and hold data in one zone at least.
        """
        positions = [self._var_pos[n] for n in names]
        active = False
        for zone in self._zones:
            variables = [zone._vars[i] for i in positions]
            have = [var._values is not None for var in variables]
            if not any(have):
                continue
            if not all(have):
                return f"some are passive in zone {zone.title!r}"
            locations = {var._location for var in variables}
            if nodal and locations != {ValueLocation.NODAL}:
                return f"are not nodal in zone {zone.title!r}"
            if len(locations) > 1:
                return f"are at different value locations in zone {zone.title!r}"
            active = True
        if self._zones and not active:
            return "are passive in every zone"
        return None

    def _set_group(
        self,
        kind: str,
        name: str,
        components: Sequence[int | str] | Mapping[str, int | str] | None,
    ) -> None:
        """Set or unset the *kind* group *name*, see :meth:`set_vector`.

        Raises:
            TypeError: If *name* is not a string or *components* a single variable.
            ValueError: As :meth:`set_vector`.
        """
        self._check_group_name(kind, name)
        if components is None:
            self._drop_group(kind, name)
            return
        names = self._resolve_group(kind, components)
        self._check_group(kind, name, names)
        self._commit_group(kind, name, names)

    @staticmethod
    def _check_group_name(kind: str, name: object) -> None:
        """Check the name of a vector or tensor.

        Raises:
            TypeError: If it is not a non-empty string.
        """
        if not isinstance(name, str) or not name.strip():
            raise TypeError(f"A {kind} name is a non-empty string, got {name!r}.")

    def _resolve_group(
        self,
        kind: str,
        components: Sequence[int | str] | Mapping[str, int | str],
    ) -> dict[str, str]:
        """Return the variables *components* of a *kind* group by label.

        Raises:
            TypeError: If *components* is a single variable.
            ValueError: If the labels do not make a whole group.
            KeyError: If a variable is not in the dataset.
        """
        if isinstance(components, Mapping):
            pairs = {str(k).strip().upper(): v for k, v in components.items()}
            if component_order(kind, pairs) is None:
                raise ValueError(
                    f"Components {sorted(pairs)} are not a whole {kind}, see "
                    f"tecio.{kind.upper()}_LABELS."
                )
        elif isinstance(components, (str, int, np.integer)):
            raise TypeError(
                f"The components of a {kind} are a sequence or a mapping of variables, "
                f"got {components!r}."
            )
        else:
            items = list(components)
            pairs = dict(zip(group_labels(kind, len(items)), items, strict=True))
        return {
            label: self._var_names[self._var_index(var)] for label, var in pairs.items()
        }

    def _check_group(
        self,
        kind: str,
        name: str,
        names: Mapping[str, str],
        planned: tuple[Zone, ValueLocation] | None = None,
    ) -> None:
        """Check that variables *names*, by label, can be the *kind* group *name*.

        Changes nothing. Variables that do not exist yet are passive in every zone.

        Args:
            kind: ``"vector"`` or ``"tensor"``.
            name: Name of the group.
            names: The component variables by label.
            planned: A zone about to get all components at one location, checked as
                it will be.

        Raises:
            ValueError: If a variable is listed twice, belongs to another group, or
                the components are at different value locations in a zone.
        """
        if len(set(names.values())) != len(names):
            raise ValueError(
                f"A variable is listed more than once for {kind} {name!r}."
            )
        for var in names.values():
            aux = self._var_aux.get(var, {})
            for other, (other_key, _, _) in KINDS.items():
                held = aux.get(other_key)
                if held is not None and (other, held) != (kind, name):
                    raise ValueError(
                        f"Variable {var!r} is a component of {other} {held!r}, unset "
                        f"it first with set_{other}({held!r}, None)."
                    )
        positions = [
            self._var_pos[var] for var in names.values() if var in self._var_pos
        ]
        for zone in self._zones:
            if planned is not None and zone is planned[0]:
                continue
            problem = _mixed_locations(kind, name, zone, positions)
            if problem:
                raise ValueError(problem)

    def _commit_group(self, kind: str, name: str, names: Mapping[str, str]) -> None:
        """Make variables *names*, by label, the *kind* group *name*."""
        name_key, label_key, size_key = KINDS[kind]
        self._drop_group(kind, name)
        for label, var in names.items():
            aux = self._var_auxdata(var)
            aux[name_key] = name
            aux[label_key] = label
            aux[size_key] = str(len(names))

    def _groups_of(self, name: str) -> list[tuple[str, str, tuple[str, ...]]]:
        """Return the whole vectors and tensors that variable *name* is a component of.

        A group the dataset holds in part is not one: its variables are scalars.

        Returns:
            ``(kind, group, component names)`` of each.
        """
        aux = self._var_aux.get(name)
        if not aux or not any(keys[0] in aux for keys in KINDS.values()):
            return []
        return [
            (kind, group, names)
            for kind, found in (("vector", self.vectors), ("tensor", self.tensors))
            for group, names in found.items()
            if name in names
        ]

    def _component_mismatch(
        self, zone: Zone, name: str, location: ValueLocation
    ) -> str | None:
        """Return why variable *name* cannot take *location* in *zone*, if it cannot.

        A component of a vector or tensor stays at the location of the other
        components that have data in the zone.
        """
        for kind, group, names in self._groups_of(name):
            for other in names:
                if other == name:
                    continue
                var = zone._vars[self._var_pos[other]]
                if var._values is not None and var._location is not location:
                    return (
                        f"Variable {name!r} is a component of {kind} {group!r}, whose "
                        f"component {other!r} is {var._location.name.lower()} in zone "
                        f"{zone.title!r}. Assign the whole {kind} with "
                        f"zone.set_{kind}({group!r}, ...) to change its value location."
                    )
        return None

    def _check_new_zone(self, zone: Zone, replacing: int | None = None) -> None:
        """Check that adding *zone* leaves each vector and tensor at one location.

        The check is against the dataset as it will be: the variables the zone adds,
        and the vectors and tensors its variable auxiliary data adds, as
        :meth:`_attach` merges them. A vector or tensor the dataset has already is
        checked in *zone* only; a new one in the other zones too, but the zone at
        index *replacing*, which leaves. Reading a file does not check: a file
        written elsewhere can be loaded and repaired.

        Raises:
            ValueError: If the components of a vector or tensor would be at different
                value locations in a zone.
        """
        if not isinstance(zone, Zone):
            return
        held = {var._name: var for var in zone._vars if var._values is not None}
        source = zone.dataset
        incoming = zone._var_aux if source is None else source._var_aux
        brought = {
            var._name: items
            for var in zone._vars
            # Any group item: a component label or a size can complete a group too
            if (items := incoming.get(var._name))
            and any(key in items for keys in KINDS.values() for key in keys)
        }
        names = list(self._var_names)
        prospective: dict[str, dict[str, tuple[str, ...]]] = {}
        if brought:
            # The zone may add vectors and tensors: find them as _attach merges
            names += [name for name in held if name not in self._var_pos]
            aux: dict[str, Mapping[str, str]] = {}
            for name in names:
                merged = dict(self._var_aux.get(name, {}))
                for key, value in brought.get(name, {}).items():
                    merged.setdefault(key, value)
                aux[name] = merged
            for kind in KINDS:
                prospective[kind] = find_groups(kind, names, aux)[0]

        def check(title: str, located: Mapping[str, ValueLocation]) -> None:
            if len(set(located.values())) > 1:
                where = ", ".join(
                    f"{n} {loc.name.lower()}" for n, loc in located.items()
                )
                raise ValueError(
                    f"The components of {kind} {group!r} must be at one value "
                    f"location in each zone, zone {title!r} has {where}."
                )

        for kind, current in (("vector", self.vectors), ("tensor", self.tensors)):
            for group, components in prospective.get(kind, current).items():
                check(
                    zone.title, {n: held[n]._location for n in components if n in held}
                )
                if current.get(group) == components:
                    continue
                # A new or changed group: the other zones hold it too
                positions = [
                    (n, self._var_pos[n]) for n in components if n in self._var_pos
                ]
                for index, other in enumerate(self._zones):
                    if index == replacing:
                        continue
                    check(
                        other.title,
                        {
                            n: other._vars[i]._location
                            for n, i in positions
                            if other._vars[i]._values is not None
                        },
                    )

    def _drop_group(self, kind: str, name: str) -> None:
        """Remove the auxiliary data that makes variables components of *name*."""
        for aux in self._var_aux.values():
            if aux.get(KINDS[kind][0]) == name:
                for key in KINDS[kind]:
                    if key in aux:
                        del aux[key]

    def _partial_groups(self, names: Sequence[str]) -> dict[str, tuple[str, ...]]:
        """Return the group items to leave out of a file that holds variables *names*.

        A vector or tensor that the file holds only in part, or that is not whole in
        the dataset, is written as plain scalars, with a :class:`ComponentWarning`.

        Returns:
            The aux keys to leave out, by variable name.
        """
        drop, messages = partial_groups(names, self._var_aux)
        for message in messages:
            warnings.warn(message, ComponentWarning, stacklevel=4)
        return drop

    def rotate(
        self,
        matrix: npt.ArrayLike,
        *,
        origin: Sequence[float] | None = None,
        zones: ZoneKeys = None,
    ) -> None:
        """Rotate the grid, and with it every vector and tensor, by *matrix*.

        Each array is rotated once and replaced, so zones that share a grid or a
        vector still share it, and data that other zones hold is not changed. The
        grid turns about *origin*, vectors and tensors (``R · T · Rᵀ``) keep their
        place. Rotated arrays keep the floating-point type of the data, and the
        normalized state.

        The number of components of a vector or tensor need not be the number of
        grid variables: a 3-D velocity on a 2-D grid turns with the 3-D rotation
        about the normal of the grid. A 2-D vector or tensor lies in the plane of a
        2-D grid, and in the x-y plane of a 3-D one.

        Args:
            matrix: A ``3 x 3`` rotation matrix, see :func:`tecio.rotation_matrix`
                and :func:`tecio.euler_matrix`, or a ``2 x 2`` one for a 2-D grid.
                A 2-D grid, and a 2-D vector or tensor, turn in their plane only:
                about z for a grid of x and y.
            origin: Point the grid turns about, the origin by default.
            zones: Zones to rotate, 0-based indices or titles. Defaults to all.

        Raises:
            ValueError: If *matrix* is not a rotation (a reflection, say), the
                dataset has no grid, the matrix turns a 2-D grid, vector or tensor
                out of its plane, a vector or tensor shares a variable with the grid
                or another one in part, or the
                components of one are not all passive or all with data in a zone, at
                one value location, and in one normalized state. Nothing is
                changed then.

        Example:
            >>> ds.rotate(tecio.rotation_matrix(5, "y"), origin=(0.25, 0, 0))
        """
        grid = self.grid
        n = len(grid)
        if n not in (2, 3):
            raise ValueError("rotate() needs a 2-D or 3-D grid, see set_grid().")
        axes = self._grid_axes()
        space = space_rotation(matrix, axes)
        center = None
        if origin is not None:
            center = np.asarray(origin, dtype=np.float64)
            if center.shape != (n,):
                raise ValueError(f"origin needs {n} coordinates, got {origin!r}.")
        coords = ", ".join(
            f"{k}={self._ref_vars[k]!r}" for k in GRID_VARIABLES if k in self._ref_vars
        )
        groups: list[tuple[str, tuple[str, ...], npt.NDArray[np.float64]]] = [
            (
                "grid",
                grid,
                restrict_rotation(
                    space,
                    axes,
                    "the grid",
                    "To turn it out of its plane, add the coordinate first: "
                    "zone['{axis}'] = 0.0 in every zone, then "
                    f"ds.set_grid({coords}, {{axis}}='{{axis}}').",
                ),
            )
        ]
        taken = set(grid)
        for kind, found in (("vector", self.vectors), ("tensor", self.tensors)):
            for group, names in found.items():
                dim = len(names) if kind == "vector" else (2 if len(names) < 6 else 3)
                if names == grid:
                    continue  # a position vector turns with the grid
                plane = plane_axes(dim, axes)
                if kind == "vector":
                    # The components of the 3-D vector, a new one for the missing axis
                    (missing,) = {0, 1, 2} - set(plane) if dim == 2 else {0}
                    parts = [repr(n) for n in names]
                    parts.insert(missing, f"'{group}_{{AXIS}}'")
                    hint = (
                        "To turn it out of its plane, make it 3-D first: "
                        f"zone['{group}_{{AXIS}}'] = 0.0 in every zone, then "
                        f"ds.set_vector({group!r}, [{', '.join(parts)}])."
                    )
                else:
                    hint = (
                        "To turn it out of its plane, make it 3-D first with the "
                        "components for {axis} and set_tensor()."
                    )
                r = restrict_rotation(
                    space, plane, f"the {dim}-D {kind} {group!r}", hint
                )
                if taken & set(names):
                    raise ValueError(
                        f"The {kind} {group!r} shares variables "
                        f"{sorted(taken & set(names))} with the grid or another "
                        f"vector or tensor."
                    )
                taken |= set(names)
                groups.append((kind, names, r))

        plans: list[
            tuple[str, npt.NDArray[np.float64], list[Variable], list[npt.NDArray[Any]]]
        ] = []
        for zone in (self._zones[i] for i in self._zone_indices(zones)):
            for kind, names, r in groups:
                variables = [zone._vars[self._var_pos[name]] for name in names]
                values = [var._values for var in variables]
                if all(v is None for v in values):
                    continue
                label = "grid" if kind == "grid" else f"{kind} {names}"
                if any(v is None for v in values):
                    raise ValueError(
                        f"The {label} is passive in part in zone {zone.title!r}."
                    )
                if len({var._location for var in variables}) > 1:
                    raise ValueError(
                        f"The components of the {label} are at different value "
                        f"locations in zone {zone.title!r}."
                    )
                if len({get_state(v) for v in values}) > 1:
                    raise ValueError(
                        f"The components of the {label} are not in one "
                        f"normalized state in zone {zone.title!r}."
                    )
                plans.append((
                    kind,
                    r,
                    variables,
                    cast("list[npt.NDArray[Any]]", values),
                ))

        # Arrays shared between zones turn once. The grid turns about the origin and
        # the rest does not, so the same arrays as a grid and as a vector differ
        done: dict[tuple[Any, ...], list[npt.NDArray[Any]]] = {}
        for kind, r, variables, values in plans:
            key = (kind, *(id(v) for v in values))
            rotated = done.get(key)
            if rotated is None:
                about = center if kind == "grid" else None
                rotated = done[key] = _rotated(kind, values, r, about)
            for var, array in zip(variables, rotated, strict=True):
                var._values = array

    @property
    def reference(self) -> DatasetReference:
        """The reference state: variables, constants and properties, read-only.

        ``ds.reference.variable``, ``ds.reference.constant`` and
        ``ds.reference.property`` are mappings. Set them with
        :meth:`set_reference_variable`, :meth:`set_reference_constant` and
        :meth:`set_reference_property`. ``repr(ds.reference)`` is a table of what is
        set and how it is written, ``ds.reference.available()`` lists what can be
        set.
        """
        return DatasetReference(self)

    def _nondim_state(
        self, name: str, zones: Sequence[Zone] | None = None
    ) -> NondimState | None:
        """Return the normalized state of variable *name*, ``None`` if not normalized.

        The state belongs to the arrays, so it is the one all arrays of the variable
        in *zones* (default all zones) have. Zones without data of their own count
        for nothing.

        Raises:
            ValueError: If the variable is normalized in some zones and not in
                others, or with different scales.
        """
        return self._nondim_info(name, zones)[0]

    def _nondim_info(
        self, name: str, zones: Sequence[Zone] | None = None
    ) -> tuple[NondimState | None, bool]:
        """Return the state of variable *name*, and whether *zones* have data for it.

        A variable that is passive in every zone has no state to match.

        Raises:
            ValueError: As :meth:`_nondim_state`.
        """
        position = self._var_pos[name]
        found: dict[NondimState | None, str] = {}
        for zone in self._zones if zones is None else zones:
            values = zone._vars[position]._values
            if values is not None:
                found.setdefault(get_state(values), zone.title)
        if len(found) > 1:
            where = "; ".join(
                f"{_describe_state(state)} in zone {title!r}"
                for state, title in found.items()
            )
            raise ValueError(
                f"Variable {name!r} is not in one state: {where}. Make the zones "
                "match first, for example by setting data that is normalized in every "
                "zone or in none."
            )
        return next(iter(found), None), bool(found)

    @property
    def _nondim(self) -> dict[str, NondimState]:
        """The state of the variables that are normalized in every zone."""
        states: dict[str, NondimState] = {}
        for name in self._var_names:
            try:
                state = self._nondim_state(name)
            except ValueError:
                continue
            if state is not None:
                states[name] = state
        return states

    def _check_nondim(
        self, incoming: Mapping[str, tuple[NondimState | None, bool]]
    ) -> None:
        """Raise if a variable that exists here has another normalized state.

        Args:
            incoming: For each variable to add, its state and whether it has data.
                A variable without data on either side has no state to match.

        Raises:
            ValueError: If the states of a variable differ, or one is normalized
                and the other is not.
        """
        for name, (state, has_data) in incoming.items():
            if name not in self._var_pos or not has_data:
                continue
            have, here = self._nondim_info(name)
            if here and have != state:
                raise ValueError(
                    f"Variable {name!r} is {_describe_state(have)} here and "
                    f"{_describe_state(state)} in the data to add. Make them match "
                    "first with normalize() or denormalize()."
                )

    def _update_reference(
        self,
        variables: Mapping[str, str | None] | None = None,
        constants: Mapping[str, float | None] | None = None,
        properties: Mapping[str, ReferenceValue | None] | None = None,
    ) -> None:
        """Set and unset reference items together, nothing changes if one is bad.

        A compressible-only item sets ``incompressible`` to False if it is not set,
        and warns if it is True.
        """
        new_vars, new_consts, new_props = (
            dict(self._ref_vars),
            dict(self._ref_consts),
            dict(self._ref_props),
        )
        for key, name in (variables or {}).items():
            if name is None:
                new_vars.pop(key, None)
            else:
                new_vars[key] = name
        for key, number in (constants or {}).items():
            if number is None:
                new_consts.pop(key, None)
            else:
                new_consts[key] = number
        for key, item in (properties or {}).items():
            if item is None:
                new_props.pop(key, None)
            else:
                new_props[key] = item
        if (
            "incompressible" not in (properties or {})
            and "incompressible" not in new_props
            and has_compressible(new_vars, new_consts)
        ):
            new_props["incompressible"] = False
        self._ref_vars, self._ref_consts, self._ref_props = (
            new_vars,
            new_consts,
            new_props,
        )
        warn_incompressible(new_vars, new_consts, new_props, 4)

    def set_reference_variable(self, **variables: int | str | None) -> None:
        """Name the variables that hold the quantities Tecplot 360 looks for.

        Each keyword takes a variable name or 0-based index. ``None`` unsets it,
        keywords that are not given keep their variable. All are set together, so
        one bad keyword changes nothing. They are written as the ``Common.*Var``
        dataset auxiliary data, as 1-based variable numbers. Of ``pressure``,
        ``temperature``, ``density``, ``stagnation_energy`` and ``mach_number`` a file
        holds two, see :attr:`reference`.

        Args:
            **variables: Any of ``u``, ``v``, ``w`` (vector components), ``c``,
                ``pressure``, ``temperature``, ``density``, ``stagnation_energy``,
                ``mach_number``, ``specific_heat``, ``gas_constant``, ``gamma``,
                ``viscosity``, ``conductivity``, ``turbulent_kinetic_energy``,
                ``turbulent_dissipation_rate``, ``turbulent_frequency``,
                ``turbulent_viscosity`` and ``turbulent_dynamic_viscosity``.

        Raises:
            TypeError: If a keyword is not one of the above.
            KeyError: If a variable is not in the dataset.

        Example:
            >>> ds.set_reference_variable(pressure="p", u=3, v=4, w=5)
            >>> ds.reference.variable["u"]
            'U'
        """
        unknown = [k for k in variables if k not in REFERENCE_VARIABLES]
        if unknown:
            hint = ""
            if set(unknown) & set(GRID_VARIABLES):
                hint = " Use set_grid() for the grid variables."
            elif set(unknown) & set(CONSTANTS):
                hint = " Use set_reference_constant() for constant values."
            elif set(unknown) & set(PROPERTIES):
                hint = " Use set_reference_property() for flags and settings."
            raise TypeError(
                f"Unknown reference variables {unknown}.{hint} "
                f"Available: {list(REFERENCE_VARIABLES)}"
            )
        resolved = {
            keyword: None if var is None else self._var_names[self._var_index(var)]
            for keyword, var in variables.items()
        }
        self._update_reference(variables=resolved)

    def set_reference_constant(self, **constants: float | None) -> None:
        """Set the constants Tecplot 360 looks for, such as the ratio of specific heats.

        ``None`` unsets a constant, keywords that are not given keep their value. All
        are set together, so one bad keyword changes nothing. They are written as the
        ``Common.*`` dataset auxiliary data. ``density`` is written as
        ``Common.ReferenceDensity``, or as ``Common.Density`` if the ``incompressible``
        property is True, and the other way around when that changes.
        ``mach_number`` and ``speed_of_sound`` only apply to compressible flow: they
        set ``incompressible`` to False if it is not set, and warn if it is True.

        Args:
            **constants: Numbers: ``pressure``, ``temperature``, ``density``,
                ``speed_of_sound``, ``mach_number``, ``u``, ``v``, ``w``,
                ``angle_of_attack``, ``gamma``, ``gas_constant``, ``specific_heat``,
                ``viscosity`` and ``conductivity``. The reference velocity is
                ``u``, ``v`` and ``w``; ``Common.ReferenceW`` is an extension of this
                library, Tecplot 360 treats it as plain auxiliary data.

        Raises:
            TypeError: If a keyword is not one of the above, or a value is not a
                number.

        Example:
            >>> ds.set_reference_constant(gamma=1.4, pressure=101325.0)
            >>> ds.reference.constant["gamma"]
            1.4
        """
        unknown = [k for k in constants if k not in CONSTANTS]
        if unknown:
            hint = ""
            if set(unknown) & set(PROPERTIES):
                hint = " Use set_reference_property() for flags and settings."
            elif any(k.startswith("reference_") for k in unknown):
                hint = " The reference_ prefix is dropped: pressure, not reference_pressure."
            raise TypeError(
                f"Unknown reference constants {unknown}.{hint} "
                f"Available: {list(CONSTANTS)}"
            )
        resolved = {
            keyword: None
            if value is None
            else float(coerce_value(keyword, float, value))
            for keyword, value in constants.items()
        }
        self._update_reference(constants=resolved)

    def set_reference_property(self, **properties: bool | float | str | None) -> None:
        """Set the flags and settings Tecplot 360 looks for.

        ``None`` unsets a property, keywords that are not given keep their value. All
        are set together, so one bad keyword changes nothing. Changing
        ``incompressible`` changes the name ``density`` is written under, see
        :meth:`set_reference_constant`.

        Args:
            **properties: Booleans: ``incompressible``, ``axisymmetric`` and
                ``vector_vars_are_velocity``. Numbers: ``axis_value``. Strings:
                ``axis_of_symmetry`` (``"X"`` or ``"Y"``) and
                ``transient_zone_visibility``.

        Raises:
            TypeError: If a keyword is not one of the above, or a value is not of
                its type.
            ValueError: If ``axis_of_symmetry`` is not ``"X"`` or ``"Y"``.

        Example:
            >>> ds.set_reference_property(incompressible=True)
        """
        unknown = [k for k in properties if k not in PROPERTIES]
        if unknown:
            hint = ""
            if set(unknown) & set(CONSTANTS):
                hint = " Use set_reference_constant() for numbers."
            raise TypeError(
                f"Unknown reference properties {unknown}.{hint} "
                f"Available: {list(PROPERTIES)}"
            )
        resolved: dict[str, ReferenceValue | None] = {}
        for keyword, value in properties.items():
            if value is None:
                resolved[keyword] = None
                continue
            item = coerce_value(keyword, PROPERTIES[keyword][1], value)
            if keyword == "axis_of_symmetry":
                item = str(item).upper()
                if item not in ("X", "Y"):
                    raise ValueError(
                        f"axis_of_symmetry must be 'X' or 'Y', got {value!r}"
                    )
            resolved[keyword] = item
        self._update_reference(properties=resolved)

    # -- Normalization ---------------------------------------------------------

    def _pair_keys(self, name: str) -> list[str]:
        """Return the reference keywords of the pairs that *name* is assigned to."""
        return [k for k in PAIRS if self._ref_vars.get(k) == name]

    def _resolve_names(self, variables: Iterable[int | str] | int | str) -> list[str]:
        """Return variable names from names, indices, or reference keywords.

        Raises:
            ValueError: If a name is both a variable and another reference variable.
        """
        keys = [variables] if isinstance(variables, (int, str)) else list(variables)
        names: list[str] = []
        for key in keys:
            if isinstance(key, str):
                assigned = self._ref_vars.get(key)
                if key in self._var_pos:
                    if assigned is not None and assigned != key and key in PAIRS:
                        raise ValueError(
                            f"{key!r} is a variable and the reference {key}, which is "
                            f"variable {assigned!r}. Use the index of the one you mean."
                        )
                    names.append(key)
                    continue
                if assigned is not None and key in REFERENCE_VARIABLES:
                    names.append(assigned)
                    continue
            names.append(self._var_names[self._var_index(key)])
        return list(dict.fromkeys(names))

    def _scale_of(self, name: str, by: float | str) -> tuple[float, str]:
        """Return the scale to divide *name* by, and how it was chosen.

        Raises:
            ValueError: If there is no reference constant, or the scale is unusable.
            TypeError: If *by* is not a number or a name.
        """
        if isinstance(by, str) and by != "reference":
            position = self._var_pos[name]
            arrays = [
                values
                for z in self._zones
                if (values := z._vars[position]._values) is not None
            ]
            return check_scale(name, statistic(arrays, by)), by  # type: ignore[arg-type]
        if not isinstance(by, str):
            if isinstance(by, (bool, np.bool_)) or not isinstance(
                by, (int, float, np.integer, np.floating)
            ):
                raise TypeError(f"by must be a number or a name, got {by!r}")
            return check_scale(name, float(by)), "value"
        keys = self._pair_keys(name)
        if not keys:
            raise ValueError(
                f"Variable {name!r} is not a reference pressure, temperature, density "
                "or velocity, so there is no reference constant to divide by. Use "
                "by='min', 'max', 'mean', 'median' or a number."
            )
        scales: dict[str, float] = {}
        for key in keys:
            if key in ("u", "v", "w"):
                if not any(k in self._ref_consts for k in ("u", "v", "w")):
                    raise ValueError(
                        "Set the reference velocity first, "
                        "set_reference_constant(u=..., v=..., w=...)."
                    )
                scales[key] = velocity_scale(self._ref_consts)
            elif key in self._ref_consts:
                scales[key] = self._ref_consts[key]
            else:
                raise ValueError(
                    f"Set the reference {key} first, set_reference_constant({key}=...)."
                )
        if len(set(scales.values())) > 1:
            raise ValueError(f"Variable {name!r} has more than one reference scale.")
        return check_scale(name, next(iter(scales.values()))), "reference"

    def _rescale(
        self,
        name: str,
        scale: float,
        divide: bool,
        inplace: bool,
        state: NondimState | None,
    ) -> None:
        """Divide or multiply the data of variable *name* by *scale* in every zone.

        Zones that hold the same array get the same new array, and an array that is
        scaled in place is scaled once. The arrays get the normalized *state*,
        or none if it is ``None``.
        """
        position = self._var_pos[name]
        done: dict[int, npt.NDArray[Any]] = {}
        for zone in self._zones:
            var = zone._vars[position]
            values = var._values
            if values is None:
                continue
            new = done.get(id(values))
            if new is None:
                if inplace and values.dtype.kind == "f" and values.flags.writeable:
                    if divide:
                        values /= scale
                    else:
                        values *= scale
                    new = values
                else:
                    new = values / scale if divide else values * scale
                done[id(values)] = new
                set_state(new, state)
            var._values = new

    def normalize(
        self,
        variables: VariableKeys | str = None,
        *,
        by: float | str | Mapping[str, float] | Dataset = "reference",
        inplace: bool = False,
    ) -> list[str]:
        """Divide variables by a scale, and remember it to undo it.

        Without *variables*, every variable assigned to a reference pressure,
        temperature, density or velocity component is scaled, unless it was already,
        or the reference constant it needs is not set. By a mapping or a probe,
        every variable it gives a value is scaled instead. The scales are kept per
        variable, shown in :attr:`reference`, written to a file and read back, so
        :meth:`denormalize` multiplies with the same scale.

        The reference velocity is the norm of the reference ``u``, ``v`` and ``w``
        constants, those that are not set count as zero. Every velocity variable is
        divided by it. Setting only ``u`` to the total velocity therefore scales all
        components by it.

        Args:
            variables: Names or 0-based indices, a reference keyword such as
                ``"pressure"`` stands for the variable assigned to it. Defaults to
                all that apply.
            by: ``"reference"`` divides by the reference constant. ``"min"``,
                ``"max"``, ``"mean"`` and ``"median"`` take that statistic of the
                variable over all zones, missing values (NaN) left out and no
                weighting. A number divides by that number. A mapping
                ``{name: value}`` divides each variable by its value. A
                :meth:`probe` of one point divides by the values there, such as
                the free stream: every variable with a value other than zero, the
                grid left out and the reference velocity components by the speed
                there, at the last time of a transient probe. Only the first
                needs a reference variable, the others scale any variable.
            inplace: Change the arrays instead of making new ones. By default the
                arrays of the dataset, which other datasets may share, are not
                touched, and zones that shared an array share the new one.

        Returns:
            The names of the variables that were scaled.

        Raises:
            ValueError: If a variable named is already normalized, has no
                reference constant or value to divide by, the scale is zero or not
                finite, or a probe holds more than one point.
            TypeError: If *by* is not a number, a name, a mapping or a probe.

        Example:
            >>> ds.set_reference_variable(pressure="p", u="U", v="V")
            >>> ds.set_reference_constant(pressure=101325.0, u=100.0)
            >>> ds.normalize()
            ['p', 'U', 'V']
            >>> ds.denormalize()
            ['p', 'U', 'V']
            >>> ds.normalize(by=ds.probe(x=-10.0, y=0.0, z=0.0))
            ['p', 'U', 'V']
        """
        if isinstance(by, (Dataset, Mapping)):
            return self._normalize_at(variables, by, inplace)
        if variables is None:
            names = [
                n
                for n in dict.fromkeys(
                    self._ref_vars[k] for k in PAIRS if k in self._ref_vars
                )
                if self._nondim_state(n) is None
            ]
            if by == "reference":
                names = [n for n in names if self._can_scale_by_reference(n)]
        else:
            names = self._resolve_names(variables)
            done = [n for n in names if self._nondim_state(n) is not None]
            if done:
                raise ValueError(
                    f"Variable(s) {done} are normalized already, call "
                    "denormalize() first."
                )
        scales = {name: self._scale_of(name, by) for name in names}
        for name, (scale, method) in scales.items():
            self._rescale(name, scale, True, inplace, (scale, method))
        return names

    def _normalize_at(
        self,
        variables: VariableKeys | str,
        by: Mapping[str, float] | Dataset,
        inplace: bool,
    ) -> list[str]:
        """Divide variables by their values at a point, or in a mapping.

        Returns:
            The names of the variables that were scaled.

        Every scale is checked before any variable is divided, so a scale that
        cannot be used leaves the dataset as it was.

        Raises:
            ValueError: If a probe holds other than one point, or its point is in
                no zone, or a variable named has no usable value.
        """
        method = "value"
        grid: set[str] = set()
        if isinstance(by, Dataset):
            values = _point_values(by)
            method = "point"
            grid = set(self.grid) | set(by.grid)  # a probe's grid is its point
            if not any(np.isfinite(v) for n, v in values.items() if n not in grid):
                raise ValueError(
                    "The probe has no values: its point is in no zone, or every "
                    "variable is passive there."
                )
        else:
            values = {str(k): float(v) for k, v in by.items()}
        velocity = []
        if method == "point":  # a mapping gives each scale as it is
            velocity = [self._ref_vars[k] for k in VELOCITY if k in self._ref_vars]
        speed = math.sqrt(sum(values.get(n, 0.0) ** 2 for n in velocity))

        def scale_of(name: str) -> float:
            return speed if name in velocity else values[name]

        if variables is None:
            names = [
                n
                for n in self.variable_names
                if n in values
                and n not in grid
                and self._nondim_state(n) is None
                and np.isfinite(values[n])
            ]
            zero = [n for n in names if not (np.isfinite(scale_of(n)) and scale_of(n))]
            if zero:
                warnings.warn(
                    f"Variables {zero} are zero or have no speed at the point, and "
                    "are not scaled.",
                    stacklevel=3,
                )
            names = [n for n in names if n not in zero]
        else:
            names = self._resolve_names(variables)
            done = [n for n in names if self._nondim_state(n) is not None]
            if done:
                raise ValueError(
                    f"Variable(s) {done} are normalized already, call "
                    "denormalize() first."
                )
            missing = [
                n for n in names if n not in values or not np.isfinite(values[n])
            ]
            if missing:
                raise ValueError(f"Variable(s) {missing} have no value at the point.")
        scales = {name: check_scale(name, scale_of(name)) for name in names}
        for name, scale in scales.items():
            self._rescale(name, scale, True, inplace, (scale, method))
        return names

    def _can_scale_by_reference(self, name: str) -> bool:
        keys = self._pair_keys(name)
        if any(k in ("u", "v", "w") for k in keys):
            return any(k in self._ref_consts for k in ("u", "v", "w"))
        return any(k in self._ref_consts for k in keys)

    def denormalize(self, variables: VariableKeys | str = None) -> list[str]:
        """Multiply variables by the scale they were normalized with.

        Args:
            variables: Names or 0-based indices. Defaults to every variable that
                is normalized.

        Returns:
            The names of the variables that were scaled back.

        Raises:
            ValueError: If a variable named is not normalized.
        """
        names = (
            list(self._var_names)
            if variables is None
            else self._resolve_names(variables)
        )
        states = {name: self._nondim_state(name) for name in names}
        if variables is None:
            names = [name for name in names if states[name] is not None]
        else:
            missing = [n for n in names if states[n] is None]
            if missing:
                raise ValueError(f"Variable(s) {missing} are not normalized.")
        for name in names:
            scale = cast("NondimState", states[name])[0]
            self._rescale(name, scale, False, False, None)
        return names

    def nondimensionalize(
        self,
        variables: VariableKeys | str = None,
        *,
        by: float | str | Mapping[str, float] | Dataset = "reference",
        inplace: bool = False,
    ) -> list[str]:
        """Deprecated name of :meth:`normalize`, to be removed in a future release.

        Returns:
            What :meth:`normalize` returns.
        """
        warnings.warn(
            "nondimensionalize() is renamed normalize(); the old name will be removed "
            "in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.normalize(variables, by=by, inplace=inplace)

    def redimensionalize(self, variables: VariableKeys | str = None) -> list[str]:
        """Deprecated name of :meth:`denormalize`, to be removed in a future release.

        Returns:
            What :meth:`denormalize` returns.
        """
        warnings.warn(
            "redimensionalize() is renamed denormalize(); the old name will be removed "
            "in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.denormalize(variables)

    # -- Sharing -----------------------------------------------------------------------

    def share_variables(
        self, variables: VariableKeys, source: int | str = 0, zones: ZoneKeys = None
    ) -> None:
        """Share variables of one zone with other zones, for example a common grid.

        Args:
            variables: Names or 0-based indices of the variables to share.
            source: 0-based index or title of the zone holding the data.
            zones: Zones that share it, 0-based indices or titles. Defaults to all.

        Raises:
            ValueError: If a variable is passive in the source zone or does not fit
                one of the zones.
        """
        origin = self.zones[source]
        indices = self._var_indices(variables)
        for index in self._zone_indices(zones):
            zone = self._zones[index]
            if zone is not origin:
                zone.share_variables(indices, origin)

    def share_connectivity(self, source: int | str = 0, zones: ZoneKeys = None) -> None:
        """Share the connectivity of one zone with other zones of its type and size.

        Args:
            source: 0-based index or title of the zone holding the connectivity.
            zones: Zones that share it, 0-based indices or titles. Defaults to all.

        Raises:
            ValueError: If one of the zones differs from the source in type or size.
        """
        origin = self.zones[source]
        for index in self._zone_indices(zones):
            zone = self._zones[index]
            if zone is not origin:
                zone.share_connectivity(origin)

    def branch_sharing(
        self, variables: VariableKeys = None, zones: ZoneKeys = None
    ) -> None:
        """Split variable sharing, giving zones their own copy of shared data.

        Args:
            variables: Variables to branch, names or 0-based indices. Defaults to
                all.
            zones: Zones to branch, 0-based indices or titles. Defaults to all.
        """
        selected = self._zone_indices(zones)
        for index in self._var_indices(variables):
            holders: dict[int, int] = {}
            for zone in self._zones:
                values = zone._vars[index]._values
                if values is not None:
                    holders[id(values)] = holders.get(id(values), 0) + 1
            for zone_index in selected:
                var = self._zones[zone_index]._vars[index]
                values = var._values
                if values is not None and holders[id(values)] > 1:
                    # The last zone left holding an array keeps it
                    holders[id(values)] -= 1
                    var._values = values.copy()

    def branch_connectivity(self, zones: ZoneKeys = None) -> None:
        """Split connectivity sharing, giving zones their own copy of the node map.

        Args:
            zones: Zones to branch, 0-based indices or titles. Defaults to all.
        """
        holders: dict[tuple[Any, ...], int] = {}
        for zone in self._zones:
            if zone._conn is not None:
                key = zone._conn.key()
                holders[key] = holders.get(key, 0) + 1
        for index in self._zone_indices(zones):
            zone = self._zones[index]
            conn = zone._conn
            if conn is not None and holders[conn.key()] > 1:
                holders[conn.key()] -= 1
                zone._conn = conn.copy()

    def merge_connectivity(self, zones: ZoneKeys = None) -> int:
        """Share the connectivity of zones that describe the same cells.

        A zone shares with the first earlier zone of its type whose connectivity is
        equal. Connectivity a file cannot share (global face neighbors, poly zones
        with boundary faces) is left alone.

        Args:
            zones: Zones to compare, 0-based indices or titles. Defaults to all.

        Returns:
            Number of zones that share the connectivity of an earlier zone.
        """
        sources: dict[tuple[Any, ...], list[Zone]] = {}
        merged = 0
        for index in self._zone_indices(zones):
            zone = self._zones[index]
            conn = zone._conn
            if conn is None:
                continue
            candidates = sources.setdefault(
                (zone._zone_type, *zone._share_signature()), []
            )
            for source in candidates:
                if source._conn is not None and source._conn.same_as(conn):
                    zone._conn = source._conn
                    merged += 1
                    break
            else:
                candidates.append(zone)
        return merged

    def _grid_indices(self, variables: VariableKeys) -> list[int]:
        """Return the indices of the grid variables, given, assigned, or guessed.

        Raises:
            ValueError: If no grid variable is given, assigned, or found by name.
        """
        if variables is not None:
            return self._var_indices(variables)
        names = self.grid or tuple(_guess_grid(self._var_names))
        if not names:
            raise ValueError(
                "The dataset has no grid variables: call set_grid() or pass variables."
            )
        return [self._var_pos[name] for name in names]

    def merge_grids(
        self,
        zones: ZoneKeys = None,
        variables: VariableKeys = None,
        *,
        rtol: float = GRID_RTOL,
        reorder: bool = True,
    ) -> int:
        """Share the grid of zones that have the same grid.

        A zone is compared with the earlier zones of its type and size, cheapest
        check first: the range of each grid variable, then the values in the order
        they are stored and, for finite-element zones, the connectivity. A zone that
        matches shares the grid variables and connectivity of the earlier zone.

        The same unstructured grid can be stored with its nodes and cells in another
        order. Such a classic finite-element or FEMIXED zone is matched node by node
        and cell by cell with :func:`~tecio.match_nodes` and
        :func:`~tecio.match_cells`, which need coordinates that are exactly equal.
        Its other variables are then put in the order of the earlier zone, in new
        arrays, and zones that shared them keep sharing them.

        Zones whose grid variables are passive or not nodal are left alone. Ordered
        and poly zones, and zones with face neighbors read from a file, are not
        reordered.

        Args:
            zones: Zones to compare, 0-based indices or titles. Defaults to all.
            variables: Grid variables, names or 0-based indices. Defaults to the
                variables of :meth:`set_grid`, or else those named like coordinates
                (``x``, ``Y``, ``z-coordinate``, ...).
            rtol: Largest difference between grid values in the same order taken as
                equal, as a fraction of the largest extent of the grid in any
                direction, so it does not depend on the origin of the coordinates.
                The default 0 needs equal values. Text files round their values, so
                set it for grids that went through one.
            reorder: Also match grids stored in another order.

        Returns:
            Number of zones that share the grid of an earlier zone.

        Raises:
            ValueError: If the dataset has no grid variables.
        """
        grid = self._grid_indices(variables)
        match = _GridMatcher(grid, rtol, reorder)
        sources: dict[tuple[Any, ...], list[Zone]] = {}
        merged = 0
        chosen = self._zone_indices(zones)
        # Matching replaces arrays and connectivity, so a failure puts them back
        restore = self._save_state(data=True)
        try:
            for index in chosen:
                zone = self._zones[index]
                if any(
                    zone._vars[i]._values is None
                    or zone._vars[i]._location is not ValueLocation.NODAL
                    for i in grid
                ):
                    continue
                candidates = sources.setdefault(
                    (zone._zone_type, *zone._share_signature()), []
                )
                for source in candidates:
                    orders = match(source, zone)
                    if orders is None:
                        continue
                    match.reorder_data(zone, *orders)
                    for i in grid:
                        zone._vars[i]._values = source._vars[i]._values
                    zone._conn = source._conn
                    merged += 1
                    break
                else:
                    candidates.append(zone)
        except BaseException:
            restore()
            raise
        return merged

    def resolve_face_connections(self, zones: ZoneKeys = None) -> int:
        """Find the face neighbors of finite-element zones that have none.

        See :meth:`tecio.Zone.resolve_face_connections`. Zones that share
        connectivity are resolved once and keep sharing it.

        Args:
            zones: Zones to resolve, 0-based indices or titles. Defaults to all.

        Returns:
            Number of zones that have resolved face connections.
        """
        resolved: dict[tuple[Any, ...], NodeMap] = {}
        count = 0
        for index in self._zone_indices(zones):
            zone = self._zones[index]
            conn = zone._conn
            if not isinstance(conn, NodeMap) or conn.given_neighbors is not None:
                continue
            key = (zone._zone_type, conn.num_nodes, id(conn.node_map))
            done = resolved.get(key)
            if done is None:
                zone.resolve_face_connections()
                assert isinstance(zone._conn, NodeMap)  # narrowed: unchanged type
                done = resolved[key] = zone._conn
            else:
                zone._conn = done
            count += done.resolved
        return count

    # -- Combining and copying ---------------------------------------------------------

    def merge(
        self,
        other: Any,
        merge_grids: bool = False,
        *,
        join: str = "outer",
        variable_map: Mapping[str, str] | None = None,
        aliases: Aliases = True,
        copy: bool = False,
        reference: bool = True,
        grid_rtol: float = GRID_RTOL,
    ) -> None:
        """Append the zones of another dataset or file to this dataset.

        Variables are combined by name. A variable of *other* that is new to this
        dataset can instead be combined with one that has another name, through
        *variable_map* or *aliases*. What happens to the variables that only one
        side has is set by *join*. Dataset and variable auxiliary data, the grid and
        the reference variables and constants of *other* are added where this
        dataset has none.

        By default no data is copied: the added zones reference the arrays of
        *other* and keep the sharing among themselves. Changing values in place
        then shows in both datasets, the zones and variables themselves are
        separate.

        Args:
            other: A :class:`Dataset`, or anything a :class:`Dataset` is created
                from, such as a file path.
            merge_grids: Share the grid of zones that have the same grid afterwards,
                see :meth:`merge_grids`.
            join: ``"outer"`` keeps the variables of both, passive in the zones of
                the side that lacks them. ``"inner"`` keeps only the variables both
                have and removes the others from this dataset. ``"left"`` keeps the
                variables of this dataset and adds none.
            variable_map: ``{name in other: name in this dataset}`` for variables to
                combine or rename. Names that *other* does not have are ignored.
            aliases: Names that mean the same variable. A variable of *other* that
                is new to this dataset is combined with the first dataset variable
                it is an alias of. ``True`` uses the alias file ``tecplot.alias``
                from the current directory, its parent, or the home directory, if
                there is one. A path uses that alias file, which holds one group of
                names per line, separated by semicolons. Groups of names, such as
                ``[("P", "pres")]``, are used as given. ``False`` uses none.
            copy: Copy the data of *other* so the datasets share no arrays.
            reference: Take the grid and reference variables and constants of
                *other* where this dataset has none.
            grid_rtol: The *rtol* of :meth:`merge_grids`, used with *merge_grids*.

        Raises:
            ValueError: If *join* is not one of the above, or *variable_map* gives
                two variables of *other* the same name.

        Example:
            >>> ds.merge("b.plt", variable_map={"pres": "P"})
            >>> ds.merge("c.plt", join="inner", aliases=[("T", "Temp")])
        """
        if join not in JOINS:
            raise ValueError(f"join must be one of {JOINS}, got {join!r}")
        options = _LoadOptions(
            join=join,
            variable_map=variable_map,
            aliases=alias_groups(aliases),
            reference=reference,
            memo={} if copy else None,
        )
        sources = list(other) if isinstance(other, (list, tuple)) else [other]
        # Loading and matching the grids are one step, a failure leaves no trace
        restore = self._save_state(data=True)
        try:
            self._load_sources(sources, None, None, options)
            if merge_grids:
                self.merge_grids(rtol=grid_rtol)
        except BaseException:
            restore()
            raise

    def _save_state(self, data: bool = False) -> Callable[[], None]:
        """Return a function that puts back the structure the dataset has now.

        The arrays are not copied, as loading adds, drops and reorders the variables
        of zones, and adds zones and metadata, but does not change an array. With
        *data*, the array and the connectivity each zone refers to are put back too,
        which matching grids replaces.
        """
        title, file_type = self._title, self._file_type
        var_names, var_pos = list(self._var_names), dict(self._var_pos)
        zones = [(zone, zone._vars, zone._varlist) for zone in self._zones]
        held = (
            [
                (zone, zone._conn, [(v, v._values, v._location) for v in zone._vars])
                for zone in self._zones
            ]
            if data
            else []
        )
        var_aux = {name: (aux, dict(aux)) for name, aux in self._var_aux.items()}
        auxdata = dict(self._auxdata)
        ref_vars, ref_consts = dict(self._ref_vars), dict(self._ref_consts)
        ref_props = dict(self._ref_props)

        def restore() -> None:
            self._title, self._file_type = title, file_type
            self._var_names, self._var_pos = var_names, var_pos
            kept = {id(zone) for zone, _, _ in zones}
            for zone in self._zones:
                if id(zone) not in kept:
                    zone._dataset = None
            self._zones = [zone for zone, _, _ in zones]
            for zone, variables, varlist in zones:
                zone._vars, zone._varlist = variables, varlist
            for zone, conn, items in held:
                zone._conn = conn
                for var, values, location in items:
                    var._data, var._location = values, location
            self._var_aux = {}
            for name, (aux, items) in var_aux.items():
                aux.clear()
                aux.update(items)
                self._var_aux[name] = aux
            self._auxdata.clear()
            self._auxdata.update(auxdata)
            self._ref_vars, self._ref_consts = ref_vars, ref_consts
            self._ref_props = ref_props
            self._share_rebuild()

        return restore

    def copy(self, deep: bool = False) -> Dataset:
        """Return a copy of the dataset.

        Args:
            deep: Copy the data and connectivity arrays, keeping the sharing between
                zones. By default the copy references the same arrays.

        Returns:
            The new dataset.
        """
        dataset = Dataset()
        dataset._load_dataset(self, None, None, _LoadOptions(memo={} if deep else None))
        return dataset

    def __copy__(self) -> Dataset:
        return self.copy()

    def __deepcopy__(self, memo: dict[int, Any]) -> Dataset:
        return self.copy(deep=True)

    # -- Writing -----------------------------------------------------------------------

    def _plan_write(
        self,
        zones: Sequence[Zone],
        var_indices: Sequence[int],
        face_connections: bool | None = None,
        branch: bool = False,
    ) -> tuple[list[_ZonePlan], list[Zone]]:
        """Work out what each zone writes itself and what it shares.

        An array is written by the first zone holding it and shared by later zones
        of the same size holding it for the same variable. A zone left without data
        of its own is not written. Face neighbors are written by the zone that
        writes the connectivity, see :meth:`write` for which ones. With *branch*,
        every zone writes its own variables, as a GRID file needs.

        Returns:
            The plan of each written zone, and the zones that are skipped.
        """
        # Resolved face neighbors go with a node map, whichever zone holds them
        resolved: dict[tuple[Any, ...], NodeMap] = {}
        if face_connections:
            for zone in zones:
                conn = zone._conn
                if isinstance(conn, NodeMap) and conn.resolved:
                    resolved.setdefault((zone._zone_type, *conn.key()), conn)

        plans: list[_ZonePlan] = []
        skipped: list[Zone] = []
        written: dict[tuple[Any, ...], int] = {}
        connectivity: dict[tuple[Any, ...], int] = {}
        for zone in zones:
            signature = zone._share_signature()
            own: list[int] = []
            passive: list[int] = []
            sharing: dict[int, int] = {}
            keys: list[tuple[Any, ...]] = []
            for position, index in enumerate(var_indices):
                var = zone._vars[index]
                values = var._values
                if values is None:
                    passive.append(position)
                    continue
                key = (position, id(values), var._location, signature)
                source = None if branch else written.get(key)
                if source is None:
                    own.append(position)
                    keys.append(key)
                else:
                    sharing[position] = source
            if not own:
                skipped.append(zone)
                continue

            out = len(plans)
            for key in keys:
                written[key] = out
            con_sharing = None
            neighbors = None
            conn = zone._conn
            if conn is not None:
                con_key = (zone._zone_type, *conn.key())
                if conn.shareable:
                    con_sharing = connectivity.get(con_key)
                    if con_sharing is None:
                        connectivity[con_key] = out
                if (
                    isinstance(conn, NodeMap)
                    and con_sharing is None
                    and face_connections is not False
                ):
                    if conn.given_neighbors is not None:
                        neighbors = conn
                    elif face_connections:
                        neighbors = resolved.get(con_key)
            plans.append(_ZonePlan(zone, own, passive, sharing, con_sharing, neighbors))
        return plans, skipped

    def _split_check(
        self,
        zones: Sequence[Zone],
        var_indices: Sequence[int],
        fmt: str | None,
        precision: DataType | None,
        face_connections: bool | None,
        skip_empty_zones: bool,
    ) -> tuple[list[str], list[Zone], int]:
        """Return what keeps *var_indices* of *zones* from a GRID and a SOLUTION file.

        The grid variables go to a GRID file and the others to a SOLUTION file, which
        needs no nodal variable. A GRID file has as many zones as its SOLUTION file,
        and a zone that holds the grid of an earlier zone has nothing to write there,
        so the grid is written again for each zone. Both files are checked as
        :meth:`_write_problems` checks one, and nothing is created.

        Returns:
            The problems, the zones the SOLUTION file will write, which are those of
            the GRID file, and how many of them hold a grid that an earlier one has.
        """
        names = self.grid
        if not names:
            return ["There is no grid to write, set it with set_grid()."], [], 0
        grid_indices = [self._var_pos[n] for n in names]
        rest = [i for i in var_indices if i not in grid_indices]
        if not rest:
            return ["There are no variables besides the grid for the solution."], [], 0
        problems, plans, _ = self._write_problems(
            zones,
            rest,
            fmt,
            precision,
            face_connections,
            skip_empty_zones,
            solution=True,
        )
        written = [plan.zone for plan in plans]
        if problems:
            return problems, written, 0
        _, unused = self._plan_write(written, grid_indices, face_connections, True)
        if unused:
            titles = ", ".join(repr(zone._title) for zone in unused)
            return (
                [
                    f"Zone(s) {titles} have solution data but no data for the grid "
                    "variables, so the GRID file would have fewer zones than the "
                    "SOLUTION file."
                ],
                written,
                0,
            )
        problems, _, _ = self._write_problems(
            written, grid_indices, fmt, precision, face_connections, False, True
        )
        shared, skipped = self._plan_write(written, grid_indices, face_connections)
        repeated = sum(len(plan.sharing) for plan in shared) + len(skipped)
        return problems, written, repeated

    @staticmethod
    def _commit(staged: Sequence[tuple[Path, Path]]) -> None:
        """Move each temporary file onto its target, or leave every target as it was.

        A target that exists is set aside first and put back if any move fails.
        """
        moved: list[Path] = []
        backups: list[tuple[Path, Path]] = []
        try:
            for tmp, target in staged:
                if target.exists():
                    backup = target.with_name(
                        f".{target.stem}_{uuid.uuid4().hex[:8]}{target.suffix}.bak"
                    )
                    target.replace(backup)
                    backups.append((target, backup))
                tmp.replace(target)
                moved.append(target)
        except BaseException:
            for target in moved:
                target.unlink(missing_ok=True)
            for target, backup in backups:
                backup.replace(target)
            raise
        for _, backup in backups:
            backup.unlink(missing_ok=True)

    def _write_split(
        self,
        path: str | os.PathLike,
        grid_path: str | os.PathLike,
        var_indices: list[int],
        *,
        zones: ZoneKeys,
        title: str | None,
        reference: bool,
        aux: bool,
        face_connections: bool | None,
        skip_empty_zones: bool,
        options: dict[str, Any],
    ) -> None:
        """Write the grid variables to a GRID file and the rest to a SOLUTION file.

        Both files are checked before either is written, written to temporary files,
        and moved in place together, so an existing file is only replaced when both
        were written.

        Raises:
            ValueError: If there is no grid or nothing besides it to write, if the
                paths are the same or differ in extension, or *file_type* is given.
        """
        if Path(grid_path) == Path(path):
            raise ValueError(
                "The grid file and the solution file need different paths."
            )
        if "file_type" in options:
            raise ValueError("file_type is set by writing the grid to its own file.")
        _validated_ext(Path(grid_path))
        if Path(grid_path).suffix.lower() != Path(path).suffix.lower():
            raise ValueError(
                "The grid file and the solution file need the same extension."
            )
        selected = [self._zones[i] for i in self._zone_indices(zones)]
        fmt = check_format(_validated_ext(Path(path)))
        precision = check_precision(options.get("precision"))
        problems, written, repeated = self._split_check(
            selected, var_indices, fmt, precision, face_connections, skip_empty_zones
        )
        finish(problems, True)
        if repeated:
            warnings.warn(
                f"{repeated} zone(s) share the grid with an earlier zone. A GRID file "
                "has as many zones as its SOLUTION file, so the grid is written once "
                "for each zone.",
                SharingWarning,
                stacklevel=3,
            )
        grid_indices = [self._var_pos[n] for n in self.grid]
        rest = [i for i in var_indices if i not in grid_indices]
        index = {id(zone): i for i, zone in enumerate(self._zones)}
        common: dict[str, Any] = {
            "title": title,
            "reference": reference,
            "aux": aux,
            "face_connections": face_connections,
            "skip_empty_zones": skip_empty_zones,
            "options": options,
        }
        solution: dict[str, Any] = {"zones": zones, **common}
        grid_args: dict[str, Any] = {
            "zones": [index[id(zone)] for zone in written],
            "branch": True,
            **common,
        }
        if Path(path).suffix.lower() != ".szplt":
            # The classic API holds one open file at a time, and needs no link
            staged: list[tuple[Path, Path]] = []
            try:
                self._write(
                    grid_path,
                    grid_indices,
                    file_type=FileType.GRID,
                    stage=staged,
                    **grid_args,
                )
                self._write(
                    path, rest, file_type=FileType.SOLUTION, stage=staged, **solution
                )
                self._commit(staged)
            except BaseException:
                for tmp, _ in staged:
                    tmp.unlink(missing_ok=True)
                raise
            return
        pending: list[tuple[TecplotWriter, Path, Path]] = []
        try:
            self._write(
                grid_path,
                grid_indices,
                file_type=FileType.GRID,
                pending=pending,
                **grid_args,
            )
            # A SZPLT solution file is written while the grid file is still open
            self._write(
                path,
                rest,
                file_type=FileType.SOLUTION,
                grid_writer=pending[0][0],
                pending=pending,
                **solution,
            )
            for writer, _, _ in reversed(pending):
                writer.close()
            self._commit([(tmp, target) for _, tmp, target in pending])
        except BaseException:
            for writer, tmp, _ in pending:
                try:
                    writer.close()
                except Exception:  # noqa: BLE001
                    pass
                tmp.unlink(missing_ok=True)
            raise

    def select(self, zones: ZoneKeys = None, variables: VariableKeys = None) -> Dataset:
        """Return a dataset with some of the zones and variables, referencing the arrays.

        Nothing is copied: the new dataset has zones of its own that hold the same
        arrays, so a change made in place shows in both and the sharing between the
        zones is kept. Titles, variable lists and whether a variable is passive are
        independent. The grid, reference state, and units of the variables that are
        kept come with them. Use :meth:`copy` with ``deep=True`` for independent
        data.

        Args:
            zones: Zones to take, 0-based indices or titles, in the order given.
                Defaults to all.
            variables: Variables to take, names or 0-based indices, in the order
                given. Defaults to all.

        Returns:
            The new dataset.

        Example:
            >>> wing = ds.select(zones=["wing"], variables=["x", "y", "z", "p"])
        """
        dataset = Dataset()
        dataset._load_dataset(self, zones, variables, _LoadOptions())
        return dataset

    def isel(
        self,
        indexers: Mapping[str, int | builtins.slice] | None = None,
        *,
        zones: ZoneKeys = None,
        squeeze: bool = True,
        deep: bool = False,
        **indexers_kwargs: int | builtins.slice,
    ) -> Dataset:
        """Return a dataset of the same part of every selected ordered zone.

        Each zone is cut as by :meth:`Zone.isel`, see there for the indices and what
        a cell-centered variable keeps. Zones that share an array share the part cut
        from it, so the sharing, the grid, the reference state and the other
        metadata of the dataset come with the zones.

        Args:
            indexers: ``{"k": index, ...}`` with the axes ``i``, ``j`` and ``k``.
            zones: Zones to cut, 0-based indices or titles. Defaults to all.
            squeeze: An integer index removes the axis, see :meth:`Zone.isel`.
            deep: Copy the data instead of viewing it, see :meth:`Zone.isel`.
            **indexers_kwargs: ``i=...``, ``j=...``, ``k=...``.

        Returns:
            The new dataset.

        Raises:
            TypeError: If a zone is not ordered.
            ValueError, IndexError: As :meth:`Zone.isel`, for any of the zones.

        Example:
            >>> surface = ds.isel(k=0)
            >>> window = ds.isel(i=slice(10, 50), j=slice(None, None, 2), deep=True)
        """
        out = self.select(zones)
        memo: dict[tuple[Any, ...], npt.NDArray[Any]] = {}
        for index, zone in enumerate(list(out._zones)):
            out._replace_zone(
                index, zone._isel(indexers, indexers_kwargs, squeeze, deep, memo)
            )
        return out

    def where(
        self,
        condition: Condition,
        other: Any = np.nan,
        *,
        drop: bool = False,
        zones: ZoneKeys = None,
        cells: CellRule = "all",
    ) -> Dataset:
        """Return a dataset of the selected zones with *other* where *condition* is false.

        Each zone is filtered as by :meth:`Zone.where`, see there for what is
        filled and what ``drop=True`` cuts away. With ``drop=True``, zones where
        nothing meets the condition are left out. Arrays that change are new, so
        they are no longer shared between zones. The grid, the reference state
        and the other metadata of the dataset come with the zones.

        Args:
            condition: A :class:`~tecio.Criterion`, or a function of a zone that
                returns a boolean array of its nodes or cells.
            other: The number put where the condition is false, ``nan`` by
                default.
            drop: Cut away what is not kept instead of filling it.
            zones: Zones to take, 0-based indices or titles. Defaults to all.
            cells: How a cell meets a nodal condition, ``"all"`` or ``"any"`` of
                its nodes, see :meth:`Zone.where`.

        Returns:
            The new dataset.

        Raises:
            ValueError: As :meth:`Zone.where`, except that nothing meeting the
                condition only leaves the zone out, or *cells* is not ``"all"`` or
                ``"any"``.
            TypeError: If *other* is not a real number.
            NotImplementedError: As :meth:`Zone.where`.

        Example:
            >>> shock = ds.where(tecio.var("Mach") > 1.0)
            >>> wake = ds.where(tecio.var("x") > 1.0, drop=True, zones=["wake"])
        """
        if cells not in ("all", "any"):
            raise ValueError(f"cells is 'all' or 'any', got {cells!r}.")
        out = self.select(zones)
        empty = []
        for index, zone in enumerate(list(out._zones)):
            part = where_zone(zone, condition, cells, other, drop)
            if part is None:
                empty.append(index)
            else:
                out._replace_zone(index, part)
        if empty:
            out.delete_zones(empty)
        return out

    def to_fe(self, zones: ZoneKeys = None) -> Dataset:
        """Return a dataset with the selected ordered zones as finite-element zones.

        Each zone is converted as by :meth:`Zone.to_fe`. Zones that share an array
        share the converted array, and zones of the same dimensions share their
        connectivity. Other zones of the selection are kept as they are.

        Args:
            zones: Zones to take, 0-based indices or titles. Defaults to all.

        Returns:
            The new dataset.

        Raises:
            ValueError: As :meth:`Zone.to_fe`, for any of the ordered zones.

        Example:
            >>> fe = ds.to_fe()
        """
        out = self.select(zones)
        memo: dict[Any, Any] = {}
        for index, zone in enumerate(list(out._zones)):
            if zone.zone_type is ZoneType.ORDERED:
                out._replace_zone(index, ordered_to_fe(zone, memo))
        return out

    def to_ordered(self, zones: ZoneKeys = None, *, errors: str = "raise") -> Dataset:
        """Return a dataset with the selected finite-element zones as ordered zones.

        Each FELINESEG, FEQUADRILATERAL and FEBRICK zone is converted as by
        :meth:`Zone.to_ordered`. Zones that share an array share the converted
        array, and zones of the same connectivity are walked once. Other zones of
        the selection are kept as they are.

        Args:
            zones: Zones to take, 0-based indices or titles. Defaults to all.
            errors: ``"raise"``, the default, raises for the zones whose cells do
                not make one structured block, all named at once; ``"keep"``
                keeps them as they are.

        Returns:
            The new dataset.

        Raises:
            ValueError: If *errors* is ``"raise"`` and a zone is not one
                structured block, or *errors* is neither value.

        Example:
            >>> blocks = ds.to_ordered(errors="keep")
        """
        if errors not in ("raise", "keep"):
            raise ValueError(f'errors must be "raise" or "keep", got {errors!r}.')
        out = self.select(zones)
        memo: dict[Any, Any] = {}
        failed: list[str] = []
        convertible = (ZoneType.FELINESEG, ZoneType.FEQUADRILATERAL, ZoneType.FEBRICK)
        for index, zone in enumerate(list(out._zones)):
            if zone.zone_type not in convertible:
                continue
            try:
                out._replace_zone(index, fe_to_ordered(zone, memo))
            except ValueError as error:
                failed.append(str(error))
        if failed and errors == "raise":
            raise ValueError(
                "These zones are not one structured block each:\n  "
                + "\n  ".join(failed)
            )
        return out

    def _transient(self, zones: ZoneKeys) -> list[Zone]:
        """Return the zones named, or the transient zones, for a time series.

        Raises:
            ValueError: If no zone is selected.
        """
        if zones is None:
            picked = [z for z in self._zones if z.strand_id != 0]
            if not picked:
                raise ValueError(
                    "The dataset has no transient zones, name the zones of the time "
                    "series with zones=."
                )
            return picked
        picked = list(self.select(zones)._zones)
        if not picked:
            raise ValueError("No zones are selected.")
        return picked

    def time_series(
        self, variable: str | int, zones: ZoneKeys = None, *, group: str = "strand"
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[Any]]:
        """Return the values of *variable* in a time series of zones, time last.

        A time series is a list of zones with the same cells at different times. By
        default each strand is a series. Files that write each sample as its own
        strand are combined with *group*: ``"mesh"`` makes a series of the zones of
        one type and size, ``"all"`` a series of all the zones given. Zones of other
        strands are never combined unless *group* says so, since zones of the same
        size need not be the same region; :meth:`set_strand` puts them on one
        strand in the dataset instead.

        However they are grouped, the zones of a series must match: one zone type,
        the same dimensions or numbers of nodes and cells, the same connectivity in
        the same order, and each variable passive in all or none of them, in one
        value location, shape and normalized state. Coordinates may change, as
        on a moving mesh: what matters is that a node or cell index is the same node
        or cell at every time. Solution times must be finite and distinct. The
        zones must be one series, sorted by solution time here.

        The times need not be evenly spaced, and are not resampled: a discrete
        Fourier transform of the values assumes they are.

        Time is the last axis, as in :meth:`stack_time` and as NumPy's and SciPy's
        FFT and spectral functions take it by default, so ``values[..., n]`` is the
        array of the variable at ``times[n]``.

        Args:
            variable: Name or 0-based index of the variable.
            zones: The zones of the series, 0-based indices or titles. Defaults to
                the transient zones.
            group: ``"strand"``, ``"mesh"`` or ``"all"``, how zones form series.

        Returns:
            The times ``(T,)``, and the values ``(*shape, T)`` with the shape of the
            variable in one zone.

        Raises:
            ValueError: If the zones are not one series or do not match, or the
                variable is passive in them.

        Example:
            >>> t, p = ds.time_series("p")  # 534 x 1 x 130 walls: (534, 130, T)
            >>> spectrum = np.fft.rfft(p - p.mean(axis=-1, keepdims=True))
        """
        from ._timeseries import check_series, time_series, values_over_time

        name = self._resolve_names([variable])[0]
        series = time_series(self._transient(zones), group)
        if len(series) > 1:
            strands = sorted({z.strand_id for s in series for z in s})
            hint = (
                " When each sample is its own strand, combine them with "
                "group='mesh' or group='all', or put them on one strand with "
                "set_strand."
                if all(len(s) == 1 for s in series)
                else ""
            )
            raise ValueError(
                f"The zones are {len(series)} time series, strands {strands}. Pick "
                f"one with zones=.{hint}"
            )
        steps = series[0]
        position = self._var_pos[name]
        check_series(steps, self.variable_names, [position])
        times = np.array([z.solution_time for z in steps], dtype=np.float64)
        return times, values_over_time(steps, position, name)

    def stack_time(
        self,
        zones: ZoneKeys = None,
        *,
        name: str = "t",
        axis: str | None = None,
        group: str = "strand",
    ) -> Dataset:
        """Return a dataset of one zone per time series, with time as a dimension.

        A time series is a list of zones with the same cells at different times. By
        default each strand is a series. Files that write each sample as its own
        strand are combined with *group*: ``"mesh"`` makes a series of the zones of
        one type and size, ``"all"`` a series of all the zones given. Zones of other
        strands are never combined unless *group* says so, since zones of the same
        size need not be the same region; :meth:`set_strand` puts them on one
        strand in the dataset instead.

        However they are grouped, the zones of a series must match: one zone type,
        the same dimensions or numbers of nodes and cells, the same connectivity in
        the same order, and each variable passive in all or none of them, in one
        value location, shape and normalized state. Coordinates may change, as
        on a moving mesh: what matters is that a node or cell index is the same node
        or cell at every time. Solution times must be finite and distinct. Every
        series is checked before any is built, so a series that does not match
        leaves nothing half made.

        Each series becomes one static zone of the next cell dimension:

        - An ordered zone takes time as its slowest index, after the indices of
          more than one node, which keep their order: an I line becomes an I x T
          surface, an I x J surface an I x J x T volume, and an I x 1 x K surface
          an I x K x T volume, its K now J. A node of every zone, as a probe by
          index, becomes a T line. With *axis*, the indices stay as they are and
          time takes that index of one node instead.
        - A FELINESEG zone becomes FEQUADRILATERAL. FETRIANGLE and
          FEQUADRILATERAL zones, and FEMIXED zones of triangles and
          quadrilaterals, become FEBRICK, a triangle a prism with repeated nodes.

        A new nodal variable *name* holds the solution time of each node. A cell
        between two times holds the cell-centered values of the earlier one. The
        zone takes the auxiliary data of the first zone, and a title from the first
        and last. Volume zones have no dimension left: cut them first, with
        :meth:`isel`.

        Args:
            zones: The zones to stack, 0-based indices or titles. Defaults to the
                transient zones.
            name: Name of the new time variable.
            axis: The index of ordered zones that takes time, ``"i"``, ``"j"`` or
                ``"k"``, one of a single node, keeping the other indices. By
                default time is the last index.
            group: ``"strand"``, ``"mesh"`` or ``"all"``, how zones form series.

        Returns:
            A new dataset with the stacked zones, the variables, grid and metadata
            of this one, and the time variable.

        Raises:
            ValueError: If *name* is a variable already, a series has one zone or
                its zones do not match, or a zone is a volume.
            NotImplementedError: For polygonal zones.

        Example:
            >>> xt = ds.stack_time()  # 534 x 1 x 130 walls -> 534 x 130 x T
            >>> xt.set_grid(x="x", y="t")
            >>> xt.plot.contour("p", zones=[0])
        """
        from ._timeseries import check_stack, stack_zones, time_series

        if name in self._var_pos:
            raise ValueError(f"Variable {name!r} exists, pick another name= for time.")
        names = list(self.variable_names)
        every = time_series(self._transient(zones), group)
        for series in every:  # all checked before any array is made
            check_stack(series, names, axis)
        stacked = [stack_zones(series, names, name, axis) for series in every]
        out = self.select(zones=[])
        for zone in stacked:
            out.add_zone(zone)
        return out

    def slice(
        self,
        x: float | npt.ArrayLike | None = None,
        y: float | npt.ArrayLike | None = None,
        z: float | npt.ArrayLike | None = None,
        *,
        plane: npt.ArrayLike | None = None,
        i: int | None = None,
        j: int | None = None,
        k: int | None = None,
        zones: ZoneKeys = None,
        group: str = "zone",
        strand_id: int | None = None,
        tolerance: float = 0.0,
    ) -> Dataset:
        """Return a dataset of the slices of the zones by planes.

        *x*, *y* and *z* are values of the first, second and third grid variable,
        whatever their names. One of them makes a plane, an array of values many
        parallel planes. Two make the line where their planes meet and three a
        point. *plane* gives ``(A, B, C, D)`` of the plane ``A x + B y + C z + D =
        0``, one coefficient per grid variable and the constant, or rows of them for
        many planes. *i*, *j* and *k* cut ordered zones at a node index, as
        :meth:`isel`.

        A slice interpolates linearly along the edges of the cells the plane cuts,
        so a cut has no holes where the zone has none. A volume gives a surface, a
        surface a line and a line points:

        - An ordered zone whose lines of one index each cross the plane once,
          all from the same side, gives an ordered zone of the other indices,
          an IJK block cut across I a JK zone. Otherwise, and for zones with
          cell-centered data, the slice is unstructured.
        - Surfaces cut from volumes are FEQUADRILATERAL zones, a triangle with a
          repeated node, and FEPOLYGON zones when cut from polyhedra.
        - Lines are I-ordered zones when they chain into one line, FELINESEG zones
          otherwise. Points are an I-ordered zone.

        Nodal values are interpolated, a cell keeps the value of the cell it was cut
        from. Without *zones*, the zones whose cells have the dimension of the grid
        are cut, volumes in 3-D, or the zones of the highest dimension when there
        are none. A grid that does not move is cut once for all times, and the
        slices share their grid and connectivity.

        With ``group="all"`` or ``"region"``, points of different zones join where
        every coordinate differs by no more than the rounding of the nodes they
        are cut from, so zones that meet at nodes they both have join there, and
        a gap stays a gap however small, wherever the mesh is and however far
        the slice reaches. A point joins only the nearest point of each other
        zone, so a joined point is never two points of one zone, and within a
        zone cells join only at nodes they share.

        Args:
            x: Value of the first grid variable, or values for many slices.
            y: Value of the second grid variable.
            z: Value of the third grid variable.
            plane: ``(A, B, C, D)``, or rows of them.
            i: Node index along I of ordered zones.
            j: Node index along J of ordered zones.
            k: Node index along K of ordered zones.
            zones: Zones to cut, 0-based indices or titles.
            group: ``"zone"``, one slice per zone cut, with its title, time, strand
                and auxiliary data. ``"all"``, one slice per time of all the zones
                cut, points that coincide joined, a strand per set of zones cut.
                ``"region"``, as ``"all"`` with one zone per connected region.
            strand_id: First strand of the transient slices. A transient zone's
                slices take a new strand per plane, numbered from 1 by default.
            tolerance: Distance in each coordinate within which points of
                different zones also join, for zones whose faces meet only
                approximately. 0, the default, joins only within rounding.
                Keep it below the size of the cells: a point joins only the
                nearest point of each other zone, but a larger one can still
                join neighbouring points where zones meet.

        Returns:
            A new dataset of the slices, with the variables, grid and metadata of
            this one. Slices take the solution time of their zones and an auxiliary
            item ``Slice`` describing the cut.

        Raises:
            ValueError: If no cut or two kinds of cut are given, values for a line or
                point are not single, *plane* does not fit the grid, *group* is
                unknown, or *tolerance* is negative or not finite.

        Example:
            >>> stations = ds.slice(x=np.linspace(0.2, 0.45, 11))
            >>> section = ds.slice(y=0.5, zones=walls)  # a line on the surfaces
            >>> tilted = ds.slice(plane=(1.0, 0.0, 1.0, -0.3), group="region")
        """
        from ._slicing import Cut, slice_dataset

        indices = {a: v for a, v in (("i", i), ("j", j), ("k", k)) if v is not None}
        values = {n: v for n, v in enumerate((x, y, z)) if v is not None}
        if indices:
            if values or plane is not None:
                raise ValueError("Give index cuts i, j, k or planes, not both.")
            return self.isel(indices, zones=zones)
        grid = tuple(self.grid)
        if not grid:
            raise ValueError("Set the grid first, with set_grid() or guess_grid().")
        if plane is not None:
            if values:
                raise ValueError("Give plane= or x, y, z, not both.")
            rows = np.atleast_2d(np.asarray(plane, dtype=np.float64))
            if rows.ndim != 2 or rows.shape[1] != len(grid) + 1:
                raise ValueError(
                    f"A plane of a grid of {len(grid)} variables has {len(grid) + 1} "
                    f"coefficients, got shape {np.shape(plane)}."
                )
            cuts = [
                Cut([(tuple(r[:-1]), float(r[-1]))], _plane_label(r, grid))
                for r in rows
            ]
        elif values:
            if max(values) >= len(grid):
                raise ValueError(
                    f"The grid has {len(grid)} variables, {grid}, there is no "
                    f"{'xyz'[max(values)]} to cut at."
                )
            arrays = {
                a: np.atleast_1d(np.asarray(v, dtype=np.float64))
                for a, v in values.items()
            }
            if len(arrays) > 1 and any(a.size != 1 for a in arrays.values()):
                raise ValueError(
                    "A line or point of two or three values takes single values."
                )
            if len(arrays) == 1:
                ((axis, array),) = arrays.items()
                cuts = [
                    Cut([_axis_plane(axis, v, len(grid))], f"{grid[axis]} = {v:g}")
                    for v in array.ravel()
                ]
            else:
                planes = [
                    _axis_plane(a, float(v[0]), len(grid)) for a, v in arrays.items()
                ]
                label = ", ".join(
                    f"{grid[a]} = {float(v[0]):g}" for a, v in arrays.items()
                )
                cuts = [Cut(planes, label)]
        else:
            raise ValueError("Give a cut: x, y or z values, plane=, or i, j or k.")
        return slice_dataset(self, cuts, zones, group, strand_id, tolerance=tolerance)

    def isosurface(
        self,
        variable: str,
        values: float | npt.ArrayLike,
        *,
        zones: ZoneKeys = None,
        group: str = "zone",
        strand_id: int | None = None,
        tolerance: float = 0.0,
    ) -> Dataset:
        """Return a dataset of the surfaces where a variable takes values.

        The zones are cut where *variable* crosses each of *values*, by linear
        interpolation along the edges of the cells, as :meth:`slice` cuts by a
        plane. A volume gives a surface, a surface lines and a line points, so
        the zones of a 2-D grid, or surfaces named with *zones*, give contour
        lines:

        - Surfaces are FETRIANGLE zones, each triangle facing the way the
          variable grows, by the edges its points are cut on. A cell cut in a
          ring of five points or more is fanned about a point added at the
          middle of the ring, its values the mean of the ring's, unless the
          ring is concave about it: then it is cut into triangles of its own
          points. In a concave polyhedron, the triangles are those of the
          ring's points that stay inside the cell, to within the warp of its
          faces; a ring with none, or too long to search, is left out, with a
          warning.
        - An ordered zone whose lines of one index each cross the value once,
          all from the same side, gives an ordered zone of the other indices,
          as a shock crossing each grid line from a body once. It keeps the
          order of its grid, and faces the way its indices do. Otherwise, and
          for zones with cell-centered data, the surface is unstructured.
        - Lines are I-ordered zones when they chain into one line, FELINESEG
          zones otherwise. Points are an I-ordered zone.

        A node at the value counts as above it, so a layer of nodes at the
        value is cut from the cells below it, twice, two sheets facing apart,
        where both sides are below, as along a ridge. Cell-centered values of
        *variable* are averaged to the nodes first, and cells with a node where
        it is not finite, as blanked by NaN, are not cut. A face crossed four
        times, its nodes above and below the value in turn, joins the nodes
        above it across the face, the same from both of its cells and however
        its nodes are numbered, so the surface has no holes where the zone has
        none. A concave face of a polyhedron, or a concave polygon, is cut into
        triangles of its nodes first, so the surface or line bends round
        inside it. Zones where *variable* is passive are not cut.

        Nodal values are interpolated, a cell keeps the value of the cell it was
        cut from. The surface depends on the values, so the isosurfaces of each
        time are cut on their own and do not share their grid. *zones*, *group*,
        *strand_id* and *tolerance* are as for :meth:`slice`: without *zones*,
        the zones whose cells have the dimension of the grid are cut.

        Args:
            variable: Name of the variable.
            values: Value of the variable, or values for many surfaces.
            zones: Zones to cut, 0-based indices or titles.
            group: ``"zone"``, one surface per zone cut, with its title, time,
                strand and auxiliary data. ``"all"``, one surface per time of
                all the zones cut, points that coincide joined. ``"region"``,
                as ``"all"`` with one zone per connected region.
            strand_id: First strand of the transient surfaces. A transient
                zone's surfaces take a new strand per value, numbered from 1 by
                default.
            tolerance: Distance in each coordinate within which points of
                different zones also join, as for :meth:`slice`.

        Returns:
            A new dataset of the surfaces, with the variables, grid and metadata
            of this one. Surfaces take the solution time of their zones and an
            auxiliary item ``Isosurface`` describing the cut.

        Raises:
            KeyError: If there is no variable *variable*.
            ValueError: If no value is given or a value is not finite, the grid
                is not set, *group* is unknown, or *tolerance* is negative or
                not finite.

        Example:
            >>> shell = ds.isosurface("mach", 1.0, group="all")
            >>> levels = ds.isosurface("temp", [300.0, 400.0, 500.0])
            >>> isobars = ds.isosurface("pres", 1.0e5, zones=["wall"])  # lines
        """
        from ._slicing import Cut, slice_dataset

        if variable not in self.variable_names:
            raise KeyError(f"No variable {variable!r} in the dataset.")
        levels = np.atleast_1d(np.asarray(values, dtype=np.float64)).ravel()
        if not len(levels):
            raise ValueError("Give a value of the variable to cut at.")
        if not np.isfinite(levels).all():
            raise ValueError(f"Values must be finite, got {levels.tolist()}.")
        if not tuple(self.grid):
            raise ValueError("Set the grid first, with set_grid() or guess_grid().")
        cuts = [
            Cut([], f"{variable} = {v:g}", iso=(variable, float(v))) for v in levels
        ]
        return slice_dataset(self, cuts, zones, group, strand_id, tolerance=tolerance)

    def slice_line(
        self,
        start: npt.ArrayLike,
        end: npt.ArrayLike,
        *,
        zones: ZoneKeys = None,
        group: str = "region",
        strand_id: int | None = None,
        tolerance: float = 0.0,
    ) -> Dataset:
        """Return the straight line from *start* to *end* through the zones.

        The points are where the line crosses the faces of the cells, not a number
        of samples, and the values are interpolated as by :meth:`slice`: the line
        is cut by two planes that hold it, or one in a 2-D grid. Lines run from
        *start* towards *end*.

        A line along a face goes through the cells on one side of it, those on
        the negative side of its planes, and through the cells on the other side
        where that side has none, as past a step in a wall; a cell-centered
        value is of one of the cells, never a mean. A line along an edge of a
        volume that a plane only touches, as a box turned 45 degrees about it,
        is cut by other planes through it.

        Args:
            start: First point, one coordinate per grid variable.
            end: Last point.
            zones: Zones to cut, as :meth:`slice`.
            group: ``"region"``, the default, one I-ordered zone per piece of line
                inside the zones, ``"all"`` one zone per time, ``"zone"`` one per
                zone cut.
            strand_id: First strand of transient lines, see :meth:`slice`.
            tolerance: Distance within which points of different zones also
                join, see :meth:`slice`.

        Returns:
            A new dataset of the lines.

        Raises:
            ValueError: If the points do not fit the grid or are the same, the
                grid has other than 2 or 3 variables, or *tolerance* is negative
                or not finite.

        Example:
            >>> profile = ds.slice_line((0.4, 0.069, 0.0), (0.4, 0.072, 0.0))
            >>> profile.plot.line("uvel", "y")
        """
        from ._lines import line_planes
        from ._probe import as_points
        from ._slicing import Cut, slice_dataset

        grid = tuple(self.grid)
        if len(grid) not in (2, 3):
            raise ValueError(f"A line needs a grid of 2 or 3 variables, got {grid}.")
        a = as_points(start, len(grid))[0]
        b = as_points(end, len(grid))[0]
        unit, _, normals = line_planes(a, b)
        planes = [(tuple(n), float(-n @ a)) for n in normals]
        clip = [(tuple(unit), float(-unit @ a)), (tuple(-unit), float(unit @ b))]
        label = f"line {tuple(float(v) for v in a)} to {tuple(float(v) for v in b)}"
        cut = Cut(planes, label, clip=clip, direction=tuple(unit))
        return slice_dataset(
            self,
            [cut],
            zones,
            group,
            strand_id,
            allow_ordered=False,
            tolerance=tolerance,
        )

    def slice_lines(
        self,
        starts: npt.ArrayLike,
        ends: npt.ArrayLike,
        *,
        variables: Sequence[str] | None = None,
        zones: ZoneKeys = None,
        cells: npt.ArrayLike | None = None,
        batch: int = 4096,
    ) -> Iterator[LineBatch]:
        """Follow many straight lines through the zones, a batch at a time.

        Each line gives the points of :meth:`slice_line` from *start* to *end*: one
        point where it crosses a face of a cell, with values linear along the
        edges of that face, and its start and end. A line steps from a cell to
        the one behind the face it leaves by, so the cost grows with the cells it
        crosses, not with the zones; lines of a batch step together.

        A line goes on into another zone where it leaves one, and past a gap,
        around a concave wall, into the first zone ahead; the piece in the gap
        has no cell. A line on a face or along an edge goes through the cells on
        one side of it, as ``slice_line`` does, and along the boundary of the
        zones through the cells there: from its start, into the zones it goes
        on into, and past a step in a wall, back to its side where there are
        cells again. A start on a face between zones goes on in the zone
        ahead. At a point between zones, a nodal value is the first finite one
        of the two zones, as for ``slice_line``.

        The cells and neighbors are made once a call, for its batches and their
        ``extend``: coordinates changed in place between calls are taken as
        they are. Values keep the normalized state of their variables.

        Without *zones*, the zones whose cells have the dimension of the grid, as
        :meth:`probe`: volumes in 3-D. They must be of one time.

        Args:
            starts: First points, ``(n, d)`` with one coordinate per grid variable.
            ends: Last points, ``(n, d)``.
            variables: Variables to give values of, all but the grid by default.
            zones: Zones to follow the lines through, 0-based indices or titles.
            cells: The cell holding each start, when it is known, as the cell at a
                wall: ``(n,)`` cell indices with one zone, or ``(n, 2)`` zone and
                cell pairs, the zone a 0-based index in the dataset. A cell of -1
                is searched for.
            batch: Lines followed at once, which bounds the memory.

        Yields:
            :class:`~tecio.LineBatch` of up to *batch* lines: their points, values
            and how each ended. ``batch.extend(new_ends)`` takes the lines on from
            where they ended.

        Raises:
            ValueError: If the points do not fit the grid, a start is its end, the
                zones are of more than one time, a variable is unknown, or a
                variable is normalized in some zones and not in others.

        Example:
            >>> for part in ds.slice_lines(wall, wall + 0.01 * normals):
            ...     thickness = [
            ...         part.distance[part.line(l)][-1] for l in range(len(part))
            ...     ]
        """
        from ._lines import Run
        from ._probe import as_points
        from ._slicing import _by_time, _cell_dimension

        grid = tuple(self.grid)
        if len(grid) not in (2, 3):
            raise ValueError(f"Lines need a grid of 2 or 3 variables, got {grid}.")
        a = as_points(starts, len(grid))
        b = as_points(ends, len(grid))
        if a.shape != b.shape:
            raise ValueError(f"Give one end per start, {a.shape}, got {b.shape}.")
        if zones is None:
            picked = [
                n for n, z in enumerate(self.zones) if _cell_dimension(z) == len(grid)
            ]
        else:
            picked = self._zone_indices(zones)
            flat = [
                self.zones[n].title
                for n in picked
                if _cell_dimension(self.zones[n]) != len(grid)
            ]
            if flat:
                raise ValueError(
                    f"Zones {flat} have cells of another dimension than the grid, "
                    f"{len(grid)}, so no line goes through them."
                )
        if not picked:
            raise ValueError(
                f"No zone has cells of the grid's dimension, {len(grid)}, for lines."
            )
        times = _by_time(self, picked)
        if len(times) > 1:
            raise ValueError(
                f"The zones are of {len(times)} times. Lines go through the zones of "
                "one time: pick them with zones=."
            )
        if variables is None:
            names = [n for n in self.variable_names if n not in grid]
        else:
            names = list(variables)
            unknown = [n for n in names if n not in self.variable_names]
            if unknown:
                raise ValueError(f"Unknown variables {unknown}.")
        zone_of, cell_of = _start_cells(cells, picked, len(a))
        if batch < 1:
            raise ValueError(f"batch must be at least 1, got {batch}.")
        run = Run(self, [self.zones[n] for n in picked], grid, names)
        yield from run.batches(a, b, (zone_of, cell_of), batch)

    def probe(
        self,
        points: npt.ArrayLike | None = None,
        *,
        x: npt.ArrayLike | None = None,
        y: npt.ArrayLike | None = None,
        z: npt.ArrayLike | None = None,
        zones: ZoneKeys = None,
        strand_id: int | None = None,
    ) -> Dataset:
        """Return the values at points, one I-ordered zone of the points per time.

        The cell holding each point is found with a k-d tree of the nodes, and its
        values interpolated linearly, as a slice does. A cell-centered value is that
        of the cell, at the point. A point in no zone has NaN. A point in more than
        one zone takes the values of the first, in the order of *zones* (or of the
        dataset) where each strand first comes, transient zones before static
        ones, and a warning tells when they differ. A zone holding the point as
        its coordinates are stored comes before one holding it only within
        their rounding.

        Without *zones*, the zones whose cells have the dimension of the grid hold
        the points: volumes in 3-D. To probe surfaces, set a 2-D grid. Static zones
        give one zone, transient ones a zone per time, a strand to stack with
        :meth:`stack_time`. To probe by node index, use :meth:`isel`.

        Args:
            points: The points, ``(n, d)`` with one coordinate per grid variable, or
                one point.
            x: Values of the first grid variable, instead of *points*.
            y: Values of the second grid variable, broadcast with the others.
            z: Values of the third grid variable.
            zones: Zones that hold the points, 0-based indices or titles.
            strand_id: Strand of transient probes, 1 by default.

        Returns:
            A new dataset, the grid variables the points and the other variables
            their values, all nodal.

        Raises:
            ValueError: If the points do not fit the grid, or no zone can hold them.

        Example:
            >>> ref = ds.probe(x=-10.0, y=0.0, z=0.0)
            >>> ds.normalize(by=ref)
            >>> history = ds.probe((0.4, 0.07, 0.0)).stack_time()
        """
        from ._probe import as_points
        from ._slicing import probe_dataset

        grid = tuple(self.grid)
        if points is None:
            given = list((x, y, z)[: len(grid)])
            if any(v is None for v in given):
                raise ValueError(
                    f"Give points, or x, y, z for every grid variable {grid}."
                )
            points = np.column_stack([
                np.ravel(v)
                for v in np.broadcast_arrays(*[
                    np.asarray(v, dtype=np.float64) for v in given
                ])
            ])
        elif any(v is not None for v in (x, y, z)):
            raise ValueError("Give points or x, y, z, not both.")
        return probe_dataset(self, as_points(points, len(grid)), zones, strand_id)

    # -- Integrals ---------------------------------------------------------------------

    def _vector_components(
        self, vector: str | Sequence[int | str]
    ) -> list[tuple[int, str]]:
        """Return the ``(axis, name)`` of the components of a vector, in X, Y, Z order.

        Raises:
            ValueError: If the vector is unknown, or has neither 3 components nor
                one per grid variable.
        """
        if isinstance(vector, str) and vector in self.vectors:
            names = list(self.vectors[vector])
        elif isinstance(vector, str):
            raise ValueError(
                f"{vector!r} is not a vector of the dataset, {sorted(self.vectors)}; "
                "set it with set_vector(), or give the component variables."
            )
        else:
            names = [self._scalar_name(key) for key in vector]
        if len(names) == 3:
            return list(enumerate(names))
        axes = self._grid_axes()
        if len(names) != len(axes):
            raise ValueError(
                f"A vector has 3 components or one per grid variable, {len(axes)}; "
                f"got {names}."
            )
        return list(zip(axes, names, strict=True))

    def gradient(
        self,
        variable: int | str,
        *,
        zones: ZoneKeys = None,
        name: str | None = None,
        method: str = "auto",
        overwrite: bool = False,
    ) -> str:
        """Add an estimate of the gradient of a variable or a vector to zones.

        The result is a vector or a tensor, estimated from the stored values and
        the grid; it is not the solver's own gradient, see :meth:`Zone.gradient
        <tecio.Zone.gradient>`.

        The gradient of a scalar variable is a vector of the dataset, of a vector of
        :attr:`vectors` a tensor, ``T["XY"]`` the derivative of the X component
        along y; each zone's is :meth:`Zone.gradient <tecio.Zone.gradient>`, at the
        location of the values, see there for the methods. Zones where the variable
        is passive are skipped, and the result is passive in them. Every zone is
        computed, and every name checked, before any is changed. Divergence,
        vorticity, the Q-criterion and directional derivatives follow from the
        result, see the user guide.

        Args:
            variable: A vector of :attr:`vectors`, by name (a vector first), or a
                variable, by name or 0-based index; an index is always a variable.
            zones: The zones, 0-based indices or titles; all by default.
            name: Name of the result, ``"grad_<variable>"`` by default; its
                components are ``<name>_X``, ``<name>_Y`` (``<name>_XY`` for a
                tensor), or those of the vector or tensor of that name.
            method: ``"auto"``, ``"differences"``, ``"element"``,
                ``"least-squares"``, ``"green-gauss"`` or
                ``"green-gauss-corrected"``, see :meth:`Zone.gradient
                <tecio.Zone.gradient>`.
            overwrite: Replace the result if it, or a variable of a component's
                name, exists. The grid, the variable itself and the components of
                other vectors and tensors are never replaced.

        Returns:
            The name of the vector or tensor.

        Raises:
            ValueError: If the variable is passive in every zone chosen, the dataset
                has no grid, *method* does not fit a zone or the values, the result
                exists and *overwrite* is false, or it would replace the grid, the
                variable, or a component of another vector or tensor.
            KeyError: If the variable is not in the dataset.

        Example:
            >>> ds.gradient("p")  # the vector "grad_p"
            'grad_p'
            >>> ds.gradient("Velocity", name="dU", method="least-squares")
            'dU'
            >>> div = ds.zones[0].tensor("dU").trace()
        """
        zones = self._zone_indices(zones)
        vector = isinstance(variable, str) and variable in self.vectors
        if vector:
            assert isinstance(variable, str)
            source, parts = variable, self.vectors[variable]
        else:
            source = self._scalar_name(variable)
            parts = (source,)
        result = name if name is not None else f"grad_{source}"
        found: dict[int, Vector | Tensor] = {}
        skipped: list[int] = []
        for index in zones:
            zone = self._zones[index]
            if any(zone.variables[part]._values is None for part in parts):
                skipped.append(index)
                continue
            # A scalar by its values, so a vector of its name is not taken instead
            given = zone.vector(source) if vector else zone[source]
            found[index] = zone.gradient(given, method=method)
        if not found:
            raise ValueError(f"{source!r} is passive in every zone chosen.")
        kind, other = ("tensor", "vector") if vector else ("vector", "tensor")
        same = self.tensors if vector else self.vectors
        if result in (self.vectors if vector else self.tensors):
            raise ValueError(
                f"{result!r} is a {other}, the gradient of {source!r} is a {kind}."
            )
        existing = same.get(result)
        labels = next(iter(found.values())).labels
        outputs = existing or tuple(f"{result}_{label}" for label in labels)
        kept = (set(self.grid) | set(parts)) & set(outputs)
        if kept:
            raise ValueError(
                f"The {kind} {result!r} would replace {sorted(kept)}, the grid or "
                f"{source!r} itself; choose another name."
            )
        for group, members in (*self.vectors.items(), *self.tensors.items()):
            taken = set(members) & set(outputs)
            if taken and not (group == result and members == existing):
                raise ValueError(
                    f"The {kind} {result!r} would replace {sorted(taken)} of "
                    f"{group!r}; choose another name."
                )
        present = [n for n in outputs if n in self._var_pos]
        if (existing is not None or present) and not overwrite:
            raise ValueError(
                f"{result!r} exists ({', '.join(present) or result}); pass "
                "overwrite=True to replace it, or choose another name."
            )
        for index, value in found.items():
            zone = self._zones[index]
            if isinstance(value, Tensor):
                zone.set_tensor(result, value)
            else:
                zone.set_vector(result, value)
        # A result from before, or a variable of a component's name that overwrite
        # replaced, stays in no zone where the variable is passive now
        stale = [n for n in (same.get(result) or outputs) if n in self._var_pos]
        if skipped and stale:
            self.set_passive(stale, zones=skipped)
        return result

    def _scalar_name(self, variable: int | str) -> str:
        return self._resolve_names([variable])[0]

    def integrate(
        self,
        variable: int | str | None = None,
        *,
        zones: ZoneKeys,
        weight: int | str | None = None,
        over: str | None = None,
        method: str = "trapezoid",
    ) -> float | Dataset:
        """Return the integral of a variable over the cells of zones.

        Lines are integrated along their length, surfaces over their area and
        volumes over their volume, in the units of the grid; the zones must all have
        cells of one dimension. Without *variable* the result is the length, area or
        volume. Nodal values are integrated with a linear function over every
        triangle or tetrahedron of each cell, split about the mean of its corners,
        which is exact for a field linear in space and, along a line, is
        :func:`scipy.integrate.trapezoid` over the arc length. A cell-centered value
        is multiplied by the cell's measure, see :meth:`Zone.cell_measures
        <tecio.Zone.cell_measures>`; with values at both locations, the nodal ones
        are integrated over each cell and the result multiplied by the
        cell-centered ones. Cells whose value is not finite, as cells blanked by
        NaN, are left out. A single node of an ordered zone is a cell of no
        measure: its integrals are 0.

        Zones at one time, static ones or transient ones of a single solution time,
        give one number. When the transient zones span several solution times, the
        zones of each time are summed, with the static ones at every time, into a
        dataset of one I-ordered zone of the time ``t`` (``time`` if the result is
        named ``t``) and the result. Each strand must then have zones at the same
        times.

        Args:
            variable: Name or 0-based index of the variable, or ``None`` for the
                length, area or volume.
            zones: The zones to integrate over, 0-based indices or titles.
            weight: A variable to multiply by, as the density for a mass.
            over: Index axes of ordered zones to integrate along, ``"j"`` for the
                J-lines at every I (and K), ``"jk"`` for the JK-planes at every I.
                The result is a dataset of a zone per zone, of the other axes, with
                the integrals at its nodes, at its cells for a cell-centered
                variable or weight, and the grid variables the centroids of the
                lines or planes.
            method: ``"trapezoid"``, or ``"simpson"`` for ordered zones and nodal
                values: :func:`scipy.integrate.simpson` along each line over its
                arc length, fourth order on straight lines, and over planes and
                volumes only of rectilinear grids on the coordinate axes (each
                index direction along one coordinate of its own, strictly
                monotonic, the others exactly constant along it; the spacing may
                vary). Lines with consecutive nodes at one place are refused;
                NaN values give NaN.

        Returns:
            The integral, or a dataset as described.

        Raises:
            ValueError: If no zone is selected, the dataset has no grid, the zones
                have cells of different dimensions, a variable is passive, or
                *over* or *method* do not fit the zones.

        Example:
            >>> volume = ds.integrate(zones="fluid")
            >>> mass = ds.integrate("rho", zones="fluid")
            >>> wake = ds.integrate("u", zones="wake", over="j")  # at every I
        """
        from ._integrals import Integrand, run, scalar_field

        zones = self._zone_indices(zones)  # once: an iterator is read once
        names: tuple[str, ...] = ()
        specs = {}
        for key in (variable, weight):
            if key is not None:
                name = self._scalar_name(key)
                names += (name,)
                specs[name] = scalar_field(name)
        if names:
            result_name = names[0]
        else:
            from ._integrals import measure_name

            result_name = measure_name(self, zones, over)

        def combine(sums: list[Any]) -> dict[str, Any]:
            return {result_name: sums[0]}

        result = run(
            self,
            zones,
            [Integrand("scalar", names)],
            specs,
            combine,
            title="integral",
            over=over,
            method=method,
        )
        return result[result_name] if isinstance(result, dict) else result

    def average(
        self,
        variable: int | str,
        *,
        zones: ZoneKeys,
        weight: int | str | None = None,
        flux: str | Sequence[int | str] | None = None,
        toward: ZoneKeys | Zone | Sequence[Zone] = None,
        over: str | None = None,
        method: str = "trapezoid",
    ) -> float | Dataset:
        """Return the average of a variable over the cells of zones.

        The integral of the variable times a weight, divided by the integral of the
        weight, both as :meth:`integrate` takes them, over the same cells: cells
        where either is not finite are left out of both. The weight is the
        length, area or volume by default; *weight* multiplies it by a variable,
        and *flux* by the flux of a vector through surfaces (curves of a 2-D grid),
        as :meth:`flux` takes it. With both, ``average("T", weight="rho",
        flux="velocity")`` is the mass-flux-weighted average of ``T``. Where the
        flow reverses through part of the surface, the weights there are
        negative, so such an average may lie outside the values.

        Results are as :meth:`integrate` gives them: a number for zones at one
        time, a dataset over time for transient zones of several solution times, a
        dataset of stations with *over*.

        Args:
            variable: Name or 0-based index of the variable to average.
            zones: The zones, 0-based indices or titles.
            weight: A variable to weight by.
            flux: A vector of :attr:`vectors`, or its component variables, to
                weight by its flux.
            toward: Volume zones the normals of *flux* turn into, see :meth:`flux`.
            over: Index axes of ordered zones to average along, see
                :meth:`integrate`.
            method: ``"trapezoid"`` or ``"simpson"``, see :meth:`integrate`.

        Returns:
            The average, NaN where the weights sum to 0, or a dataset.

        Raises:
            ValueError: As :meth:`integrate` and :meth:`flux` raise.

        Example:
            >>> ds.average("p", zones="outlet")  # area-weighted
            >>> ds.average("T", zones="outlet", weight="rho", flux="velocity")
        """
        from ._integrals import Integrand, run, scalar_field, vector_field

        zones = self._zone_indices(zones)  # once: an iterator is read once
        name = self._scalar_name(variable)
        specs = {name: scalar_field(name)}
        weights: tuple[str, ...] = ()
        if weight is not None:
            weights = (self._scalar_name(weight),)
            specs[weights[0]] = scalar_field(weights[0])
        if flux is not None:
            specs["\0flux"] = vector_field(self._vector_components(flux))
            integrands = [
                Integrand("flux", (name, *weights), "\0flux"),
                Integrand("flux", weights, "\0flux"),
            ]
        else:
            integrands = [
                Integrand("scalar", (name, *weights)),
                Integrand("scalar", weights),
            ]

        def combine(sums: list[Any]) -> dict[str, Any]:
            with np.errstate(divide="ignore", invalid="ignore"):
                return {
                    name: np.where(
                        sums[1] != 0,
                        sums[0] / np.where(sums[1] != 0, sums[1], 1.0),
                        np.nan,
                    )
                }

        result = run(
            self,
            zones,
            integrands,
            specs,
            combine,
            title="average",
            over=over,
            method=method,
            toward=toward,
            surfaces=flux is not None,
        )
        return result[name] if isinstance(result, dict) else result

    def flux(
        self,
        vector: str | Sequence[int | str],
        *,
        zones: ZoneKeys,
        weight: int | str | None = None,
        toward: ZoneKeys | Zone | Sequence[Zone] = None,
        over: str | None = None,
        method: str = "trapezoid",
    ) -> float | Dataset:
        """Return the flux of a vector through surfaces, or curves of a 2-D grid.

        The integral of ``weight * vector · n`` over the area, with ``n`` the unit
        normal of :meth:`Zone.normals <tecio.Zone.normals>`: with ``weight="rho"``
        and the velocity, the mass flow. The normals follow the order of the nodes
        of each cell (for an ORDERED zone, the first grid direction crossed with
        the second), which may differ from zone to zone; *toward* turns them into
        volume zones, so a flux through a wall is positive into the flow. Nodal
        values are integrated as :meth:`integrate` does, exactly for a linear
        vector field on flat cells.

        Results are as :meth:`integrate` gives them. With *over*, the lines or
        planes are surfaces through an ordered zone, as the JK-planes of a duct at
        every I with ``over="jk"``, each oriented toward the next station: the
        flux is positive in the direction of increasing I.

        Args:
            vector: A vector of :attr:`vectors`, or its component variables: three,
                or one per grid variable.
            zones: The zones, 0-based indices or titles, of cells of one dimension
                less than the grid.
            weight: A variable to multiply by.
            toward: The volume zones, or one, the normals turn into, as indices,
                titles or zones; see :meth:`Zone.normals <tecio.Zone.normals>`.
                A transient surface turns into the static volumes and those at its
                own solution time; a static one into the static volumes and those
                at each solution time of the results, so its share may change with
                time.
            over: Index axes of ordered zones to integrate along, see
                :meth:`integrate`.
            method: ``"trapezoid"`` or ``"simpson"``, see :meth:`integrate`.

        Returns:
            The flux, or a dataset as described.

        Raises:
            ValueError: As :meth:`integrate` raises, or if the cells are not of one
                dimension less than the grid.

        Example:
            >>> ds.set_vector("velocity", ["u", "v", "w"])
            >>> mdot = ds.flux("velocity", zones="outlet", weight="rho")
            >>> along = ds.flux("velocity", zones="duct", weight="rho", over="jk")
        """
        from ._integrals import Integrand, run, scalar_field, vector_field

        zones = self._zone_indices(zones)  # once: an iterator is read once
        specs = {"\0flux": vector_field(self._vector_components(vector))}
        weights: tuple[str, ...] = ()
        if weight is not None:
            weights = (self._scalar_name(weight),)
            specs[weights[0]] = scalar_field(weights[0])
        result = run(
            self,
            zones,
            [Integrand("flux", weights, "\0flux")],
            specs,
            lambda sums: {"flux": sums[0]},
            title="flux",
            over=over,
            method=method,
            toward=toward,
            surfaces=True,
        )
        return result["flux"] if isinstance(result, dict) else result

    def _loads(
        self,
        kind: str,
        pressure: int | str | None,
        shear: str | Sequence[int | str] | None,
        reference: float,
        zones: ZoneKeys,
        toward: Any,
        origin: Any,
    ) -> npt.NDArray[np.float64] | Dataset:
        from ._integrals import Integrand, run, scalar_field, vector_field

        zones = self._zone_indices(zones)  # once: an iterator is read once
        if pressure is None and shear is None:
            raise ValueError("Give the pressure, the shear stress, or both.")
        specs = {}
        integrands = []
        moment = kind == "M"
        if pressure is not None:
            name = self._scalar_name(pressure)
            specs[name] = scalar_field(name, offset=float(reference))
            integrands.append(Integrand("area_moment" if moment else "area", (name,)))
        if shear is not None:
            specs["\0shear"] = vector_field(self._vector_components(shear))
            integrands.append(
                Integrand("vector_moment" if moment else "vector", (), "\0shear")
            )
        labels = [f"{kind}_{a}" for a in "xyz"]

        def combine(sums: list[Any]) -> dict[str, Any]:
            total = np.zeros_like(sums[0])
            k = 0
            if pressure is not None:
                total = total - sums[0]
                k = 1
            if shear is not None:
                total = total + sums[k]
            return {label: total[:, a] for a, label in enumerate(labels)}

        point = None
        if moment:
            given = np.asarray(origin, dtype=np.float64).reshape(-1)
            axes = self._grid_axes()
            point = np.zeros(3)
            if len(given) == 3:
                point = given
            elif len(given) == len(axes):
                point[list(axes)] = given
            else:
                raise ValueError(
                    f"origin has one coordinate per grid variable, {len(axes)}, or 3; "
                    f"got {len(given)}."
                )
        result = run(
            self,
            zones,
            integrands,
            specs,
            combine,
            title="force" if kind == "F" else "moment",
            toward=toward,
            origin=point,
            surfaces=True,
        )
        if isinstance(result, dict):
            return np.array([result[label] for label in labels])
        return result

    def force(
        self,
        pressure: int | str | None = None,
        *,
        zones: ZoneKeys,
        shear: str | Sequence[int | str] | None = None,
        reference: float = 0.0,
        toward: ZoneKeys | Zone | Sequence[Zone] = None,
    ) -> npt.NDArray[np.float64] | Dataset:
        """Return the force of the flow on surfaces, or curves of a 2-D grid.

        ``-∫ (p - reference) n dA + ∫ τ dA``, with ``n`` the unit normals of
        :meth:`Zone.normals <tecio.Zone.normals>` pointing into the flow and ``τ``
        the shear stress (wall shear stress vector) the flow exerts on the
        surface. Give *toward* the volume zones of the flow for normals into it;
        otherwise they follow the order of the nodes, which must then point into
        the flow. Along a curve of a 2-D grid the force is per unit depth.
        Nodal values are integrated as :meth:`integrate` does, exactly for a
        pressure linear in space on flat cells.

        Args:
            pressure: Name or 0-based index of the pressure variable.
            zones: The zones of the surfaces, 0-based indices or titles.
            shear: A vector of :attr:`vectors`, or its component variables, of the
                shear stress.
            reference: Pressure subtracted from *pressure*, as the free-stream
                pressure; a closed surface feels none of it.
            toward: The volume zones of the flow, as indices, titles or zones.

        Returns:
            The force ``(Fx, Fy, Fz)`` on the X, Y and Z axes of the grid, 0 on an
            axis the grid lacks; for transient zones of several solution times a
            dataset over time of ``F_x``, ``F_y`` and ``F_z``, as
            :meth:`integrate` gives.

        Raises:
            ValueError: If neither *pressure* nor *shear* is given, or as
                :meth:`flux` raises.

        Example:
            >>> lift_drag = ds.force("p", zones="wing", reference=p_inf, toward="fluid")
        """
        return self._loads("F", pressure, shear, reference, zones, toward, None)

    def moment(
        self,
        pressure: int | str | None = None,
        *,
        zones: ZoneKeys,
        origin: npt.ArrayLike = (0.0, 0.0, 0.0),
        shear: str | Sequence[int | str] | None = None,
        reference: float = 0.0,
        toward: ZoneKeys | Zone | Sequence[Zone] = None,
    ) -> npt.NDArray[np.float64] | Dataset:
        """Return the moment of the force of the flow on surfaces about a point.

        ``∫ (r - origin) × dF`` with ``dF`` the force of :meth:`force` on each part
        of the surface. Nodal values are integrated as :meth:`integrate` does,
        exactly for a uniform pressure, nodal or cell-centered, on any cells:
        a cell-centered value multiplies the moment of the cell's area.

        Args:
            pressure: Name or 0-based index of the pressure variable.
            zones: The zones of the surfaces, 0-based indices or titles.
            origin: The point the moments are about, one coordinate per grid
                variable or 3.
            shear: The shear stress, see :meth:`force`.
            reference: Pressure subtracted from *pressure*.
            toward: The volume zones of the flow, see :meth:`force`.

        Returns:
            The moment ``(Mx, My, Mz)`` about the X, Y and Z axes, or for transient
            zones of several solution times a dataset over time of ``M_x``,
            ``M_y`` and ``M_z``.

        Raises:
            ValueError: As :meth:`force` raises, or if *origin* does not fit the
                grid.

        Example:
            >>> pitch = ds.moment("p", zones="wing", origin=(0.25, 0, 0))[1]
        """
        return self._loads("M", pressure, shear, reference, zones, toward, origin)

    def _reference_aux(self, names: Sequence[str]) -> dict[str, str]:
        """Return the reference state as the dataset auxiliary data of a file.

        Args:
            names: The variables written, in file order.
        """
        position = {name: i + 1 for i, name in enumerate(names)}  # 1-based in a file
        aux: dict[str, str] = {}
        for keyword in GRID_VARIABLES:
            name = self._ref_vars.get(keyword)
            if name in position:
                aux[_VARIABLE_NAMES[keyword]] = str(position[name])
        incompressible = self._ref_props.get("incompressible")
        written, dropped = plan_variables(
            {k: n for k, n in self._ref_vars.items() if k in REFERENCE_VARIABLES},
            incompressible if isinstance(incompressible, bool) else None,
            set(names),
        )
        for keyword, name in written.items():
            aux[REFERENCE_VARIABLES[keyword]] = str(position[name])
        left_out = [k for k, why in dropped.items() if why == "only two of five"]
        if left_out:
            warnings.warn(
                f"Reference variables {left_out} are not written, a file holds two of "
                "pressure, temperature, density, stagnation_energy and mach_number. "
                "They stay in ds.reference.variable.",
                ReferenceWarning,
                stacklevel=3,
            )
        for keyword, value in self._ref_consts.items():
            name = CONSTANTS[keyword][0]
            if keyword == "density" and incompressible is True:
                name = DENSITY_INCOMPRESSIBLE
            aux[name] = format_value(value)
        for keyword, item in self._ref_props.items():
            aux[PROPERTIES[keyword][0]] = format_value(item)
        warn_incompressible(self._ref_vars, self._ref_consts, self._ref_props, 3)
        return aux

    def validate(
        self,
        raise_errors: bool = True,
        *,
        zones: ZoneKeys = None,
        variables: VariableKeys = None,
        format: str | None = None,  # noqa: A002
        precision: DataType | str | None = None,
        writable: bool = False,
        grid: str | os.PathLike | bool = True,
        face_connections: bool | None = None,
        skip_empty_zones: bool = False,
    ) -> list[str]:
        """Check that the dataset is consistent, and optionally that it can be written.

        Every zone is checked with :meth:`Zone.validate`. The dataset itself checks
        what no single zone can see: zones that share an array must have the same
        dimensions and value location, grid variables must be nodal, the components
        of a vector or tensor checked whole must be at one value location in each
        zone, and a variable must be in one normalized state in the zones
        checked. The arrays are not
        scanned, apart from the integers of a *format* check. A zone needs nodal
        variables to be plotted on its own, unless :attr:`file_type` is
        :attr:`~tecio.FileType.SOLUTION`.

        An empty list means the data is consistent, not that :meth:`write` will
        succeed: an empty dataset, or a zone that has no data of its own among the
        variables written, is consistent. With *writable*, the check is the one
        :meth:`write` makes before it creates a file, for the same zones and
        variables, with the grid variables added as :meth:`write` adds them.

        Args:
            raise_errors: Raise one ``ValueError`` that lists every problem. If
                false, return the problems instead.
            zones: Zones to check, 0-based indices or titles. Defaults to all.
            variables: Variables to check, 0-based indices or names. Defaults to all.
            format: ``"plt"``, ``"szplt"`` or ``"dat"``, to also check what that
                format cannot hold: integers outside the range of their stored type
                and the zone types its writer refuses (poly zones in SZPLT, FEMIXED
                zones in PLT and DAT). Whether data can be written depends on the
                format, so without it only what holds for every format is checked.
            precision: Storage precision of PLT and DAT files, ``"single"`` or
                ``"double"``. By default the narrowest that holds the variables
                checked exactly, as :meth:`Dataset.write` chooses it.
            writable: Also check what :meth:`write` checks: there are variables and
                data to write, every zone written has data of its own, a variable is
                in one normalized state in the zones written, and the writer
                can store the zones.
            grid: With *writable*, add the grid variables as ``write(grid="auto")``
                does. Pass ``False`` for ``write(grid=False)``. A path checks
                ``write(path, grid=grid_path)``: the grid variables as a GRID file
                and the others as a SOLUTION file, which needs no nodal variable. It
                implies *writable*, and the extension of the path is the *format* if
                that is not given. Nothing is created.
            face_connections: With *writable*, as in :meth:`write`.
            skip_empty_zones: With *writable*, as in :meth:`write`.

        Returns:
            The problems found, an empty list if there are none.

        Raises:
            ValueError: If there are problems and *raise_errors* is true, or *format*
                is not a Tecplot format.

        Example:
            >>> for problem in ds.validate(raise_errors=False, format="szplt"):
            ...     print(problem)
        """
        split = isinstance(grid, (str, os.PathLike)) and not (
            isinstance(grid, str) and grid == "auto"
        )
        if split and format is None:
            format = _validated_ext(Path(cast("str | os.PathLike", grid)))  # noqa: A001
        fmt, kind = check_format(format), check_precision(precision)
        chosen = [self._zones[i] for i in self._zone_indices(zones)]
        indices = list(dict.fromkeys(self._var_indices(variables)))
        solution = self._file_type is FileType.SOLUTION
        if split:
            problems, _, _ = self._split_check(
                chosen, indices, fmt, kind, face_connections, skip_empty_zones
            )
            return finish(problems, raise_errors)
        if writable:
            problems, _, _ = self._write_problems(
                chosen,
                self._with_grid(indices, grid is not False),
                fmt,
                kind,
                face_connections,
                skip_empty_zones,
                solution=solution,
            )
            return finish(problems, raise_errors)
        problems = self._problems(chosen, indices, fmt, kind)
        problems.extend(self._format_problems(chosen, fmt))
        for zone in chosen:
            problems.extend(
                zone._writable_problems([zone._vars[i] for i in indices], solution)
            )
        for i in indices:
            try:
                self._nondim_state(self._var_names[i], chosen)
            except ValueError as error:
                problems.append(str(error))
        return finish(problems, raise_errors)

    def _write_problems(
        self,
        zones: Sequence[Zone],
        var_indices: Sequence[int],
        fmt: str | None,
        precision: DataType | None,
        face_connections: bool | None,
        skip_empty_zones: bool,
        branch: bool = False,
        solution: bool = False,
    ) -> tuple[list[str], list[_ZonePlan], list[Zone]]:
        """Return what keeps *var_indices* of *zones* from being written to a file.

        Also the plan of what each zone writes, and the zones left out because they
        have no data of their own, for :meth:`_write` to go on with. :meth:`write`
        and :meth:`validate` ask the same question, so they cannot disagree. A
        SOLUTION file, *solution*, needs no nodal variable, its grid is in another
        file.
        """
        if not var_indices:
            return ["Cannot write a dataset without variables."], [], []
        problems = self._problems(zones, var_indices, fmt, precision)
        problems.extend(self._format_problems(zones, fmt))
        if problems:
            return problems, [], []
        plans, skipped = self._plan_write(zones, var_indices, face_connections, branch)
        if skipped and not skip_empty_zones:
            titles = ", ".join(repr(zone._title) for zone in skipped)
            problems.append(
                f"Zone(s) {titles} have no data of their own among the written "
                "variables (every one is passive or shared). Choose other zones or "
                "variables, or pass skip_empty_zones=True to leave them out."
            )
        elif not plans:
            problems.append(
                "Cannot write a dataset without data: no selected zone has an active "
                "variable of its own."
            )
        written = [plan.zone for plan in plans]
        for zone in written:
            problems.extend(
                zone._writable_problems([zone._vars[i] for i in var_indices], solution)
            )
        for i in var_indices:
            try:
                self._nondim_state(self._var_names[i], written)
            except ValueError as error:
                problems.append(str(error))
        return problems, plans, skipped

    @staticmethod
    def _precision(
        zones: Sequence[Zone],
        indices: Sequence[int],
        fmt: str | None,
        precision: DataType | None,
    ) -> DataType:
        """Return *precision*, or the narrowest that holds *indices* of *zones* exactly.

        See :func:`~tecio._validate.file_precision`.
        """
        if precision is not None:
            return precision
        dtypes = (
            values.dtype
            for zone in zones
            for i in indices
            if (values := zone._vars[i]._values) is not None
        )
        return file_precision(dtypes, fmt)

    @staticmethod
    def _format_problems(zones: Sequence[Zone], fmt: str | None) -> list[str]:
        """Return the zones of which the writers of format *fmt* cannot write the type."""
        found = (zone._format_problem(fmt) for zone in zones)
        return [text for text in found if text is not None]

    def _problems(
        self,
        zones: Sequence[Zone],
        indices: Sequence[int],
        fmt: str | None,
        precision: DataType | None,
    ) -> list[str]:
        """Return what is inconsistent in the variables *indices* of *zones*."""
        precision = self._precision(zones, indices, fmt, precision)
        problems: list[str] = []
        for zone in zones:
            problems.extend(
                zone._problems([zone._vars[i] for i in indices], fmt, precision)
            )
        # A vector or tensor written whole has its components at one location; one
        # written in part is written as scalars
        chosen = set(indices)
        for kind, found in (("vector", self.vectors), ("tensor", self.tensors)):
            for group, names in found.items():
                positions = [self._var_pos[name] for name in names]
                if not chosen.issuperset(positions):
                    continue
                for zone in zones:
                    problem = _mixed_locations(kind, group, zone, positions)
                    if problem:
                        problems.append(
                            f"{problem} Assign it with zone.set_{kind}(), or unset "
                            f"it with ds.set_{kind}({group!r}, None) to write its "
                            "components as scalars."
                        )
        grid = {self._var_pos[name] for name in self.grid if name in self._var_pos}
        for i in indices:
            holders: dict[int, Zone] = {}
            name = self._var_names[i]
            for zone in zones:
                var = zone._vars[i]
                array = var._values
                if array is None:
                    continue
                if i in grid and var._location is ValueLocation.CELL_CENTERED:
                    problems.append(
                        f"Grid variable {name!r} is cell centered in zone "
                        f"{zone._title!r}, it must be nodal."
                    )
                first = holders.setdefault(id(array), zone)
                if first is zone:
                    continue
                if None not in (first._dims, zone._dims) and first._dims != zone._dims:
                    problems.append(
                        f"Variable {name!r} is shared by zones {first._title!r} and "
                        f"{zone._title!r}, which have dimensions {first._dims} and "
                        f"{zone._dims}. Shared variables need identical dimensions."
                    )
                elif first._vars[i]._location is not var._location:
                    problems.append(
                        f"Variable {name!r} is shared by zones {first._title!r} and "
                        f"{zone._title!r} with different value locations."
                    )
        return problems

    def write(
        self,
        path: str | os.PathLike,
        *,
        zones: ZoneKeys = None,
        variables: VariableKeys = None,
        title: str | None = None,
        file_type: FileType | None = None,
        reference: bool = True,
        aux: bool = True,
        face_connections: bool | None = None,
        skip_empty_zones: bool = False,
        grid: str | os.PathLike | bool = "auto",
        strict: bool = False,
        **options: Any,
    ) -> None:
        """Write the dataset, or a subset of it, to a Tecplot file.

        The extension selects the format, as for :func:`tecio.open`. Variable and
        connectivity sharing is written for the zones that hold the same arrays. A
        variable that is passive in every zone is written as passive. A zone with no
        data of its own among the written variables, every variable passive or
        shared, cannot be written, see *skip_empty_zones*.

        Args:
            path: Output file path (``.szplt``, ``.plt``, ``.dat``, ...).
            zones: Zones to write, 0-based indices or titles, in the order given.
                Defaults to all.
            variables: Variables to write, 0-based indices or names, in the order
                given. Defaults to all.
            title: Dataset title of the file. Defaults to :attr:`title`.
            file_type: File type of the file. Defaults to :attr:`file_type`.
            reference: Write the grid and the reference variables and constants, as
                ``Common.*`` dataset auxiliary data. Variables are written as
                1-based variable numbers of the file.
            aux: Write the dataset, zone and variable auxiliary data.
            face_connections: Face neighbors of finite-element zones to write. By
                default those read from a file or set with
                :meth:`~tecio.Zone.set_face_neighbors`, but not those found by
                :meth:`resolve_face_connections`, which Tecplot 360 finds itself.
                ``True`` writes both, ``False`` writes none.
            skip_empty_zones: Skip zones with no data of their own, each with an
                :class:`~tecio.EmptyZoneWarning`, instead of raising.
            grid: What to do with the grid variables of :meth:`set_grid`. ``"auto"``
                adds them, in front, when a variable that is not part of the grid is
                written, so the file can be plotted. ``False`` writes only the
                variables asked for. A path writes the grid variables of the zones
                written to that GRID file, and the other variables to *path* as a
                SOLUTION file, which needs no nodal variable. Both are checked
                first, and replace existing files only when both are written. Use
                ``Path("auto")`` for a file of that name.
            strict: Raise the first warning the write would emit, instead of
                warning and going on, so that nothing is written that departs from
                Tecplot conventions or from the consistency of the dataset. The
                warning class is raised, for example :class:`~tecio.SharingWarning`.
                Warnings are filtered for the whole process while writing, so do not
                write from several threads at once with it.
            **options: Further arguments of the writer. ``precision``, ``"single"``
                or ``"double"``, sets the one precision of a PLT file, and of the
                floating-point variables of a DAT file. By default it is the
                narrowest that holds every variable written exactly: single when
                the arrays are float32, or for PLT integers of 16 bits or fewer,
                double otherwise. SZPLT files store each variable at its own type.

        Raises:
            ValueError: If there is nothing to write: no variables, or no zone with
                data of its own. Also for a zone with no data of its own unless
                *skip_empty_zones* is set, and for an unsupported extension.
            NotImplementedError: If the format cannot hold a zone, poly zones in
                SZPLT or FEMIXED zones in PLT and DAT.
            RuntimeError: If the writer does not write a zone as planned.

        Example:
            >>> ds.write(
            ...     "surface.plt", zones=["WingSurface"], variables=["x", "y", "z"]
            ... )
            >>> ds.write("flow.szplt", grid="grid.szplt")  # GRID and SOLUTION files
        """
        with warnings.catch_warnings() if strict else nullcontext():
            if strict:
                warnings.simplefilter("error", UserWarning)
            var_indices = list(dict.fromkeys(self._var_indices(variables)))
            if isinstance(grid, (str, os.PathLike)) and not (
                isinstance(grid, str) and grid == "auto"
            ):
                self._write_split(
                    path,
                    grid,
                    var_indices,
                    zones=zones,
                    title=title,
                    reference=reference,
                    aux=aux,
                    face_connections=face_connections,
                    skip_empty_zones=skip_empty_zones,
                    options=options,
                )
                return
            self._write(
                path,
                self._with_grid(var_indices, grid is not False),
                zones=zones,
                title=title,
                file_type=file_type,
                reference=reference,
                aux=aux,
                face_connections=face_connections,
                skip_empty_zones=skip_empty_zones,
                options=options,
            )

    def _with_grid(self, var_indices: list[int], add: bool) -> list[int]:
        """Return *var_indices* with the grid variables in front, if they are needed.

        The grid is added when a variable that is not part of it is written, so the
        file can be plotted.
        """
        grid_names = list(self.grid)
        if not add or not grid_names:
            return var_indices
        written = {self._var_names[i] for i in var_indices}
        if written <= set(grid_names):
            return var_indices
        front = [self._var_pos[n] for n in grid_names if n not in written]
        return front + var_indices

    def _write(
        self,
        path: str | os.PathLike,
        var_indices: list[int],
        *,
        zones: ZoneKeys,
        title: str | None,
        file_type: FileType | None,
        reference: bool,
        aux: bool,
        face_connections: bool | None,
        skip_empty_zones: bool,
        options: dict[str, Any],
        grid_writer: TecplotWriter | None = None,
        pending: list[tuple[TecplotWriter, Path, Path]] | None = None,
        stage: list[tuple[Path, Path]] | None = None,
        branch: bool = False,
    ) -> None:
        """Write *var_indices* of the selected zones to one file.

        With *pending*, the file is left open and the writer, the temporary path and
        the target are added to it for the caller to finish. With *stage*, the file
        is written and closed, and the temporary path and the target are added to it
        for the caller to move in place. *grid_writer* is the open writer of the GRID
        file that a SOLUTION file needs.

        Raises:
            ValueError: If there is nothing to write, or a zone cannot be written.
            RuntimeError: If the writer does not write a zone as planned.
        """
        selected = [self._zones[i] for i in self._zone_indices(zones)]
        # Nothing is created until every zone is known to be writable
        target = Path(path)
        fmt = check_format(_validated_ext(target))
        precision = self._precision(
            selected, var_indices, fmt, check_precision(options.get("precision"))
        )
        if fmt in ("plt", "dat"):
            # One precision for the file, the narrowest unless one was given
            options = {**options, "precision": precision}
        out_type = self._file_type if file_type is None else file_type
        limits = self._format_problems(selected, fmt)
        if limits:
            raise NotImplementedError(" ".join(limits))
        problems, plans, skipped = self._write_problems(
            selected,
            var_indices,
            fmt,
            precision,
            face_connections,
            skip_empty_zones,
            branch,
            out_type is FileType.SOLUTION,
        )
        for zone in skipped if skip_empty_zones else []:
            warnings.warn(
                f"Zone {zone._title!r} has no data of its own to write (every "
                "variable is passive or shared), skipping it.",
                EmptyZoneWarning,
                stacklevel=2,
            )
        finish(problems, True)

        names = [self._var_names[i] for i in var_indices]
        partial = self._partial_groups(names) if aux else {}
        dataset_aux: dict[str, str] = dict(self._auxdata) if aux else {}
        if reference:
            dataset_aux.update(self._reference_aux(names))
        var_aux: dict[int, dict[str, str]] = {}
        for position, name in enumerate(names):
            items: dict[str, str] = {}
            if aux and self._var_aux.get(name):
                items.update(self._var_aux[name])
                for key in partial.get(name, ()):
                    items.pop(key, None)
            state = (
                self._nondim_state(name, [p.zone for p in plans]) if reference else None
            )
            if state is not None:
                scale, method = state
                items[NONDIM_SCALE] = repr(scale)
                items[NONDIM_METHOD] = method
            if items:
                var_aux[position] = items
        out_index: dict[object, int] = {}
        for position, plan in enumerate(plans):
            out_index.setdefault(plan.zone._uid, position)

        # Write to a temporary file next to the target and move it in place when
        # complete, so a failed write leaves neither a partial file nor a lost one.
        tmp = target.with_name(f".{target.stem}_{uuid.uuid4().hex[:8]}{target.suffix}")
        writer: TecplotWriter | None = None
        try:
            out_title = self._title if title is None else title
            if isinstance(grid_writer, TecplotSzlWriter):
                # Only here is a SOLUTION file linked to its open GRID file
                writer = TecplotSzlWriter(
                    str(tmp), out_title, None, out_type, **options
                )
                writer._link_grid_file(grid_writer)
                writer._open(names)
            else:
                writer = tecio_open(
                    tmp,
                    "w",
                    title=out_title,
                    variables=names,
                    file_type=out_type,
                    **options,
                )
            if dataset_aux:
                writer.add_auxdataset_dict(dataset_aux)
            if var_aux:
                writer.add_auxvar_dict(var_aux)
            for position, plan in enumerate(plans):
                self._write_zone(
                    writer, plan, var_indices, out_index, position, aux, reference
                )
                if writer.current_zone != position:
                    raise RuntimeError(
                        f"Zone {plan.zone._title!r} was not written as planned."
                    )
            if pending is not None:
                pending.append((writer, tmp, target))
                return
            writer.close()
            if stage is not None:
                stage.append((tmp, target))
                return
            tmp.replace(target)
        except BaseException:
            if writer is not None:
                try:
                    writer.close()
                except Exception:  # noqa: BLE001
                    pass
            tmp.unlink(missing_ok=True)
            raise

    @staticmethod
    def _write_zone(
        writer: TecplotWriter,
        plan: _ZonePlan,
        var_indices: Sequence[int],
        out_index: Mapping[object, int],
        position: int,
        aux: bool,
        reference: bool = True,
    ) -> None:
        """Write one zone as planned, *position* is its index in the file."""
        zone = plan.zone
        variables = [zone._vars[var_indices[i]] for i in plan.own]
        active = [var for var in variables if var._values is not None]
        data = [cast("npt.NDArray[Any]", var._values) for var in active]
        common: dict[str, Any] = {
            "title": zone._title,
            "value_locations": [var._location for var in variables],
            "passive_vars": plan.passive,
            "var_sharing": plan.sharing,
            "solution_time": zone._solution_time,
            "strand_id": zone._strand_id,
            "aux": _zone_aux(zone, aux, reference) or None,
        }
        conn = zone._conn
        shared = plan.con_sharing
        if conn is None:
            # The writers take every array as (I, J, K), nodal or cell-centered
            dims = zone._known_dims()
            cells = _cell_dims(dims)
            data = [
                cast("npt.NDArray[Any]", var._values).reshape(
                    cells if var._location is ValueLocation.CELL_CENTERED else dims
                )
                for var in active
            ]
            writer.write_ordered_zone(data=data, dimensions=dims, **common)
        elif isinstance(conn, NodeMap):
            extra: dict[str, Any] = {}
            if shared is None:
                extra["node_map"] = conn.node_map
                given = plan.neighbors
                flat = mode = None
                if given is not None:
                    flat, mode = given.face_neighbors, given.face_neighbor_mode
                if given is not None and flat is not None and mode is not None:
                    if isinstance(writer, TecplotSzlWriter):
                        warnings.warn(
                            f"Zone {zone._title!r}: face-neighbor connections cannot "
                            "be written to SZPLT and are left out.",
                            stacklevel=3,
                        )
                    else:
                        if mode in GLOBAL_MODES:
                            lookup = zone._zone_lookup(given.zone_frame, out_index)
                            assert lookup is not None  # narrowed: out_index is given
                            flat = remap_face_neighbor_zones(flat, mode, lookup)
                        if flat.size:
                            extra["face_neighbors"] = flat
                            extra["face_neighbor_mode"] = mode
            writer.write_fe_zone(
                data=data,
                zone_type=zone._zone_type,
                con_sharing=shared,
                **extra,
                **common,
            )
        elif isinstance(conn, SectionMaps):
            writer.write_femixed_zone(
                data=data,
                cell_shapes=None if shared is not None else conn.section_shapes,
                node_maps=None if shared is not None else conn.node_maps,
                con_sharing=shared,
                **common,
            )
        else:
            faces: dict[str, Any] = {}
            if shared is None:
                # Boundary connections may name the zones written so far and this one
                lookup = zone._zone_lookup(
                    conn.zone_frame,
                    {uid: i for uid, i in out_index.items() if i <= position},
                )
                assert lookup is not None  # narrowed: an output index is given
                view: Any = SimpleNamespace(
                    title=zone._title,
                    face_nodes=conn.face_nodes,
                    face_node_counts=zone.face_node_counts,
                    face_left_elements=conn.face_left_elements,
                    face_right_elements=conn.face_right_elements,
                    num_boundary_faces=conn.num_boundary_faces,
                    boundary_connection_counts=conn.boundary_connection_counts,
                    boundary_connection_elements=conn.boundary_connection_elements,
                    boundary_connection_zones=conn.boundary_connection_zones,
                )
                zone_map = {i: int(out) for i, out in enumerate(lookup) if out >= 0}
                faces = poly_face_kwargs(view, zone_map)
            writer.write_poly_zone(
                data=data,
                zone_type=zone._zone_type,
                con_sharing=shared,
                **faces,
                **common,
            )


def _mixed_locations(
    kind: str, name: str, zone: Zone, positions: Sequence[int]
) -> str | None:
    """Return why the components *positions* of a group mix locations in *zone*."""
    located = {
        var._name: var._location
        for var in (zone._vars[i] for i in positions)
        if var._values is not None
    }
    if len(set(located.values())) < 2:
        return None
    where = ", ".join(f"{var} {loc.name.lower()}" for var, loc in located.items())
    return (
        f"The components of {kind} {name!r} must be at one value location in each "
        f"zone, zone {zone.title!r} has {where}."
    )


def _rotated(
    kind: str,
    values: list[npt.NDArray[Any]],
    matrix: npt.NDArray[np.float64],
    center: npt.NDArray[np.float64] | None,
) -> list[npt.NDArray[Any]]:
    """Return the components *values* of a grid, vector or tensor rotated by *matrix*.

    A grid turns about *center*, given for a grid only. The arrays keep a
    floating-point type of the data, ``float64`` for integers, and the normalized
    state.

    Returns:
        The rotated components, in the order given.
    """
    dtype = np.result_type(*values)
    if dtype.kind != "f":
        dtype = np.dtype(np.float64)
    if kind == "tensor":
        labels = group_labels("tensor", len(values))
        rotated = list(Tensor(dict(zip(labels, values, strict=True))).rotate(matrix))
    else:
        parts: list[Any] = list(values)
        if center is not None:
            parts = [part - c for part, c in zip(parts, center, strict=True)]
        rotated = list(Vector(parts).rotate(matrix))
        if center is not None:
            rotated = [part + c for part, c in zip(rotated, center, strict=True)]
    state = get_state(values[0])
    out = []
    for array in rotated:
        array = np.asarray(array).astype(dtype, copy=False)
        if state is not None:
            set_state(array, state)
        out.append(array)
    return out


def _axis_plane(
    axis: int, value: float, dimension: int
) -> tuple[tuple[float, ...], float]:
    """Return the plane where grid variable *axis* is *value*."""
    normal = tuple(1.0 if a == axis else 0.0 for a in range(dimension))
    return normal, -float(value)


def _plane_label(row: npt.NDArray[np.float64], grid: Sequence[str]) -> str:
    """Return ``A x + B y + C z + D = 0`` with the grid names."""
    terms = [f"{c:g} {name}" for c, name in zip(row[:-1], grid, strict=True) if c]
    return " + ".join([*terms, f"{row[-1]:g}"]) + " = 0"


def _point_values(probe: Dataset) -> dict[str, float]:
    """Return the values of a probe of one point, at its last time.

    Raises:
        ValueError: If the probe has no zones, or more than one point.
    """
    if not probe.zones:
        raise ValueError("The probe has no zones.")
    zone = max(probe.zones, key=lambda z: z.solution_time)
    if zone.num_nodes != 1:
        raise ValueError(
            f"Scaling by a probe takes one point, the probe has {zone.num_nodes}."
        )
    values = {}
    for var in zone._vars:
        if var._values is not None:
            values[var._name] = float(np.ravel(var._values)[0])
    return values


def _start_cells(
    cells: npt.ArrayLike | None, picked: list[int], count: int
) -> tuple[npt.NDArray[np.int64] | None, npt.NDArray[np.int64] | None]:
    """Return the zone, among *picked*, and the cell of each start, if given.

    Raises:
        ValueError: If the cells do not fit the lines or the zones.
    """
    if cells is None:
        return None, None
    given = np.asarray(cells, dtype=np.int64)
    if given.ndim == 1:
        if len(picked) != 1:
            raise ValueError(
                "Give cells as (zone, cell) pairs, (n, 2), for lines through "
                f"{len(picked)} zones."
            )
        given = np.column_stack([np.full(len(given), picked[0]), given])
    if given.shape != (count, 2):
        raise ValueError(f"Give one cell per line, ({count},) or ({count}, 2).")
    rank = {n: k for k, n in enumerate(picked)}
    zone = np.array([rank.get(int(n), -1) for n in given[:, 0]], dtype=np.int64)
    bad = (zone < 0) & (given[:, 1] >= 0)
    if bad.any():
        raise ValueError(
            f"Cells given in zones {sorted(set(given[bad, 0].tolist()))}, which the "
            "lines do not go through."
        )
    return zone, np.where(zone >= 0, given[:, 1], -1)
