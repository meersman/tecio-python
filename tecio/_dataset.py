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
    ds.variables  # variable names, in order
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
    * The grid, the reference variables and the reference constants that
      Tecplot 360 looks for are kept apart from the auxiliary data, as variable
      names and typed values. They are read from and written to the ``Common.*``
      dataset auxiliary data, where a file numbers its variables from 1.

Example:
    Combine two files, share the grid of matching zones, and write a subset::

        ds = tecio.Dataset("step_1.plt", grid=["X", "Y", "Z"])
        ds.merge("step_2.plt", merge_grids=True)
        ds.zones[0]["Q"] = q  # passive in every other zone
        ds.write("out.szplt", variables=["X", "Y", "Z", "Q"])
"""

from __future__ import annotations

import os
import uuid
import warnings
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, overload

import numpy as np
import numpy.typing as npt

from ._aliases import Aliases, alias_groups
from ._auxdata import AuxData
from ._constants import FileType, ValueLocation, ZoneType
from ._containers import ZoneList
from ._elements import match_cells, match_nodes
from ._io import _validated_ext
from ._io import open as tecio_open
from ._reader import (
    TecplotFEMixedZoneReader,
    TecplotFEZoneReader,
    TecplotOrderedZoneReader,
    TecplotPolyZoneReader,
    TecplotReader,
    TecplotZoneReader,
)
from ._szl_write import TecplotSzlWriter
from ._utils import public_dir
from ._variable import Variable, check_name
from ._writer import EmptyZoneWarning, TecplotWriter, poly_face_kwargs
from ._zone import (
    GLOBAL_MODES,
    Connectivity,
    FaceMap,
    NodeMap,
    SectionMaps,
    Zone,
    _pad3,
    remap_face_neighbor_zones,
)

__all__ = ["Dataset"]

# Keyword to dataset auxiliary data name of the variables Tecplot 360 looks for. A
# file holds each as a 1-based variable number.
GRID_VARIABLES: dict[str, str] = {
    "x": "Common.XVar",
    "y": "Common.YVar",
    "z": "Common.ZVar",
}
REFERENCE_VARIABLES: dict[str, str] = {
    "u": "Common.UVar",
    "v": "Common.VVar",
    "w": "Common.WVar",
    "c": "Common.CVar",
    "pressure": "Common.PressureVar",
    "temperature": "Common.TemperatureVar",
    "density": "Common.DensityVar",
    "stagnation_energy": "Common.StagnationEnergyVar",
    "mach_number": "Common.MachNumberVar",
    "specific_heat": "Common.SpecificHeatVar",
    "gas_constant": "Common.GasConstantVar",
    "gamma": "Common.GammaVar",
    "viscosity": "Common.ViscosityVar",
    "conductivity": "Common.ConductivityVar",
    "turbulent_kinetic_energy": "Common.TurbulentKineticEnergyVar",
    "turbulent_dissipation_rate": "Common.TurbulentDissipationRateVar",
    "turbulent_frequency": "Common.TurbulentFrequencyVar",
    "turbulent_viscosity": "Common.TurbulentViscosityVar",
    "turbulent_dynamic_viscosity": "Common.TurbulentDynamicViscosityVar",
}
_VARIABLE_NAMES: dict[str, str] = {**GRID_VARIABLES, **REFERENCE_VARIABLES}
_VARIABLE_KEYWORDS: dict[str, str] = {
    name: keyword for keyword, name in _VARIABLE_NAMES.items()
}

# Keyword to dataset auxiliary data name and type of the constants Tecplot 360 looks
# for. A file holds each as a string.
REFERENCE_CONSTANTS: dict[str, tuple[str, type]] = {
    "incompressible": ("Common.Incompressible", bool),
    "density": ("Common.Density", float),
    "specific_heat": ("Common.SpecificHeat", float),
    "gas_constant": ("Common.GasConstant", float),
    "gamma": ("Common.Gamma", float),
    "viscosity": ("Common.Viscosity", float),
    "conductivity": ("Common.Conductivity", float),
    "axisymmetric": ("Common.Axisymmetric", bool),
    "axis_of_symmetry": ("Common.AxisOfSymmetryVarAssignment", str),
    "axis_value": ("Common.AxisValue", float),
    "vector_vars_are_velocity": ("Common.VectorVarsAreVelocity", bool),
    "reference_u": ("Common.ReferenceU", float),
    "reference_v": ("Common.ReferenceV", float),
    "reference_mach_number": ("Common.ReferenceMachNumber", float),
    "angle_of_attack": ("Common.AngleOfAttack", float),
    "reference_pressure": ("Common.ReferencePressure", float),
    "reference_density": ("Common.ReferenceDensity", float),
    "reference_temperature": ("Common.ReferenceTemperature", float),
    "reference_speed_of_sound": ("Common.ReferenceSpeedOfSound", float),
    "transient_zone_visibility": ("Common.TransientZoneVisibility", str),
}
_CONSTANT_KEYWORDS: dict[str, str] = {
    name: keyword for keyword, (name, _) in REFERENCE_CONSTANTS.items()
}
_TRUE: frozenset[str] = frozenset({"yes", "y", "true", "t", "on", "1"})
_FALSE: frozenset[str] = frozenset({"no", "n", "false", "f", "off", "0"})

ReferenceValue = float | bool | str

# Grids stored in the same order are equal when no coordinate differs by more than
# this fraction of the largest absolute value of the variable. Text files round their
# values.
GRID_RTOL = 1e-8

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
        all_matches: A name selects every item of that name instead of the first.
        missing_ok: Skip a name that is not in *names* instead of raising.

    Raises:
        KeyError: If a name is not in *names*.
    """
    if keys is None:
        return list(range(len(names)))
    listed = [keys] if isinstance(keys, (str, int, np.integer)) else list(keys)
    indices: list[int] = []
    for key in listed:
        if isinstance(key, str):
            matches = [i for i, name in enumerate(names) if name == key]
            if not matches and not missing_ok:
                raise KeyError(f"No {kind} named {key!r}. Available: {list(names)}")
            indices += matches if all_matches else matches[:1]
        else:
            indices.append(_as_index(key, len(names), kind))
    return indices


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


def _guess_grid(names: Sequence[str]) -> list[str]:
    """Return the variables of *names* that look like X, Y, and Z coordinates."""
    grid: list[str] = []
    for axis in "xyz":
        synonyms = {fmt.format(axis) for fmt in _AXIS_NAME_FORMATS}
        match = next((n for n in names if n.strip().lower() in synonyms), None)
        if match is not None:
            grid.append(match)
    return grid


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


def _parse_constant(kind: type, text: str) -> ReferenceValue | None:
    """Return a reference constant read from a file, ``None`` if it is malformed."""
    if kind is str:
        return text
    word = text.strip().lower()
    if kind is bool:
        return True if word in _TRUE else False if word in _FALSE else None
    try:
        return float(word)
    except ValueError:
        return None


def _format_constant(value: ReferenceValue) -> str:
    """Return a reference constant as the string a file holds."""
    if isinstance(value, bool):
        return "Y" if value else "N"
    return value if isinstance(value, str) else repr(value)


def _as_constant(keyword: str, kind: type, value: object) -> ReferenceValue:
    """Return *value* as the type of reference constant *keyword*.

    Raises:
        TypeError: If *value* is not of that type.
    """
    if kind is bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        parsed = _parse_constant(bool, value) if isinstance(value, str) else None
        if parsed is not None:
            return parsed
    elif kind is float:
        numbers = (int, float, np.integer, np.floating)
        if isinstance(value, numbers) and not isinstance(value, bool):
            return float(value)
    elif isinstance(value, str):
        return value
    raise TypeError(f"{keyword} must be a {kind.__name__}, got {value!r}")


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
) -> list[Zone]:
    """Return the selected zones of a file, read into memory.

    Shared variables and connectivity are read once and referenced by every zone
    sharing them, also when the zone they are shared from is not selected.
    """
    arrays: dict[tuple[int, int], npt.NDArray[Any]] = {}
    connectivity: dict[int, Connectivity] = {}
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
        else:
            owner = _connectivity_owner(zones, index)
            conn = connectivity.get(owner)
            if conn is None:
                conn = connectivity[owner] = _read_connectivity(zones[owner])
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
                    var._values, var._location = zone._fit_values(
                        values, reader.value_location
                    )
                    arrays.setdefault(key, var._values)
            zone._vars.append(var)
        uids[index] = zone._uid
        loaded.append(zone)

    # Zones named by cross-zone connectivity are positions in this file
    frame = tuple(uids)
    for conn in connectivity.values():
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
        self._dataset._replace_zone(_as_index(index, len(self._items), "zone"), zone)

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
    ``del ds.variables["p"]`` or ``ds.variables.pop("p")``.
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
    """

    join: str = "outer"
    variable_map: Mapping[str, str] | None = None
    aliases: Mapping[str, tuple[str, ...]] | None = None
    reference: bool = True
    memo: dict[int, Any] | None = None
    found: dict[str, str] = field(default_factory=dict)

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

    def __call__(self, source: Zone, zone: Zone) -> Orders | None:
        """Check that *zone* has the grid of *source*, a zone of its type and size.

        Returns:
            The order of the nodes and of the cells of *source* in *zone*, each
            ``None`` if it is the same, so that ``values[order]`` puts data of
            *zone* in the order of *source*. ``None`` if the grids differ.
        """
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

        # The range of each grid variable
        pairs: list[tuple[npt.NDArray[Any], npt.NDArray[Any], float]] = []
        for a, b in zip(ref, got, strict=True):
            if a is None or b is None or a.dtype != b.dtype:
                return None
            ref_range, got_range = self._range(a), self._range(b)
            if ref_range is None or got_range is None:
                if ref_range != got_range:
                    return None
                pairs.append((a, b, 0.0))
                continue
            atol = self._rtol * max(abs(ref_range[0]), abs(ref_range[1]))
            if any(
                abs(r - g) > atol for r, g in zip(ref_range, got_range, strict=True)
            ):
                return None
            pairs.append((a, b, atol))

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
                hit = self._reordered[key] = ((values, order), values[order])
            var._values = hit[1]


# ======================================================================================
# Dataset
# ======================================================================================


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
        >>> zone = ds.create_zone("plate", data={"x": x, "y": y, "p": p})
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
        "_auxdata",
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
        # Grid and reference variables by keyword, as variable names
        self._ref_vars: dict[str, str] = {}
        self._ref_consts: dict[str, ReferenceValue] = {}
        self._auxdata: AuxData = AuxData()

        if source is not None:
            options = _LoadOptions(aliases=alias_groups(aliases), reference=reference)
            sources = list(source) if isinstance(source, (list, tuple)) else [source]
            for item in sources:
                self._load(item, zones, variables, options)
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
        data: Mapping[str, npt.ArrayLike | None],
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
        dataset.create_zone(zone_title, data=data, **zone_options)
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

    def __repr__(self) -> str:  # pragma: no cover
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
        if len(self._auxdata):
            parts.append(f"aux={len(self._auxdata)}")
        return f"Dataset({', '.join(parts)})"

    # -- Loading -----------------------------------------------------------------------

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
            elif key in _CONSTANT_KEYWORDS:
                if not reference:
                    continue
                keyword = _CONSTANT_KEYWORDS[key]
                parsed = _parse_constant(REFERENCE_CONSTANTS[keyword][1], value)
                if parsed is not None:
                    self._ref_consts.setdefault(keyword, parsed)
                    continue
            self._auxdata.setdefault(key, value)

    def _load_reader(
        self,
        reader: TecplotReader,
        zones: ZoneKeys,
        variables: VariableKeys,
        options: _LoadOptions,
    ) -> None:
        """Read the selected zones and variables of an open file."""
        file_names = _unique_names(reader.variables)
        file_zones = reader.zones
        zone_indices = _select(
            zones, [zone.title for zone in file_zones], "zone", all_matches=True
        )
        if not self._zones and not self._var_names:
            self._file_type = reader.file_type
        var_indices, names = self._combine(file_names, variables, options)

        if not self._title:
            self._title = reader.title
        for index, name in zip(var_indices, names, strict=True):
            self._ensure_variable(name)
            aux = reader.get_var_auxdata(index)
            if len(aux):
                _merge_aux(self._var_auxdata(name), aux)
        self._load_aux(
            reader.auxdata,
            dict(zip(var_indices, names, strict=True)),
            len(file_names),
            options.reference,
        )
        for zone in _read_zones(file_zones, zone_indices, var_indices, names):
            self._attach(zone)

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
        for zone in copies:
            self._attach(zone)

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
        are the grid (:attr:`grid`), the reference variables
        (:attr:`reference_variables`) and the reference constants
        (:attr:`reference_constants`), and are written as auxiliary data.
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
        else:
            self._zones.insert(index, zone)
        return zone

    def _release(self, zone: Zone) -> None:
        """Detach *zone*, which keeps a copy of the variable auxiliary data."""
        zone._var_aux = {name: aux.copy() for name, aux in self._var_aux.items() if aux}
        zone._dataset = None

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
        """
        if copy and isinstance(zone, Zone):
            zone = zone.copy(deep=True)
        if index is not None:
            # Inserting at the end is allowed, as for a list
            count = len(self._zones)
            index = count if index == count else _as_index(index, count, "zone")
        return self._attach(zone, index)

    def create_zone(
        self,
        title: str | None = None,
        zone_type: ZoneType | str = ZoneType.ORDERED,
        data: Mapping[str, npt.ArrayLike | Variable | None] | None = None,
        **options: Any,
    ) -> Zone:
        """Create a zone in the dataset, see :class:`~tecio.Zone` for the arguments.

        Args:
            title: Zone title. Defaults to ``"Zone {n}"``, counting from 1.
            zone_type: A :class:`~tecio.ZoneType` or its name. Defaults to ORDERED.
            data: Variables as ``{name: values}``.
            **options: Further arguments of :class:`~tecio.Zone`, such as
                ``node_map``, ``solution_time``, ``strand_id`` and ``aux``.

        Returns:
            The new zone.
        """
        if title is None:
            title = f"Zone {len(self._zones) + 1}"
        return self._attach(Zone(title, zone_type, data, **options))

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
    def variables(self) -> _DatasetVariables:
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

    def add_variable(self, name: str, aux: Mapping[str, Any] | None = None) -> None:
        """Add a variable that is passive in every zone.

        Assign its data zone by zone with ``ds.zones[i][name] = values``. Assigning
        a new name to a zone adds the variable as well.

        Args:
            name: Name of the new variable.
            aux: Variable-level auxiliary data.

        Raises:
            ValueError: If the variable exists already.
        """
        if check_name(name) in self._var_pos:
            raise ValueError(f"Variable {name!r} already exists.")
        self._append_variable(name)
        if aux:
            self._var_auxdata(name).update(aux)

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
        resolved = {
            keyword: None if var is None else self._var_names[self._var_index(var)]
            for keyword, var in variables.items()
        }
        for keyword, name in resolved.items():
            if name is None:
                self._ref_vars.pop(keyword, None)
            else:
                self._ref_vars[keyword] = name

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

    @property
    def grid(self) -> tuple[str, ...]:
        """Names of the grid variables set with :meth:`set_grid`, in X, Y, Z order."""
        return tuple(self._ref_vars[k] for k in GRID_VARIABLES if k in self._ref_vars)

    @property
    def dimension(self) -> int:
        """Number of grid variables set with :meth:`set_grid`, 0 if none."""
        return len(self.grid)

    def set_reference_variable(self, **variables: int | str | None) -> None:
        """Name the variables that hold the quantities Tecplot 360 looks for.

        Each keyword takes a variable name or 0-based index. ``None`` unsets it,
        keywords that are not given keep their variable. They are written as the
        ``Common.*Var`` dataset auxiliary data, as 1-based variable numbers.

        Args:
            **variables: Any of ``u``, ``v``, ``w`` (vector components), ``c``
                (contour variable), ``pressure``, ``temperature``, ``density``,
                ``stagnation_energy``, ``mach_number``, ``specific_heat``,
                ``gas_constant``, ``gamma``, ``viscosity``, ``conductivity``,
                ``turbulent_kinetic_energy``, ``turbulent_dissipation_rate``,
                ``turbulent_frequency``, ``turbulent_viscosity`` and
                ``turbulent_dynamic_viscosity``.

        Raises:
            TypeError: If a keyword is not one of the above. The grid variables are
                set with :meth:`set_grid`.

        Example:
            >>> ds.set_reference_variable(pressure="p", u=3, v=4, w=5)
            >>> ds.reference_variables["u"]
            'U'
        """
        unknown = [k for k in variables if k not in REFERENCE_VARIABLES]
        if unknown:
            hint = ""
            if set(unknown) & set(GRID_VARIABLES):
                hint = " Use set_grid() for x, y and z."
            elif set(unknown) & set(REFERENCE_CONSTANTS):
                hint = " Use set_reference_constant() for constant values."
            raise TypeError(
                f"Unknown reference variables {unknown}.{hint} "
                f"Available: {list(REFERENCE_VARIABLES)}"
            )
        self._set_reference_variables(variables)

    @property
    def reference_variables(self) -> dict[str, str]:
        """Reference variables as ``{keyword: variable name}``.

        Keywords are those of :meth:`set_reference_variable`. Use a name to get the
        data, ``zone[ds.reference_variables["pressure"]]``.
        """
        return {
            k: self._ref_vars[k] for k in REFERENCE_VARIABLES if k in self._ref_vars
        }

    def set_reference_constant(self, **constants: float | bool | str | None) -> None:
        """Set the constants Tecplot 360 looks for, such as the ratio of specific heats.

        ``None`` unsets a constant, keywords that are not given keep their value.
        They are written as the ``Common.*`` dataset auxiliary data.

        Args:
            **constants: Numbers: ``gamma``, ``gas_constant``, ``specific_heat``,
                ``density``, ``viscosity``, ``conductivity``, ``reference_u``,
                ``reference_v``, ``reference_mach_number``, ``angle_of_attack``,
                ``reference_pressure``, ``reference_density``,
                ``reference_temperature``, ``reference_speed_of_sound`` and
                ``axis_value``. Booleans: ``incompressible``, ``axisymmetric`` and
                ``vector_vars_are_velocity``. Strings: ``axis_of_symmetry`` (``"X"``
                or ``"Y"``) and ``transient_zone_visibility``.

        Raises:
            TypeError: If a keyword is not one of the above, or a value is not of
                its type.

        Example:
            >>> ds.set_reference_constant(gamma=1.4, reference_pressure=101325.0)
            >>> ds.reference_constants["gamma"]
            1.4
        """
        unknown = [k for k in constants if k not in REFERENCE_CONSTANTS]
        if unknown:
            hint = ""
            if set(unknown) & set(REFERENCE_VARIABLES):
                hint = " Use set_reference_variable() to name a variable."
            raise TypeError(
                f"Unknown reference constants {unknown}.{hint} "
                f"Available: {list(REFERENCE_CONSTANTS)}"
            )
        resolved = {
            keyword: None
            if value is None
            else _as_constant(keyword, REFERENCE_CONSTANTS[keyword][1], value)
            for keyword, value in constants.items()
        }
        for keyword, value in resolved.items():
            if value is None:
                self._ref_consts.pop(keyword, None)
            else:
                self._ref_consts[keyword] = value

    @property
    def reference_constants(self) -> dict[str, float | bool | str]:
        """Reference constants as ``{keyword: value}``, numbers as ``float``.

        Keywords are those of :meth:`set_reference_constant`.
        """
        return {
            k: self._ref_consts[k] for k in REFERENCE_CONSTANTS if k in self._ref_consts
        }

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
        self, zones: ZoneKeys = None, variables: VariableKeys = None
    ) -> None:
        """Split variable sharing, giving zones their own copy of shared data.

        Args:
            zones: Zones to branch, 0-based indices or titles. Defaults to all.
            variables: Variables to branch, names or 0-based indices. Defaults to
                all.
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
                equal, as a fraction of the largest absolute value of the variable.
                Text files round their values.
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
        for index in self._zone_indices(zones):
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
        for source in sources:
            self._load(source, None, None, options)
        if merge_grids:
            self.merge_grids()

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
    ) -> tuple[list[_ZonePlan], list[Zone]]:
        """Work out what each zone writes itself and what it shares.

        An array is written by the first zone holding it and shared by later zones
        of the same size holding it for the same variable. A zone left without data
        of its own is not written. Face neighbors are written by the zone that
        writes the connectivity, see :meth:`write` for which ones.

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
                source = written.get(key)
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
        **options: Any,
    ) -> None:
        """Write the dataset, or a subset of it, to a Tecplot file.

        The extension selects the format, as for :func:`tecio.open`. Variable and
        connectivity sharing is written for the zones that hold the same arrays. A
        zone with no data of its own among the written variables, every variable
        passive or shared, is skipped with an :class:`~tecio.EmptyZoneWarning`.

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
            **options: Further arguments of the writer, such as ``precision``.

        Raises:
            ValueError: If there is nothing to write: no variables, or no zone with
                data of its own. Also for an unsupported extension.
            NotImplementedError: If the format cannot hold a zone, poly zones in
                SZPLT or FEMIXED zones in PLT and DAT.
            RuntimeError: If the writer does not write a zone as planned.

        Example:
            >>> ds.write(
            ...     "surface.plt", zones=["WingSurface"], variables=["x", "y", "z"]
            ... )
        """
        var_indices = list(dict.fromkeys(self._var_indices(variables)))
        if not var_indices:
            raise ValueError("Cannot write a dataset without variables.")
        selected = [self._zones[i] for i in self._zone_indices(zones)]
        plans, skipped = self._plan_write(selected, var_indices, face_connections)
        for zone in skipped:
            warnings.warn(
                f"Zone {zone._title!r} has no data of its own to write (every "
                "variable is passive or shared), skipping it.",
                EmptyZoneWarning,
                stacklevel=2,
            )
        if not plans:
            raise ValueError(
                "Cannot write a dataset without data: no selected zone has an active "
                "variable of its own."
            )

        names = [self._var_names[i] for i in var_indices]
        dataset_aux: dict[str, str] = dict(self._auxdata) if aux else {}
        if reference:
            # A file numbers its variables from 1
            for keyword, name in self._ref_vars.items():
                if name in names:
                    dataset_aux[_VARIABLE_NAMES[keyword]] = str(names.index(name) + 1)
            for keyword, value in self._ref_consts.items():
                dataset_aux[REFERENCE_CONSTANTS[keyword][0]] = _format_constant(value)
        var_aux: dict[int, dict[str, str]] = {}
        if aux:
            var_aux = {
                position: dict(self._var_aux[name])
                for position, name in enumerate(names)
                if self._var_aux.get(name)
            }
        out_index: dict[object, int] = {}
        for position, plan in enumerate(plans):
            out_index.setdefault(plan.zone._uid, position)

        # Write to a temporary file next to the target and move it in place when
        # complete, so a failed write leaves neither a partial file nor a lost one.
        target = Path(path)
        _validated_ext(target)
        tmp = target.with_name(f".{target.stem}_{uuid.uuid4().hex[:8]}{target.suffix}")
        writer: TecplotWriter | None = None
        try:
            writer = tecio_open(
                tmp,
                "w",
                title=self._title if title is None else title,
                variables=names,
                file_type=self._file_type if file_type is None else file_type,
                **options,
            )
            if dataset_aux:
                writer.add_auxdataset_dict(dataset_aux)
            if var_aux:
                writer.add_auxvar_dict(var_aux)
            for position, plan in enumerate(plans):
                self._write_zone(writer, plan, var_indices, out_index, position, aux)
                if writer.current_zone != position:
                    raise RuntimeError(
                        f"Zone {plan.zone._title!r} was not written as planned."
                    )
            writer.close()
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
    ) -> None:
        """Write one zone as planned, *position* is its index in the file."""
        zone = plan.zone
        variables = [zone._vars[var_indices[i]] for i in plan.own]
        data = [var._values for var in variables if var._values is not None]
        common: dict[str, Any] = {
            "title": zone._title,
            "value_locations": [var._location for var in variables],
            "passive_vars": plan.passive,
            "var_sharing": plan.sharing,
            "solution_time": zone._solution_time,
            "strand_id": zone._strand_id,
            "aux": (dict(zone._auxdata) or None) if aux else None,
        }
        conn = zone._conn
        shared = plan.con_sharing
        if conn is None:
            # The writer needs arrays of one zone to have the same number of dimensions
            data = [a if a.ndim == 3 else a.reshape(_pad3(a.shape)) for a in data]
            writer.write_ordered_zone(data=data, **common)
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
