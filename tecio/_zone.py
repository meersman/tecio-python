"""In-memory zone of a :class:`~tecio.Dataset`.

A :class:`Zone` is the mutable counterpart of :class:`~tecio.TecplotZoneReader` and
covers every topology in one class: ORDERED, the classic finite-element types
(FELINESEG to FEBRICK), FEMIXED, and the face-based FEPOLYGON and FEPOLYHEDRON. It
exposes the reader properties of its topology (``dimensions``, ``node_map``,
``node_maps``, ``face_nodes``, ...), a property that does not apply to the zone type
raises :exc:`AttributeError`, so code written against a reader also works here.

Parent-child relationships::

    zone.dataset  # Dataset | None
    zone.variables  # VariableList of Variable
    zone.variables["p"].zone  # the zone again

A zone is self-contained. It can be built on its own, added to a dataset, removed from
it, and added to another one. A dataset keeps the variables of all its zones in step:
a variable created in one zone is created passive in every other zone.

Data access::

    zone["p"]  # Located array, or PassiveVariable without data
    zone.get_array("p")  # the stored ndarray, None if passive
    zone["p"] = p  # create or replace, value location inferred from the shape
    zone["p"] = 0.0  # a constant fills the zone, nodal unless it exists as cells
    zone.add_variable("c", c, location="cell")  # state the value location
    zone.set_passive("p")  # the only way to make a variable passive
    zone["x"] = other["x"]  # share the array of another zone

Sharing:
    Zones share variable data, and connectivity, by holding the same array objects.
    Sharing is found from the arrays when the dataset is written, so removing,
    reordering, or combining zones needs no bookkeeping. See
    :meth:`Zone.share_variables`, :meth:`Zone.share_connectivity`,
    :meth:`Zone.branch_sharing`, and :meth:`Zone.branch_connectivity`. Setting a
    variable equal to something always gives this zone its own data, with a
    :class:`~tecio.SharingWarning` if it was shared. ``zone["x"] *= 2`` on a zone that
    shares ``x`` is ``zone["x"] = zone["x"] * 2``. Changing the zone that owns shared
    data in place changes it for every zone sharing it, and warns.

Ordered zone arrays have the natural dimensionality of the zone: the axes of
``dimensions`` with more than one node, ``(4, 3)`` for ``(4, 3, 1)`` and ``(4,)`` for
a line. Cell-centered arrays have the cell counts of those axes, ``(I-1, J-1, K-1)``
floored at 1. An array is accepted in that shape, in the padded ``(I, J, K)`` shape,
or flat, which is read in Fortran order. A zone is initialized once its dimensions
are known, from ``dimensions`` or the first nodal array. Until then it holds
constants, cell-centered and passive variables as given, and its arrays cannot be
read or written.
"""

from __future__ import annotations

import math
import operator
import warnings
import weakref
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast, overload

import numpy as np
import numpy.typing as npt

from ._auxdata import AuxData
from ._constants import (
    DataType,
    FaceNeighborMode,
    FeCellShape,
    FileType,
    ValueLocation,
    ZoneType,
)
from ._containers import VariableList, select_variable_arrays
from ._criteria import CellRule
from ._elements import _FACE_NODES, CELL_SHAPE_DIMENSION, cell_face_neighbors
from ._located import (
    Located,
    PassiveVariable,
    SharedArray,
    SharingWarning,
    guard_array,
)
from ._nondim import carry_state
from ._reader import _NODES_PER_ELEM, reshape_face_connections
from ._reference import (
    ZONE_PROPERTIES,
    ZONE_PROPERTY_AUX,
    ReferenceValue,
    ReferenceWarning,
    ZoneReference,
    boundary_condition,
    coerce_value,
    parse_value,
)
from ._subset import Condition, fe_to_ordered, ordered_to_fe, where_zone
from ._utils import public_dir
from ._validate import check_format, check_precision, file_precision, finish
from ._variable import (
    NONE_MESSAGE,
    Sharing,
    Variable,
    as_value_location,
    as_values,
    check_name,
)
from ._varmeta import LABEL_KEY
from ._vectors import Tensor, Vector
from ._writer import _as_cell_shape, _check_section_node_map, count_face_connections

if TYPE_CHECKING:
    from ._dataset import Dataset
    from .plotting import PlotAccessor

__all__ = ["Zone"]

CLASSIC_FE_TYPES: frozenset[ZoneType] = frozenset(_NODES_PER_ELEM)
POLY_TYPES: frozenset[ZoneType] = frozenset({
    ZoneType.FEPOLYGON,
    ZoneType.FEPOLYHEDRON,
})
GLOBAL_MODES: frozenset[FaceNeighborMode] = frozenset({
    FaceNeighborMode.GLOBAL_ONE_TO_ONE,
    FaceNeighborMode.GLOBAL_ONE_TO_MANY,
})

# Spatial dimension of the cells of each finite-element zone type with a fixed one.
_CELL_DIMENSION: dict[ZoneType, int] = {
    ZoneType.FELINESEG: 1,
    ZoneType.FETRIANGLE: 2,
    ZoneType.FEQUADRILATERAL: 2,
    ZoneType.FETETRAHEDRON: 3,
    ZoneType.FEBRICK: 3,
    ZoneType.FEPOLYGON: 2,
    ZoneType.FEPOLYHEDRON: 3,
}

# Constructor arguments that apply to each kind of zone.
_ORDERED_ARGS: frozenset[str] = frozenset({"dimensions"})
_CLASSIC_ARGS: frozenset[str] = frozenset({
    "node_map",
    "num_nodes",
    "num_elements",
    "face_neighbors",
    "face_neighbor_mode",
})
_MIXED_ARGS: frozenset[str] = frozenset({
    "cell_shapes",
    "node_maps",
    "num_nodes",
    "num_elements",
})
_POLY_ARGS: frozenset[str] = frozenset({
    "num_nodes",
    "num_elements",
    "num_faces",
    "face_nodes",
    "face_node_counts",
    "face_left_elements",
    "face_right_elements",
    "boundary_connection_counts",
    "boundary_connection_elements",
    "boundary_connection_zones",
})

# Positions of the zones that cross-zone connectivity was defined against, each the
# identity token of a zone, or None for a zone that was not loaded.
ZoneFrame = tuple[object | None, ...]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


# The largest strand ID files hold, a signed 32-bit integer
MAX_STRAND = 2**31 - 1


def _strand(strand_id: int) -> int:
    """Return *strand_id* as an int, checked to be one files hold.

    Raises:
        TypeError: If it is not an integer, such as a float.
        ValueError: If it is not 0 to :data:`MAX_STRAND`.
    """
    try:
        value = operator.index(strand_id)
    except TypeError:
        raise TypeError(
            f"strand_id must be an integer, got {type(strand_id).__name__} "
            f"{strand_id!r}"
        ) from None
    if not 0 <= value <= MAX_STRAND:
        raise ValueError(f"strand_id must be 0 to {MAX_STRAND}, got {value}")
    return value


def _free_strand(used: Collection[int]) -> int:
    """Return a strand ID none of *used* is: past the largest, or else the least.

    Raises:
        ValueError: If every strand ID is used.
    """
    top = max(used, default=0)
    if top < MAX_STRAND:
        return top + 1
    taken = set(used)
    for strand_id in range(1, MAX_STRAND + 1):
        if strand_id not in taken:
            return strand_id
    raise ValueError("Every strand ID is in use.")


def _pad3(shape: tuple[int, ...]) -> tuple[int, int, int]:
    """Return *shape* padded with trailing ones to three dimensions."""
    padded = shape + (1,) * (3 - len(shape))
    return (padded[0], padded[1], padded[2])


def _cell_dims(dims: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return the cell-centered dimensions of nodal *dims*."""
    return (max(dims[0] - 1, 1), max(dims[1] - 1, 1), max(dims[2] - 1, 1))


def _active_axes(dims: tuple[int, int, int]) -> tuple[int, ...]:
    """Return the axes of nodal *dims* with more than one node, at least the first."""
    return tuple(axis for axis, n in enumerate(dims) if n > 1) or (0,)


def _natural(dims: tuple[int, int, int]) -> tuple[int, ...]:
    """Return the entries of *dims* on its active axes, which are nodal ones."""
    return tuple(dims[axis] for axis in _active_axes(dims))


def _match(
    arr: npt.NDArray[Any], canonical: tuple[int, ...], padded: tuple[int, ...] | None
) -> npt.NDArray[Any] | None:
    """Return *arr* in the *canonical* shape, ``None`` if it has no such form.

    An array of that shape is returned as is. One that equals the *padded*
    three-dimensional shape once trailing ones are added is a view, and a flat
    array of the right size is read in Fortran order.
    """
    if arr.shape == canonical:
        return arr
    if padded is None:
        return None
    if arr.ndim <= 3 and _pad3(arr.shape) == padded:
        return arr.reshape(canonical)
    if arr.ndim == 1 and arr.size == math.prod(canonical):
        return arr.reshape(canonical, order="F")
    return None


def _span(
    arrays: Sequence[tuple[str, npt.NDArray[Any]]], label: str
) -> tuple[int, int, int]:
    """Return the dimensions of the nodal *arrays*, which must all agree.

    Arrays of more than one dimension give theirs, padded. A flat array is a line,
    and gives its size when no other array gives the shape.

    Raises:
        ValueError: If the arrays give different dimensions.
    """
    shaped: dict[tuple[int, int, int], str] = {}
    flat: dict[int, str] = {}
    for name, arr in arrays:
        if arr.ndim == 1:
            flat.setdefault(arr.size, name)
        else:
            shaped.setdefault(_pad3(arr.shape), name)
    if len(shaped) > 1 or (not shaped and len(flat) > 1):
        found = {f"{name!r}: {key}" for key, name in (shaped or flat).items()}
        raise ValueError(
            f"{label} do not have the same dimensions ({', '.join(found)})."
        )
    if shaped:
        return next(iter(shaped))
    return (next(iter(flat)), 1, 1)


def _fit_all(
    arrays: Sequence[tuple[str, npt.NDArray[Any]]], dims: tuple[int, int, int]
) -> bool:
    """Return whether every array fits ordered *dims* as nodal or cell centered."""
    axes = _active_axes(dims)
    for _, arr in arrays:
        for form in (dims, _cell_dims(dims)):
            if _match(arr, tuple(form[a] for a in axes), form) is not None:
                break
        else:
            return False
    return True


# Zone types the writers of a format refuse
_UNSUPPORTED_ZONES: dict[str, frozenset[ZoneType]] = {
    "szplt": frozenset({ZoneType.FEPOLYGON, ZoneType.FEPOLYHEDRON}),
    "plt": frozenset({ZoneType.FEMIXED}),
    "dat": frozenset({ZoneType.FEMIXED}),
}


@dataclass(frozen=True, slots=True)
class _Pick:
    """What an index selects along one axis of an ordered zone.

    Attributes:
        nodes: The selected node indices.
        cells: The cells they hold values for, one fewer than the nodes unless a
            single node is selected, where it is the cell next to it.
        drop: The axis goes, it was selected by an integer.
    """

    nodes: range
    cells: range
    drop: bool

    def index(self, nodal: bool) -> slice:
        """Return the slice of the nodal or the cell-centered axis."""
        picked = self.nodes if nodal else self.cells
        stop = picked.stop if picked.stop >= 0 else None
        return slice(picked.start, stop, picked.step)


def _pick(axis: str, size: int, key: int | slice, squeeze: bool) -> _Pick:
    """Return what *key* selects along an axis of *size* nodes.

    A slice selects nodes, and the cells between them: the cell above each selected
    node but the last (below it going down). A single node selects the cell above
    it, the last node the cell below it.

    Raises:
        IndexError: If an integer is out of range.
        ValueError: If a slice selects nothing.
        TypeError: If *key* is not an integer or a slice.
    """
    if isinstance(key, (bool, np.bool_)) or not isinstance(
        key, (int, np.integer, slice)
    ):
        raise TypeError(
            f"The index of axis {axis!r} must be an integer or a slice, got {key!r}"
        )
    cell = max(size - 2, 0)
    if isinstance(key, slice):
        nodes = range(size)[key]
        if not nodes:
            raise ValueError(f"The slice {key} selects no nodes of axis {axis!r}.")
        if len(nodes) == 1:
            return _Pick(
                nodes, range(min(nodes[0], cell), min(nodes[0], cell) + 1), False
            )
        cells = nodes[:-1] if nodes.step > 0 else nodes[1:]
        return _Pick(nodes, cells, False)
    index = int(key) + size if key < 0 else int(key)
    if not 0 <= index < size:
        raise IndexError(
            f"Index {key} is out of range for axis {axis!r} of size {size}."
        )
    at = min(index, cell)
    return _Pick(range(index, index + 1), range(at, at + 1), squeeze)


@dataclass
class _Plan:
    """Arrays checked against a zone, ready to store with :meth:`Zone._commit`.

    *dims* are the dimensions an uninitialized ordered zone gets, ``None`` otherwise.
    """

    dims: tuple[int, int, int] | None
    values: dict[str, tuple[npt.NDArray[Any], ValueLocation]]


def _same_array(a: npt.NDArray[Any] | None, b: npt.NDArray[Any] | None) -> bool:
    """Return whether two optional arrays are the same object or hold equal values."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    return a.shape == b.shape and bool(np.array_equal(a, b))


def _copy_array(arr: npt.NDArray[Any] | None) -> npt.NDArray[Any] | None:
    return None if arr is None else arr.copy()


def _is_passive_value(values: object) -> bool:
    """Return whether *values* stands for a variable without data."""
    return isinstance(values, PassiveVariable) or (
        isinstance(values, Variable) and values._values is None
    )


@dataclass(frozen=True)
class _Item:
    """An array on its way into a zone, with what is known about where it came from.

    *dims* are the dimensions of the ordered zone that holds the array when it is
    shared from there, they must be the dimensions of the zone that receives it.
    """

    array: Any
    location: ValueLocation | None = None
    dims: tuple[int, int, int] | None = None


def _unwrap(values: Any) -> _Item:
    """Return the array behind assigned *values*, its location and source, if known.

    A variable or a located array that views a whole stored array gives that array,
    so assigning it to another zone shares the data. Reading a variable checks that
    its zone is initialized.

    Raises:
        RuntimeError: If *values* is a variable of a zone that is not initialized.
    """
    if isinstance(values, Variable):
        zone = values.zone
        return _Item(
            values.values,
            values.value_location,
            None if zone is None else zone._dims,
        )
    if isinstance(values, Located):
        stored = values._stored
        if stored is None:
            return _Item(values.view(np.ndarray), values._loc)
        ref = values._zone
        zone = None if ref is None else ref()
        return _Item(stored, values._loc, None if zone is None else zone._dims)
    return _Item(values)


def _index_array(value: npt.ArrayLike, name: str) -> npt.NDArray[np.integer]:
    """Return *value* as a flat integer array, the same object when already flat.

    Raises:
        ValueError: If *value* is not an integer array.
    """
    arr = np.asarray(value)
    if arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer array, got dtype {arr.dtype}.")
    return arr if arr.ndim == 1 else arr.ravel()


def as_zone_type(zone_type: ZoneType | str) -> ZoneType:
    """Return *zone_type* as a :class:`~tecio.ZoneType`, from a member or name.

    Raises:
        ValueError: If *zone_type* is not a member or name of the enum.
    """
    if isinstance(zone_type, ZoneType):
        return zone_type
    try:
        return ZoneType[str(zone_type).upper()]
    except KeyError:
        raise ValueError(f"Unknown zone type {zone_type!r}.") from None


def uid_index(zones: Iterable[Zone]) -> dict[object, int]:
    """Return the position of each zone by identity token, the first one wins."""
    index: dict[object, int] = {}
    for i, zone in enumerate(zones):
        index.setdefault(zone._uid, i)
    return index


def apply_zone_lookup(
    lookup: npt.NDArray[np.int64], zones: npt.NDArray[np.integer]
) -> npt.NDArray[np.int64]:
    """Return ``lookup[zones]``, with -1 for a zone outside *lookup*."""
    out = np.full(zones.shape, -1, dtype=np.int64)
    valid = (zones >= 0) & (zones < lookup.size)
    out[valid] = lookup[zones[valid]]
    return out


def remap_face_neighbor_zones(
    flat: npt.NDArray[np.integer],
    mode: FaceNeighborMode,
    lookup: npt.NDArray[np.int64],
) -> npt.NDArray[np.integer]:
    """Renumber the zones that global face-neighbor connections refer to.

    Args:
        flat: Flat 0-based connections of a global face-neighbor mode.
        mode: GLOBAL_ONE_TO_ONE or GLOBAL_ONE_TO_MANY.
        lookup: New index of each zone, -1 to drop the connections to it.

    Returns:
        A new flat array. A record left with no neighbor is dropped.
    """
    if mode is FaceNeighborMode.GLOBAL_ONE_TO_ONE:
        rows = flat.reshape(-1, 4)
        zones = apply_zone_lookup(lookup, rows[:, 2])
        keep = zones >= 0
        out = rows[keep].copy()
        out[:, 2] = zones[keep]
        return out.ravel()

    # Records are (cell, face, obscured, n) followed by n (zone, cell) pairs.
    parts: list[npt.NDArray[np.integer]] = []
    i = 0
    while i < flat.size:
        end = i + 4 + 2 * int(flat[i + 3])
        pairs = flat[i + 4 : end].reshape(-1, 2)
        zones = apply_zone_lookup(lookup, pairs[:, 0])
        keep = zones >= 0
        if keep.any():
            header = flat[i : i + 4].copy()
            header[3] = int(keep.sum())
            kept = pairs[keep].copy()
            kept[:, 0] = zones[keep]
            parts += [header, kept.ravel()]
        i = end
    return np.concatenate(parts) if parts else flat[:0].copy()


# --------------------------------------------------------------------------------------
# Connectivity
# --------------------------------------------------------------------------------------


@dataclass(slots=True, eq=False)
class NodeMap:
    """Connectivity of a classic finite-element zone.

    ``resolved`` marks face neighbors that were worked out from the node map. They
    add nothing to the node map, so they do not count when connectivity is compared.
    """

    node_map: npt.NDArray[np.integer]
    num_nodes: int
    face_neighbors: npt.NDArray[np.integer] | None = None
    face_neighbor_mode: FaceNeighborMode | None = None
    zone_frame: ZoneFrame | None = None
    resolved: bool = False

    @property
    def num_elements(self) -> int:
        """Number of cells."""
        return int(self.node_map.shape[0])

    @property
    def shareable(self) -> bool:
        """Whether a file can share this connectivity between zones."""
        return self.face_neighbor_mode not in GLOBAL_MODES

    @property
    def given_neighbors(self) -> npt.NDArray[np.integer] | None:
        """Face neighbors that were read from a file or set, not resolved."""
        return None if self.resolved else self.face_neighbors

    def key(self) -> tuple[Any, ...]:
        """Return the identity of the arrays, equal for zones sharing them."""
        if self.resolved:
            return (id(self.node_map), id(None), None)
        return (id(self.node_map), id(self.face_neighbors), self.face_neighbor_mode)

    def copy(self) -> NodeMap:
        """Return a copy that owns its arrays."""
        return NodeMap(
            self.node_map.copy(),
            self.num_nodes,
            _copy_array(self.face_neighbors),
            self.face_neighbor_mode,
            self.zone_frame,
            self.resolved,
        )

    def same_as(self, other: object) -> bool:
        """Return whether *other* describes the same cells and can share them."""
        if not isinstance(other, NodeMap) or not self.shareable:
            return False
        given, other_given = self.given_neighbors, other.given_neighbors
        return (
            self.num_nodes == other.num_nodes
            and (given is None) == (other_given is None)
            and (given is None or self.face_neighbor_mode is other.face_neighbor_mode)
            and _same_array(self.node_map, other.node_map)
            and _same_array(given, other_given)
        )


@dataclass(slots=True, eq=False)
class SectionMaps:
    """Connectivity of a FEMIXED zone, one node map per section."""

    section_shapes: tuple[FeCellShape, ...]
    node_maps: tuple[npt.NDArray[np.integer], ...]
    num_nodes: int

    @property
    def num_elements(self) -> int:
        """Number of cells over all sections."""
        return sum(int(node_map.shape[0]) for node_map in self.node_maps)

    @property
    def shareable(self) -> bool:
        """Whether a file can share this connectivity between zones."""
        return True

    def key(self) -> tuple[Any, ...]:
        """Return the identity of the arrays, equal for zones sharing them."""
        return (self.section_shapes, *(id(node_map) for node_map in self.node_maps))

    def copy(self) -> SectionMaps:
        """Return a copy that owns its arrays."""
        return SectionMaps(
            self.section_shapes,
            tuple(node_map.copy() for node_map in self.node_maps),
            self.num_nodes,
        )

    def same_as(self, other: object) -> bool:
        """Return whether *other* describes the same cells."""
        return (
            isinstance(other, SectionMaps)
            and self.num_nodes == other.num_nodes
            and self.section_shapes == other.section_shapes
            and all(
                _same_array(a, b)
                for a, b in zip(self.node_maps, other.node_maps, strict=True)
            )
        )


@dataclass(slots=True, eq=False)
class FaceMap:
    """Connectivity of a FEPOLYGON or FEPOLYHEDRON zone.

    ``face_node_counts`` is ``None`` for a polygon, whose faces all have 2 nodes. The
    boundary connection arrays are ``None`` for a zone without boundary faces.
    """

    face_nodes: npt.NDArray[np.integer]
    face_node_counts: npt.NDArray[np.integer] | None
    face_left_elements: npt.NDArray[np.integer]
    face_right_elements: npt.NDArray[np.integer]
    num_nodes: int
    num_elements: int
    boundary_connection_counts: npt.NDArray[np.integer] | None = None
    boundary_connection_elements: npt.NDArray[np.integer] | None = None
    boundary_connection_zones: npt.NDArray[np.integer] | None = None
    zone_frame: ZoneFrame | None = None

    @property
    def num_faces(self) -> int:
        """Number of faces."""
        return int(self.face_left_elements.size)

    @property
    def num_boundary_faces(self) -> int:
        """Number of boundary faces."""
        counts = self.boundary_connection_counts
        return 0 if counts is None else int(counts.size)

    @property
    def shareable(self) -> bool:
        """Whether a file can share this connectivity between zones."""
        return self.num_boundary_faces == 0

    def _arrays(self) -> tuple[npt.NDArray[np.integer] | None, ...]:
        return (
            self.face_nodes,
            self.face_node_counts,
            self.face_left_elements,
            self.face_right_elements,
            self.boundary_connection_counts,
            self.boundary_connection_elements,
            self.boundary_connection_zones,
        )

    def key(self) -> tuple[Any, ...]:
        """Return the identity of the arrays, equal for zones sharing them."""
        return tuple(id(arr) for arr in self._arrays())

    def copy(self) -> FaceMap:
        """Return a copy that owns its arrays."""
        return FaceMap(
            self.face_nodes.copy(),
            _copy_array(self.face_node_counts),
            self.face_left_elements.copy(),
            self.face_right_elements.copy(),
            self.num_nodes,
            self.num_elements,
            _copy_array(self.boundary_connection_counts),
            _copy_array(self.boundary_connection_elements),
            _copy_array(self.boundary_connection_zones),
            self.zone_frame,
        )

    def same_as(self, other: object) -> bool:
        """Return whether *other* describes the same cells and can share them."""
        return (
            isinstance(other, FaceMap)
            and self.shareable
            and other.shareable
            and self.num_nodes == other.num_nodes
            and self.num_elements == other.num_elements
            and all(
                _same_array(a, b)
                for a, b in zip(self._arrays(), other._arrays(), strict=True)
            )
        )


Connectivity = NodeMap | SectionMaps | FaceMap


def _as_face_neighbors(
    face_neighbors: npt.ArrayLike | None, mode: FaceNeighborMode | None
) -> tuple[npt.NDArray[np.integer] | None, FaceNeighborMode | None]:
    """Return validated flat face-neighbor connections and their mode.

    Raises:
        ValueError: If a mode is given without connections, or the connections are
            malformed.
    """
    if face_neighbors is None:
        if mode is not None:
            raise ValueError("face_neighbor_mode was given without face_neighbors.")
        return None, None
    flat = _index_array(face_neighbors, "face_neighbors")
    mode = mode or FaceNeighborMode.LOCAL_ONE_TO_ONE
    count_face_connections(flat, mode)
    return flat, mode


@dataclass(frozen=True, slots=True)
class _Sizes:
    """The sizes of a finite-element zone whose connectivity is not assigned yet.

    They fix the shape of every array of the zone, and the connectivity assigned
    later must agree with them. ``num_faces`` is only used by poly zones.
    """

    num_nodes: int
    num_elements: int
    num_faces: int | None = None


def _as_sizes(
    zone_type: ZoneType,
    num_nodes: int | None,
    num_elements: int | None,
    num_faces: int | None = None,
) -> _Sizes:
    """Return the sizes of a zone declared by counts, without connectivity.

    Raises:
        ValueError: If a count is missing or not positive.
    """
    needed = {"num_nodes": num_nodes, "num_elements": num_elements}
    if zone_type in POLY_TYPES:
        needed["num_faces"] = num_faces
    missing = [name for name, value in needed.items() if value is None]
    if missing:
        if zone_type in CLASSIC_FE_TYPES:
            given = "a node_map"
        elif zone_type is ZoneType.FEMIXED:
            given = "cell_shapes and node_maps"
        else:
            given = "face_nodes, face_left_elements and face_right_elements"
        raise ValueError(
            f"A {zone_type.name} zone needs {given}, or the counts "
            f"{', '.join(needed)} to assign them later. Missing: {', '.join(missing)}."
        )
    counts = {name: int(value) for name, value in needed.items() if value is not None}
    bad = [f"{name}={value}" for name, value in counts.items() if value < 1]
    if bad:
        raise ValueError(f"Counts must be positive, got {', '.join(bad)}.")
    return _Sizes(counts["num_nodes"], counts["num_elements"], counts.get("num_faces"))


def _as_node_map(
    zone_type: ZoneType,
    node_map: npt.ArrayLike | None,
    num_nodes: int | None,
    face_neighbors: npt.ArrayLike | None,
    face_neighbor_mode: FaceNeighborMode | None,
    num_elements: int | None = None,
) -> NodeMap:
    """Return the validated connectivity of a classic finite-element zone.

    Raises:
        ValueError: If the node map is missing or malformed, or disagrees with the
            counts.
    """
    if node_map is None:
        raise ValueError(f"A {zone_type.name} zone needs a node_map.")
    nodes_per_cell = _NODES_PER_ELEM[zone_type]
    arr = np.asarray(node_map)
    if arr.dtype.kind not in "iu":
        raise ValueError(f"node_map must hold integers, got dtype {arr.dtype}.")
    if arr.ndim == 1 and arr.size % nodes_per_cell == 0:
        arr = arr.reshape(-1, nodes_per_cell)
    if arr.ndim != 2 or arr.shape[1] != nodes_per_cell or arr.shape[0] == 0:
        raise ValueError(
            f"A {zone_type.name} node_map must have shape (num_cells, "
            f"{nodes_per_cell}), got {arr.shape}."
        )
    if int(arr.min()) < 0:
        raise ValueError("node_map must hold 0-based node indices (no negatives).")
    top = int(arr.max()) + 1
    if num_nodes is not None and num_nodes < top:
        raise ValueError(f"node_map references node {top - 1}, past {num_nodes} nodes.")
    if num_elements is not None and num_elements != arr.shape[0]:
        raise ValueError(
            f"node_map has {arr.shape[0]} cells, num_elements is {num_elements}."
        )
    flat, mode = _as_face_neighbors(face_neighbors, face_neighbor_mode)
    return NodeMap(arr, top if num_nodes is None else int(num_nodes), flat, mode)


def _as_section_maps(
    cell_shapes: Sequence[FeCellShape | int | str] | None,
    node_maps: Sequence[npt.ArrayLike] | None,
    num_nodes: int | None,
    num_elements: int | None = None,
) -> SectionMaps:
    """Return the validated connectivity of a FEMIXED zone.

    Raises:
        ValueError: If the sections are missing, malformed, of mixed dimension, or
            disagree with the counts.
    """
    if cell_shapes is None or node_maps is None or len(cell_shapes) != len(node_maps):
        raise ValueError(
            "A FEMIXED zone needs cell_shapes and node_maps, one of each per section."
        )
    shapes = tuple(_as_cell_shape(shape) for shape in cell_shapes)
    if not 1 <= len(shapes) <= 16:
        raise ValueError(f"A FEMIXED zone needs 1 to 16 sections, got {len(shapes)}.")
    if len({CELL_SHAPE_DIMENSION[shape] for shape in shapes}) > 1:
        raise ValueError(
            "All sections of a FEMIXED zone must have the same spatial dimension."
        )
    maps = tuple(
        _check_section_node_map(node_map, shape, i)
        for i, (node_map, shape) in enumerate(zip(node_maps, shapes, strict=True))
    )
    if not any(node_map.size for node_map in maps):
        raise ValueError("A FEMIXED zone needs at least one cell.")
    top = max(int(node_map.max()) for node_map in maps if node_map.size) + 1
    if num_nodes is not None and num_nodes < top:
        raise ValueError(f"node_maps reference node {top - 1}, past {num_nodes} nodes.")
    total = sum(int(node_map.shape[0]) for node_map in maps)
    if num_elements is not None and num_elements != total:
        raise ValueError(
            f"The sections have {total} cells, num_elements is {num_elements}."
        )
    return SectionMaps(shapes, maps, top if num_nodes is None else int(num_nodes))


def _as_face_map(
    zone_type: ZoneType,
    num_nodes: int | None,
    face_nodes: npt.ArrayLike | None,
    face_node_counts: npt.ArrayLike | None,
    face_left_elements: npt.ArrayLike | None,
    face_right_elements: npt.ArrayLike | None,
    boundary_connection_counts: npt.ArrayLike | None,
    boundary_connection_elements: npt.ArrayLike | None,
    boundary_connection_zones: npt.ArrayLike | None,
    num_elements: int | None = None,
    num_faces: int | None = None,
) -> FaceMap:
    """Return the connectivity of a poly zone, checked as far as its sizes need.

    The face map is validated in full when the zone is written.

    Raises:
        ValueError: If the face map is incomplete or inconsistent, or disagrees with
            the counts.
    """
    if face_nodes is None or face_left_elements is None or face_right_elements is None:
        raise ValueError(
            f"A {zone_type.name} zone needs face_nodes, face_left_elements and "
            "face_right_elements."
        )
    nodes = _index_array(face_nodes, "face_nodes")
    left = _index_array(face_left_elements, "face_left_elements")
    right = _index_array(face_right_elements, "face_right_elements")
    if left.size == 0 or left.size != right.size or nodes.size == 0:
        raise ValueError(
            "face_left_elements and face_right_elements need one entry per face, and "
            "a poly zone at least one face."
        )
    counts = None
    if zone_type is ZoneType.FEPOLYHEDRON:
        if face_node_counts is None:
            raise ValueError("face_node_counts is required for FEPOLYHEDRON zones.")
        counts = _index_array(face_node_counts, "face_node_counts")
    top_element = max(int(np.max(left)), int(np.max(right))) + 1
    if top_element < 1:
        raise ValueError("No face references an element.")
    if num_faces is not None and num_faces != left.size:
        raise ValueError(f"The zone has {left.size} faces, num_faces is {num_faces}.")
    if num_elements is not None and num_elements < top_element:
        raise ValueError(
            f"The faces reference element {top_element - 1}, past {num_elements} cells."
        )
    num_elements = top_element if num_elements is None else int(num_elements)
    top = int(np.max(nodes)) + 1
    if num_nodes is not None and num_nodes < top:
        raise ValueError(f"face_nodes references node {top - 1}, past {num_nodes}.")

    bcounts = belements = bzones = None
    if (
        boundary_connection_counts is not None
        and boundary_connection_elements is not None
        and boundary_connection_zones is not None
    ):
        bcounts = _index_array(boundary_connection_counts, "boundary_connection_counts")
        if bcounts.size:
            belements = _index_array(
                boundary_connection_elements, "boundary_connection_elements"
            )
            bzones = _index_array(
                boundary_connection_zones, "boundary_connection_zones"
            )
        else:
            bcounts = None
    elif (
        boundary_connection_counts is not None
        or boundary_connection_elements is not None
        or boundary_connection_zones is not None
    ):
        raise ValueError(
            "boundary_connection_counts, boundary_connection_elements and "
            "boundary_connection_zones must be given together."
        )
    return FaceMap(
        nodes,
        counts,
        left,
        right,
        top if num_nodes is None else int(num_nodes),
        num_elements,
        bcounts,
        belements,
        bzones,
    )


# ======================================================================================
# Zone
# ======================================================================================


# Zone titles named in a message about shared data
_TITLES = 5


def _sharing_note(var: Variable, role: str) -> str:
    """Return what to say about changing the shared data of *var* in place."""
    name = var._name
    members = var._sharing_zones()
    if role == "source":
        titles = ", ".join(repr(z._title) for z in members[:_TITLES])
        if len(members) > _TITLES:
            titles += f" and {len(members) - _TITLES} more"
        return (
            f"Variable {name!r} is shared by zones {titles}. An in-place change "
            f"applies to all of them, call branch_sharing({name!r}) first to change "
            "the zones individually."
        )
    zone = var.zone
    title = None if zone is None else zone._title
    source = members[0]._title if members else "?"
    return (
        f"Variable {name!r} of zone {title!r} shares its data with zone {source!r}, "
        f"so it cannot be changed in place. Assign a new array, zone[{name!r}] = ..., "
        f"or call branch_sharing({name!r}) first."
    )


class Zone:
    """One zone held in memory: metadata, variables, and connectivity.

    The connectivity arguments follow the ``write_*_zone`` methods of
    :class:`~tecio.TecplotWriter` and depend on *zone_type*. All indices are 0-based.

    Args:
        title: Zone title.
        zone_type: A :class:`~tecio.ZoneType` or its name. Defaults to ORDERED.
        data: Variables as ``{name: values}``. ``zone[name]`` of a passive variable
            gives a variable with no data, use that to create a passive variable.
        locations: ``{name: location}`` for variables whose location cannot be
            inferred from their shape.
        dimensions: Nodal ``(I[, J[, K]])`` of an ORDERED zone. If omitted, the nodal
            arrays of *data* set them, or the zone stays uninitialized.
        node_map: ``(num_cells, nodes_per_cell)`` connectivity of a classic FE zone.
        num_nodes: Node count of an FE zone, inferred from its connectivity if
            omitted. Without connectivity, the counts *num_nodes*, *num_elements*
            (and *num_faces* for a poly zone) define the zone, and the connectivity
            is assigned later.
        num_elements: Cell count of an FE zone, checked against its connectivity.
        num_faces: Face count of a poly zone, checked against its faces.
        face_neighbors: Flat face-neighbor connections of a classic FE zone.
        face_neighbor_mode: Mode of *face_neighbors*, LOCAL_ONE_TO_ONE if omitted.
        cell_shapes: Cell shape of each section of a FEMIXED zone.
        node_maps: Connectivity of each section of a FEMIXED zone.
        face_nodes: Flat node indices of all faces of a poly zone.
        face_node_counts: Nodes per face, required for FEPOLYHEDRON.
        face_left_elements: Element left of each face of a poly zone.
        face_right_elements: Element right of each face of a poly zone.
        boundary_connection_counts: Connections per boundary face of a poly zone.
        boundary_connection_elements: Flat neighbor elements of the boundary faces.
        boundary_connection_zones: Flat zone index of each neighbor element, a
            position in the dataset when it is written.
        solution_time: Solution time, 0.0 for static data.
        strand_id: Strand ID, 0 for static data.
        aux: Zone-level auxiliary data.

    Example:
        >>> x, y = np.meshgrid(
        ...     np.linspace(0, 1, 5), np.linspace(0, 1, 4), indexing="ij"
        ... )
        >>> zone = Zone("plate", data={"x": x, "y": y})
        >>> zone.dimensions
        (5, 4, 1)
        >>> zone["p"] = x * y
    """

    __slots__ = (
        "_uid",
        "_title",
        "_zone_type",
        "_solution_time",
        "_strand_id",
        "_auxdata",
        "_ref_props",
        "_vars",
        "_varlist",
        "_var_aux",
        "_dataset",
        "_dims",
        "_conn",
        "_sizes",
        "__weakref__",
    )

    def __init__(
        self,
        title: str = "",
        zone_type: ZoneType | str = ZoneType.ORDERED,
        data: Mapping[str, npt.ArrayLike | Variable | PassiveVariable | None]
        | None = None,
        *,
        locations: Mapping[str, ValueLocation | str] | None = None,
        dimensions: Sequence[int] | None = None,
        node_map: npt.ArrayLike | None = None,
        num_nodes: int | None = None,
        num_elements: int | None = None,
        num_faces: int | None = None,
        face_neighbors: npt.ArrayLike | None = None,
        face_neighbor_mode: FaceNeighborMode | None = None,
        cell_shapes: Sequence[FeCellShape | int | str] | None = None,
        node_maps: Sequence[npt.ArrayLike] | None = None,
        face_nodes: npt.ArrayLike | None = None,
        face_node_counts: npt.ArrayLike | None = None,
        face_left_elements: npt.ArrayLike | None = None,
        face_right_elements: npt.ArrayLike | None = None,
        boundary_connection_counts: npt.ArrayLike | None = None,
        boundary_connection_elements: npt.ArrayLike | None = None,
        boundary_connection_zones: npt.ArrayLike | None = None,
        solution_time: float = 0.0,
        strand_id: int = 0,
        aux: Mapping[str, Any] | None = None,
    ) -> None:
        """Build the zone and assign *data*.

        Raises:
            TypeError: If an argument does not apply to *zone_type*.
            ValueError: If the connectivity is missing or malformed, or an array in
                *data* does not fit the zone.
            KeyError: If *locations* names a variable that is not in *data*.
        """
        zone_type = as_zone_type(zone_type)
        self._init_base(title, zone_type, solution_time, strand_id, aux)

        topology = {
            "dimensions": dimensions,
            "node_map": node_map,
            "num_nodes": num_nodes,
            "num_elements": num_elements,
            "num_faces": num_faces,
            "face_neighbors": face_neighbors,
            "face_neighbor_mode": face_neighbor_mode,
            "cell_shapes": cell_shapes,
            "node_maps": node_maps,
            "face_nodes": face_nodes,
            "face_node_counts": face_node_counts,
            "face_left_elements": face_left_elements,
            "face_right_elements": face_right_elements,
            "boundary_connection_counts": boundary_connection_counts,
            "boundary_connection_elements": boundary_connection_elements,
            "boundary_connection_zones": boundary_connection_zones,
        }
        if zone_type is ZoneType.ORDERED:
            allowed = _ORDERED_ARGS
        elif zone_type in CLASSIC_FE_TYPES:
            allowed = _CLASSIC_ARGS
        elif zone_type is ZoneType.FEMIXED:
            allowed = _MIXED_ARGS
        else:
            allowed = _POLY_ARGS
        extra = [
            name
            for name, value in topology.items()
            if value is not None and name not in allowed
        ]
        if extra:
            raise TypeError(
                f"{', '.join(extra)} do not apply to a {zone_type.name} zone."
            )

        if zone_type is ZoneType.ORDERED:
            if dimensions is not None:
                self._dims = self._as_dims(dimensions)
        elif zone_type in CLASSIC_FE_TYPES:
            if node_map is None:
                if face_neighbors is not None:
                    raise ValueError("face_neighbors need a node_map.")
                self._sizes = _as_sizes(zone_type, num_nodes, num_elements)
            else:
                self._conn = _as_node_map(
                    zone_type,
                    node_map,
                    num_nodes,
                    face_neighbors,
                    face_neighbor_mode,
                    num_elements,
                )
        elif zone_type is ZoneType.FEMIXED:
            if cell_shapes is None and node_maps is None:
                self._sizes = _as_sizes(zone_type, num_nodes, num_elements)
            else:
                self._conn = _as_section_maps(
                    cell_shapes, node_maps, num_nodes, num_elements
                )
        else:
            arrays = (
                face_nodes,
                face_node_counts,
                face_left_elements,
                face_right_elements,
            )
            if all(arr is None for arr in arrays):
                self._sizes = _as_sizes(zone_type, num_nodes, num_elements, num_faces)
            else:
                self._conn = _as_face_map(
                    zone_type,
                    num_nodes,
                    face_nodes,
                    face_node_counts,
                    face_left_elements,
                    face_right_elements,
                    boundary_connection_counts,
                    boundary_connection_elements,
                    boundary_connection_zones,
                    num_elements,
                    num_faces,
                )

        if data:
            self._init_data(data, locations or {})

    def _init_base(
        self,
        title: str,
        zone_type: ZoneType,
        solution_time: float,
        strand_id: int,
        aux: Mapping[str, Any] | None,
    ) -> None:
        """Set every attribute that does not depend on the zone topology."""
        self._uid: object = object()
        self._zone_type: ZoneType = zone_type
        self._auxdata: AuxData = AuxData(aux)
        # The boundary items are typed state, not auxiliary data
        self._ref_props: dict[str, ReferenceValue] = {}
        for name, keyword in ZONE_PROPERTY_AUX.items():
            text = self._auxdata.get(name)
            if text is None:
                continue
            try:
                parsed = parse_value(ZONE_PROPERTIES[keyword][1], text)
                if parsed is not None and keyword == "boundary_condition":
                    parsed = boundary_condition(str(parsed))
            except ValueError:
                parsed = None
            if parsed is not None:
                self._ref_props[keyword] = parsed
                del self._auxdata[name]
        self._vars: list[Variable] = []
        self._varlist: VariableList[Variable] | None = None
        self._var_aux: dict[str, AuxData] = {}
        self._dataset: weakref.ReferenceType[Dataset] | None = None
        self._dims: tuple[int, int, int] | None = None
        self._conn: Connectivity | None = None
        self._sizes: _Sizes | None = None
        self.title = title
        self.solution_time = solution_time
        self.strand_id = strand_id

    @staticmethod
    def _as_dims(dimensions: Sequence[int]) -> tuple[int, int, int]:
        """Return nodal *dimensions* padded to ``(I, J, K)``.

        Raises:
            ValueError: If there are not 1 to 3 positive dimensions.
        """
        dims = tuple(int(n) for n in dimensions)
        if not 1 <= len(dims) <= 3 or min(dims) < 1:
            raise ValueError(
                f"dimensions must be 1 to 3 positive integers, got {dimensions!r}."
            )
        return _pad3(dims)

    def _init_data(
        self,
        data: Mapping[str, npt.ArrayLike | Variable | PassiveVariable | None],
        locations: Mapping[str, ValueLocation | str],
    ) -> None:
        """Create the variables of *data*, setting the ordered dimensions if needed.

        Raises:
            KeyError: If *locations* names a variable that is not in *data*.
            TypeError: If a value is ``None``, use :meth:`set_passive`.
        """
        unknown = [name for name in locations if name not in data]
        if unknown:
            raise KeyError(f"locations names variables not in data: {unknown}")
        asked = {name: as_value_location(kind) for name, kind in locations.items()}
        ref: weakref.ReferenceType[Zone] = weakref.ref(self)
        items: dict[str, _Item] = {}
        for name, values in data.items():
            if values is None:
                raise TypeError(f"{name!r}: {NONE_MESSAGE}")
            check_name(name)
            self._vars.append(Variable._passive(name, ref))
            if _is_passive_value(values):
                continue
            items[name] = self._prepare(name, values, asked.get(name))
        self._commit(self._plan_values(items))

    @staticmethod
    def _infer_dims(
        entries: Mapping[str, tuple[npt.NDArray[Any], ValueLocation | None]],
        grid: Collection[str] = (),
    ) -> tuple[int, int, int] | None:
        """Return the nodal dimensions that the arrays of *entries* span.

        Arrays that are nodal, explicitly or as grid variables, set them. Without
        any, the dimensions are those one array has when every array with no
        location fits them as nodal or cell centered data. A flat array is a line
        unless an array of more dimensions gives the shape. Constants and cell
        centered arrays say nothing, ``None`` if no array does.

        Raises:
            ValueError: If an array has more than three dimensions, the nodal arrays
                differ, or the arrays with no location do not fit each other.
        """
        nodal: list[tuple[str, npt.NDArray[Any]]] = []
        free: list[tuple[str, npt.NDArray[Any]]] = []
        for name, (arr, location) in entries.items():
            if arr.ndim == 0 or location is ValueLocation.CELL_CENTERED:
                continue
            if arr.ndim > 3:
                raise ValueError(
                    f"{name!r}: ordered zone arrays must be 1D, 2D, or 3D, got "
                    f"{arr.ndim}D."
                )
            if location is ValueLocation.NODAL or name in grid:
                nodal.append((name, arr))
            else:
                free.append((name, arr))
        if nodal:
            return _span(nodal, "The nodal arrays")
        if not free:
            return None
        shaped = {_pad3(arr.shape) for _, arr in free if arr.ndim > 1}
        candidates = shaped or {(arr.size, 1, 1) for _, arr in free}
        valid = [dims for dims in sorted(candidates) if _fit_all(free, dims)]
        if len(valid) == 1:
            return valid[0]
        found = ", ".join(f"{name!r}: {arr.shape}" for name, arr in free)
        if not valid:
            raise ValueError(
                f"The arrays do not have the same dimensions ({found}), and they do "
                "not fit one another as nodal and cell centered data."
            )
        raise ValueError(
            f"The arrays ({found}) fit more than one set of dimensions, state their "
            "locations."
        )

    def __dir__(self) -> list[str]:  # pragma: no cover
        """List only the public attributes and methods.

        Returns:
            list[str]: Names of the public attributes and methods, and the dunder names.
        """
        return public_dir(self)

    def __repr__(self) -> str:
        title = self._title
        if len(title) > 30:
            title = title[:29] + "\u2026"
        if self._zone_type is ZoneType.ORDERED:
            if self._dims is None:
                size = "uninitialized"
            else:
                i, j, k = self._dims
                size = f"initialized, I={i}, J={j}, K={k}"
        else:
            size = f"initialized, N={self.num_nodes}, E={self.num_elements}"
            if self._conn is None:
                size += ", no connectivity"
        extra = f", aux={len(self._auxdata)}" if len(self._auxdata) else ""
        shared = self.connectivity_sharing
        if shared:
            source = shared.source
            if source is self:
                extra += f", connectivity shared by {len(shared) - 1}"
            elif source is not None:
                extra += f", connectivity shared with {source._title!r}"
        return f"Zone({title!r}, {self._zone_type.name}, {size}{extra})"

    # -- Reference properties ------------------------------------------------------------

    @property
    def reference(self) -> ZoneReference:
        """The reference properties of this zone, read-only.

        They are ``is_boundary`` and ``boundary_condition``. Set them with
        :meth:`set_reference_property`.
        """
        return ZoneReference(self)

    def set_reference_property(self, **properties: bool | str | None) -> None:
        """Mark the zone as a boundary and give it a boundary condition.

        ``None`` unsets a property, keywords that are not given keep their value. A
        boundary condition makes the zone a boundary. They are written as the
        ``Common.IsBoundaryZone`` and ``Common.BoundaryCondition`` zone auxiliary
        data.

        Args:
            **properties: ``is_boundary`` (bool) and ``boundary_condition``, one of
                Interzone, Inflow, Outflow, Wall, Slip Wall, Symmetry and
                Extrapolated, in any case.

        Raises:
            TypeError: If a keyword is not one of the above, or a value is not of
                its type.
            ValueError: If the boundary condition is unknown, or is set for a zone
                that ``is_boundary=False`` says is not a boundary.

        Warns:
            ReferenceWarning: If the cells of a boundary zone have the dimension of
                the grid. With no grid set, if they are 3D.

        Example:
            >>> ds.zones["wing"].set_reference_property(boundary_condition="wall")
        """
        unknown = [k for k in properties if k not in ZONE_PROPERTIES]
        if unknown:
            raise TypeError(
                f"Unknown zone reference properties {unknown}. "
                f"Available: {list(ZONE_PROPERTIES)}"
            )
        new = dict(self._ref_props)
        for keyword, value in properties.items():
            if value is None:
                new.pop(keyword, None)
            elif keyword == "boundary_condition":
                new[keyword] = boundary_condition(
                    str(coerce_value(keyword, str, value))
                )
            else:
                new[keyword] = coerce_value(keyword, bool, value)
        if new.get("boundary_condition") is not None:
            if properties.get("is_boundary") is False:
                raise ValueError(
                    "A zone with a boundary condition is a boundary, is_boundary cannot "
                    "be False."
                )
            new["is_boundary"] = True
        self._ref_props = new
        if new.get("is_boundary"):
            self._check_boundary_cells()

    def _check_boundary_cells(self) -> None:
        """Warn if the cells are not one dimension below the grid."""
        dataset = self.dataset
        grid_dimension = 0 if dataset is None else dataset.dimension
        cells = self.cell_dimension
        if (grid_dimension and cells >= grid_dimension) or (
            not grid_dimension and cells == 3
        ):
            wanted = grid_dimension or 3
            warnings.warn(
                f"Zone {self._title!r} is a boundary but has {cells}D cells, boundary "
                f"cells are {wanted - 1}D for a {wanted}D grid.",
                ReferenceWarning,
                stacklevel=3,
            )

    # -- Parent ------------------------------------------------------------------------

    @property
    def dataset(self) -> Dataset | None:
        """Dataset holding this zone, or ``None``."""
        ref = self._dataset
        return ref() if ref is not None else None

    @property
    def zone_index(self) -> int | None:
        """0-based index of this zone in its dataset, or ``None`` without one."""
        dataset = self.dataset
        if dataset is None:
            return None
        index = dataset._order().get(id(self))
        return dataset._zones.index(self) if index is None else index

    # -- Metadata ----------------------------------------------------------------------

    @property
    def title(self) -> str:
        """Zone title string."""
        return self._title

    @title.setter
    def title(self, title: str) -> None:
        if not isinstance(title, str):
            raise TypeError(f"Zone title must be a string, got {title!r}")
        self._title: str = title

    @property
    def plot(self) -> PlotAccessor:
        """Plots of the zone: ``zone.plot()`` or ``zone.plot.line(...)``.

        See :class:`tecio.plotting.PlotAccessor`. matplotlib draws them by default.
        """
        from .plotting import PlotAccessor

        return PlotAccessor(self)

    @property
    def label(self) -> str | None:
        """Label of the zone for plot legends, ``None`` if not set.

        Stored as the zone auxiliary data ``Label`` and written with the file, so
        Tecplot 360 shows it with the dynamic text ``&(AUXZONE[n]:Label)``. A plot
        uses the title when no label is set. Set ``None``, or delete it, to remove
        it.

        Example:
            >>> zone.label = "Nose tip"
        """
        return self._auxdata.get(LABEL_KEY)

    @label.setter
    def label(self, label: str | None) -> None:
        if label is None:
            self._auxdata.pop(LABEL_KEY, None)
            return
        if not isinstance(label, str):
            raise TypeError(f"A zone label is a string, got {label!r}.")
        self._auxdata[LABEL_KEY] = label

    @label.deleter
    def label(self) -> None:
        self._auxdata.pop(LABEL_KEY, None)

    @property
    def zone_type(self) -> ZoneType:
        """The zone's :class:`~tecio.ZoneType`."""
        return self._zone_type

    @property
    def solution_time(self) -> float:
        """Solution time, 0.0 for static data."""
        return self._solution_time

    @solution_time.setter
    def solution_time(self, solution_time: float) -> None:
        self._solution_time: float = float(solution_time)

    @property
    def strand_id(self) -> int:
        """Strand ID, 0 for static data."""
        return self._strand_id

    @strand_id.setter
    def strand_id(self, strand_id: int) -> None:
        self._strand_id: int = _strand(strand_id)

    @property
    def auxdata(self) -> AuxData:
        """Zone-level auxiliary data."""
        return self._auxdata

    # -- Size --------------------------------------------------------------------------

    @property
    def num_nodes(self) -> int:
        """Number of nodes/points, 0 for an ordered zone without dimensions yet."""
        conn = self._conn
        if conn is not None:
            return conn.num_nodes
        if self._sizes is not None:
            return self._sizes.num_nodes
        return 0 if self._dims is None else math.prod(self._dims)

    @property
    def num_elements(self) -> int:
        """Number of cells, 0 for an ordered zone without dimensions yet."""
        conn = self._conn
        if conn is not None:
            return conn.num_elements
        if self._sizes is not None:
            return self._sizes.num_elements
        return 0 if self._dims is None else math.prod(_cell_dims(self._dims))

    @property
    def cell_dimension(self) -> int:
        """Spatial dimension of the cells: 1 (lines), 2 (surfaces), or 3 (volumes).

        For an ordered zone, the number of dimensions with more than one node.

        Raises:
            ValueError: If the zone is FEMIXED and its sections are not assigned yet.
        """
        conn = self._conn
        if isinstance(conn, SectionMaps):
            return CELL_SHAPE_DIMENSION[conn.section_shapes[0]]
        if self._zone_type is ZoneType.FEMIXED:
            raise ValueError(
                f"The cell dimension of FEMIXED zone {self._title!r} is not known "
                "until its sections are assigned."
            )
        if self._zone_type is not ZoneType.ORDERED:
            return _CELL_DIMENSION[self._zone_type]
        return sum(n > 1 for n in self._dims or ())

    def _ordered_dims(self) -> tuple[int, int, int]:
        if self._zone_type is not ZoneType.ORDERED:
            raise AttributeError(f"A {self._zone_type.name} zone has no IJK dimensions")
        return self._dims or (0, 0, 0)

    @property
    def dimensions(self) -> tuple[int, int, int]:
        """Nodal ``(I, J, K)`` of an ORDERED zone, zeros until the first data is set."""
        return self._ordered_dims()

    @property
    def I(self) -> int:  # noqa: E743 N802
        """Nodal I dimension of an ORDERED zone."""
        return self._ordered_dims()[0]

    @property
    def J(self) -> int:  # noqa: N802
        """Nodal J dimension of an ORDERED zone."""
        return self._ordered_dims()[1]

    @property
    def K(self) -> int:  # noqa: N802
        """Nodal K dimension of an ORDERED zone."""
        return self._ordered_dims()[2]

    @property
    def is_initialized(self) -> bool:
        """Whether the dimensions are known, always true except for some ORDERED zones.

        An uninitialized ordered zone holds the constants, cell-centered and passive
        variables assigned so far as given. Its arrays cannot be read or written. The
        first nodal array, ``dimensions`` at creation or :meth:`initialize` sets the
        dimensions, which do not change afterwards.
        """
        return self._zone_type is not ZoneType.ORDERED or self._dims is not None

    def _require_initialized(self) -> None:
        """Raise unless the zone is initialized.

        Raises:
            RuntimeError: If the dimensions of the zone are not known yet.
        """
        if not self.is_initialized:
            raise RuntimeError(
                f"Zone {self._title!r} is not initialized, so its dimensions are "
                "unknown. Assign a nodal array, or call "
                "zone.initialize(dimensions=...)."
            )

    def initialize(self, dimensions: Sequence[int]) -> None:
        """Set the nodal dimensions of an ORDERED zone that does not have them yet.

        The data assigned before is checked against them, and the zone is left as it
        was if any of it does not fit. The dimensions do not change afterwards.

        Args:
            dimensions: Nodal ``(I[, J[, K]])``.

        Raises:
            TypeError: If the zone is not ORDERED.
            ValueError: If the zone has other dimensions, or the data does not fit.

        Example:
            >>> zone = ds.create_ordered_zone(title="surface")
            >>> zone.add_variable("c", c, location="cell")
            >>> zone.initialize((4, 3))
            >>> zone["c"].shape
            (3, 2)
        """
        if self._zone_type is not ZoneType.ORDERED:
            raise TypeError(f"A {self._zone_type.name} zone has no dimensions to set.")
        dims = self._as_dims(dimensions)
        if self._dims is not None:
            if dims != self._dims:
                raise ValueError(
                    f"Zone {self._title!r} has dimensions {self._dims} already, "
                    f"they cannot change to {dims}."
                )
            return
        self._commit(self._plan_values({}, dims))

    @property
    def active_axes(self) -> tuple[int, ...]:
        """Axes of an ORDERED zone with more than one node, ``(0, 1)`` for a plane.

        Arrays have the entries of ``dimensions`` on these axes. The first axis is
        used for a zone with a single node.
        """
        return _active_axes(self._known_dims())

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of nodal arrays: the active entries of ``dimensions``, else the nodes.

        ``(4, 3)`` for dimensions ``(4, 3, 1)``, ``(4,)`` for a line, and
        ``(num_nodes,)`` for a zone that is not ORDERED.
        """
        if self._zone_type is ZoneType.ORDERED:
            return _natural(self._known_dims())
        return (self.num_nodes,)

    @property
    def cell_dimensions(self) -> tuple[int, int, int]:
        """Cells per axis of an ORDERED zone, ``(I-1, J-1, K-1)`` floored at 1."""
        return _cell_dims(self._known_dims())

    @property
    def cell_shape(self) -> tuple[int, ...]:
        """Shape of cell-centered arrays, ``(3, 2)`` for dimensions ``(4, 3, 1)``.

        ``(num_elements,)`` for a zone that is not ORDERED.
        """
        if self._zone_type is ZoneType.ORDERED:
            dims = self._known_dims()
            cells = _cell_dims(dims)
            return tuple(cells[axis] for axis in _active_axes(dims))
        return (self.num_elements,)

    def _known_dims(self) -> tuple[int, int, int]:
        """Return the dimensions of an initialized ORDERED zone.

        Raises:
            AttributeError: If the zone is not ORDERED.
            RuntimeError: If the dimensions are not known yet.
        """
        if self._zone_type is not ZoneType.ORDERED:
            raise AttributeError(f"A {self._zone_type.name} zone has no IJK dimensions")
        self._require_initialized()
        assert self._dims is not None  # narrowed by the check above
        return self._dims

    def _share_signature(self) -> tuple[Any, ...]:
        """Return the sizes two zones must have in common to share variable data."""
        if self._zone_type is ZoneType.ORDERED:
            if self._dims is None:
                return ("uninitialized", self._uid)
            return ("ordered", self._dims)
        return ("fe", self.num_nodes, self.num_elements)

    def _conn_missing(self) -> bool:
        """Return whether this is a finite-element zone without connectivity."""
        return self._zone_type is not ZoneType.ORDERED and self._conn is None

    def _require_connectivity(self) -> None:
        """Raise if this is a finite-element zone whose connectivity is not assigned.

        Raises:
            ValueError: If the zone has sizes but no connectivity yet.
        """
        if self._conn_missing():
            raise ValueError(
                f"Zone {self._title!r} has no connectivity yet. {self._assign_hint()}"
            )

    def _assign_hint(self) -> str:
        """Return how to assign the connectivity of this zone."""
        if self._zone_type in CLASSIC_FE_TYPES:
            return "Assign zone.node_map or call zone.share_connectivity()."
        if self._zone_type is ZoneType.FEMIXED:
            return "Call zone.set_sections() or zone.share_connectivity()."
        return "Call zone.set_faces() or zone.share_connectivity()."

    # -- Variables ---------------------------------------------------------------------

    @property
    def variables(self) -> VariableList[Variable]:
        """Variables in this zone, by 0-based index or exact name."""
        varlist = self._varlist
        if varlist is None:
            varlist = self._varlist = VariableList(self._vars)
        return varlist

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self.variables

    def __iter__(self) -> Iterator[str]:
        """Iterate over the variable names.

        Returns:
            Iterator over the names, in dataset order.
        """
        return iter([var._name for var in self._vars])

    @overload
    def get_array(self, key: int | str) -> npt.NDArray[Any] | None: ...
    @overload
    def get_array(self, key: list[str]) -> tuple[npt.NDArray[Any] | None, ...]: ...

    def get_array(
        self, key: int | str | list[str]
    ) -> npt.NDArray[Any] | None | tuple[npt.NDArray[Any] | None, ...]:
        """Return variable data array(s) for this zone.

        A single key (0-based index or exact name) returns one array. A list of
        exact names returns a tuple of arrays in the order given::

            p = zone.get_array("p")
            x, y, z = zone.get_array(["x", "y", "z"])

        Returns:
            One array (``None`` if the variable is passive) for a single key, a tuple
            of such arrays for a list of names.

        Raises:
            KeyError: If a name does not exist.
            IndexError: If an index is out of range.
        """
        keys = key if isinstance(key, list) else [key]
        if not self.is_initialized and any(
            self.variables[k]._values is not None for k in keys
        ):
            self._require_initialized()
        return select_variable_arrays(self.variables, key)

    @overload
    def __getitem__(self, key: int | str) -> Located | PassiveVariable: ...
    @overload
    def __getitem__(self, key: list[str]) -> tuple[Located | PassiveVariable, ...]: ...

    def __getitem__(
        self, key: int | str | list[str]
    ) -> Located | PassiveVariable | tuple[Located | PassiveVariable, ...]:
        """Return the data of variable(s) as located arrays.

        A located array is a NumPy view of the stored data that knows its value
        location, see :class:`~tecio.Located`. A variable without data gives a
        :class:`~tecio.PassiveVariable`. Use :meth:`get_array` for the stored
        array itself. If the variable shares its data with an earlier zone, the
        array is read-only and ``zone["x"] *= 2`` gives this zone its own data.

        Returns:
            One array for a single key, a tuple of arrays for a list of names.
        """
        if isinstance(key, list):
            return tuple(self._view(self.variables[k]) for k in key)
        if isinstance(key, np.integer):
            key = int(key)
        return self._view(self.variables[key])

    def _view(self, var: Variable) -> Located | PassiveVariable:
        """Return the data of *var* as a located array, or a passive variable."""
        values = var._values
        if values is None:
            return PassiveVariable(var._name, self._title, self.zone_index)
        self._require_initialized()
        role = None
        dataset = self.dataset
        if dataset is not None:
            role = dataset._share_role(var)
        note = partial(_sharing_note, var, role) if role else ""
        return Located.wrap(values, var._location, self, var._name, role, note)

    def __setitem__(
        self,
        key: int | str,
        values: npt.ArrayLike | Variable | PassiveVariable,
    ) -> None:
        """Assign the data of a variable, creating it if *key* is a new name.

        A new variable is created passive in every other zone of the dataset. The
        value location is, in this order: the one of a located array, the one the
        variable has in this zone, the one the shape of an array fits, and the
        nodes for a constant. Use :meth:`add_variable` to state it. Setting a
        variable equal to something gives this zone its own data, with a
        :class:`~tecio.SharingWarning` if the data was shared. A component of a
        vector or tensor stays at the location of the others, move them together
        with :meth:`set_vector` or :meth:`set_tensor`.

        Raises:
            TypeError: If *values* is ``None``, use :meth:`set_passive`, or *key* is
                not a name or an index.
            ValueError: If the values do not fit the zone, are passive for a
                variable that has data, or would put a component of a vector or
                tensor at another location than the others.
        """
        if values is None:
            raise TypeError(NONE_MESSAGE)
        if isinstance(key, tuple):
            raise TypeError(
                "A key is a variable name or index. To state the value location use "
                "zone.add_variable(name, values, location=...), or assign a located "
                "array from as_nodal() or as_cell_centered()."
            )
        if isinstance(key, str) and key not in self.variables:
            self.add_variable(key, values)
        else:
            self._set_values(self.variables[key], values, None)

    def add_variable(
        self,
        name: str,
        values: npt.ArrayLike | Variable | PassiveVariable | None = None,
        *,
        location: ValueLocation | str | None = None,
        dtype: npt.DTypeLike | None = None,
    ) -> Variable:
        """Create a variable in this zone and, passive, in the rest of the dataset.

        A variable that exists but is passive in this zone, because another zone
        created it, is given the data.

        Args:
            name: Name of the variable.
            values: Data array or constant. Left out, the variable is passive here
                too.
            location: ``"nodal"`` or ``"cell"``. By default the one of a located
                array, else the one the shape of an array fits, else nodal. Needed
                for a constant that should fill the cells, and for an array that
                fits both.
            dtype: Data type of the values, a Python number is ``float32`` otherwise.

        Returns:
            The variable of this zone.

        Raises:
            ValueError: If the variable has data in this zone already, or *values*
                does not fit the zone.
        """
        check_name(name)
        if name in self.variables:
            existing = self.variables[name]
            if existing._values is not None:
                raise ValueError(
                    f"Variable {name!r} already exists with data in zone "
                    f"{self._title!r}, assign new data with zone[{name!r}] = values."
                )
            # A variable that is passive here is filled in
            if values is None or _is_passive_value(values):
                return existing
            self._set_values(
                existing,
                values,
                None if location is None else as_value_location(location),
                dtype,
            )
            return existing
        kind = None if location is None else as_value_location(location)
        plan = None
        if values is not None and not _is_passive_value(values):
            # Check the data before the variable is created anywhere
            plan = self._plan_values({name: self._prepare(name, values, kind, dtype)})

        dataset = self.dataset
        if dataset is None:
            self._vars = [*self._vars, Variable._passive(name, weakref.ref(self))]
            self._varlist = None
        else:
            dataset._append_variable(name)
        if plan is not None:
            self._commit(plan)
        return self._vars[-1]

    # -- Vectors and tensors -----------------------------------------------------------

    def vector(self, name: str) -> Vector:
        """Return the values of a vector of the dataset in this zone.

        The components are located arrays of this zone's data, not copies, so
        results of operations keep their value location when assigned to a zone.

        Args:
            name: A vector of :attr:`Dataset.vectors <tecio.Dataset.vectors>`.

        Returns:
            Vector: The components.

        Raises:
            KeyError: If the dataset has no vector *name*.
            ValueError: If a component is passive in this zone, or the components
                are at different value locations.

        Example:
            >>> speed = zone.vector("Velocity").magnitude()
        """
        return Vector(self._group_values("vector", name))

    def tensor(self, name: str) -> Tensor:
        """Return the values of a tensor of the dataset in this zone.

        Like :meth:`vector`, for :attr:`Dataset.tensors <tecio.Dataset.tensors>`.

        Args:
            name: A tensor of the dataset.

        Returns:
            Tensor: The components.

        Raises:
            KeyError: If the dataset has no tensor *name*.
            ValueError: As :meth:`vector`.
        """
        return Tensor(self._group_values("tensor", name))

    def _group_names(self, kind: str, name: str) -> tuple[str, ...] | None:
        """Return the component variables of the *kind* group *name*, if it exists."""
        dataset = self.dataset
        if dataset is None:
            return None
        groups = dataset.vectors if kind == "vector" else dataset.tensors
        return groups.get(name)

    def _group_values(self, kind: str, name: str) -> list[Any]:
        """Return the located component arrays of the *kind* group *name*.

        Raises:
            KeyError: If there is no such group.
            ValueError: If a component is passive, or the locations differ.
        """
        names = self._group_names(kind, name)
        if names is None:
            dataset = self.dataset
            have = (
                []
                if dataset is None
                else list(dataset.vectors if kind == "vector" else dataset.tensors)
            )
            raise KeyError(f"No {kind} {name!r}, the {kind}s are {have}.")
        views = [self[n] for n in names]
        passive = [
            n for n, v in zip(names, views, strict=True) if not isinstance(v, Located)
        ]
        if passive:
            raise ValueError(
                f"The {kind} {name!r} has no data in zone {self._title!r}, "
                f"{passive} passive."
            )
        if len({v._loc for v in views}) > 1:
            raise ValueError(
                f"The components of the {kind} {name!r} are at different value "
                f"locations in zone {self._title!r}."
            )
        return views

    def set_vector(
        self,
        name: str,
        value: Vector | Sequence[npt.ArrayLike] | Mapping[str, npt.ArrayLike] | Any,
        *,
        location: ValueLocation | str | None = None,
    ) -> None:
        """Assign the values of a vector in this zone, creating it if it is new.

        A new vector's components are new variables ``<name>_X``, ``<name>_Y``,
        ``<name>_Z``, made a vector of the dataset with :meth:`Dataset.set_vector
        <tecio.Dataset.set_vector>`. The value location is found as for
        ``zone[name] = values``: results of operations on :meth:`vector` keep the
        location of the data.

        Args:
            name: Name of the vector.
            value: A :class:`~tecio.Vector`, or its components: a sequence, a mapping
                of ``"X"``, ``"Y"``, ``"Z"`` to them, or one array with the
                components along its last axis.
            location: ``"nodal"`` or ``"cell"``, to state it.

        All components get one value location. A constant, such as ``0`` for a
        missing Z component, takes the location of the arrays. Nothing changes if a
        component does not fit the zone.

        Raises:
            ValueError: If the zone is not in a dataset, the vector exists with
                another number of components, or the components do not fit the zone
                or are at different value locations.

        Example:
            >>> vel = zone.vector("Velocity")
            >>> zone.set_vector("Velocity", vel.rotate(tecio.rotation_matrix(30, "z")))
            >>> zone.set_vector("Normal", np.column_stack([nx, ny, nz]))
        """
        vector = value if isinstance(value, Vector) else Vector(value)
        self._set_group("vector", name, vector.labels, vector.components, location)

    def set_tensor(
        self,
        name: str,
        value: Tensor | Sequence[npt.ArrayLike] | Mapping[str, npt.ArrayLike] | Any,
        *,
        location: ValueLocation | str | None = None,
    ) -> None:
        """Assign the values of a tensor in this zone, creating it if it is new.

        Like :meth:`set_vector`; new components are ``<name>_XX``, ``<name>_XY``,
        and so on.

        Args:
            name: Name of the tensor.
            value: A :class:`~tecio.Tensor`, or what makes one.
            location: ``"nodal"`` or ``"cell"``, to state it.

        Raises:
            ValueError: As :meth:`set_vector`.
        """
        tensor = value if isinstance(value, Tensor) else Tensor(value)
        self._set_group("tensor", name, tensor.labels, tensor.components, location)

    def gradient(
        self,
        source: str | Vector | npt.ArrayLike,
        *,
        method: str = "auto",
        location: ValueLocation | str | None = None,
    ) -> Vector | Tensor:
        """Return an estimate of the gradient of a scalar or a vector in this zone.

        The gradient is reconstructed from the stored values and the grid, so it
        is an estimate: it is not the gradient the solver that wrote the data
        used, which had its own stencils, weights, limiters and locations, and on
        stretched, curved cells the methods differ from each other and from it.

        The gradient of a scalar is a :class:`~tecio.Vector`, of a vector a
        :class:`~tecio.Tensor` with ``T[i, j]`` the derivative of component *i*
        along axis *j*: ``T["XY"]`` is ``∂v_x/∂y``, the order of VTK and PyVista. A
        vector and the grid of different dimensions are padded to the larger with
        zeros, so the gradient of a 3-D vector on a 2-D grid has no ``∂/∂z``, and a
        1-D grid gives 2-D results. The result is at the location of the values,
        ``float64``. A directional derivative is the gradient dotted with the
        direction, ``grad.dot((1, 0, 0))`` or ``grad.dot(zone.vector("n"))``.

        The methods are these.

        - ``"differences"``, ORDERED zones: second-order differences along the grid
          lines (:func:`numpy.gradient`) turned into space with the grid metrics.
          Exact for a quadratic on a uniform grid. At an end where the grid
          clusters so much that the second-order metric turns back (as ``x = i²``)
          that direction is differenced to first order. Cell-centered values are
          differenced on the grid of the cell centroids, which needs at least two
          cells along every grid direction.
        - ``"element"``: a linear fit to the distinct corners of each cell, and for
          nodal values the plain average of the cells around each node, each cell
          once. Exact for a
          linear field. On triangles and tetrahedra this is the result of
          ``vtkGradientFilter`` (ParaView's Gradient filter); on other cells VTK
          differentiates the cell's interpolation at each corner instead, which
          differs where the cells are not parallelograms or parallelepipeds.
          Cell-centered values are averaged to the nodes first, which is not
          exact for a linear field.
        - ``"least-squares"``: a linear fit about each point to its neighbors,
          weighted by the inverse square of their distance: the nodes sharing a
          cell with a node, the cells sharing a node with a cell, at their
          centroids. Exact for a linear field, also at the boundary.
        - ``"green-gauss"``, cell-centered values: the face values times the
          outward area vectors summed over the cell's faces, divided by its volume,
          the gradient of a cell-centered finite-volume solver. A face between two
          cells takes the value interpolated between their centroids by their
          distances from the face along its normal; a face with no cell behind it,
          the cell's value extrapolated with its least-squares gradient. Exact for
          a linear field when the faces are planar and the line between two
          neighbors' centroids meets their face at its centroid, as on rectilinear
          grids of bricks; not on tetrahedra, skewed cells or warped faces.
        - ``"green-gauss-corrected"``, cell-centered values: ``"green-gauss"`` with
          each interpolated face value moved to the face's centroid with the two
          cells' least-squares gradients, interpolated alike (skewness
          correction), and warped faces summed over their triangles with that
          gradient. Exact for a linear field on volume cells of any shape
          (tetrahedra, skewed cells and warped faces included) and on planar
          surfaces, where every cell has neighbors along each direction; on a
          curved surface it has discretization error, as every method does.
        - ``"auto"``, the default: ``"differences"`` for ORDERED zones, unless their
          cell-centered values cannot be differenced; ``"element"`` for nodal and
          ``"least-squares"`` for cell-centered values of other zones.

        Cell-centered values are taken at the centroids of the cells, where a
        finite-volume solver's cell averages are exact for a linear field. Faces are
        matched within the zone: a face between two zones is a boundary face. A
        value that is not finite, as in a blanked cell, makes its gradient and the
        gradients that use it NaN. A surface gives the gradient in its tangent
        plane, a curve along its tangent: a cell's own, a node's from the cells
        around it.

        Every fit is solved by singular value decomposition, so cells stretched a
        million to one keep the derivative across them. A point whose neighbors
        span fewer directions than its cells, as a cell one layer thick, gets a
        NaN gradient and a warning, not a zero derivative.

        Args:
            source: A vector of :attr:`Dataset.vectors <tecio.Dataset.vectors>` or a
                variable, by name (a vector first), or the values: a
                :class:`~tecio.Vector` or an array of one value per node or cell.
            method: ``"auto"``, ``"differences"``, ``"element"``,
                ``"least-squares"``, ``"green-gauss"`` or ``"green-gauss-corrected"``.
            location: ``"nodal"`` or ``"cell"``, where values that are not a located
                array of this zone are. Found from their size by default.

        Returns:
            A :class:`~tecio.Vector` for a scalar, a :class:`~tecio.Tensor` for a
            vector, of located arrays.

        Raises:
            ValueError: If the dataset has no grid, a grid variable is not nodal in
                this zone, the values are passive, their size fits neither the
                nodes nor the cells, or *method* is unknown or does not fit the
                zone or the location.

        Example:
            >>> grad = zone.gradient("Velocity")
            >>> zone["vorticity_z"] = grad["YX"] - grad["XY"]
            >>> zone["divergence"] = grad.trace()
            >>> zone.set_vector("grad_p", zone.gradient("p", method="green-gauss"))
            >>> zone["dp_dn"] = zone.gradient("p").dot(zone.vector("n"))
        """
        from ._geometry import grid_names
        from ._gradients import gradient

        dataset = self.dataset
        if (
            isinstance(source, str)
            and dataset is not None
            and source in dataset.vectors
        ):
            source = self.vector(source)
        if isinstance(source, str):
            values = self[source]
            if not isinstance(values, Located):
                raise ValueError(
                    f"Variable {source!r} is passive in zone {self._title!r}."
                )
            parts: list[Any] = [values]
        elif isinstance(source, Vector):
            parts = list(source.components)
        else:
            parts = [source if isinstance(source, Located) else np.asarray(source)]
        loc = self._parts_location(parts, location)
        dimension = max(len(grid_names(self)), 2)
        if isinstance(source, Vector):
            dimension = max(dimension, source.dimension)
        arrays = [np.asarray(part, dtype=np.float64) for part in parts]
        if isinstance(source, Vector):
            zero = np.zeros_like(arrays[0])
            arrays += [zero] * (dimension - len(arrays))
        grads = gradient(self, arrays, loc, dimension, method)
        shape = self.shape if loc is ValueLocation.NODAL else self.cell_shape
        rows = [
            [Located.wrap(g.reshape(shape), loc, self) for g in row] for row in grads
        ]
        if not isinstance(source, Vector):
            return Vector(rows[0])
        labels = "XYZ"
        return Tensor({
            labels[i] + labels[j]: rows[i][j]
            for i in range(dimension)
            for j in range(dimension)
        })

    def _parts_location(
        self, parts: list[Any], location: ValueLocation | str | None
    ) -> ValueLocation:
        """Return the location of values *parts* of this zone.

        Raises:
            ValueError: If the parts are at different locations, or their size fits
                neither the nodes nor the cells.
        """
        if location is not None:
            loc = as_value_location(location)
        else:
            found = {
                p._loc for p in parts if isinstance(p, Located) and p._loc is not None
            }
            if len(found) > 1:
                raise ValueError("The components are at different value locations.")
            if found:
                loc = found.pop()
            else:
                size = np.size(parts[0])
                if size == self.num_nodes:
                    loc = ValueLocation.NODAL
                elif size == self.num_elements:
                    loc = ValueLocation.CELL_CENTERED
                else:
                    raise ValueError(
                        f"{size} values fit neither the {self.num_nodes} nodes nor "
                        f"the {self.num_elements} cells of zone {self._title!r}."
                    )
        count = self.num_nodes if loc is ValueLocation.NODAL else self.num_elements
        for part in parts:
            if np.size(part) != count:
                raise ValueError(
                    f"{np.size(part)} values do not fit the {count} "
                    f"{'nodes' if loc is ValueLocation.NODAL else 'cells'} of zone "
                    f"{self._title!r}."
                )
        return loc

    def normals(
        self,
        location: ValueLocation | str = "cell",
        *,
        area: bool = False,
        toward: Zone | Sequence[Zone] | None = None,
    ) -> Vector:
        """Return the normals of a surface or curve zone, a 3-D :class:`~tecio.Vector`.

        Surfaces are FETRIANGLE and FEQUADRILATERAL zones, FEMIXED zones of triangles
        and quadrilaterals, and ORDERED zones with two dimensions more than 1. A grid
        of two coordinates is the plane ``z = 0``. The direction follows the
        right-hand rule around the corners of each cell, for an ORDERED zone the
        first grid direction (I, or J for a JK zone) crossed with the second.

        Curves, such as the wall of a 2-D flow, are FELINESEG zones, FEMIXED zones
        of segments, and ORDERED zones with one dimension more than 1, in a grid of
        two coordinates. Their normal is in the grid's plane, the tangent from node
        to node turned by 90 degrees: ``(t1, -t0)`` in the grid's coordinates,
        outward of a curve that goes counterclockwise around a body.

        The direction thus follows the order of the nodes, which may point into a
        body, and differ from zone to zone. *toward* turns each cell's normal into
        the volume cell at it, whose nodes include all of the cell's.

        Args:
            location: ``"cell"`` for one normal per cell, ``"nodal"`` for one per node,
                from the cells around it weighted by their area (length).
            area: Return area vectors instead of unit normals: the area of each cell,
                or the share of each node of the cells around it (a quarter of each
                quadrilateral, a third of each triangle, half of each segment), so
                their sum is the area vector of the surface. A curve's are as long
                as its segments.
            toward: The volume zones, or one, the normals turn into, of cells of
                one dimension more than this zone's. Nodes are matched by their
                coordinates; a cell whose nodes are in no volume cell keeps its
                direction, with a warning.

        Returns:
            Vector: Located arrays, a zero normal where the area is zero.

        Raises:
            ValueError: If the zone is not such a surface or curve, has no grid, a
                curve's grid has other than two coordinates, or a zone of *toward*
                has cells of another dimension than one more than this zone's.
            TypeError: If *toward* holds other than zones.

        Example:
            >>> n = zone.normals()
            >>> zone["p_x"] = (
            ...     zone["p"].as_cell_centered() * zone.normals(area=True)["X"]
            ... )
        """
        from ._geometry import area_vectors, nodal_area_vectors
        from ._geometry import toward as turn_toward

        loc = as_value_location(location)
        cell = area_vectors(self)
        if toward is not None:
            volumes = [toward] if isinstance(toward, Zone) else list(toward)
            for volume in volumes:
                if not isinstance(volume, Zone):
                    raise TypeError(f"toward takes zones, not {type(volume).__name__}.")
                volume._require_connectivity()
                if volume.cell_dimension != self.cell_dimension + 1:
                    raise ValueError(
                        f"toward: zone {volume._title!r} has "
                        f"{volume.cell_dimension}-D cells; the normals of the "
                        f"{self.cell_dimension}-D cells of zone {self._title!r} "
                        f"turn into zones of {self.cell_dimension + 1}-D cells."
                    )
            cell, missing = turn_toward(self, cell, volumes)
            if missing.any():
                warnings.warn(
                    f"{int(missing.sum())} of {missing.size} cells of zone "
                    f"{self._title!r} have their nodes in no cell of the volume "
                    "zones given, and keep their direction.",
                    stacklevel=2,
                )
        if loc is ValueLocation.NODAL:
            parts = nodal_area_vectors(self, cell)
            shape = self.shape
        else:
            parts = cell
            shape = self.cell_shape
        vector = Vector([Located.wrap(p.reshape(shape), loc, self) for p in parts])
        return vector if area else vector.normalized()

    def cell_measures(self) -> Located:
        """Return the length, area or volume of each cell, a cell-centered array.

        Segments have their length, surface cells their area, volume cells their
        volume, in the units of the grid; a curve or surface in a 3-D grid has
        its length or area in space. Every cell is split into triangles or
        tetrahedra about the mean of its corners, so collapsed corners, as a
        tetrahedron stored as a brick, count once, and the cells of a mesh fill it
        without gaps; volumes are positive whichever way the cells are numbered.
        Multiplied by a cell-centered value and summed, they give its integral, see
        :meth:`Dataset.integrate <tecio.Dataset.integrate>`.

        Returns:
            Located: ``float64`` values of the cell-centered shape of the zone.

        Raises:
            ValueError: If the dataset has no grid, or a grid variable is not nodal
                in this zone.

        Example:
            >>> volume = zone.cell_measures()
            >>> mass = float((zone["rho"].as_cell_centered() * volume).sum())
        """
        from ._integrals import measures, zone_mesh

        values = measures(zone_mesh(self))
        return Located.wrap(
            values.reshape(self.cell_shape), ValueLocation.CELL_CENTERED, self
        )

    def _set_group(
        self,
        kind: str,
        name: str,
        labels: tuple[str, ...],
        components: tuple[Any, ...],
        location: ValueLocation | str | None,
    ) -> None:
        """Assign *components* of the *kind* group *name*, see :meth:`set_vector`.

        Raises:
            ValueError: If there is no dataset, or the group has other components.
        """
        dataset = self.dataset
        if dataset is None:
            raise ValueError(
                f"A {kind} belongs to a dataset, add zone {self._title!r} to one first."
            )
        dataset._check_group_name(kind, name)
        names = self._group_names(kind, name)
        if names is not None and len(names) != len(labels):
            raise ValueError(
                f"The {kind} {name!r} has {len(names)} components, got {len(labels)}."
            )
        new = names is None
        if new:
            names = tuple(check_name(f"{name}_{label}") for label in labels)
        kind_location = None if location is None else as_value_location(location)
        plan = self._plan_group(kind, name, names, components, kind_location)
        by_label = dict(zip(labels, names, strict=True))
        if new:
            # The dataset as it will be: the components of another group are not
            # taken, and the other zones hold them at one location. An existing
            # group changes in this zone only, which the plan checked
            dataset._check_group(
                kind, name, by_label, planned=(self, plan.values[names[0]][1])
            )
        # Everything is checked, nothing has changed so far
        replaced = []
        for var_name in names:
            if var_name not in self.variables:
                dataset._append_variable(var_name)
                continue
            var = self.variables[var_name]
            old = var._values
            if old is not None and plan.values[var_name][0] is not old:
                replaced.append((
                    var,
                    [z for z in var._sharing_zones() if z is not self],
                ))
        self._commit(plan)
        for var, others in replaced:
            self._warn_unshared(var, others)
        if new:
            dataset._commit_group(kind, name, by_label)

    def _plan_group(
        self,
        kind: str,
        name: str,
        names: Sequence[str],
        components: Sequence[Any],
        location: ValueLocation | None,
    ) -> _Plan:
        """Check the *components* of a group against this zone, changing nothing.

        All components get one value location: the one asked for, else the one of
        located arrays, else the one the variables have in this zone, else the one the
        shapes fit. A constant takes the location of the arrays.

        Returns:
            The plan to store the components with :meth:`_commit`.

        Raises:
            ValueError: If a component does not fit the zone, or the components are
                at different value locations.
        """
        items = {
            var_name: self._prepare(var_name, component, location)
            for var_name, component in zip(names, components, strict=True)
        }

        def mixed(found: Mapping[str, ValueLocation]) -> str:
            where = ", ".join(f"{n} {loc.name.lower()}" for n, loc in found.items())
            return (
                f"The components of the {kind} {name!r} must be at one value location "
                f"in zone {self._title!r}, got {where}."
            )

        def located(found: Mapping[str, ValueLocation]) -> dict[str, _Item]:
            loc = next(iter(found.values()))
            return {
                n: item if item.location is not None else replace(item, location=loc)
                for n, item in items.items()
            }

        stated = {n: item.location for n, item in items.items() if item.location}
        if len(set(stated.values())) > 1:
            raise ValueError(mixed(stated))
        if not stated:
            held = {
                n: var._location
                for n in names
                if n in self.variables
                and (var := self.variables[n])._values is not None
            }
            if len(set(held.values())) == 1:
                stated = held
        if stated:
            items = located(stated)
        plan = self._plan_values(items)
        found = {n: plan.values[n][1] for n in names}
        if len(set(found.values())) > 1:
            arrays = {n: loc for n, loc in found.items() if np.ndim(items[n].array)}
            if len(set(arrays.values())) != 1:
                raise ValueError(mixed(found))
            # Constants fill the location of the arrays
            items = located(arrays)
            plan = self._plan_values(items)
        loc = plan.values[names[0]][1]
        dataset = self.dataset
        if loc is ValueLocation.CELL_CENTERED and dataset is not None:
            grid = [n for n in names if n in dataset.grid]
            if grid:
                raise ValueError(f"Grid variable {grid[0]!r} must stay nodal.")
        return plan

    def set_passive(self, variables: Iterable[int | str] | int | str) -> None:
        """Make variables passive in this zone, the only way to drop their data.

        Zones that share the data keep it, and a variable that is passive already is
        left as it is.

        Args:
            variables: Names or 0-based indices of the variables.

        Example:
            >>> zone.set_passive(["p", "t"])
        """
        keys: list[int | str]
        if isinstance(variables, (int, str, np.integer)):
            keys = [int(variables) if isinstance(variables, np.integer) else variables]
        else:
            keys = list(variables)
        for key in keys:
            self.variables[key].set_passive()

    def to_dict(self) -> dict[str, npt.NDArray[Any]]:
        """Return the active variables as ``{name: array}``, without copying."""
        if any(var._values is not None for var in self._vars):
            self._require_initialized()
        return {var._name: var._values for var in self._vars if var._values is not None}

    def _position(self, var: Variable) -> int:
        """Return the 0-based index of *var* in this zone."""
        return self._vars.index(var)

    def _var_auxdata(self, name: str) -> AuxData:
        """Return the auxiliary data of variable *name*, kept by the dataset if any."""
        dataset = self.dataset
        store = self._var_aux if dataset is None else dataset._var_aux
        aux = store.get(name)
        if aux is None:
            aux = store[name] = AuxData()
        return aux

    def _rename_variable(self, var: Variable, name: str) -> None:
        """Rename *var*, in every zone when this zone belongs to a dataset.

        Raises:
            ValueError: If another variable has the new name.
        """
        if check_name(name) == var._name:
            return
        dataset = self.dataset
        if dataset is not None:
            dataset.rename_variable(var._name, name)
            return
        if name in self.variables:
            raise ValueError(f"Variable {name!r} already exists.")
        aux = self._var_aux.pop(var._name, None)
        if aux is not None:
            self._var_aux[name] = aux
        var._name = name
        self._varlist = None

    def _rename_variables(self, names: Mapping[str, str]) -> None:
        """Rename variables of a zone without a dataset, ``{old name: new name}``."""
        if not names:
            return
        for var in self._vars:
            var._name = names.get(var._name, var._name)
        self._var_aux = {
            names.get(name, name): aux for name, aux in self._var_aux.items()
        }
        self._varlist = None

    def _conform(self, names: Sequence[str]) -> None:
        """Put the variables in the order of *names*, passive where one is missing."""
        current = self._vars
        if len(current) == len(names) and all(
            var._name == name for var, name in zip(current, names, strict=True)
        ):
            return
        by_name = {var._name: var for var in current}
        ref: weakref.ReferenceType[Zone] = weakref.ref(self)
        variables: list[Variable] = []
        for name in names:
            var = by_name.get(name)
            variables.append(Variable._passive(name, ref) if var is None else var)
        self._vars = variables
        self._varlist = None

    # -- Fitting data to the zone ------------------------------------------------------

    def _set_values(
        self,
        var: Variable,
        values: npt.ArrayLike | Variable | PassiveVariable,
        location: ValueLocation | None,
        dtype: npt.DTypeLike | None = None,
        *,
        check_group: bool = True,
    ) -> None:
        """Assign *values* to *var* after checking them against this zone.

        The location is the one asked for, else the one a located array carries,
        else the one *var* has here, else the one the shape fits.

        A component of a vector or tensor keeps the location of the other
        components, unless *check_group* is false: files are read as they are.

        Raises:
            TypeError: If *values* is ``None``.
            ValueError: If the values do not fit, are passive for a variable that has
                data, or would put a component of a vector or tensor at another
                location than the rest.
        """
        if values is None:
            raise TypeError(NONE_MESSAGE)
        if _is_passive_value(values):
            if var._values is not None:
                raise ValueError(
                    f"Variable {var._name!r} has data in zone {self._title!r}, use "
                    "set_passive() to make it passive."
                )
            return
        item = self._prepare(var._name, values, location, dtype)
        old = var._values
        kept = item.location is None and old is not None
        if kept:
            item = _Item(item.array, var._location, item.dims)
        try:
            plan = self._plan_values({var._name: item})
        except ValueError as error:
            if not kept:
                raise
            raise ValueError(
                f"{error} The variable holds {var._location.name} data in this "
                "zone. Assign a located array (as_nodal(), as_cell_centered()) or "
                "use Variable.set_values(values, value_location=...) to change it."
            ) from None
        array, kind = plan.values[var._name]
        dataset = self.dataset
        if (
            kind is ValueLocation.CELL_CENTERED
            and dataset is not None
            and var._name in dataset.grid
        ):
            raise ValueError(f"Grid variable {var._name!r} must stay nodal.")
        if check_group and dataset is not None:
            mismatch = dataset._component_mismatch(self, var._name, kind)
            if mismatch:
                raise ValueError(mismatch)
        others = []
        if old is not None and array is not old:
            others = [z for z in var._sharing_zones() if z is not self]
        self._commit(plan)
        self._warn_unshared(var, others)

    def _warn_unshared(
        self, var: Variable, others: Sequence[Zone], stacklevel: int = 4
    ) -> None:
        """Warn that *var* of this zone no longer shares its data with *others*."""
        if not others:
            return
        titles = ", ".join(repr(z._title) for z in others[:_TITLES])
        if len(others) > _TITLES:
            titles += f" and {len(others) - _TITLES} more"
        warnings.warn(
            f"Variable {var._name!r} of zone {self._title!r} no longer shares "
            f"its data with zone(s) {titles}.",
            SharingWarning,
            stacklevel=stacklevel,
        )

    def _targets(
        self, dims: tuple[int, int, int] | None
    ) -> dict[ValueLocation, tuple[tuple[int, ...], tuple[int, ...] | None]]:
        """Return the shape of each value location, canonical and padded to 3D.

        The padded shape is ``None`` for a zone that is not ORDERED.
        """
        if dims is None:
            return {
                ValueLocation.NODAL: ((self.num_nodes,), None),
                ValueLocation.CELL_CENTERED: ((self.num_elements,), None),
            }
        cells = _cell_dims(dims)
        axes = _active_axes(dims)
        return {
            ValueLocation.NODAL: (tuple(dims[a] for a in axes), dims),
            ValueLocation.CELL_CENTERED: (tuple(cells[a] for a in axes), cells),
        }

    def _fit_to(
        self,
        dims: tuple[int, int, int] | None,
        arr: npt.NDArray[Any],
        location: ValueLocation | None,
        name: str = "",
    ) -> tuple[npt.NDArray[Any], ValueLocation]:
        """Return *arr* in the canonical shape of the zone, and its value location.

        The array is returned as is when it has that shape, so shared data stays
        shared. A constant fills the zone, at the nodes unless *location* says
        otherwise. *dims* are the ordered dimensions, ``None`` for other zone types.

        Raises:
            ValueError: If the array has no valid form for the location, or fits
                both the nodes and the cells and *location* is not given.
        """
        targets = self._targets(dims)
        kinds = (ValueLocation.NODAL, ValueLocation.CELL_CENTERED)
        if location is not None:
            kinds = (location,)
        if arr.ndim == 0:
            return np.full(targets[kinds[0]][0], arr[()], dtype=arr.dtype), kinds[0]
        hits = []
        for kind in kinds:
            fitted = _match(arr, *targets[kind])
            if fitted is not None:
                hits.append((fitted, kind))
        if len(hits) == 1:
            return hits[0]
        label = f"Variable {name!r}: " if name else ""
        if hits:
            raise ValueError(
                f"{label}values of shape {arr.shape} fit both the nodes and the cells "
                f"of zone {self._title!r}. State the location, location='nodal' or "
                "location='cell' in add_variable."
            )
        wanted = "" if location is None else f" as {location.name}"
        options = []
        for kind in (ValueLocation.NODAL, ValueLocation.CELL_CENTERED):
            canonical, padded = targets[kind]
            forms = [str(canonical)]
            if padded is not None and padded != canonical:
                forms.append(str(padded))
            if padded is not None and len(canonical) > 1:
                forms.append(f"flat ({math.prod(canonical)},)")
            options.append(f"{kind.name.lower()} {' or '.join(forms)}")
        raise ValueError(
            f"{label}values of shape {arr.shape} do not fit zone "
            f"{self._title!r}{wanted}. Valid shapes: {'; '.join(options)}."
        )

    def validate(
        self,
        raise_errors: bool = True,
        *,
        variables: Iterable[int | str] | int | str | None = None,
        format: str | None = None,  # noqa: A002
        precision: DataType | str | None = None,
    ) -> list[str]:
        """Check that the zone is consistent and can be written.

        The zone must be initialized if it holds data, every variable must pass
        :meth:`Variable.validate`, and the zone needs as many active nodal variables,
        its own or shared, as the dimension of its cells, one at least, since
        without coordinates it cannot be plotted. A zone with no active variable has
        nothing to check, :meth:`Dataset.write` decides what to do with it.

        Args:
            raise_errors: Raise one ``ValueError`` that lists every problem. If
                false, return the problems instead.
            variables: Variables to check, names or 0-based indices. Defaults to all.
            format: ``"plt"``, ``"szplt"`` or ``"dat"``, to also check that the data
                can be stored exactly in that format.
            precision: Storage precision of PLT and DAT files, ``"single"`` or
                ``"double"``. By default the narrowest that holds every variable
                checked exactly, as :meth:`Dataset.write` chooses it.

        Returns:
            The problems found, an empty list if there are none.

        Raises:
            ValueError: If there are problems and *raise_errors* is true, or *format*
                is not a Tecplot format.
        """
        fmt, kind = check_format(format), check_precision(precision)
        chosen = self._vars if variables is None else self._select(variables)
        if kind is None:
            kind = file_precision(
                (var._values.dtype for var in chosen if var._values is not None), fmt
            )
        dataset = self.dataset
        solution = dataset is not None and dataset.file_type is FileType.SOLUTION
        problems = self._problems(chosen, fmt, kind)
        problems += self._writable_problems(chosen, solution)
        return finish(problems, raise_errors)

    def _select(self, variables: Iterable[int | str] | int | str) -> list[Variable]:
        """Return the variables of this zone named by *variables*."""
        if isinstance(variables, (int, str)):
            return [self.variables[variables]]
        return [self.variables[key] for key in variables]

    def _problems(
        self, variables: Sequence[Variable], fmt: str | None, precision: DataType
    ) -> list[str]:
        """Return what is inconsistent in *variables* of this zone."""
        problems: list[str] = []
        if self._zone_type is not ZoneType.ORDERED and self._conn is None:
            problems.append(
                f"Zone {self._title!r} has no connectivity yet. {self._assign_hint()}"
            )
        active = [var for var in variables if var._values is not None]
        if not active:
            return problems
        if not self.is_initialized:
            return [
                f"Zone {self._title!r} is not initialized, its dimensions are "
                "unknown. Assign a nodal array or call zone.initialize(dimensions=...) "
                "first."
            ]
        for var in active:
            problems.extend(var._problems(fmt, precision))
        return problems

    def _format_problem(self, fmt: str | None) -> str | None:
        """Return why a file of format *fmt* cannot hold this zone, if it cannot."""
        if fmt is None or self._zone_type not in _UNSUPPORTED_ZONES.get(fmt, ()):
            return None
        return (
            f"Zone {self._title!r} is a {self._zone_type.name} zone, which "
            f"{fmt.upper()} files cannot hold."
        )

    def _writable_problems(
        self, variables: Sequence[Variable], solution: bool = False
    ) -> list[str]:
        """Return a problem if *variables* lack the nodal variables the zone needs.

        A SOLUTION file takes the grid from its GRID file, so it needs none.
        """
        active = [var for var in variables if var._values is not None]
        if solution or not active or not self.is_initialized or self._conn_missing():
            return []
        nodal = sum(var._location is ValueLocation.NODAL for var in active)
        needed = max(1, self.cell_dimension)
        if nodal >= needed:
            return []
        return [
            f"Zone {self._title!r} has {self.cell_dimension}D cells and needs at "
            f"least {needed} active nodal variable(s), the coordinates for "
            f"instance, but has {nodal} among the variables checked. Passive "
            "variables and cell-centered ones do not count."
        ]

    def _expected_shape(self, location: ValueLocation) -> tuple[int, ...]:
        """Return the shape that arrays at *location* have in this zone."""
        dims = self._dims if self._zone_type is ZoneType.ORDERED else None
        return self._targets(dims)[location][0]

    def _prepare(
        self,
        name: str,
        values: Any,
        location: ValueLocation | None,
        dtype: npt.DTypeLike | None = None,
    ) -> _Item:
        """Return assigned *values* as an array, with its location and source.

        The source is the zone that holds the array when *values* is a variable or
        a whole stored located array, or else a zone of the dataset that holds the
        same array for this variable. Its dimensions and location are checked
        against what is asked for here.

        Raises:
            ValueError: If *location* differs from the one of the source.
            RuntimeError: If *values* is a variable of a zone that is not
                initialized.
        """
        item = _unwrap(values)
        kind = self._merge_location(location, item.location)
        array = as_values(item.array, dtype)
        dims = item.dims if array is item.array else None
        if dims is None and array.ndim:
            owner = self._find_array_owner(name, array)
            if owner is not None:
                dims = owner[0]
                kind = self._merge_location(kind, owner[1])
        return _Item(array, kind, dims)

    def _find_array_owner(
        self, name: str, arr: npt.NDArray[Any]
    ) -> tuple[tuple[int, int, int], ValueLocation] | None:
        """Return the dimensions and location of the zone that holds *arr* as *name*.

        Assigning an array that another zone holds for the same variable shares it,
        and the zones then need the same dimensions and value location.

        Returns:
            ``None`` if no initialized zone of the dataset holds the array.
        """
        dataset = self.dataset
        if dataset is None:
            return None
        group = dataset._shares.get((id(arr), name))
        if group is None:
            return None
        for var in group.members.values():
            zone = var.zone
            if (
                zone is not None
                and zone is not self
                and var._data is arr
                and zone._dims is not None
            ):
                return zone._dims, var._location
        return None

    def _grid_names(self) -> set[str]:
        """Return the names of the grid variables, those of the dataset or guessed."""
        from ._dataset import _guess_grid

        dataset = self.dataset
        if dataset is not None and dataset.grid:
            return set(dataset.grid)
        return set(_guess_grid([var._name for var in self._vars]))

    def _shared_dims(self, items: Mapping[str, _Item]) -> tuple[int, int, int] | None:
        """Return the dimensions of the zones that *items* are shared from.

        Raises:
            ValueError: If they differ from each other or from the zone's own.
        """
        shared: tuple[int, int, int] | None = None
        for name, item in items.items():
            held = item.dims
            if held is None:
                continue
            if self._dims is not None and held != self._dims:
                raise ValueError(
                    f"Variable {name!r} cannot be shared with a zone of dimensions "
                    f"{held}, zone {self._title!r} has {self._dims}. Shared "
                    "variables need identical dimensions."
                )
            if shared is not None and held != shared:
                raise ValueError(
                    f"Variable {name!r} is shared from zones with dimensions {shared} "
                    f"and {held}."
                )
            shared = held
        return shared

    def _plan_values(
        self,
        items: Mapping[str, _Item],
        dims: tuple[int, int, int] | None = None,
    ) -> _Plan:
        """Check *items*, ``{name: item}``, and return how to store them.

        Nothing changes until :meth:`_commit`. The nodal arrays of an
        uninitialized ordered zone set its dimensions, or *dims* does, or the
        dimensions of the zone that an array is shared from. Everything held
        until then is checked against them too, and stays as it is if any of it
        does not fit.

        Returns:
            The plan, to be stored with :meth:`_commit`.

        Raises:
            ValueError: If an array does not fit the zone, or is shared between
                zones of different dimensions.
        """
        if self._zone_type is not ZoneType.ORDERED:
            return _Plan(
                None,
                {
                    name: self._fit_to(None, item.array, item.location, name)
                    for name, item in items.items()
                },
            )
        shared = self._shared_dims(items)
        current = self._dims
        if current is not None:
            return _Plan(
                None,
                {
                    name: self._fit_to(current, item.array, item.location, name)
                    for name, item in items.items()
                },
            )
        # Uninitialized: everything held so far is checked together with the new data
        entries: dict[str, tuple[npt.NDArray[Any], ValueLocation | None]] = {}
        for var in self._vars:
            if var._values is not None and var._name not in items:
                entries[var._name] = (var._values, var._location)
        for name, item in items.items():
            entries[name] = (item.array, item.location)
        dims = dims or shared or self._infer_dims(entries, self._grid_names())
        if dims is None:
            # Constants and cell centered arrays wait for the dimensions
            return _Plan(
                None,
                {
                    name: (arr, location or ValueLocation.NODAL)
                    for name, (arr, location) in entries.items()
                    if name in items
                },
            )
        # An array with no location that fits the nodes is nodal, so the arrays that
        # gave the dimensions are never taken for cell centered data
        axes = _active_axes(dims)
        nodal = (tuple(dims[a] for a in axes), dims)
        return _Plan(
            dims,
            {
                name: self._fit_to(
                    dims,
                    arr,
                    location
                    or (
                        ValueLocation.NODAL if _match(arr, *nodal) is not None else None
                    ),
                    name,
                )
                for name, (arr, location) in entries.items()
            },
        )

    def _commit(self, plan: _Plan) -> None:
        """Store what :meth:`_plan_values` checked."""
        if plan.dims is not None:
            self._dims = plan.dims
        by_name = {var._name: var for var in self._vars}
        for name, (arr, kind) in plan.values.items():
            var = by_name[name]
            var._values, var._location = arr, kind

    def _merge_location(
        self, location: ValueLocation | None, given: ValueLocation | None
    ) -> ValueLocation | None:
        """Return the value location asked for, checked against the one carried.

        Raises:
            ValueError: If the two differ.
        """
        if location is not None and given is not None and location is not given:
            raise ValueError(
                f"The values are {given.name} but {location.name} was asked for, "
                "convert them with as_nodal() or as_cell_centered() first."
            )
        return location or given

    # -- Connectivity: classic finite-element zones ------------------------------------

    def _node_conn(self) -> NodeMap | None:
        """Return the node map, ``None`` if not assigned yet.

        Raises:
            AttributeError: If the zone is not a classic FE zone.
        """
        if self._zone_type not in CLASSIC_FE_TYPES:
            raise AttributeError(f"A {self._zone_type.name} zone has no node map")
        return cast("NodeMap | None", self._conn)

    def _node_conn_required(self) -> NodeMap:
        """Return the node map of a classic FE zone.

        Raises:
            AttributeError: If the zone is not a classic FE zone.
            ValueError: If the node map is not assigned yet.
        """
        conn = self._node_conn()
        if conn is None:
            self._require_connectivity()
        assert conn is not None  # narrowed: the check above raises
        return conn

    @property
    def nodes_per_cell(self) -> int:
        """Nodes per cell of a classic FE zone, fixed by its zone type."""
        self._node_conn()
        return _NODES_PER_ELEM[self._zone_type]

    @property
    def node_map(self) -> npt.NDArray[np.integer] | None:
        """Node connectivity ``(num_elements, nodes_per_cell)`` of a classic FE zone.

        ``None`` while the zone has only its sizes, a zone made from ``num_nodes`` and
        ``num_elements``. Assigning a node map checks it against them. Once it is
        assigned, a new one must have the same number of cells, and replaces the
        connectivity and drops the face neighbors. Assigning the node map of another
        zone shares it.
        """
        conn = self._node_conn()
        return None if conn is None else self._guard_connectivity(conn.node_map)

    @node_map.setter
    def node_map(self, node_map: npt.ArrayLike) -> None:
        self._node_conn()
        if isinstance(node_map, SharedArray) and node_map._stored is not None:
            node_map = node_map._stored  # keep the identity that marks sharing
        new = _as_node_map(
            self._zone_type, node_map, self.num_nodes, None, None, self.num_elements
        )
        self._conn = new
        self._sizes = None

    @property
    def face_neighbor_mode(self) -> FaceNeighborMode | None:
        """Face-neighbor mode of a classic FE zone, ``None`` without connections."""
        conn = self._node_conn()
        return None if conn is None else conn.face_neighbor_mode

    @property
    def num_face_connections(self) -> int | None:
        """Number of face-neighbor connections of a classic FE zone, else ``None``."""
        flat = self.get_face_connections()
        mode = self.face_neighbor_mode
        if flat is None or mode is None:
            return None
        return count_face_connections(flat, mode)

    def get_face_connections(
        self, reshape: bool = False
    ) -> npt.NDArray[np.integer] | None:
        """Return the face-neighbor connections of a classic FE zone, else ``None``.

        The zones of a global mode are positions in the dataset. Connections to a
        zone that is not in the dataset are left out.

        Args:
            reshape: Return a ``(num_face_connections, 3 or 4)`` array for a
                one-to-one mode instead of the flat array.

        Returns:
            Flat 0-based connections, or a 2D array if *reshape* is True.

        Raises:
            ValueError: If *reshape* is True for a one-to-many mode, which is ragged.
        """
        conn = self._node_conn()
        if conn is None:
            return None
        flat, mode = conn.face_neighbors, conn.face_neighbor_mode
        if flat is None or mode is None:
            return None
        if mode in GLOBAL_MODES:
            lookup = self._zone_lookup(conn.zone_frame)
            if lookup is not None:
                flat = remap_face_neighbor_zones(flat, mode, lookup)
        if not reshape:
            return flat
        if mode not in (
            FaceNeighborMode.LOCAL_ONE_TO_ONE,
            FaceNeighborMode.GLOBAL_ONE_TO_ONE,
        ):
            raise ValueError(
                f"get_face_connections(reshape=True) needs a one-to-one mode, this "
                f"zone's mode is {mode.name}."
            )
        result = reshape_face_connections(
            cast("npt.NDArray[np.int64]", flat),
            mode,
            count_face_connections(flat, mode),
        )
        assert isinstance(result, np.ndarray)  # narrowed: one-to-one modes above
        return result

    def set_face_neighbors(
        self,
        face_neighbors: npt.ArrayLike | None,
        face_neighbor_mode: FaceNeighborMode | None = None,
    ) -> None:
        """Set or remove the face-neighbor connections of a classic FE zone.

        Zones that shared the connectivity of this zone keep theirs unchanged.

        Args:
            face_neighbors: Flat 0-based connections, ``None`` to remove them. The
                zones of a global mode are positions in the dataset.
            face_neighbor_mode: Mode of the connections, LOCAL_ONE_TO_ONE if omitted.
        """
        conn = self._node_conn_required()
        flat, mode = _as_face_neighbors(face_neighbors, face_neighbor_mode)
        self._conn = NodeMap(conn.node_map, conn.num_nodes, flat, mode)

    def resolve_face_connections(self) -> int:
        """Find the cell across every face of every cell, from the node map.

        Most files do not hold face neighbors. This finds them for FETRIANGLE,
        FEQUADRILATERAL, FETETRAHEDRON and FEBRICK zones with
        :func:`~tecio.cell_face_neighbors` and stores them as LOCAL_ONE_TO_ONE
        connections, read with :meth:`get_face_connections`. Connections read from a
        file or set with :meth:`set_face_neighbors` are kept as they are. Other zone
        types are left alone: ordered and poly zones define their neighbors by
        their structure.

        Resolved connections follow from the node map, so they do not end
        connectivity sharing, and :meth:`~tecio.Dataset.write` leaves them out unless
        asked to write them.

        Returns:
            Number of face connections of the zone, 0 for a zone type without them.
        """
        conn = self._conn
        if not isinstance(conn, NodeMap) or self._zone_type not in _FACE_NODES:
            return 0
        if conn.given_neighbors is None:
            neighbors = cell_face_neighbors(conn.node_map, self._zone_type)
            cells, faces = np.nonzero(neighbors >= 0)
            if cells.size == 0:
                self._conn = NodeMap(conn.node_map, conn.num_nodes)
                return 0
            flat = np.empty((cells.size, 3), dtype=np.int64)
            flat[:, 0] = cells
            flat[:, 1] = faces
            flat[:, 2] = neighbors[cells, faces]
            self._conn = NodeMap(
                conn.node_map,
                conn.num_nodes,
                flat.ravel(),
                FaceNeighborMode.LOCAL_ONE_TO_ONE,
                resolved=True,
            )
        return self.num_face_connections or 0

    # -- Connectivity: FEMIXED zones ---------------------------------------------------

    def _section_conn(self) -> SectionMaps | None:
        """Return the sections, ``None`` if not assigned yet.

        Raises:
            AttributeError: If the zone is not FEMIXED.
        """
        if self._zone_type is not ZoneType.FEMIXED:
            raise AttributeError(f"A {self._zone_type.name} zone has no sections")
        return cast("SectionMaps | None", self._conn)

    @property
    def num_sections(self) -> int:
        """Number of sections of a FEMIXED zone, 0 until they are assigned."""
        conn = self._section_conn()
        return 0 if conn is None else len(conn.section_shapes)

    @property
    def section_shapes(self) -> tuple[FeCellShape, ...] | None:
        """Cell shape of each section of a FEMIXED zone, ``None`` until assigned."""
        conn = self._section_conn()
        return None if conn is None else conn.section_shapes

    @property
    def section_num_elements(self) -> tuple[int, ...] | None:
        """Number of cells in each section of a FEMIXED zone, ``None`` until assigned."""
        conn = self._section_conn()
        if conn is None:
            return None
        return tuple(int(m.shape[0]) for m in conn.node_maps)

    @property
    def node_maps(self) -> tuple[npt.NDArray[np.integer], ...] | None:
        """Node connectivity of each section of a FEMIXED zone, ``None`` until assigned."""
        conn = self._section_conn()
        if conn is None:
            return None
        return tuple(self._guard_connectivity(m) for m in conn.node_maps)

    def set_sections(
        self,
        cell_shapes: Sequence[FeCellShape | int | str],
        node_maps: Sequence[npt.ArrayLike],
    ) -> None:
        """Assign the sections of a FEMIXED zone, one cell shape and node map each.

        They are checked against ``num_nodes`` and ``num_elements`` of the zone, which
        the new sections must match.

        Args:
            cell_shapes: A cell shape for each section.
            node_maps: 0-based node indices ``(cells, nodes_per_cell)`` of each section.

        Raises:
            AttributeError: If the zone is not FEMIXED.
            ValueError: If the sections are malformed or disagree with the zone's sizes.
        """
        self._section_conn()
        new = _as_section_maps(
            cell_shapes, node_maps, self.num_nodes, self.num_elements
        )
        self._conn = new
        self._sizes = None

    # -- Connectivity: poly zones ------------------------------------------------------

    def _face_conn(self) -> FaceMap | None:
        """Return the face map, ``None`` if not assigned yet.

        Raises:
            AttributeError: If the zone is not a poly zone.
        """
        if self._zone_type not in POLY_TYPES:
            raise AttributeError(f"A {self._zone_type.name} zone has no face map")
        return cast("FaceMap | None", self._conn)

    @property
    def num_faces(self) -> int:
        """Number of faces of a poly zone."""
        conn = self._face_conn()
        if conn is not None:
            return conn.num_faces
        assert self._sizes is not None and self._sizes.num_faces is not None
        return self._sizes.num_faces

    @property
    def num_boundary_faces(self) -> int:
        """Number of boundary faces of a poly zone."""
        conn = self._face_conn()
        return 0 if conn is None else conn.num_boundary_faces

    @property
    def num_boundary_connections(self) -> int:
        """Total number of boundary connections of a poly zone."""
        conn = self._face_conn()
        elements = None if conn is None else conn.boundary_connection_elements
        return 0 if elements is None else int(elements.size)

    @property
    def face_nodes(self) -> npt.NDArray[np.integer] | None:
        """Flat 0-based node indices of all faces of a poly zone, in face order.

        ``None`` while the faces are not assigned, see :meth:`set_faces`.
        """
        conn = self._face_conn()
        return None if conn is None else self._guard_connectivity(conn.face_nodes)

    @property
    def face_node_counts(self) -> npt.NDArray[np.integer] | None:
        """Number of nodes of each face of a poly zone, all 2 for a polygon.

        ``None`` while the faces are not assigned.
        """
        conn = self._face_conn()
        if conn is None:
            return None
        if conn.face_node_counts is None:
            return np.full(conn.num_faces, 2, dtype=np.int64)
        return self._guard_connectivity(conn.face_node_counts)

    @property
    def face_left_elements(self) -> npt.NDArray[np.integer] | None:
        """Element on the left of each face of a poly zone, ``None`` until assigned."""
        conn = self._face_conn()
        return (
            None if conn is None else self._guard_connectivity(conn.face_left_elements)
        )

    @property
    def face_right_elements(self) -> npt.NDArray[np.integer] | None:
        """Element on the right of each face of a poly zone, ``None`` until assigned."""
        conn = self._face_conn()
        return (
            None if conn is None else self._guard_connectivity(conn.face_right_elements)
        )

    @property
    def boundary_connection_counts(self) -> npt.NDArray[np.integer]:
        """Connections of each boundary face of a poly zone."""
        conn = self._face_conn()
        counts = None if conn is None else conn.boundary_connection_counts
        return np.zeros(0, dtype=np.int64) if counts is None else counts

    @property
    def boundary_connection_elements(self) -> npt.NDArray[np.integer]:
        """0-based neighbor element of every boundary connection of a poly zone."""
        conn = self._face_conn()
        elements = None if conn is None else conn.boundary_connection_elements
        return np.zeros(0, dtype=np.int64) if elements is None else elements

    @property
    def boundary_connection_zones(self) -> npt.NDArray[np.integer]:
        """Zone of the neighbor of every boundary connection of a poly zone.

        Positions in the dataset, -1 for a zone that is not in it.
        """
        conn = self._face_conn()
        zones = None if conn is None else conn.boundary_connection_zones
        if conn is None or zones is None:
            return np.zeros(0, dtype=np.int64)
        lookup = self._zone_lookup(conn.zone_frame)
        return zones if lookup is None else apply_zone_lookup(lookup, zones)

    def set_faces(
        self,
        face_nodes: npt.ArrayLike,
        face_left_elements: npt.ArrayLike,
        face_right_elements: npt.ArrayLike,
        face_node_counts: npt.ArrayLike | None = None,
        *,
        boundary_connection_counts: npt.ArrayLike | None = None,
        boundary_connection_elements: npt.ArrayLike | None = None,
        boundary_connection_zones: npt.ArrayLike | None = None,
    ) -> None:
        """Assign the faces of a poly zone.

        They are checked against ``num_nodes``, ``num_elements`` and ``num_faces`` of
        the zone, which the new faces must match.

        Args:
            face_nodes: Flat 0-based node indices of all faces, in face order.
            face_left_elements: Element on the left of each face.
            face_right_elements: Element on the right of each face, -1 for none.
            face_node_counts: Number of nodes of each face. Required for a
                FEPOLYHEDRON zone, a polygon's faces all have 2.
            boundary_connection_counts: Connections of each boundary face.
            boundary_connection_elements: Neighbor element of every connection.
            boundary_connection_zones: Zone of every connection.

        Raises:
            AttributeError: If the zone is not a poly zone.
            ValueError: If the faces are malformed or disagree with the zone's sizes.
        """
        self._face_conn()
        new = _as_face_map(
            self._zone_type,
            self.num_nodes,
            face_nodes,
            face_node_counts,
            face_left_elements,
            face_right_elements,
            boundary_connection_counts,
            boundary_connection_elements,
            boundary_connection_zones,
            self.num_elements,
            self.num_faces,
        )
        self._conn = new
        self._sizes = None

    # -- Cross-zone references ---------------------------------------------------------

    def _zone_lookup(
        self, frame: ZoneFrame | None, out_index: Mapping[object, int] | None = None
    ) -> npt.NDArray[np.int64] | None:
        """Return the current index of each zone that cross-zone connectivity names.

        Boundary connections of poly zones and global face neighbors name other zones.
        Read from a file, they are kept as positions in *frame*, the zones of that
        file, so that they stay valid when zones are removed, reordered, or combined.
        Without a frame they are positions in the dataset.

        Args:
            frame: Zones the references were defined against, or ``None``.
            out_index: Output position of each written zone by identity token.
                ``None`` looks the zones up in the dataset.

        Returns:
            Index of every referenced zone, -1 for one that is gone, or ``None`` if
            the stored references are positions in the dataset already.
        """
        dataset = self.dataset
        zones = [self] if dataset is None else dataset._zones
        if out_index is None:
            if frame is None:
                return None
            out_index = uid_index(zones)
        elif frame is None:
            frame = tuple(zone._uid for zone in zones)
        return np.array(
            [-1 if uid is None else out_index.get(uid, -1) for uid in frame],
            dtype=np.int64,
        )

    # -- Sharing -----------------------------------------------------------------------

    def _resolve_zone(self, source: Zone | int) -> Zone:
        """Return *source* as a zone, an index is a position in the dataset.

        Raises:
            ValueError: If an index is given for a zone without a dataset.
        """
        if isinstance(source, Zone):
            return source
        dataset = self.dataset
        if dataset is None:
            raise ValueError("A zone index needs a zone that belongs to a dataset.")
        return dataset.zones[source]

    def share_variables(
        self, variables: Iterable[int | str] | int | str, source: Zone | int
    ) -> None:
        """Share variable data of another zone, for example its grid.

        Args:
            variables: Names or 0-based indices of the variables to share.
            source: Zone to share from, or its 0-based index in the dataset.

        Raises:
            ValueError: If a variable is passive in *source* or does not fit this
                zone.
        """
        source = self._resolve_zone(source)
        keys = [variables] if isinstance(variables, (int, str)) else list(variables)
        for key in keys:
            var = self.variables[key]
            var.share(source.variables[var._name])

    @property
    def shared_connectivity(self) -> int | None:
        """0-based index of the first earlier zone with the same connectivity.

        ``None`` for an ordered zone, a zone without a dataset, or the first zone
        holding the connectivity, which writes it for the later ones.
        """
        conn = self._conn
        dataset = self.dataset
        if conn is None or dataset is None:
            return None
        key = conn.key()
        for index, zone in enumerate(dataset._zones):
            if zone is self:
                return None
            other = zone._conn
            if (
                other is not None
                and zone._zone_type is self._zone_type
                and other.key() == key
            ):
                return index
        return None

    def _connectivity_zones(self) -> list[Zone]:
        """Return the zones with this connectivity, in order, if it is shared."""
        conn = self._conn
        dataset = self.dataset
        if conn is None or dataset is None:
            return []
        key = conn.key()
        members = [
            zone
            for zone in dataset._zones
            if zone._conn is not None
            and zone._zone_type is self._zone_type
            and zone._conn.key() == key
        ]
        return members if len(members) > 1 else []

    @property
    def connectivity_sharing(self) -> Sharing:
        """The zones that hold the same connectivity as this zone.

        Empty and false when the connectivity is not shared. Worked out when asked.
        """
        return Sharing(self._connectivity_zones())

    def _guard_connectivity(self, array: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Return a connectivity array, read-only when it is shared by another zone.

        The zone that owns shared connectivity gets a view that warns when it is
        changed in place.
        """
        members = self._connectivity_zones()
        if not members:
            return array
        if members[0] is self:
            titles = ", ".join(repr(z._title) for z in members)
            return guard_array(
                array,
                "source",
                f"Connectivity is shared by zones {titles}. An in-place change applies "
                "to all of them, call branch_connectivity() first to change the zones "
                "individually.",
            )
        return guard_array(
            array,
            "sharer",
            f"Connectivity of zone {self._title!r} is shared with zone "
            f"{members[0]._title!r}, so it cannot be changed in place. Assign a new "
            "array, or call branch_connectivity() first.",
        )

    def share_connectivity(self, source: Zone | int) -> None:
        """Share the connectivity of another zone of the same type and size.

        Args:
            source: Zone to share from, or its 0-based index in the dataset.

        Raises:
            ValueError: If either zone is ordered, or the zones differ in type or
                in their number of nodes or cells.
        """
        source = self._resolve_zone(source)
        conn = source._conn
        if (
            conn is None
            or self._zone_type is ZoneType.ORDERED
            or source._zone_type is not self._zone_type
            or source._share_signature() != self._share_signature()
        ):
            raise ValueError(
                f"Zone {self._title!r} cannot share the connectivity of zone "
                f"{source._title!r}: both must be finite-element zones of the same "
                "type with the same number of nodes and cells."
            )
        self._conn = conn
        self._sizes = None

    def branch_sharing(
        self, variables: Iterable[int | str] | int | str | None = None
    ) -> None:
        """Give this zone its own copy of variable data shared with other zones.

        Args:
            variables: Names or 0-based indices to branch, all variables if omitted.
        """
        if variables is None:
            selected: list[Variable] = list(self._vars)
        elif isinstance(variables, (int, str)):
            selected = [self.variables[variables]]
        else:
            selected = [self.variables[key] for key in variables]
        for var in selected:
            var.branch()

    def branch_connectivity(self) -> None:
        """Give this zone its own copy of connectivity shared with other zones."""
        conn = self._conn
        dataset = self.dataset
        if conn is None or dataset is None:
            return
        key = conn.key()
        if any(
            zone is not self and zone._conn is not None and zone._conn.key() == key
            for zone in dataset._zones
        ):
            self._conn = conn.copy()

    # -- Slicing -----------------------------------------------------------------------

    def isel(
        self,
        indexers: Mapping[str, int | slice] | None = None,
        *,
        squeeze: bool = True,
        deep: bool = False,
        **indexers_kwargs: int | slice,
    ) -> Zone:
        """Return the part of an ordered zone selected by node indices.

        The axes are ``i``, ``j`` and ``k``, an index is an integer or a slice of
        the nodes of that axis, as in :meth:`xarray.Dataset.isel`. An axis that is
        not named is kept whole. Nodal variables are cut at the selected nodes.
        Cell-centered variables keep the cells between them: ``i=slice(10, 50)``
        keeps cells 10 to 48. A single node, from an integer or a slice, keeps the
        cell above it, the one below it for the last node. A step larger than one
        keeps the cell above each selected node as it is, the values are not
        averaged.

        Args:
            indexers: ``{"i": index, ...}``. May be combined with keywords.
            squeeze: An integer index removes the axis, so ``k=-1`` of an IJK zone
                gives an IJ zone and ``i=0`` gives a zone of the old J and K. With
                ``False``, or for a slice of one node, the axis is kept with one
                node and the data is the same.
            deep: Copy the data. By default the arrays are views of the data of this
                zone wherever a slice allows it, so writing to one changes the
                other and a small slice keeps the whole array alive. Strided views
                are stored and written as they are.
            **indexers_kwargs: ``i=...``, ``j=...``, ``k=...``.

        Returns:
            A new zone that belongs to no dataset. The title, solution time, strand
            and auxiliary data are copied, as are the boundary properties, which
            are those of the whole zone, set them again for a slice at another
            boundary. Passive variables stay passive. The normalized state of
            the data is kept.

        Raises:
            TypeError: If the zone is not ordered, or an index is not an integer
                or a slice.
            ValueError: If the zone has no dimensions yet, an axis is not ``i``,
                ``j`` or ``k``, or a slice selects nothing.
            IndexError: If an integer is out of range.

        Example:
            >>> plane = zone.isel(k=-1)  # the last K plane, an IJ zone
            >>> coarse = zone.isel(i=slice(None, None, 2), j=slice(10, 50))
            >>> line = zone.isel(i=0, j=0)  # the K line
        """
        return self._isel(indexers, indexers_kwargs, squeeze, deep, {})

    def _isel(
        self,
        indexers: Mapping[str, int | slice] | None,
        keywords: Mapping[str, int | slice],
        squeeze: bool,
        deep: bool,
        memo: dict[tuple[Any, ...], npt.NDArray[Any]],
    ) -> Zone:
        """Return the zone :meth:`isel` describes.

        The arrays cut from the same array in the same way are the same array while
        the *memo* is shared, so zones that share data still do.

        Raises:
            TypeError: If the zone is not ordered.
            ValueError: If the zone has no dimensions, or an axis is wrong.
        """
        if self._zone_type is not ZoneType.ORDERED:
            raise TypeError(
                f"Only ordered zones can be indexed, zone {self._title!r} is "
                f"{self._zone_type.name}."
            )
        dims = self._dims
        if dims is None:
            raise ValueError(
                f"Zone {self._title!r} has no dimensions yet, set its data first."
            )
        keys: dict[str, int | slice] = {}
        for source in (indexers or {}, keywords):
            for name, key in source.items():
                axis = str(name).lower()
                if axis not in ("i", "j", "k"):
                    raise ValueError(f"Unknown axis {name!r}, use 'i', 'j' or 'k'.")
                if axis in keys:
                    raise ValueError(f"Axis {axis!r} is indexed twice.")
                keys[axis] = key
        picks = tuple(
            _pick(axis, size, keys.get(axis, slice(None)), squeeze)
            for axis, size in zip("ijk", dims, strict=True)
        )
        kept = [len(p.nodes) for p in picks if not p.drop]
        new_dims = _pad3(tuple(kept))
        node_shape = _natural(new_dims)
        cell_shape = tuple(_cell_dims(new_dims)[a] for a in _active_axes(new_dims))

        zone = self._copy(None)
        zone._uid = object()
        zone._dims = new_dims
        node_index = tuple(p.index(True) for p in picks)
        cell_index = tuple(p.index(False) for p in picks)
        for var in zone._vars:
            values = var._values
            if values is None:
                continue
            nodal = var._location is ValueLocation.NODAL
            key = (id(values), nodal, tuple((p.nodes, p.cells, p.drop) for p in picks))
            cut = memo.get(key)
            if cut is None:
                form = dims if nodal else _cell_dims(dims)
                view = values.reshape(form)[node_index if nodal else cell_index]
                cut = view.reshape(node_shape if nodal else cell_shape)
                if deep:
                    cut = cut.copy()
                carry_state(values, cut)
                memo[key] = cut
            var._values = cut
        return zone

    # -- Filtering ---------------------------------------------------------------------

    def where(
        self,
        condition: Condition,
        other: Any = np.nan,
        *,
        drop: bool = False,
        cells: CellRule = "all",
    ) -> Zone:
        """Return this zone with *other* wherever *condition* is false.

        As :meth:`xarray.DataArray.where`: the zone keeps its shape and
        connectivity, and the values that do not meet the condition become
        *other*, ``nan`` by default, which a plot leaves out. Integer variables
        become floating point to hold ``nan``. In a zone of surface or volume
        cells the grid variables keep their values, as xarray keeps coordinates,
        since a plot needs finite coordinates. A line zone fills them too, so a
        line plot breaks there.

        With ``drop=True`` what is not kept is cut away, and what is left of it
        is still filled:

        * An ordered zone drops each I, J or K index at which nothing is kept,
          and stays ordered. A 1-D zone so keeps the points that meet the
          condition. Cell-centered data has no values between nodes that were not
          neighbors, so dropping indices between kept ones raises for it.
        * A finite-element zone keeps the cells that meet the condition, and the
          nodes those cells use, renumbered. FEMIXED sections left empty are
          dropped, face neighbors too.

        Args:
            condition: A :class:`~tecio.Criterion` such as
                ``tecio.var("Mach") > 1``, a boolean array of the zone's nodes or
                cells, or a function of the zone that returns one.
            other: The number put where the condition is false.
            drop: Cut away what is not kept instead of filling it.
            cells: How a cell meets a nodal condition: ``"all"`` of its nodes
                meet it, or ``"any"`` of them does. A node meets a cell-centered
                condition when any cell around it does.

        Returns:
            A new zone that belongs to no dataset. Arrays that change are new,
            the others are those of this zone. Title, solution time, strand,
            auxiliary data and passive variables are kept.

        Raises:
            ValueError: If ``drop=True`` and nothing meets the condition, cell
                data would lose its cells, *cells* is not ``"all"`` or ``"any"``,
                or an array does not fit the zone, or fits both its nodes and its
                cells and has no location.
            TypeError: If *other* is not a real number.
            NotImplementedError: If cells of a polygonal or polyhedral zone are
                dropped.

        Example:
            >>> fast = zone.where(tecio.var("Mach") > 1.0)
            >>> upper = zone.where(tecio.var("y") >= tecio.var("x"), drop=True)
        """
        if cells not in ("all", "any"):
            raise ValueError(f"cells is 'all' or 'any', got {cells!r}.")
        zone = where_zone(self, condition, cells, other, drop)
        if zone is None:
            raise ValueError(f"Nothing in zone {self._title!r} meets the condition.")
        return zone

    def to_fe(self) -> Zone:
        """Return this ordered zone as a finite-element zone.

        An I zone becomes FELINESEG, an IJ zone FEQUADRILATERAL and an IJK zone
        FEBRICK, by its axes of more than one node, so an I by 1 by K zone is
        FEQUADRILATERAL. Nodes and cells are numbered as the ordered zone stores
        its arrays, I fastest, so a nodal array of the result is the ordered one
        raveled in Fortran order. Cells keep the orientation of the I, J, K axes.

        Returns:
            A new zone that belongs to no dataset, with copied arrays. Title,
            solution time, strand, auxiliary data and passive variables are kept.

        Raises:
            TypeError: If the zone is not ordered.
            ValueError: If it has no dimensions yet, or is a single node.

        Example:
            >>> fe = zone.to_fe()
            >>> fast = fe.where(tecio.var("Mach") > 1.0, drop=True)
        """
        return ordered_to_fe(self, {})

    def to_ordered(self) -> Zone:
        """Return this finite-element zone as an ordered zone, if it is one block.

        A FELINESEG, FEQUADRILATERAL or FEBRICK zone whose cells make one
        structured block, as a CFD grid written cell by cell, becomes an ordered
        zone: I, J and K follow the first, second and third axes of the cells (in
        Tecplot's node order, corner 0 to corners 1, 3 and 4). The test is of the
        connectivity alone, so the cells may be of any shape, stretched, skewed or
        curved, but every cell must be oriented alike, as :meth:`to_fe` makes them,
        its corners wound the same way and starting at the same corner of the
        block, and the block must not wrap around, meet itself at a seam or
        collapse to a pole. ``zone.to_fe().to_ordered()`` gives back the ordered
        zone, with index dimensions of one node dropped.

        Returns:
            A new zone that belongs to no dataset, with permuted copies of the
            arrays. Title, solution time, strand, auxiliary data and passive
            variables are kept; face-neighbor connections are left out, with a
            warning, and references to the cells from other zones no longer hold.

        Raises:
            TypeError: If the zone is not FELINESEG, FEQUADRILATERAL or FEBRICK.
            ValueError: If its cells do not make one structured block, with the
                reason.

        Example:
            >>> block = ds.zones["fluid"].to_ordered()
            >>> wall = block["P"][0]  # the I = 0 plane, the wall if I starts there
        """
        return fe_to_ordered(self, {})

    # -- Copying -----------------------------------------------------------------------

    def copy(self, deep: bool = False) -> Zone:
        """Return a copy of this zone that belongs to no dataset.

        Args:
            deep: Copy the data and connectivity arrays. By default the copy
                references the same arrays, so it shares them with this zone when
                both are in one dataset.

        Returns:
            The new zone.
        """
        return self._copy({} if deep else None)

    def __copy__(self) -> Zone:
        return self._copy(None)

    def __deepcopy__(self, memo: dict[int, Any]) -> Zone:
        return self._copy({})

    def _copy(
        self, memo: dict[int, Any] | None, names: Sequence[str] | None = None
    ) -> Zone:
        """Return a copy holding the variables *names*, all of them by default.

        With *memo*, each distinct array and connectivity is copied once, so zones
        copied with the same *memo* keep sharing among themselves.
        """
        zone = object.__new__(type(self))
        zone._init_base(
            self._title, self._zone_type, self._solution_time, self._strand_id, None
        )
        # The copy is the same zone to cross-zone references
        zone._uid = self._uid
        zone._auxdata = self._auxdata.copy()
        zone._ref_props = dict(self._ref_props)
        zone._dims = self._dims
        zone._sizes = self._sizes
        conn = self._conn
        if conn is not None and memo is not None:
            copied = memo.get(id(conn))
            if copied is None:
                copied = memo[id(conn)] = conn.copy()
            conn = copied
        zone._conn = conn

        ref: weakref.ReferenceType[Zone] = weakref.ref(zone)
        variables = (
            self._vars if names is None else [self.variables[name] for name in names]
        )
        zone._vars = [var._copy_to(ref, memo) for var in variables]
        dataset = self.dataset
        store = self._var_aux if dataset is None else dataset._var_aux
        for var in variables:
            aux = store.get(var._name)
            if aux:
                zone._var_aux[var._name] = aux.copy()
        return zone
