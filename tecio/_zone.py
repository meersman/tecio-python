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

    zone["p"]  # ndarray | None, same as zone.get_array("p")
    zone["p"] = p  # create or replace, value location inferred from the size
    zone["p"] = None  # passive
    zone["x"] = other["x"]  # share the array of another zone

Sharing:
    Zones share variable data, and connectivity, by holding the same array objects.
    Sharing is found from the arrays when the dataset is written, so removing,
    reordering, or combining zones needs no bookkeeping. See
    :meth:`Zone.share_variables`, :meth:`Zone.share_connectivity`,
    :meth:`Zone.branch_sharing`, and :meth:`Zone.branch_connectivity`.

Ordered zone arrays have shape ``(I, J, K)`` for nodal and ``(I-1, J-1, K-1)``
(floored at 1) for cell-centered variables, trailing dimensions of 1 may be left out.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast, overload

import numpy as np
import numpy.typing as npt

from ._auxdata import AuxData
from ._constants import FaceNeighborMode, FeCellShape, ValueLocation, ZoneType
from ._containers import VariableList, select_variable_arrays
from ._elements import _FACE_NODES, CELL_SHAPE_DIMENSION, cell_face_neighbors
from ._reader import _NODES_PER_ELEM, reshape_face_connections
from ._utils import public_dir
from ._variable import Variable, as_value_location, as_values, check_name
from ._writer import _as_cell_shape, _check_section_node_map, count_face_connections

if TYPE_CHECKING:
    from ._dataset import Dataset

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
    "face_neighbors",
    "face_neighbor_mode",
})
_MIXED_ARGS: frozenset[str] = frozenset({"cell_shapes", "node_maps", "num_nodes"})
_POLY_ARGS: frozenset[str] = frozenset({
    "num_nodes",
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


def _pad3(shape: tuple[int, ...]) -> tuple[int, int, int]:
    """Return *shape* padded with trailing ones to three dimensions."""
    padded = shape + (1,) * (3 - len(shape))
    return (padded[0], padded[1], padded[2])


def _cell_dims(dims: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return the cell-centered dimensions of nodal *dims*."""
    return (max(dims[0] - 1, 1), max(dims[1] - 1, 1), max(dims[2] - 1, 1))


def _same_array(a: npt.NDArray[Any] | None, b: npt.NDArray[Any] | None) -> bool:
    """Return whether two optional arrays are the same object or hold equal values."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    return a.shape == b.shape and bool(np.array_equal(a, b))


def _copy_array(arr: npt.NDArray[Any] | None) -> npt.NDArray[Any] | None:
    return None if arr is None else arr.copy()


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


def _as_node_map(
    zone_type: ZoneType,
    node_map: npt.ArrayLike | None,
    num_nodes: int | None,
    face_neighbors: npt.ArrayLike | None,
    face_neighbor_mode: FaceNeighborMode | None,
) -> NodeMap:
    """Return the validated connectivity of a classic finite-element zone.

    Raises:
        ValueError: If the node map is missing or malformed.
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
    flat, mode = _as_face_neighbors(face_neighbors, face_neighbor_mode)
    return NodeMap(arr, top if num_nodes is None else int(num_nodes), flat, mode)


def _as_section_maps(
    cell_shapes: Sequence[FeCellShape | int | str] | None,
    node_maps: Sequence[npt.ArrayLike] | None,
    num_nodes: int | None,
) -> SectionMaps:
    """Return the validated connectivity of a FEMIXED zone.

    Raises:
        ValueError: If the sections are missing, malformed, or of mixed dimension.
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
) -> FaceMap:
    """Return the connectivity of a poly zone, checked as far as its sizes need.

    The face map is validated in full when the zone is written.

    Raises:
        ValueError: If the face map is incomplete or inconsistent.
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
    num_elements = max(int(np.max(left)), int(np.max(right))) + 1
    if num_elements < 1:
        raise ValueError("No face references an element.")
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


class Zone:
    """One zone held in memory: metadata, variables, and connectivity.

    The connectivity arguments follow the ``write_*_zone`` methods of
    :class:`~tecio.TecplotWriter` and depend on *zone_type*. All indices are 0-based.

    Args:
        title: Zone title.
        zone_type: A :class:`~tecio.ZoneType` or its name. Defaults to ORDERED.
        data: Variables as ``{name: values}``, ``None`` for a passive variable.
        value_locations: ``{name: location}`` for variables whose location cannot be
            inferred from their size.
        dimensions: Nodal ``(I[, J[, K]])`` of an ORDERED zone. Inferred from the
            largest array in *data* if omitted.
        node_map: ``(num_cells, nodes_per_cell)`` connectivity of a classic FE zone.
        num_nodes: Node count of an FE zone, inferred from its connectivity if
            omitted.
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
        "_vars",
        "_varlist",
        "_var_aux",
        "_dataset",
        "_dims",
        "_conn",
        "__weakref__",
    )

    def __init__(
        self,
        title: str = "",
        zone_type: ZoneType | str = ZoneType.ORDERED,
        data: Mapping[str, npt.ArrayLike | Variable | None] | None = None,
        *,
        value_locations: Mapping[str, ValueLocation | str] | None = None,
        dimensions: Sequence[int] | None = None,
        node_map: npt.ArrayLike | None = None,
        num_nodes: int | None = None,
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
            KeyError: If *value_locations* names a variable that is not in *data*.
        """
        zone_type = as_zone_type(zone_type)
        self._init_base(title, zone_type, solution_time, strand_id, aux)

        topology = {
            "dimensions": dimensions,
            "node_map": node_map,
            "num_nodes": num_nodes,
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
            self._conn = _as_node_map(
                zone_type, node_map, num_nodes, face_neighbors, face_neighbor_mode
            )
        elif zone_type is ZoneType.FEMIXED:
            self._conn = _as_section_maps(cell_shapes, node_maps, num_nodes)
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
            )

        if data:
            self._init_data(data, value_locations or {})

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
        self._vars: list[Variable] = []
        self._varlist: VariableList[Variable] | None = None
        self._var_aux: dict[str, AuxData] = {}
        self._dataset: weakref.ReferenceType[Dataset] | None = None
        self._dims: tuple[int, int, int] | None = None
        self._conn: Connectivity | None = None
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
        data: Mapping[str, npt.ArrayLike | Variable | None],
        value_locations: Mapping[str, ValueLocation | str],
    ) -> None:
        """Create the variables of *data*, inferring ordered dimensions if needed.

        Raises:
            KeyError: If *value_locations* names a variable that is not in *data*.
        """
        unknown = [name for name in value_locations if name not in data]
        if unknown:
            raise KeyError(f"value_locations names variables not in data: {unknown}")
        locations = {
            name: as_value_location(location)
            for name, location in value_locations.items()
        }
        arrays: dict[str, npt.NDArray[Any] | None] = {}
        for name, values in data.items():
            if isinstance(values, Variable):
                if values._values is not None:
                    locations.setdefault(name, values._location)
                values = values._values
            arrays[check_name(name)] = None if values is None else as_values(values)

        if self._zone_type is ZoneType.ORDERED and self._dims is None:
            self._dims = self._infer_dims(arrays, locations)
        ref: weakref.ReferenceType[Zone] = weakref.ref(self)
        for name, arr in arrays.items():
            var = Variable._passive(name, ref)
            if arr is not None:
                var._values, var._location = self._fit_values(arr, locations.get(name))
            self._vars.append(var)

    @staticmethod
    def _infer_dims(
        arrays: Mapping[str, npt.NDArray[Any] | None],
        locations: Mapping[str, ValueLocation],
    ) -> tuple[int, int, int] | None:
        """Return the nodal dimensions spanned by *arrays*, ``None`` if there are none.

        Nodal arrays are the largest along every axis, so the largest shape over all
        arrays not declared cell-centered gives the dimensions.

        Raises:
            ValueError: If an array has more than three dimensions.
        """
        dims: tuple[int, int, int] | None = None
        cell: npt.NDArray[Any] | None = None
        for name, arr in arrays.items():
            if arr is None or arr.ndim == 0:
                continue
            if arr.ndim > 3:
                raise ValueError(
                    f"Ordered zone arrays must be 1D, 2D, or 3D, got {arr.ndim}D."
                )
            if locations.get(name) is ValueLocation.CELL_CENTERED:
                cell = arr if cell is None else cell
                continue
            shape = _pad3(arr.shape)
            dims = (
                shape
                if dims is None
                else (
                    max(dims[0], shape[0]),
                    max(dims[1], shape[1]),
                    max(dims[2], shape[2]),
                )
            )
        if dims is None and cell is not None:
            dims = _pad3(tuple(n + 1 for n in cell.shape))
        return dims

    def __dir__(self) -> list[str]:  # pragma: no cover
        """List only the public attributes and methods.

        Returns:
            list[str]: Names of the public attributes and methods, and the dunder names.
        """
        return public_dir(self)

    def __repr__(self) -> str:  # pragma: no cover
        title = self._title
        if len(title) > 30:
            title = title[:29] + "\u2026"
        if self._zone_type is ZoneType.ORDERED:
            i, j, k = self._dims or (0, 0, 0)
            size = f"I={i}, J={j}, K={k}"
        else:
            size = f"N={self.num_nodes}, E={self.num_elements}"
        extra = f", aux={len(self._auxdata)}" if len(self._auxdata) else ""
        return f"Zone({title!r}, {self._zone_type.name}, {size}{extra})"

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
        return None if dataset is None else dataset._zones.index(self)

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
        strand_id = int(strand_id)
        if strand_id < 0:
            raise ValueError(f"strand_id must not be negative, got {strand_id}")
        self._strand_id: int = strand_id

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
        return 0 if self._dims is None else math.prod(self._dims)

    @property
    def num_elements(self) -> int:
        """Number of cells, 0 for an ordered zone without dimensions yet."""
        conn = self._conn
        if conn is not None:
            return conn.num_elements
        return 0 if self._dims is None else math.prod(_cell_dims(self._dims))

    @property
    def cell_dimension(self) -> int:
        """Spatial dimension of the cells: 1 (lines), 2 (surfaces), or 3 (volumes).

        For an ordered zone, the number of dimensions with more than one node.
        """
        conn = self._conn
        if isinstance(conn, SectionMaps):
            return CELL_SHAPE_DIMENSION[conn.section_shapes[0]]
        if conn is not None:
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

    def _share_signature(self) -> tuple[Any, ...]:
        """Return the sizes two zones must have in common to share variable data."""
        if self._conn is None:
            return ("ordered", self._dims)
        return ("fe", self._conn.num_nodes, self._conn.num_elements)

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
        return select_variable_arrays(self.variables, key)

    @overload
    def __getitem__(self, key: int | str) -> npt.NDArray[Any] | None: ...
    @overload
    def __getitem__(self, key: list[str]) -> tuple[npt.NDArray[Any] | None, ...]: ...

    def __getitem__(
        self, key: int | str | list[str]
    ) -> npt.NDArray[Any] | None | tuple[npt.NDArray[Any] | None, ...]:
        """Return variable data array(s), see :meth:`get_array`.

        Returns:
            One array for a single key, a tuple of arrays for a list of names.
        """
        return select_variable_arrays(self.variables, key)

    def __setitem__(
        self, key: int | str, values: npt.ArrayLike | Variable | None
    ) -> None:
        """Assign the data of a variable, creating it if *key* is a new name.

        A new variable is created passive in every other zone of the dataset.
        ``None`` makes the variable passive in this zone.
        """
        if isinstance(key, str) and key not in self.variables:
            self.add_variable(key, values)
        else:
            self._set_values(self.variables[key], values, None)

    def add_variable(
        self,
        name: str,
        values: npt.ArrayLike | Variable | None = None,
        *,
        value_location: ValueLocation | str | None = None,
    ) -> Variable:
        """Create a variable in this zone and, passive, in the rest of the dataset.

        Args:
            name: Name of the new variable.
            values: Data array, or ``None`` to leave the variable passive here too.
            value_location: NODAL or CELL_CENTERED, needed only when the zone has as
                many nodes as cells.

        Returns:
            The new variable of this zone.

        Raises:
            ValueError: If the variable exists already, or *values* does not fit the
                zone.
        """
        if check_name(name) in self.variables:
            raise ValueError(f"Variable {name!r} already exists.")
        location = None if value_location is None else as_value_location(value_location)
        if isinstance(values, Variable):
            if values._values is not None:
                location = location or values._location
            values = values._values
        # Check the data before the variable is created anywhere
        fitted = None if values is None else self._fit_values(values, location)

        dataset = self.dataset
        if dataset is None:
            self._vars = [*self._vars, Variable._passive(name, weakref.ref(self))]
            self._varlist = None
        else:
            dataset._append_variable(name)
        var = self._vars[-1]
        if fitted is not None:
            var._values, var._location = fitted
        return var

    def to_dict(self) -> dict[str, npt.NDArray[Any]]:
        """Return the active variables as ``{name: array}``, without copying."""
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
        values: npt.ArrayLike | Variable | None,
        location: ValueLocation | None,
    ) -> None:
        """Assign *values* to *var* after checking them against this zone."""
        if isinstance(values, Variable):
            if values._values is not None:
                location = location or values._location
            values = values._values
        if values is None:
            var._values = None
        else:
            var._values, var._location = self._fit_values(values, location)

    def _fit_values(
        self, values: npt.ArrayLike, location: ValueLocation | None
    ) -> tuple[npt.NDArray[Any], ValueLocation]:
        """Return *values* as an array that fits this zone, and its value location.

        The array is returned as is when its shape fits, so shared data stays shared.
        A scalar fills the zone. The first array of an ordered zone without
        dimensions sets them.

        Raises:
            ValueError: If the values fit neither the nodes nor the cells, or not the
                *location* asked for.
        """
        arr = as_values(values)
        if self._zone_type is ZoneType.ORDERED:
            if arr.ndim > 3:
                raise ValueError(
                    f"Ordered zone arrays must be 1D, 2D, or 3D, got {arr.ndim}D."
                )
            if self._dims is None:
                if arr.ndim == 0:
                    raise ValueError(
                        "A scalar cannot set the dimensions of an ordered zone."
                    )
                if location is ValueLocation.CELL_CENTERED:
                    self._dims = _pad3(tuple(n + 1 for n in arr.shape))
                else:
                    self._dims = _pad3(arr.shape)
            nodal: tuple[int, ...] = self._dims
            cell: tuple[int, ...] = _cell_dims(self._dims)
            shape: tuple[int, ...] = _pad3(arr.shape)
        else:
            nodal, cell, shape = (self.num_nodes,), (self.num_elements,), arr.shape

        for target, kind in (
            (nodal, ValueLocation.NODAL),
            (cell, ValueLocation.CELL_CENTERED),
        ):
            if location not in (None, kind):
                continue
            if arr.ndim == 0:
                return np.full(target, arr[()]), kind
            if shape == target:
                return arr, kind
            # A flat array holds an ordered zone in Fortran order
            if arr.ndim == 1 and arr.size == math.prod(target):
                return arr.reshape(target, order="F"), kind
        wanted = "" if location is None else f" as {location.name}"
        raise ValueError(
            f"Values of shape {arr.shape} do not fit zone {self._title!r}{wanted}: "
            f"nodal shape is {nodal}, cell-centered shape is {cell}."
        )

    # -- Connectivity: classic finite-element zones ------------------------------------

    def _node_conn(self) -> NodeMap:
        conn = self._conn
        if not isinstance(conn, NodeMap):
            raise AttributeError(f"A {self._zone_type.name} zone has no node map")
        return conn

    @property
    def nodes_per_cell(self) -> int:
        """Nodes per cell of a classic FE zone, fixed by its zone type."""
        self._node_conn()
        return _NODES_PER_ELEM[self._zone_type]

    @property
    def node_map(self) -> npt.NDArray[np.integer]:
        """Node connectivity ``(num_elements, nodes_per_cell)`` of a classic FE zone.

        Assigning a node map with the same number of cells replaces the connectivity
        and drops the face neighbors. Assigning the node map of another zone shares
        it.
        """
        return self._node_conn().node_map

    @node_map.setter
    def node_map(self, node_map: npt.ArrayLike) -> None:
        old = self._node_conn()
        new = _as_node_map(self._zone_type, node_map, old.num_nodes, None, None)
        if new.num_elements != old.num_elements:
            raise ValueError(
                f"node_map has {new.num_elements} cells, zone {self._title!r} has "
                f"{old.num_elements}."
            )
        self._conn = new

    @property
    def face_neighbor_mode(self) -> FaceNeighborMode | None:
        """Face-neighbor mode of a classic FE zone, ``None`` without connections."""
        return self._node_conn().face_neighbor_mode

    @property
    def num_face_connections(self) -> int | None:
        """Number of face-neighbor connections of a classic FE zone, else ``None``."""
        flat = self.get_face_connections()
        mode = self._node_conn().face_neighbor_mode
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
        conn = self._node_conn()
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

    def _section_conn(self) -> SectionMaps:
        conn = self._conn
        if not isinstance(conn, SectionMaps):
            raise AttributeError(f"A {self._zone_type.name} zone has no sections")
        return conn

    @property
    def num_sections(self) -> int:
        """Number of sections of a FEMIXED zone."""
        return len(self._section_conn().section_shapes)

    @property
    def section_shapes(self) -> tuple[FeCellShape, ...]:
        """Cell shape of each section of a FEMIXED zone."""
        return self._section_conn().section_shapes

    @property
    def section_num_elements(self) -> tuple[int, ...]:
        """Number of cells in each section of a FEMIXED zone."""
        return tuple(int(m.shape[0]) for m in self._section_conn().node_maps)

    @property
    def node_maps(self) -> tuple[npt.NDArray[np.integer], ...]:
        """Node connectivity of each section of a FEMIXED zone."""
        return self._section_conn().node_maps

    # -- Connectivity: poly zones ------------------------------------------------------

    def _face_conn(self) -> FaceMap:
        conn = self._conn
        if not isinstance(conn, FaceMap):
            raise AttributeError(f"A {self._zone_type.name} zone has no face map")
        return conn

    @property
    def num_faces(self) -> int:
        """Number of faces of a poly zone."""
        return self._face_conn().num_faces

    @property
    def num_boundary_faces(self) -> int:
        """Number of boundary faces of a poly zone."""
        return self._face_conn().num_boundary_faces

    @property
    def num_boundary_connections(self) -> int:
        """Total number of boundary connections of a poly zone."""
        elements = self._face_conn().boundary_connection_elements
        return 0 if elements is None else int(elements.size)

    @property
    def face_nodes(self) -> npt.NDArray[np.integer]:
        """Flat 0-based node indices of all faces of a poly zone, in face order."""
        return self._face_conn().face_nodes

    @property
    def face_node_counts(self) -> npt.NDArray[np.integer]:
        """Number of nodes of each face of a poly zone, all 2 for a polygon."""
        conn = self._face_conn()
        if conn.face_node_counts is None:
            return np.full(conn.num_faces, 2, dtype=np.int64)
        return conn.face_node_counts

    @property
    def face_left_elements(self) -> npt.NDArray[np.integer]:
        """Element on the left of each face of a poly zone."""
        return self._face_conn().face_left_elements

    @property
    def face_right_elements(self) -> npt.NDArray[np.integer]:
        """Element on the right of each face of a poly zone."""
        return self._face_conn().face_right_elements

    @property
    def boundary_connection_counts(self) -> npt.NDArray[np.integer]:
        """Connections of each boundary face of a poly zone."""
        counts = self._face_conn().boundary_connection_counts
        return np.zeros(0, dtype=np.int64) if counts is None else counts

    @property
    def boundary_connection_elements(self) -> npt.NDArray[np.integer]:
        """0-based neighbor element of every boundary connection of a poly zone."""
        elements = self._face_conn().boundary_connection_elements
        return np.zeros(0, dtype=np.int64) if elements is None else elements

    @property
    def boundary_connection_zones(self) -> npt.NDArray[np.integer]:
        """Zone of the neighbor of every boundary connection of a poly zone.

        Positions in the dataset, -1 for a zone that is not in it.
        """
        conn = self._face_conn()
        zones = conn.boundary_connection_zones
        if zones is None:
            return np.zeros(0, dtype=np.int64)
        lookup = self._zone_lookup(conn.zone_frame)
        return zones if lookup is None else apply_zone_lookup(lookup, zones)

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
            or self._conn is None
            or source._zone_type is not self._zone_type
            or source._share_signature() != self._share_signature()
        ):
            raise ValueError(
                f"Zone {self._title!r} cannot share the connectivity of zone "
                f"{source._title!r}: both must be finite-element zones of the same "
                "type with the same number of nodes and cells."
            )
        self._conn = conn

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
        zone._dims = self._dims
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
