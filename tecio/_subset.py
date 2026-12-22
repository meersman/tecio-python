"""Zones made from part of a zone: filtered by a criterion, or ordered made FE."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt

from ._constants import ValueLocation, ZoneType
from ._criteria import CellRule, Criterion, Mask, cell_mask
from ._nondim import carry_state

if TYPE_CHECKING:
    from ._zone import Zone

__all__ = ["Condition", "ordered_to_fe", "where_zone"]

#: What selects the part of a zone: a criterion, a function of the zone that
#: returns a boolean array, or such an array
Condition: TypeAlias = Criterion | Callable[["Zone"], Any] | npt.ArrayLike

# The FE zone type of an ordered zone of 1, 2 or 3 active axes
_FE_TYPE = {1: ZoneType.FELINESEG, 2: ZoneType.FEQUADRILATERAL, 3: ZoneType.FEBRICK}
# Corners of a cell as offsets along its active axes, in Tecplot's node order
_CORNERS = {
    1: ((0,), (1,)),
    2: ((0, 0), (1, 0), (1, 1), (0, 1)),
    3: (
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ),
}


def _mask(
    zone: Zone, condition: Condition, location: ValueLocation, cells: CellRule
) -> Mask:
    """Return *condition* in *zone* as a boolean array at *location*.

    Raises:
        ValueError: If the array does not fit the zone at either location, or a
            nodal one is asked of a cell-centered one.
    """
    if isinstance(condition, Criterion):
        return condition.mask(zone, location, cells)
    found = condition(zone) if callable(condition) else condition
    at = getattr(found, "location", None)
    values = np.asarray(found, dtype=bool)
    nodal, cell = tuple(zone.shape), tuple(zone.cell_shape)
    if at is None:
        if values.shape == (nodal if location is ValueLocation.NODAL else cell):
            at = location
        elif values.shape in (nodal, cell):
            at = ValueLocation.NODAL if values.shape == nodal else location
        else:
            raise ValueError(
                f"A mask of shape {values.shape} does not fit zone {zone.title!r}, "
                f"its nodal arrays are {nodal} and its cell arrays {cell}."
            )
    if at is location:
        return values
    if location is ValueLocation.NODAL:
        raise ValueError(
            f"The condition is cell-centered in zone {zone.title!r}, it has no "
            "value at the nodes."
        )
    return cell_mask(zone, values, cells)


def where_zone(zone: Zone, condition: Condition, cells: CellRule) -> Zone | None:
    """Return the part of *zone* where *condition* is true, ``None`` if none is.

    Raises:
        TypeError: If the zone is ordered with more than one active axis.
        NotImplementedError: If the zone is polygonal or polyhedral.
        ValueError: If a 1-D ordered zone holds cell-centered data, or the
            condition does not fit the zone.
    """
    zone_type = zone.zone_type
    if zone_type is ZoneType.ORDERED:
        if len(zone.active_axes) > 1:
            raise TypeError(
                f"Zone {zone.title!r} is ordered with {len(zone.active_axes)} axes, "
                "filtering cells would break its I, J, K structure. Make it a "
                "finite-element zone first with to_fe(), or cut index ranges with "
                "isel()."
            )
        return _where_line(zone, condition)
    if zone_type in (ZoneType.FEPOLYGON, ZoneType.FEPOLYHEDRON):
        raise NotImplementedError(
            f"Filtering {zone_type.name} zone {zone.title!r} is not supported yet."
        )
    keep = _mask(zone, condition, ValueLocation.CELL_CENTERED, cells)
    if not keep.any():
        return None
    if zone_type is ZoneType.FEMIXED:
        return _where_sections(zone, keep)
    node_map = zone.node_map
    if node_map is None:
        raise ValueError(f"Zone {zone.title!r} has no node map yet.")
    nodes, new_map = np.unique(node_map[keep], return_inverse=True)
    new_map = new_map.reshape(-1, node_map.shape[1]).astype(node_map.dtype)
    return _rebuild(zone, zone_type, nodes, keep, _node_map(new_map, len(nodes)))


def _where_sections(zone: Zone, keep: Mask) -> Zone:
    """Return the cells *keep* of FEMIXED *zone*, dropping sections left empty."""
    from ._zone import SectionMaps

    maps = zone.node_maps or ()
    counts = [len(m) for m in maps]
    parts = np.split(keep, np.cumsum(counts)[:-1])
    kept = [
        (shape, m[part])
        for shape, m, part in zip(zone.section_shapes or (), maps, parts, strict=True)
        if part.any()
    ]
    nodes = np.unique(np.concatenate([m.ravel() for _, m in kept]))
    renumber = np.full(zone.num_nodes, -1, dtype=kept[0][1].dtype)
    renumber[nodes] = np.arange(len(nodes), dtype=renumber.dtype)
    conn = SectionMaps(
        tuple(shape for shape, _ in kept),
        tuple(renumber[m] for _, m in kept),
        len(nodes),
    )
    return _rebuild(zone, ZoneType.FEMIXED, nodes, keep, conn)


def _where_line(zone: Zone, condition: Condition) -> Zone | None:
    """Return the points of 1-D ordered *zone* where *condition* is true.

    Raises:
        ValueError: If the zone holds cell-centered data.
    """
    centered = [
        v.name
        for v in zone.variables
        if not v.is_passive() and v.value_location is ValueLocation.CELL_CENTERED
    ]
    if centered:
        raise ValueError(
            f"Zone {zone.title!r} holds cell-centered variables {centered}, which "
            "have no values once points between them are removed. Make them nodal "
            "with zone[name] = zone[name].as_nodal() first."
        )
    keep = _mask(zone, condition, ValueLocation.NODAL, "all")
    if not keep.any():
        return None
    dims = list(zone.dimensions)
    dims[zone.active_axes[0]] = int(keep.sum())
    new = _detached(zone)
    new._dims = (dims[0], dims[1], dims[2])
    for var in new._vars:
        if var._values is not None:
            var._values = _taken(var._values, keep)
    return new


def _rebuild(
    zone: Zone, zone_type: ZoneType, nodes: npt.NDArray[Any], cells: Any, conn: Any
) -> Zone:
    """Return *zone* made *zone_type* with connectivity *conn*, keeping *nodes*.

    *cells* indexes the cells kept, a mask or indices. Face neighbors are dropped,
    they no longer apply.
    """
    new = _detached(zone)
    new._zone_type = zone_type
    new._dims = None
    new._sizes = None
    new._conn = conn
    for var in new._vars:
        values = var._values
        if values is None:
            continue
        nodal = var.value_location is ValueLocation.NODAL
        var._values = _taken(values.ravel(order="F"), nodes if nodal else cells)
    return new


def _taken(values: npt.NDArray[Any], index: Any) -> npt.NDArray[Any]:
    """Return *values* at *index*, a new array with the nondimensional state."""
    taken = np.ascontiguousarray(values[index])
    carry_state(values, taken)
    return taken


def _detached(zone: Zone) -> Zone:
    """Return a copy of *zone* that is a new zone to cross-zone references."""
    new = zone._copy(None)
    new._uid = object()
    return new


def _node_map(node_map: npt.NDArray[np.integer], num_nodes: int) -> Any:
    from ._zone import NodeMap

    return NodeMap(node_map, num_nodes)


def ordered_to_fe(zone: Zone, memo: dict[Any, Any]) -> Zone:
    """Return ordered *zone* as a FELINESEG, FEQUADRILATERAL or FEBRICK zone.

    Arrays raveled from the same array are the same array while *memo* is shared,
    so zones that share data still do, and zones of the same dimensions share
    their connectivity.

    Raises:
        TypeError: If the zone is not ordered.
        ValueError: If it has no dimensions yet, or is a single node.
    """
    if zone.zone_type is not ZoneType.ORDERED:
        raise TypeError(
            f"Zone {zone.title!r} is {zone.zone_type.name}, only ordered zones are "
            "made finite-element zones."
        )
    if not zone.is_initialized:
        raise ValueError(f"Zone {zone.title!r} has no dimensions yet.")
    dims = zone.dimensions
    axes = [axis for axis, n in enumerate(dims) if n > 1]
    if not axes:
        raise ValueError(f"Zone {zone.title!r} is a single node, it has no cells.")
    new = _detached(zone)
    new._zone_type = _FE_TYPE[len(axes)]
    new._dims = None
    new._sizes = None
    conn = memo.get(("connectivity", dims))
    if conn is None:
        conn = memo[("connectivity", dims)] = _ordered_node_map(dims, axes)
    new._conn = conn
    for var in new._vars:
        values = var._values
        if values is None:
            continue
        flat = memo.get(id(values))
        if flat is None:
            flat = np.asarray(values).ravel(order="F")
            if not flat.flags.writeable or np.shares_memory(flat, values):
                flat = flat.copy()
            carry_state(values, flat)
            memo[id(values)] = flat
        var._values = flat
    return new


def _ordered_node_map(dims: tuple[int, int, int], axes: list[int]) -> Any:
    """Return the connectivity of the cells of an ordered zone of *dims*."""
    strides = (1, dims[0], dims[0] * dims[1])
    cell_counts = [dims[axis] - 1 for axis in axes]
    # First node of each cell, cells numbered as cell-centered arrays are stored
    first = np.zeros(int(np.prod(cell_counts)), dtype=np.int64)
    for axis, index in zip(
        axes, np.indices(cell_counts).reshape(len(axes), -1, order="F"), strict=True
    ):
        first += index * strides[axis]
    offsets = [
        sum(step * strides[axis] for step, axis in zip(corner, axes, strict=True))
        for corner in _CORNERS[len(axes)]
    ]
    node_map = first[:, None] + np.asarray(offsets, dtype=np.int64)
    num_nodes = dims[0] * dims[1] * dims[2]
    index_type = np.int32 if num_nodes <= np.iinfo(np.int32).max else np.int64
    return _node_map(node_map.astype(index_type), num_nodes)
