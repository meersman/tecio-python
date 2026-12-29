"""Zones made from part of a zone: filtered by a condition, or ordered made FE."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from numbers import Real
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt

from ._constants import ValueLocation, ZoneType
from ._criteria import ANYWHERE, CellRule, Criterion, Mask, cell_mask, face_nodes
from ._located import PassiveVariable
from ._nondim import carry_state
from ._variable import as_values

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


class _Keep:
    """What a condition keeps of a zone, at the nodes and at the cells.

    The other location is worked out when asked: a cell is kept when all or any of
    its nodes are (*cells*), a node when any cell around it is, so a kept cell
    keeps all its nodes. *cut* indexes both, after a zone is cut to the part kept.
    """

    def __init__(
        self, zone: Zone, values: Mask, at: ValueLocation | None, cells: CellRule
    ) -> None:
        self._zone = zone
        self._cells = cells
        self.cut: dict[ValueLocation, Any] = {}
        if at is ANYWHERE:
            # The same everywhere, as for a passive variable: no conversion needed
            same = bool(values)
            self._masks: dict[ValueLocation, Mask] = {
                ValueLocation.NODAL: np.full(zone.shape, same),
                ValueLocation.CELL_CENTERED: np.full(zone.cell_shape, same),
            }
            at = ValueLocation.NODAL
        else:
            self._masks = {at: values}
        self.at: ValueLocation = at

    def full(self, location: ValueLocation) -> Mask:
        """Return the mask of the whole zone at *location*."""
        found = self._masks.get(location)
        if found is None:
            source = self._masks[self.at]
            if location is ValueLocation.CELL_CENTERED:
                found = cell_mask(self._zone, source, self._cells)
            else:
                found = _node_mask(self._zone, source)
            self._masks[location] = found
        return found

    def given(self, location: ValueLocation) -> bool:
        """Return whether the condition has values of its own at *location*."""
        return location in self._masks

    def __call__(self, location: ValueLocation) -> Mask:
        """Return the mask at *location* of the part kept."""
        values = self.full(location)
        index = self.cut.get(location)
        return values if index is None else index(values)


def _keep(zone: Zone, condition: Condition, cells: CellRule) -> _Keep:
    """Return what *condition* keeps of *zone*.

    Raises:
        ValueError: If an array does not fit the zone, or fits both locations and
            has none.
    """
    if isinstance(condition, Criterion):
        values, at = condition._evaluate(zone, cells)
        return _Keep(zone, values, at, cells)
    found = condition(zone) if callable(condition) else condition
    if isinstance(found, PassiveVariable):
        # A function of a variable that is passive here: nothing meets it, as
        # for a Criterion
        return _Keep(zone, np.asarray(False), ANYWHERE, cells)
    at = getattr(found, "location", None)
    values = np.asarray(found, dtype=bool)
    nodal, cell = tuple(zone.shape), tuple(zone.cell_shape)
    if at is not None:
        # The location tells nodes from cells, the shape must still fit them
        expected = nodal if at is ValueLocation.NODAL else cell
        if values.shape != expected:
            raise ValueError(
                f"A {at.name.lower()} mask of shape {values.shape} does not fit "
                f"zone {zone.title!r}, whose {at.name.lower()} arrays are "
                f"{expected}."
            )
    else:
        if values.shape == nodal == cell:
            raise ValueError(
                f"A mask of shape {values.shape} fits both the nodes and the cells "
                f"of zone {zone.title!r}. Give it a location: build it from "
                "zone[name], or use a tecio.var() criterion."
            )
        if values.shape == nodal:
            at = ValueLocation.NODAL
        elif values.shape == cell:
            at = ValueLocation.CELL_CENTERED
        else:
            raise ValueError(
                f"A mask of shape {values.shape} does not fit zone {zone.title!r}, "
                f"its nodal arrays are {nodal} and its cell arrays {cell}."
            )
    return _Keep(zone, values, at, cells)


def _node_mask(zone: Zone, kept: Mask) -> Mask:
    """Return the nodes of the cells *kept* of *zone*.

    Raises:
        ValueError: If a classic FE zone has no node map yet.
    """
    zone_type = zone.zone_type
    if zone_type is ZoneType.ORDERED:
        nodes = np.zeros(zone.shape, dtype=bool)
        if nodes.size == 1:
            nodes[...] = kept.any()
            return nodes
        for corner in np.ndindex(*(2,) * nodes.ndim):
            index = tuple(
                slice(step, n - 1 + step)
                for step, n in zip(corner, nodes.shape, strict=True)
            )
            nodes[index] |= kept
        return nodes
    nodes = np.zeros(zone.num_nodes, dtype=bool)
    if zone_type in (ZoneType.FEPOLYGON, ZoneType.FEPOLYHEDRON):
        # The nodes of every face of a kept cell
        corners, counts = face_nodes(zone)
        near = np.zeros(len(counts), dtype=bool)
        for side in (zone.face_left_elements, zone.face_right_elements):
            elements = np.asarray(side, dtype=np.int64)
            valid = elements >= 0
            near[valid] |= kept[elements[valid]]
        nodes[corners[np.repeat(near, counts)]] = True
        return nodes
    if zone_type is ZoneType.FEMIXED:
        maps = zone.node_maps or ()
        parts = np.split(kept, np.cumsum([len(m) for m in maps])[:-1])
        for node_map, part in zip(maps, parts, strict=True):
            nodes[node_map[part]] = True
        return nodes
    node_map = zone.node_map
    if node_map is None:
        raise ValueError(f"Zone {zone.title!r} has no node map yet.")
    nodes[node_map[kept]] = True
    return nodes


def where_zone(
    zone: Zone, condition: Condition, cells: CellRule, other: Any, drop: bool
) -> Zone | None:
    """Return *zone* where *condition* is true, *other* elsewhere.

    With *drop*, what is not kept is cut away first, see :meth:`Zone.where`, and
    ``None`` is returned if nothing is kept.

    Raises:
        NotImplementedError: If a polygonal or polyhedral zone is cut.
        ValueError: If an ordered zone with cell-centered data is cut out of
            order, or the condition does not fit the zone.
    """
    _check_other(other)
    keep = _keep(zone, condition, cells)
    if not drop:
        # Same cells and nodes: the same zone to cross-zone references
        return _filled(zone._copy(None), zone, keep, other)
    zone_type = zone.zone_type
    if zone_type is ZoneType.ORDERED:
        cut = _cut_ordered(zone, keep)
    elif zone_type in (ZoneType.FEPOLYGON, ZoneType.FEPOLYHEDRON):
        raise NotImplementedError(
            f"Dropping cells of {zone_type.name} zone {zone.title!r} is not "
            "supported yet, fill them with drop=False."
        )
    else:
        cut = _cut_fe(zone, keep)
    return None if cut is None else _filled(cut, zone, keep, other)


def _check_other(other: Any) -> None:
    """Check that *other* is a real number, the value of every array it fills.

    Raises:
        TypeError: If it is not.
    """
    value = other.item() if isinstance(other, np.ndarray) and other.ndim == 0 else other
    kind = np.asarray(other).dtype.kind
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or kind not in "iuf"  # NumPy makes a Fraction, or an object, an object
    ):
        raise TypeError(
            f"other is the number put where the condition is false, got {other!r}."
        )


def _filled(new: Zone, zone: Zone, keep: _Keep, other: Any) -> Zone:
    """Return *new*, a part of *zone*, with *other* where *keep* is false.

    The grid of a zone of surface or volume cells keeps its values, a plot needs
    finite coordinates. A line breaks where its coordinates are *other*.
    """
    grid = zone._grid_names() if new.cell_dimension > 1 else set()
    for var in new._vars:
        values = var._values
        if values is None or var._name in grid:
            continue
        kept = keep(var.value_location)
        if kept.all():
            continue
        # Checked as any array put in a zone, so the zone stays valid
        filled = as_values(np.where(kept.reshape(values.shape), values, other))
        carry_state(values, filled)
        var._values = filled
    return new


def _cut_fe(zone: Zone, keep: _Keep) -> Zone | None:
    """Return the cells *keep* keeps of FE or FEMIXED *zone*, ``None`` if none.

    Raises:
        ValueError: If a classic FE zone has no node map yet.
    """
    kept = keep.full(ValueLocation.CELL_CENTERED)
    if not kept.any():
        return None
    if zone.zone_type is ZoneType.FEMIXED:
        nodes, conn = _cut_sections(zone, kept)
    else:
        node_map = zone.node_map
        if node_map is None:
            raise ValueError(f"Zone {zone.title!r} has no node map yet.")
        nodes, new_map = np.unique(node_map[kept], return_inverse=True)
        new_map = new_map.reshape(-1, node_map.shape[1]).astype(node_map.dtype)
        conn = _node_map(new_map, len(nodes))
    keep.cut = {
        ValueLocation.NODAL: lambda values: values[nodes],
        ValueLocation.CELL_CENTERED: lambda values: values[kept],
    }
    new = _detached(zone)
    new._dims = None
    new._sizes = None
    new._conn = conn  # face neighbors no longer apply
    for var in new._vars:
        if var._values is not None:
            nodal = var.value_location is ValueLocation.NODAL
            var._values = _taken(var._values, nodes if nodal else kept)
    return new


def _cut_sections(zone: Zone, kept: Mask) -> tuple[npt.NDArray[Any], Any]:
    """Return the nodes and connectivity of the cells *kept* of FEMIXED *zone*."""
    from ._zone import SectionMaps

    maps = zone.node_maps or ()
    parts = np.split(kept, np.cumsum([len(m) for m in maps])[:-1])
    sections = [
        (shape, m[part])
        for shape, m, part in zip(zone.section_shapes or (), maps, parts, strict=True)
        if part.any()
    ]
    nodes = np.unique(np.concatenate([m.ravel() for _, m in sections]))
    renumber = np.full(zone.num_nodes, -1, dtype=sections[0][1].dtype)
    renumber[nodes] = np.arange(len(nodes), dtype=renumber.dtype)
    conn = SectionMaps(
        tuple(shape for shape, _ in sections),
        tuple(renumber[m] for _, m in sections),
        len(nodes),
    )
    return nodes, conn


def _cut_ordered(zone: Zone, keep: _Keep) -> Zone | None:
    """Return ordered *zone* without the I, J, K planes where nothing is kept.

    As xarray drops labels: a node index of an axis stays if anything at it is
    kept, an index of cells keeps the nodes of the cells. ``None`` if nothing is
    kept.

    Raises:
        ValueError: If planes between kept ones go and the zone holds cell-centered
            data, which has no values between nodes that were not neighbors.
    """
    from ._zone import _active_axes, _cell_dims, _natural, _pad3

    mask = keep.full(keep.at)
    if not mask.any():
        return None
    dims = zone.dimensions
    axes = _active_axes(dims)
    nodes: list[npt.NDArray[np.intp]] = []
    for position, axis in enumerate(axes):
        others = tuple(a for a in range(mask.ndim) if a != position)
        hit = np.flatnonzero(mask.any(axis=others) if others else mask)
        if keep.at is ValueLocation.CELL_CENTERED and dims[axis] > 1:
            hit = np.union1d(hit, hit + 1)
        nodes.append(hit.astype(np.intp))
    gaps = any(len(n) and n[-1] - n[0] + 1 != len(n) for n in nodes)
    centered = [
        v.name
        for v in zone.variables
        if not v.is_passive() and v.value_location is ValueLocation.CELL_CENTERED
    ]
    if gaps and centered:
        raise ValueError(
            f"Zone {zone.title!r} holds cell-centered variables {centered}, which "
            "have no values once the planes between them are dropped. Make them "
            "nodal with zone[name] = zone[name].as_nodal(), or keep the planes "
            "with drop=False."
        )
    cell_counts = _cell_dims(dims)
    cells = [
        np.arange(n[0], n[-1], dtype=np.intp)
        if len(n) > 1
        else np.array([min(n[0], cell_counts[axis] - 1)], dtype=np.intp)
        for n, axis in zip(nodes, axes, strict=True)
    ]
    sizes = list(dims)
    for n, axis in zip(nodes, axes, strict=True):
        sizes[axis] = len(n)
    new_dims = _pad3(tuple(sizes))
    node_shape = _natural(new_dims)
    cell_shape = tuple(_cell_dims(new_dims)[a] for a in _active_axes(new_dims))

    def at_nodes(values: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return values[np.ix_(*nodes)].reshape(node_shape)

    def at_cells(values: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return values[np.ix_(*cells)].reshape(cell_shape)

    keep.cut = {ValueLocation.NODAL: at_nodes, ValueLocation.CELL_CENTERED: at_cells}
    new = _detached(zone)
    new._dims = new_dims
    for var in new._vars:
        values = var._values
        if values is not None:
            nodal = var.value_location is ValueLocation.NODAL
            cut = (at_nodes if nodal else at_cells)(values)
            carry_state(values, cut)
            var._values = cut
    return new


def _taken(values: npt.NDArray[Any], index: Any) -> npt.NDArray[Any]:
    """Return *values* at *index*, a new array with the normalized state."""
    taken = np.ascontiguousarray(values.ravel(order="F")[index])
    carry_state(values, taken)
    return taken


def _detached(zone: Zone) -> Zone:
    """Return a copy of *zone* that is a new zone to cross-zone references.

    For a zone whose cells change: references to its cells by number no longer
    hold.
    """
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
    # Cells keep their numbers: the same zone to cross-zone references
    new = zone._copy(None)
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


def fe_to_ordered(zone: Zone, memo: dict[Any, Any]) -> Zone:
    """Return FELINESEG, FEQUADRILATERAL or FEBRICK *zone* as an ordered zone.

    The cells must make one structured block: every cell oriented alike, as
    :meth:`Zone.to_fe <tecio.Zone.to_fe>` makes them, and the block neither
    wrapping around nor holding a node twice. Arrays permuted from the same
    array are the same array while *memo* is shared, and zones of the same
    connectivity are walked once.

    Raises:
        TypeError: If the zone is not one of those types.
        ValueError: If its cells do not make one structured block.
    """
    dim = {ZoneType.FELINESEG: 1, ZoneType.FEQUADRILATERAL: 2, ZoneType.FEBRICK: 3}
    if zone.zone_type not in dim:
        raise TypeError(
            f"Zone {zone.title!r} is {zone.zone_type.name}, only FELINESEG, "
            "FEQUADRILATERAL and FEBRICK zones are made ordered zones."
        )
    from ._zone import NodeMap

    conn = zone._conn
    if not isinstance(conn, NodeMap):
        raise ValueError(f"Zone {zone.title!r} has no connectivity yet.")
    # The block depends on the node map, the number of nodes and the cells'
    # dimension; the node map is kept in the entry so that its id is not reused
    key = ("lattice", id(conn.node_map), conn.num_nodes, dim[zone.zone_type])
    found = memo.get(key)
    if found is None:
        try:
            found = structured_block(
                np.asarray(conn.node_map), conn.num_nodes, dim[zone.zone_type]
            )
        except ValueError as error:
            found = str(error)  # refused once, for every zone that shares it
        memo[key] = (conn.node_map, found)
    else:
        found = found[1]
    if isinstance(found, str):
        raise ValueError(f"Zone {zone.title!r}: {found}")
    cells, nodes = found
    given = conn.given_neighbors
    if given is not None and given.size:
        warnings.warn(
            f"Zone {zone.title!r}: an ordered zone holds no face-neighbor "
            "connections, they are left out.",
            stacklevel=3,
        )
    # Cells are numbered anew: references to them by number no longer hold
    new = _detached(zone)
    new._zone_type = ZoneType.ORDERED
    shape = (*nodes.shape, 1, 1)
    new._dims = (int(shape[0]), int(shape[1]), int(shape[2]))
    new._conn = None
    new._sizes = None
    for var in new._vars:
        values = var._values
        if values is None:
            continue
        # Shared only where both the array and its permutation are shared
        index = cells if var._location is ValueLocation.CELL_CENTERED else nodes
        array_key = ("array", id(values), id(index))
        found_array = memo.get(array_key)
        if found_array is None:
            out = np.asarray(values)[index]
            carry_state(values, out)
            memo[array_key] = (values, out)
        else:
            out = found_array[1]
        var._values = out
    return new


def structured_block(
    node_map: npt.NDArray[np.integer], num_nodes: int, dim: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the cells and nodes of *node_map* as a structured block.

    The walk follows each cell to the one whose first corner is its next
    corner along an axis, from the one cell whose first corner is no cell's
    next corner. It needs nothing of the coordinates, only that every cell is
    oriented alike, and checks every corner of every cell before it returns.

    Returns:
        The cell at each ``(i, j, k)`` of the block, and the node at each grid
        point, both with one axis per cell axis, I first.

    Raises:
        ValueError: If the cells do not make one structured block, with the
            reason.
    """
    cells_count = node_map.shape[0]
    corners = _CORNERS[dim]
    ahead = [corners.index(tuple(int(a == b) for b in range(dim))) for a in range(dim)]
    if cells_count == 0:
        raise ValueError("it has no cells.")
    ordered = np.sort(node_map, axis=1)
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError(
            "a cell repeats a node (a collapsed cell, as at a pole), which no grid "
            "point of an ordered zone can stand for."
        )
    del ordered

    def at_corner(corner: int) -> npt.NDArray[np.int64]:
        """Return the cell with each node at *corner*, -1 where none has.

        Raises:
            ValueError: If a node is at *corner* of two cells.
        """
        column = node_map[:, corner]
        if np.bincount(column, minlength=num_nodes).max() > 1:
            raise ValueError(
                "cells are not oriented alike, or make more than one block: a node "
                f"is corner {corner} of two cells."
            )
        cell = np.full(num_nodes, -1, dtype=np.int64)
        cell[column] = np.arange(cells_count)
        return cell

    first = at_corner(0)
    is_ahead = np.zeros(num_nodes, dtype=bool)
    for corner in ahead:
        at_corner(corner)  # checked alike
        is_ahead[node_map[:, corner]] = True
    seeds = np.flatnonzero(~is_ahead[node_map[:, 0]])
    if seeds.size != 1:
        reason = (
            "the cells wrap around, as an O-grid or a periodic block"
            if seeds.size == 0
            else "they make more than one block, or are not oriented alike"
        )
        raise ValueError(
            f"its cells have {seeds.size} corner cells, not one: {reason}."
        )
    block = np.asarray(seeds[0], dtype=np.int64)  # no axes, one per axis walked
    for axis in range(dim):
        steps = [block]
        while True:
            step = first[node_map[steps[-1], ahead[axis]]]
            if (step < 0).all():
                break
            if (step < 0).any() or len(steps) * block.size >= cells_count:
                raise ValueError(
                    "its cells do not make one structured block: grid lines of "
                    "different lengths, or cells that wrap around."
                )
            steps.append(step)
        block = np.stack(steps, axis=-1)
    if (
        block.size != cells_count
        or (np.bincount(block.ravel(), minlength=cells_count) != 1).any()
    ):
        raise ValueError(
            f"its cells do not make one structured block: {block.size} of "
            f"{cells_count} cells lie in the block walked."
        )
    nodes = np.full(tuple(n + 1 for n in block.shape), -1, dtype=np.int64)
    for corner, offset in enumerate(corners):
        target = nodes[
            tuple(slice(o, o + n) for o, n in zip(offset, block.shape, strict=True))
        ]
        given = node_map[block, corner]
        if ((target >= 0) & (target != given)).any():
            raise ValueError(
                "its cells do not make one structured block: neighbors disagree on "
                "the node at a grid point."
            )
        target[...] = given
    used = np.bincount(nodes.ravel(), minlength=num_nodes)
    if used.max() > 1:
        raise ValueError(
            "a node is at more than one grid point (a seam where the block meets "
            "itself), which an ordered zone cannot share."
        )
    if used.size > num_nodes or used.min() == 0:
        raise ValueError(
            f"{int((used == 0).sum())} of its nodes are in no cell, and an ordered "
            "zone has no place for them."
        )
    return block, nodes
