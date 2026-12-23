"""Time series of zones: arrays over time, and zones with time as one more dimension.

A series is a list of zones with the same cells, sorted by solution time. Each
strand is a series. When every strand holds one zone, as in files that write each
sample as its own strand, the zones of the same mesh form a series instead.

Stacking a series gives one zone of the next cell dimension, its new direction
time:

- An ordered zone takes time on its first index of one node, so an I line becomes
  an I x T surface, an I x J surface an I x J x T volume and an I x K surface an
  I x T x K volume, the zone's own indices keep their meaning.
- A FELINESEG zone becomes FEQUADRILATERAL. FETRIANGLE and FEQUADRILATERAL
  zones, and FEMIXED zones of triangles and quadrilaterals, become FEBRICK, a
  triangle making a prism with repeated nodes.

Nodal values keep their nodes, one layer per time. A cell between two times
holds the cell-centered value of the earlier time, the values of the last time
have no cell. Volume zones have no direction left for time: slice them first.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from ._constants import FeCellShape, ValueLocation, ZoneType
from ._nondim import carry_state

if TYPE_CHECKING:
    from ._zone import Zone

_AXES = ("i", "j", "k")

# Corners of the cell between two times: lower layer then upper layer, in the
# order of the corners of the new cell type
_EXTRUDED = {
    2: (ZoneType.FEQUADRILATERAL, (0, 1), (1, 0)),  # bar: a b b' a'
    3: (ZoneType.FEBRICK, (0, 1, 2, 2), (0, 1, 2, 2)),  # prism as a brick
    4: (ZoneType.FEBRICK, (0, 1, 2, 3), (0, 1, 2, 3)),
}
_SURFACE_TYPES = {
    ZoneType.FELINESEG: 2,
    ZoneType.FETRIANGLE: 3,
    ZoneType.FEQUADRILATERAL: 4,
}
_SECTION_CORNERS = {
    FeCellShape.BAR: 2,
    FeCellShape.TRIANGLE: 3,
    FeCellShape.QUADRILATERAL: 4,
}


def time_series(zones: Sequence[Zone]) -> list[list[Zone]]:
    """Return *zones* as series, each sorted by solution time.

    Each strand is a series. When every strand holds one zone, as in files that
    write each sample as its own strand, the zones of the same mesh form a
    series instead: the same type and dimensions, or numbers of nodes and cells.

    Raises:
        ValueError: If a series has two zones at the same time.
    """
    strands: dict[int, list[Zone]] = {}
    for zone in zones:
        strands.setdefault(zone.strand_id, []).append(zone)
    groups: dict[Any, list[Zone]] = strands
    if len(strands) > 1 and all(len(members) == 1 for members in strands.values()):
        groups = {}
        for zone in zones:
            groups.setdefault(_mesh(zone), []).append(zone)
    series = []
    for members in groups.values():
        seen = [z.solution_time for z in members]
        if len(set(seen)) != len(seen):
            raise ValueError(
                f"Zones {[z.title for z in members]} have repeated solution times, "
                "so they are no time series. Pick the zones of one series with "
                "zones=."
            )
        series.append(sorted(members, key=lambda z: z.solution_time))
    return series


def _mesh(zone: Zone) -> tuple[Any, ...]:
    """Return what zones of one series share: type and sizes."""
    if zone.zone_type is ZoneType.ORDERED:
        return (zone.zone_type, zone.dimensions)
    return (zone.zone_type, zone.num_nodes, zone.num_elements)


def values_over_time(series: Sequence[Zone], position: int, name: str) -> npt.NDArray:
    """Return the values of variable *position* in each zone, time the last axis.

    Raises:
        ValueError: If the variable is passive in a zone, or its shape changes.
    """
    arrays = []
    for zone in series:
        values = zone._vars[position]._values
        if values is None:
            raise ValueError(f"Variable {name!r} is passive in zone {zone.title!r}.")
        arrays.append(values)
    shapes = {a.shape for a in arrays}
    if len(shapes) > 1:
        raise ValueError(
            f"Variable {name!r} changes shape over time, {sorted(shapes)}, so its "
            "zones are no time series."
        )
    return np.stack(arrays, axis=-1)


def stack_zones(
    series: Sequence[Zone], names: Sequence[str], time_name: str, axis: str | None
) -> Zone:
    """Return one zone holding *series* with time as one more dimension.

    Args:
        series: Zones with the same cells, sorted by solution time.
        names: The variable names of the dataset, in the order of the zones' data.
        time_name: Name of the new variable holding the time of each node.
        axis: Index of an ordered zone that takes time, ``"i"``, ``"j"`` or
            ``"k"``, keeping the other indices. By default time follows the
            indices of more than one node.

    Raises:
        ValueError: If there are fewer than two zones, the zones differ in type,
            dimensions or cells, a variable is passive in some zones only, the
            zone is a volume, or *axis* is not free.
        NotImplementedError: For polygonal zones.
    """
    first = series[0]
    if len(series) < 2:
        raise ValueError(
            f"Zone {first.title!r} is the only zone of its time series, a series "
            "needs two times or more. Pick its zones with zones=."
        )
    kinds = {z.zone_type for z in series}
    if len(kinds) > 1:
        raise ValueError(
            f"The zones of a time series must be of one type, got "
            f"{sorted(k.name for k in kinds)}."
        )
    kind = first.zone_type
    times = np.array([z.solution_time for z in series], dtype=np.float64)
    if kind is ZoneType.ORDERED:
        zone = _stack_ordered(series, names, times, time_name, axis)
    else:
        if axis is not None:
            raise ValueError("axis= is for ordered zones only.")
        zone = _stack_fe(series, names, times, time_name)
    last = series[-1].title
    zone.title = first.title if first.title == last else f"{first.title} to {last}"
    for key, value in first.auxdata.items():
        zone.auxdata[key] = value
    return zone


def _variables(
    series: Sequence[Zone], names: Sequence[str]
) -> list[tuple[str, ValueLocation, list[npt.NDArray[Any]]] | None]:
    """Return the name, location and arrays of each variable, None if passive.

    Raises:
        ValueError: If a variable is passive in some zones only, or changes location.
    """
    out: list[tuple[str, ValueLocation, list[npt.NDArray[Any]]] | None] = []
    for position, name in enumerate(names):
        variables = [z._vars[position] for z in series]
        passive = [v._values is None for v in variables]
        if all(passive):
            out.append(None)
            continue
        if any(passive):
            missing = series[passive.index(True)].title
            raise ValueError(
                f"Variable {name!r} is passive in zone {missing!r} but not in all "
                "zones of the time series."
            )
        where = {v._location for v in variables}
        if len(where) > 1:
            raise ValueError(f"Variable {name!r} changes value location over time.")
        arrays = [v._values for v in variables if v._values is not None]
        out.append((name, variables[0]._location, arrays))
    return out


def _new_zone(
    series: Sequence[Zone],
    names: Sequence[str],
    columns: list[tuple[str, ValueLocation, list[npt.NDArray[Any]]] | None],
    stacked: dict[str, npt.NDArray[Any]],
    time_name: str,
    time_values: npt.NDArray[Any],
    zone_type: ZoneType,
    **shape: Any,
) -> Zone:
    """Build the stacked zone from its arrays.

    Variables passive in the series are left out, so the dataset the zone joins
    makes them passive in it.

    Returns:
        The new zone, in no dataset.
    """
    from ._zone import Zone

    data: dict[str, Any] = {}
    locations: dict[str, str] = {}
    for name, column in zip(names, columns, strict=True):
        if column is None:
            continue
        data[name] = stacked[name]
        locations[name] = (
            "nodal" if column[1] is ValueLocation.NODAL else "cell_centered"
        )
    data[time_name] = time_values
    locations[time_name] = "nodal"
    return Zone(series[0].title, zone_type, data, locations=locations, **shape)


def _stack_ordered(
    series: Sequence[Zone],
    names: Sequence[str],
    times: npt.NDArray[np.float64],
    time_name: str,
    axis: str | None,
) -> Zone:
    """Stack ordered zones with time as their slowest index.

    By default the indices of one node are dropped and time follows the others,
    so an I x 1 x K surface becomes I x K x T. With *axis*, the indices stay and
    time takes that index of one node.

    Returns:
        The new zone, in no dataset.

    Raises:
        ValueError: If the dimensions differ, the zone is a volume, or *axis* is
            not an index of one node.
    """
    from ._zone import _cell_dims, _natural

    dims_seen = {z.dimensions for z in series}
    if len(dims_seen) > 1:
        raise ValueError(
            f"The zones of a time series must have the same dimensions, got "
            f"{sorted(dims_seen)}."
        )
    dims = series[0].dimensions
    count = len(series)
    if axis is None:
        spatial = tuple(n for n in dims if n > 1)
        if len(spatial) == 3:
            raise ValueError(
                f"Zone {series[0].title!r} is a volume, {dims}, with no index left "
                "for time. Slice it first, as with isel."
            )
        at = len(spatial)
        new_dims = (*spatial, count, 1, 1)[:3]
        node_shape = spatial
        cell_shape = tuple(n - 1 for n in spatial)
    else:
        index = str(axis).lower()
        if index not in _AXES:
            raise ValueError(f"Unknown axis {axis!r}, use 'i', 'j' or 'k'.")
        at = _AXES.index(index)
        if dims[at] != 1:
            raise ValueError(
                f"Index {index!r} of zone {series[0].title!r} has {dims[at]} nodes, "
                "time needs an index of one node."
            )
        new_dims = cast(
            "tuple[int, int, int]",
            tuple(count if a == at else n for a, n in enumerate(dims)),
        )
        node_shape = dims
        cell_shape = _cell_dims(dims)
    new_cells = _cell_dims(new_dims)
    new_cell_shape = tuple(new_cells[a] for a in _active(new_dims))
    columns = _variables(series, names)
    stacked: dict[str, npt.NDArray[Any]] = {}
    for column in columns:
        if column is None:
            continue
        name, location, arrays = column
        if location is ValueLocation.NODAL:
            parts = [a.reshape(node_shape) for a in arrays]
            shape = _natural(new_dims)
        else:
            # The cell between two times holds the earlier value
            parts = [a.reshape(cell_shape) for a in arrays[:-1]]
            shape = new_cell_shape
        values = (
            np.stack(parts, axis=at) if axis is None else np.concatenate(parts, axis=at)
        )
        values = values.reshape(shape)
        carry_state(arrays[0], values)
        stacked[name] = values
    expand = [1] * len(node_shape) if axis is not None else [1] * (len(node_shape) + 1)
    expand[at] = count
    full = (*node_shape[:at], count, *node_shape[at:]) if axis is None else new_dims
    time_values = np.broadcast_to(times.reshape(expand), full).reshape(
        _natural(new_dims)
    )
    return _new_zone(
        series,
        names,
        columns,
        stacked,
        time_name,
        np.ascontiguousarray(time_values),
        ZoneType.ORDERED,
        dimensions=new_dims,
    )


def _active(dims: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a for a, n in enumerate(dims) if n > 1) or (0,)


def _cells_of(zone: Zone) -> npt.NDArray[np.int64]:
    """Return the cells of a FE surface or line zone as corners, ``(cells, n)``.

    Triangles of a FEMIXED zone repeat their last corner as quadrilaterals do, so
    all cells of one zone have the same number of corners.

    Raises:
        ValueError: If the zone is a volume, or mixes lines with surfaces.
        NotImplementedError: If the zone is polygonal.
    """
    kind = zone.zone_type
    if kind in _SURFACE_TYPES:
        node_map = zone.node_map
        if node_map is None:
            raise ValueError(f"Zone {zone.title!r} has no connectivity yet.")
        return np.asarray(node_map, dtype=np.int64)
    if kind is ZoneType.FEMIXED:
        shapes = [FeCellShape(s) for s in zone.section_shapes or ()]
        corners = {_SECTION_CORNERS.get(s) for s in shapes}
        if None in corners:
            raise ValueError(
                f"Zone {zone.title!r} has volume cells, with no dimension left for "
                "time. Slice it first."
            )
        if 2 in corners and len(corners) > 1:
            raise ValueError(
                f"Zone {zone.title!r} mixes lines with surface cells, which stack to "
                "cells of two dimensions."
            )
        blocks = []
        for maps in zone.node_maps or ():
            maps = np.asarray(maps, dtype=np.int64)
            if maps.shape[1] == 3:
                maps = maps[:, (0, 1, 2, 2)]
            blocks.append(maps)
        return np.concatenate(blocks)
    if kind in (ZoneType.FEPOLYGON, ZoneType.FEPOLYHEDRON):
        raise NotImplementedError(
            f"Zone {zone.title!r} is {kind.name}, time stacking takes ordered and "
            "classic or FEMIXED finite-element zones."
        )
    raise ValueError(
        f"Zone {zone.title!r} is {kind.name}, a volume with no dimension left for "
        "time. Slice it first."
    )


def _stack_fe(
    series: Sequence[Zone],
    names: Sequence[str],
    times: npt.NDArray[np.float64],
    time_name: str,
) -> Zone:
    """Stack finite-element zones by sweeping their cells through time.

    Returns:
        The new zone, in no dataset.

    Raises:
        ValueError: If the zones have other cells.
    """
    cells = _cells_of(series[0])
    for zone in series[1:]:
        if zone.num_nodes != series[0].num_nodes or not np.array_equal(
            _cells_of(zone), cells
        ):
            raise ValueError(
                f"Zone {zone.title!r} has other cells than {series[0].title!r}, a "
                "time series needs the same cells at every time."
            )
    nodes = series[0].num_nodes
    zone_type, lower, upper = _EXTRUDED[cells.shape[1]]
    layers = np.arange(len(series) - 1, dtype=np.int64)[:, None, None] * nodes
    below = cells[:, lower][None] + layers
    above = cells[:, upper][None] + layers + nodes
    node_map = np.concatenate([below, above], axis=2).reshape(-1, 2 * len(lower))
    columns = _variables(series, names)
    stacked: dict[str, npt.NDArray[Any]] = {}
    for column in columns:
        if column is None:
            continue
        name, location, arrays = column
        steps = arrays if location is ValueLocation.NODAL else arrays[:-1]
        values = np.concatenate([np.ravel(a) for a in steps])
        carry_state(arrays[0], values)
        stacked[name] = values
    time_values = np.repeat(times, nodes)
    return _new_zone(
        series,
        names,
        columns,
        stacked,
        time_name,
        time_values,
        zone_type,
        node_map=node_map,
        num_nodes=nodes * len(series),
    )
