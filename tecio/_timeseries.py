"""Time series of zones: arrays over time, and zones with time as one more dimension.

A series is a list of zones with the same cells, sorted by solution time. Each
strand is a series by default. Files that write each sample as its own strand
are combined explicitly: by mesh, the zones of one type and size, or all the
zones given as one series. However they are grouped, the zones of a series must
match: one zone type, the same dimensions or numbers of nodes and cells, the
same connectivity in the same order, and each variable in the same state, value
location and shape. Their coordinates may differ, as those of a moving mesh do;
what matters is that a node or cell index is the same node or cell at every
time. Every series is checked before any is built.

Stacking a series gives one zone of the next cell dimension, its new direction
time:

- An ordered zone takes time as its last, slowest index, after those of more
  than one node, so an I line becomes an I x T surface, an I x J surface an
  I x J x T volume and an I x 1 x K surface an I x K x T volume.
- A FELINESEG zone becomes FEQUADRILATERAL. FETRIANGLE and FEQUADRILATERAL
  zones, and FEMIXED zones of triangles and quadrilaterals, become FEBRICK, a
  triangle making a prism with repeated nodes.

Nodal values keep their nodes, one layer per time. A cell between two times
holds the cell-centered value of the earlier time, the values of the last time
have no cell. Volume zones have no direction left for time: slice them first.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from ._constants import FeCellShape, ValueLocation, ZoneType
from ._nondim import carry_state, get_state

if TYPE_CHECKING:
    from ._zone import Zone

_AXES = ("i", "j", "k")
GROUPS = ("strand", "mesh", "all")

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


def time_series(zones: Sequence[Zone], group: str = "strand") -> list[list[Zone]]:
    """Return *zones* as series, each sorted by solution time.

    Args:
        zones: The zones to group.
        group: ``"strand"``, a series per strand. ``"mesh"``, a series per zone
            type and size, whatever the strands, for files that write each sample
            as its own strand. ``"all"``, the zones are one series.

    Raises:
        ValueError: If *group* is unknown, or a series has a solution time that is
            not finite or two zones at one time.
    """
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, got {group!r}.")
    groups: dict[Any, list[Zone]] = {}
    for zone in zones:
        if group == "strand":
            key: Any = zone.strand_id
        elif group == "mesh":
            key = _mesh(zone)
        else:
            key = None
        groups.setdefault(key, []).append(zone)
    series = []
    for members in groups.values():
        bad = [z.title for z in members if not math.isfinite(z.solution_time)]
        if bad:
            raise ValueError(
                f"Zones {bad} have solution times that are not finite, so they have "
                "no place in a time series."
            )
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


def check_series(
    series: Sequence[Zone], names: Sequence[str], positions: Sequence[int] | None = None
) -> None:
    """Check that the zones of *series* hold the same nodes and cells over time.

    The zones must have one type, the same dimensions, or numbers of nodes and
    cells, and the same connectivity in the same order. Each variable checked must
    be passive in all zones or none, and have one value location, shape and
    nondimensional state. Coordinates may change, as on a moving mesh.

    Args:
        series: The zones, sorted by time.
        names: The variable names of the dataset.
        positions: The variables to check, all by default.

    Raises:
        ValueError: If the zones do not match.
    """
    first = series[0]
    kinds = {z.zone_type for z in series}
    if len(kinds) > 1:
        raise ValueError(
            f"The zones of a time series must be of one type, got "
            f"{sorted(k.name for k in kinds)}."
        )
    for zone in series:
        if zone._conn_missing():
            raise ValueError(
                f"Zone {zone.title!r} has no connectivity: a time series of "
                "finite-element zones needs it to match each zone's cells."
            )
    for zone in series[1:]:
        if _mesh(zone) != _mesh(first):
            what = (
                "dimensions"
                if first.zone_type is ZoneType.ORDERED
                else "numbers of nodes and cells"
            )
            raise ValueError(
                f"Zones {first.title!r} and {zone.title!r} have other {what}, "
                f"{_mesh(first)[1:]} and {_mesh(zone)[1:]}: the zones of a time "
                "series need the same nodes and cells."
            )
        if not _same_cells(first, zone):
            raise ValueError(
                f"Zones {first.title!r} and {zone.title!r} have other connectivity, "
                "or the same cells in another order: a time series needs each cell "
                "index to be the same cell at every time."
            )
    _check_cuts(series)
    for position in range(len(names)) if positions is None else positions:
        _check_variable(series, position, names[position])


def _check_cuts(series: Sequence[Zone]) -> None:
    """Check that slices of a series come from the same edges and cells.

    A slice records where its points and cells come from. On a moving mesh a
    plane may cut other cells at other times: the slices have points, perhaps as
    many, that are not the same points.

    Raises:
        ValueError: If the slices of the series are cut through other cells.
    """
    from ._slicing import CELLS_AUX

    found = {z.auxdata.get(CELLS_AUX) for z in series}
    if len(found) > 1:
        raise ValueError(
            "The slices of this time series cut other cells at other times, so "
            "their points are not the same points: probe fixed points over time "
            "with ds.probe(...) instead."
        )


def _same_cells(a: Zone, b: Zone) -> bool:
    """Return whether two zones of one type and size have the same cells, in order."""
    kind = a.zone_type
    if kind is ZoneType.ORDERED:
        return True
    if a._conn is None or b._conn is None:
        return False
    if a._conn is b._conn:
        return True
    if kind is ZoneType.FEMIXED:
        return tuple(a.section_shapes or ()) == tuple(b.section_shapes or ()) and all(
            np.array_equal(x, y)
            for x, y in zip(a.node_maps or (), b.node_maps or (), strict=True)
        )
    if kind in (ZoneType.FEPOLYGON, ZoneType.FEPOLYHEDRON):
        return all(
            (x is None and y is None)
            or (x is not None and y is not None and np.array_equal(x, y))
            for x, y in (
                (a.face_nodes, b.face_nodes),
                (a.face_node_counts, b.face_node_counts),
                (a.face_left_elements, b.face_left_elements),
                (a.face_right_elements, b.face_right_elements),
            )
        )
    first, second = a.node_map, b.node_map
    if first is None or second is None:
        return first is None and second is None
    return np.array_equal(first, second)


def _check_variable(series: Sequence[Zone], position: int, name: str) -> None:
    """Check one variable over the zones of a series.

    Raises:
        ValueError: If it is passive in some zones only, or its value location,
            shape or nondimensional state changes.
    """
    variables = [z._vars[position] for z in series]
    passive = [v._values is None for v in variables]
    if all(passive):
        return
    if any(passive):
        missing = series[passive.index(True)].title
        raise ValueError(
            f"Variable {name!r} is passive in zone {missing!r} but not in all zones "
            "of the time series."
        )
    if len({v._location for v in variables}) > 1:
        raise ValueError(f"Variable {name!r} changes value location over time.")
    shapes = {v._values.shape for v in variables if v._values is not None}
    if len(shapes) > 1:
        raise ValueError(
            f"Variable {name!r} changes shape over time, {sorted(shapes)}, so its "
            "zones are no time series."
        )
    states = {get_state(v._values) for v in variables}
    if len(states) > 1:
        raise ValueError(
            f"Variable {name!r} is nondimensional at some times and not others, or "
            "by other scales: redimensionalize() it first."
        )


def check_stack(series: Sequence[Zone], names: Sequence[str], axis: str | None) -> None:
    """Check that *series* can be stacked, before anything is built.

    Raises:
        ValueError: If there are fewer than two zones, they do not match, the
            zone is a volume, or *axis* does not fit.
        NotImplementedError: For polygonal zones.
    """
    first = series[0]
    if len(series) < 2:
        raise ValueError(
            f"Zone {first.title!r} is the only zone of its time series, a series "
            "needs two times or more. Pick its zones with zones=, or, when each "
            "sample is its own strand, combine them with group='mesh' or "
            "group='all'."
        )
    check_series(series, names)
    if first.zone_type is ZoneType.ORDERED:
        _layout(first.dimensions, len(series), axis, first.title)
    else:
        if axis is not None:
            raise ValueError("axis= is for ordered zones only.")
        _cells_of(first)


def values_over_time(series: Sequence[Zone], position: int, name: str) -> npt.NDArray:
    """Return the values of variable *position* in each zone, time the last axis.

    Raises:
        ValueError: If the variable is passive in the zones.
    """
    arrays = [zone._vars[position]._values for zone in series]
    if any(a is None for a in arrays):
        raise ValueError(f"Variable {name!r} is passive in the zones of the series.")
    return np.stack(cast("list[npt.NDArray[Any]]", arrays), axis=-1)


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

    The series must have passed :func:`check_stack`.

    Returns:
        The new zone, in no dataset.
    """
    first = series[0]
    kind = first.zone_type
    times = np.array([z.solution_time for z in series], dtype=np.float64)
    if kind is ZoneType.ORDERED:
        zone = _stack_ordered(series, names, times, time_name, axis)
    else:
        zone = _stack_fe(series, names, times, time_name)
    last = series[-1].title
    zone.title = first.title if first.title == last else f"{first.title} to {last}"
    for key, value in first.auxdata.items():
        zone.auxdata[key] = value
    return zone


def _variables(
    series: Sequence[Zone], names: Sequence[str]
) -> list[tuple[str, ValueLocation, list[npt.NDArray[Any]]] | None]:
    """Return the name, location and arrays of each variable, None if passive."""
    out: list[tuple[str, ValueLocation, list[npt.NDArray[Any]]] | None] = []
    for position, name in enumerate(names):
        variables = [z._vars[position] for z in series]
        arrays = [v._values for v in variables if v._values is not None]
        if not arrays:
            out.append(None)
            continue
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
    """
    from ._zone import _cell_dims, _natural

    dims = series[0].dimensions
    count = len(series)
    at, new_dims, node_shape, cell_shape = _layout(dims, count, axis, series[0].title)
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


def _layout(
    dims: tuple[int, int, int], count: int, axis: str | None, title: str
) -> tuple[int, tuple[int, int, int], tuple[int, ...], tuple[int, ...]]:
    """Return where time goes in an ordered zone of *dims*, and the shapes.

    Returns:
        The axis of time in the arrays, the new dimensions, and the shapes of the
        nodal and cell arrays of one time.

    Raises:
        ValueError: If the zone is a volume, or *axis* is not an index of one node.
    """
    from ._zone import _cell_dims

    if axis is None:
        spatial = tuple(n for n in dims if n > 1)
        if len(spatial) == 3:
            raise ValueError(
                f"Zone {title!r} is a volume, {dims}, with no index left for time. "
                "Slice it first, as with isel."
            )
        new_dims = (*spatial, count, 1, 1)[:3]
        return len(spatial), new_dims, spatial, tuple(n - 1 for n in spatial)
    index = str(axis).lower()
    if index not in _AXES:
        raise ValueError(f"Unknown axis {axis!r}, use 'i', 'j' or 'k'.")
    at = _AXES.index(index)
    if dims[at] != 1:
        raise ValueError(
            f"Index {index!r} of zone {title!r} has {dims[at]} nodes, time needs an "
            "index of one node."
        )
    new_dims = cast(
        "tuple[int, int, int]",
        tuple(count if a == at else n for a, n in enumerate(dims)),
    )
    return at, new_dims, dims, _cell_dims(dims)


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

    """
    cells = _cells_of(series[0])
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
