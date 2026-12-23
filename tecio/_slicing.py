"""Slices of a dataset: zones made of the pieces a plane leaves of other zones.

The geometry is in :mod:`tecio._cut`. Here the pieces become zones:

- ``group="zone"``: one zone per zone cut, with its title, time, strand and
  auxiliary data. An ordered zone gives an ordered slice where one index
  crosses the plane once on every line.
- ``group="all"``: one zone per time, of every zone cut at that time, points
  that coincide joined.
- ``group="region"``: as ``"all"``, one zone per connected region.

Surfaces cut from volumes are FEQUADRILATERAL zones, triangles as quadrilaterals
with a repeated node, and FEPOLYGON zones when cut from polyhedra. Lines cut from
surfaces are ordered when they chain into one line, FELINESEG zones otherwise.
Points are an I-ordered zone.

A cut depends on the grid only, so zones of a grid that does not move are cut
once: the slices of every time share their grid and connectivity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from . import _cut
from ._constants import ValueLocation, ZoneType
from ._cut import IntArray, Piece, Source
from ._nondim import NondimState, get_state, set_state

if TYPE_CHECKING:
    from ._dataset import Dataset
    from ._zone import Zone

GROUPS = ("zone", "all", "region")
Plane = tuple[tuple[float, ...], float]


@dataclass
class Cut:
    """One slice: planes cut one after another, and how to name the result."""

    planes: list[Plane]
    label: str
    clip: list[Plane] = field(default_factory=list)  # keep the positive side
    direction: tuple[float, ...] | None = None  # orient lines along it


@dataclass
class Member:
    """A piece of one zone, as part of an output zone."""

    zone: Zone
    piece: Piece


@dataclass
class Shape:
    """The points and cells of an output zone, as indices into its members.

    Points index the points of the members one after another, cells the cells.
    """

    zone_type: ZoneType
    take: IntArray
    cell_take: IntArray | None = None
    dims: tuple[int, ...] | None = None
    node_map: IntArray | None = None
    faces: dict[str, IntArray] | None = None
    nodal_cells: bool = False  # cell values go to the nodes, for points


def pick_zones(ds: Dataset, zones: Any, grid: Sequence[str]) -> list[int]:
    """Return the zones to cut or probe: those named, or the grid-dimensional ones.

    Without *zones*, the zones whose cells have the dimension of the grid, or
    the zones of the highest cell dimension when there are none.

    Raises:
        ValueError: If no zone has cells.
    """
    if zones is not None:
        return ds._zone_indices(zones)
    dims = [_cell_dimension(z) for z in ds.zones]
    if not any(dims):
        raise ValueError("The dataset has no zones with cells.")
    want = len(grid) if len(grid) in dims else max(dims)
    return [n for n, d in enumerate(dims) if d == want]


def _cell_dimension(zone: Zone) -> int:
    if zone.zone_type is ZoneType.ORDERED:
        return sum(n > 1 for n in zone.dimensions)
    return zone.cell_dimension


def _has_cell_values(zone: Zone) -> bool:
    return any(
        v._values is not None and v._location is ValueLocation.CELL_CENTERED
        for v in zone._vars
    )


def _grid_key(zone: Zone, grid: Sequence[str]) -> tuple[Any, ...]:
    """Return what decides a cut of *zone*: its grid arrays and connectivity."""
    positions = [_cut.var_position(zone, n) for n in grid]
    arrays = tuple(id(zone._vars[p]._values) for p in positions)
    conn = getattr(zone, "_conn", None)
    connectivity = conn.key() if conn is not None and hasattr(conn, "key") else None
    return (zone.zone_type, zone._dims, zone.num_nodes, arrays, connectivity)


def slice_dataset(
    ds: Dataset,
    cuts: Sequence[Cut],
    zones: Any,
    group: str,
    strand_id: int | None,
    allow_ordered: bool = True,
) -> Dataset:
    """Return a dataset of the slices *cuts* of the zones.

    Raises:
        ValueError: If *group* is unknown, or the grid is not set.
    """
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, got {group!r}.")
    grid = tuple(ds.grid)
    if not grid:
        raise ValueError("Set the grid first, ds.set_grid(...).")
    picked = pick_zones(ds, zones, grid)
    sources: dict[int, Source] = {}
    pieces: dict[tuple[Any, ...], Piece | None] = {}
    strands = _Strands(strand_id)
    out = ds.select(zones=[])
    names = list(ds.variable_names)
    memo: dict[tuple[Any, ...], npt.NDArray[Any]] = {}
    shapes: dict[tuple[Any, ...], list[Shape]] = {}

    def piece_of(index: int, number: int, cut: Cut) -> Piece | None:
        zone = ds.zones[index]
        ordered = allow_ordered and not _has_cell_values(zone)
        key = (_grid_key(zone, grid), number, ordered)
        if key not in pieces:
            src = sources.get(index) or sources.setdefault(
                index, _cut.source_of(zone, grid)
            )
            pieces[key] = _cut_all(src, cut, ordered)
        return pieces[key]

    for number, cut in enumerate(cuts):
        if group == "zone":
            for index in picked:
                piece = piece_of(index, number, cut)
                if piece is None:
                    continue
                zone = ds.zones[index]
                members = [Member(zone, piece)]
                for shape in _shapes(members, cut, (id(piece),), "zone", shapes):
                    strand = strands.of((number, zone.strand_id), zone.strand_id)
                    aux = dict(zone.auxdata.items())
                    aux["Slice"] = cut.label
                    out.add_zone(
                        _zone(
                            f"{zone.title}: {cut.label}",
                            members,
                            shape,
                            names,
                            zone.solution_time,
                            strand,
                            aux,
                            memo,
                        )
                    )
            continue
        for time, indices in _by_time(ds, picked):
            members = []
            for index in indices:
                piece = piece_of(index, number, cut)
                if piece is not None:
                    members.append(Member(ds.zones[index], piece))
            if not members:
                continue
            key = tuple(id(m.piece) for m in members)
            found = _shapes(members, cut, key, group, shapes)
            for region, shape in enumerate(found):
                label = f"Slice: {cut.label}"
                if group == "region" and len(found) > 1:
                    label += f", region {region + 1}"
                static = time is None
                strand = 0 if static else strands.of((number, region), 1)
                out.add_zone(
                    _zone(
                        label,
                        members,
                        shape,
                        names,
                        0.0 if static else time,
                        strand,
                        {"Slice": cut.label},
                        memo,
                    )
                )
    return out


class _Strands:
    """New strand IDs, one per kind of output zone, from *first* on."""

    def __init__(self, first: int | None) -> None:
        self.first = first
        self.seen: dict[tuple[Any, ...], int] = {}

    def of(self, key: tuple[Any, ...], source: int) -> int:
        if source == 0:  # a slice of a static zone is static
            return 0
        if key not in self.seen:
            self.seen[key] = (self.first or 1) + len(self.seen)
        return self.seen[key]


def _by_time(
    ds: Dataset, picked: Sequence[int]
) -> list[tuple[float | None, list[int]]]:
    """Return the zones by time, static zones in every time.

    Static zones hold at every time, so they join the transient zones of each
    time, as Tecplot shows them. Without transient zones they are one group, of
    no time.
    """
    static = [n for n in picked if ds.zones[n].strand_id == 0]
    times: dict[float, list[int]] = {}
    for n in picked:
        zone = ds.zones[n]
        if zone.strand_id != 0:
            times.setdefault(zone.solution_time, []).append(n)
    if not times:
        return [(None, static)] if static else []
    return [(time, [*indices, *static]) for time, indices in sorted(times.items())]


def _cut_all(src: Source, cut: Cut, ordered: bool) -> Piece | None:
    """Cut a zone by each plane of *cut* in turn, then clip it.

    Returns:
        The piece left, ``None`` if a plane misses the zone.
    """
    normal, offset = cut.planes[0]
    piece = _cut.cut_source(src, normal, offset, ordered)
    for normal, offset in cut.planes[1:]:
        if piece is None or piece.dimension == 0:
            return None
        piece = _cut.cut_piece(piece, normal, offset)
    for normal, offset in cut.clip:
        if piece is None:
            return None
        if piece.dimension == 0:
            piece = _cut.clip_points(piece, normal, offset)
        else:
            piece = _cut.clip_lines(piece, normal, offset)
    return piece


# ======================================================================================
# Points and cells of the output zones
# ======================================================================================


def _shapes(
    members: Sequence[Member],
    cut: Cut,
    key: tuple[Any, ...],
    group: str,
    cache: dict[tuple[Any, ...], list[Shape]],
) -> list[Shape]:
    """Return the output zones of *members*, from the cache for a known piece."""
    full = (*key, group)
    if full not in cache:
        cache[full] = _make_shapes(members, cut, group)
    return cache[full]


def _make_shapes(members: Sequence[Member], cut: Cut, group: str) -> list[Shape]:
    pieces = [m.piece for m in members]
    first = pieces[0]
    if len(pieces) == 1 and first.dims is not None and first.dimension > 0:
        return [Shape(ZoneType.ORDERED, np.arange(first.num_points), dims=first.dims)]
    coords, cells, dimension = _gather(pieces)
    if len(pieces) > 1:
        rep = _cut.merge_points(coords)
        cells = _distinct([(rep[c], o) for c, o in cells])
    if dimension == 0:
        point_cells = np.concatenate([o for _, o in cells])
        points = np.concatenate([c[:, 0] for c, _ in cells])
        keep, where = np.unique(points, return_index=True)
        if cut.direction is not None:
            order = np.argsort(coords[keep] @ np.asarray(cut.direction), kind="stable")
            keep, where = keep[order], where[order]
        return [
            Shape(
                ZoneType.ORDERED,
                keep,
                cell_take=point_cells[where],
                dims=(len(keep),),
                nodal_cells=True,
            )
        ]
    if dimension == 1:
        return _line_shapes(coords, cells, cut, group, len(coords))
    return _surface_shapes(coords, cells, cut, group, all(p.polygons for p in pieces))


def _distinct(
    cells: Sequence[tuple[IntArray, IntArray]],
) -> list[tuple[IntArray, IntArray]]:
    """Drop the cells that repeat another's points, the first kept.

    A plane on the face between two zones cuts both, and their slices are the
    same cells once their points are merged.

    Returns:
        The cells, in their groups.
    """
    keep = [np.zeros(len(c), dtype=bool) for c, _ in cells]
    widths = {c.shape[1] for c, _ in cells if len(c)}
    for width in widths:
        groups = [n for n, (c, _) in enumerate(cells) if len(c) and c.shape[1] == width]
        keys = np.concatenate([np.sort(cells[n][0], axis=1) for n in groups])
        _, first = np.unique(keys, axis=0, return_index=True)
        mask = np.zeros(len(keys), dtype=bool)
        mask[first] = True
        start = 0
        for n in groups:
            size = len(cells[n][0])
            keep[n] = mask[start : start + size]
            start += size
    return [(c[k], o[k]) for (c, o), k in zip(cells, keep, strict=True)]


def _gather(
    pieces: Sequence[Piece],
) -> tuple[npt.NDArray[np.float64], list[tuple[IntArray, IntArray]], int]:
    """Return the points and cells of *pieces* one after another.

    The cell indices in the second item of each pair number the cells of all
    pieces in turn.
    """
    coords, cells = [], []
    offset = 0
    count = 0
    for piece in pieces:
        coords.append(piece.coords)
        for corners, _ in piece.fe_cells():
            cells.append((corners + offset, np.arange(len(corners)) + count))
            count += len(corners)
        offset += piece.num_points
    return np.concatenate(coords), cells, pieces[0].dimension


def _compact(take_cells: IntArray) -> tuple[IntArray, IntArray]:
    """Return the points used by cells, and the cells numbered by them."""
    used, local = np.unique(take_cells, return_inverse=True)
    return used.astype(np.int64), local.reshape(take_cells.shape).astype(np.int64)


def _line_shapes(
    coords: npt.NDArray[np.float64],
    cells: list[tuple[IntArray, IntArray]],
    cut: Cut,
    group: str,
    num_points: int,
) -> list[Shape]:
    segments = np.concatenate([c for c, _ in cells])
    owner = np.concatenate([o for _, o in cells])
    lines = _cut.polylines(segments, owner, num_points)
    if not lines:
        return []
    if cut.direction is not None:
        along = coords @ np.asarray(cut.direction, dtype=np.float64)
        lines = [_toward(line, along) for line in lines]
        lines.sort(key=lambda line: float(along[line.points].min()))
    if group == "region" or len(lines) == 1:
        shapes = []
        for line in lines:
            points = np.r_[line.points, line.points[:1]] if line.closed else line.points
            shapes.append(
                Shape(
                    ZoneType.ORDERED, points, cell_take=line.cells, dims=(len(points),)
                )
            )
        return shapes
    pairs = np.concatenate([
        np.column_stack([ln.points, np.roll(ln.points, -1)])[: len(ln.cells)]
        for ln in lines
    ])
    used, local = _compact(pairs)
    cell_take = np.concatenate([ln.cells for ln in lines])
    return [Shape(ZoneType.FELINESEG, used, cell_take=cell_take, node_map=local)]


def _toward(line: _cut.Polyline, along: npt.NDArray[np.float64]) -> _cut.Polyline:
    """Return *line* running the way *along* grows."""
    if line.closed or along[line.points[0]] <= along[line.points[-1]]:
        return line
    return _cut.Polyline(line.points[::-1], line.cells[::-1], line.closed)


def _surface_shapes(
    coords: npt.NDArray[np.float64],
    cells: list[tuple[IntArray, IntArray]],
    cut: Cut,
    group: str,
    polygons: bool,
) -> list[Shape]:
    normal = cut.planes[-1][0]
    rings = [(_cut.orient(c, coords, normal), o) for c, o in cells]
    if group == "region":
        flat_owner = np.concatenate([
            np.repeat(np.arange(len(c)) + s, c.shape[1])
            for (c, _), s in zip(rings, _starts(rings), strict=True)
        ])
        flat_points = np.concatenate([c.ravel() for c, _ in rings])
        labels = _cut._components(
            flat_owner + len(coords),
            flat_points,
            len(coords) + sum(len(c) for c, _ in rings),
        )
        _, region = np.unique(labels[len(coords) :], return_inverse=True)
        out = []
        starts = _starts(rings)
        for label in range(int(region.max()) + 1 if len(region) else 0):
            picked = []
            for (c, o), s in zip(rings, starts, strict=True):
                mask = region[s : s + len(c)] == label
                if mask.any():
                    picked.append((c[mask], o[mask]))
            out.append(_surface(picked, polygons))
        return out
    return [_surface(rings, polygons)]


def _starts(rings: Sequence[tuple[IntArray, IntArray]]) -> list[int]:
    sizes = [len(c) for c, _ in rings]
    return list(np.cumsum([0, *sizes[:-1]]))


def _surface(rings: Sequence[tuple[IntArray, IntArray]], polygons: bool) -> Shape:
    """Return a surface zone of rings: quadrilaterals, or polygons."""
    if polygons:
        return _polygon_shape(rings)
    quads, cell_take = [], []
    for corners, owner in rings:
        q, source = _cut.quads_of(corners)
        quads.append(q)
        cell_take.append(owner[source])
    used, local = _compact(np.concatenate(quads))
    return Shape(
        ZoneType.FEQUADRILATERAL,
        used,
        cell_take=np.concatenate(cell_take),
        node_map=local,
    )


def _polygon_shape(rings: Sequence[tuple[IntArray, IntArray]]) -> Shape:
    """Return a FEPOLYGON zone of rings, faces shared between neighbors."""
    starts, ends, owner_cells, polygon = [], [], [], []
    count = 0
    for corners, owner in rings:
        n, length = corners.shape
        starts.append(corners.ravel())
        ends.append(np.roll(corners, -1, axis=1).ravel())
        polygon.append(np.repeat(np.arange(n) + count, length))
        owner_cells.append(owner)
        count += n
    a, b, cell = np.concatenate(starts), np.concatenate(ends), np.concatenate(polygon)
    used, local = _compact(np.concatenate([a, b]))
    a, b = local[: len(a)], local[len(a) :]
    keys = np.minimum(a, b) * len(used) + np.maximum(a, b)
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    left = cell[first]
    right = np.full(len(unique), -1, dtype=np.int64)
    second = np.ones(len(keys), dtype=bool)
    second[first] = False
    right[inverse[second]] = cell[second]
    nodes = np.column_stack([a[first], b[first]]).ravel()
    faces = {
        "face_nodes": nodes,
        "face_left_elements": left,
        "face_right_elements": right,
    }
    return Shape(
        ZoneType.FEPOLYGON, used, cell_take=np.concatenate(owner_cells), faces=faces
    )


# ======================================================================================
# Values
# ======================================================================================


def _zone(
    title: str,
    members: Sequence[Member],
    shape: Shape,
    names: Sequence[str],
    time: float,
    strand: int,
    aux: dict[str, Any],
    memo: dict[tuple[Any, ...], npt.NDArray[Any]],
) -> Zone:
    """Build an output zone, its values interpolated from the members.

    Returns:
        The new zone, in no dataset.
    """
    from ._zone import Zone

    data: dict[str, Any] = {}
    locations: dict[str, str] = {}
    keys: dict[str, tuple[Any, ...]] = {}
    states: dict[str, Any] = {}
    for position, name in enumerate(names):
        variables = [m.zone._vars[position] for m in members]
        if all(v._values is None for v in variables):
            continue
        # Nodal if any member is: the cell values of the others go to their nodes
        nodal = any(
            v._location is ValueLocation.NODAL
            for v in variables
            if v._values is not None
        )
        if not nodal and shape.cell_take is None:
            continue
        states[name] = _state_of(name, variables)
        key = (
            tuple(
                (id(m.piece), id(v._values))
                for m, v in zip(members, variables, strict=True)
            ),
            id(shape),
            nodal,
        )
        values = memo.get(key)
        if values is None:
            values = _values(members, variables, shape, nodal, name)
        keys[name] = key
        data[name] = values
        locations[name] = "nodal" if nodal or shape.nodal_cells else "cell_centered"
    options: dict[str, Any] = {"solution_time": time, "strand_id": strand, "aux": aux}
    if shape.zone_type is ZoneType.ORDERED:
        options["dimensions"] = shape.dims
    elif shape.zone_type is ZoneType.FEPOLYGON:
        options.update(shape.faces or {})
    else:
        options["node_map"] = shape.node_map
        options["num_nodes"] = len(shape.take)
    zone = Zone(title, shape.zone_type, data, locations=locations, **options)
    # The zone keeps its arrays in their natural shape: the next zone of the same
    # values takes those very arrays, so the two share them.
    for var in zone._vars:
        if var._name in keys and var._values is not None:
            memo[keys[var._name]] = var._values
            set_state(var._values, states[var._name])
    return zone


def _state_of(name: str, variables: Sequence[Any]) -> NondimState | None:
    """Return the nondimensional state the arrays of *variables* share.

    Raises:
        ValueError: If the arrays are in different states.
    """
    found = {get_state(v._values) for v in variables if v._values is not None}
    if len(found) > 1:
        raise ValueError(
            f"Variable {name!r} is nondimensional in some zones and not in others, "
            "or by other scales: redimensionalize() it first."
        )
    return found.pop() if found else None


def _values(
    members: Sequence[Member],
    variables: Sequence[Any],
    shape: Shape,
    nodal: bool,
    name: str,
) -> npt.NDArray[Any]:
    """Return the values of one variable on the points or cells of *shape*.

    Each member is read at its own location. Nodal values of a member whose
    values are cell-centered are the averages of its cells around each node.
    """
    parts = []
    dtypes = set()
    for member, var in zip(members, variables, strict=True):
        piece = member.piece
        if nodal:
            if var._values is None:
                parts.append(np.full(piece.num_points, np.nan))
                continue
            dtypes.add(var._values.dtype)
            source = var._values
            if var._location is not ValueLocation.NODAL:
                source = np.asarray(member.zone[name].as_nodal())
            parts.append(piece.weights @ np.ravel(source, order="F").astype(np.float64))
        else:
            owners = (
                np.concatenate([o for _, o in piece.fe_cells()])
                if piece.fe_cells()
                else np.zeros(0, np.int64)
            )
            if var._values is None:
                parts.append(np.full(len(owners), np.nan))
                continue
            dtypes.add(var._values.dtype)
            cells = np.ravel(var._values, order="F")
            picked = np.where(
                owners >= 0, cells[np.maximum(owners, 0)].astype(np.float64), np.nan
            )
            parts.append(picked)
    values = np.concatenate(parts)
    take = shape.take if nodal else shape.cell_take
    values = values[take]
    if len(dtypes) == 1:
        dtype = dtypes.pop()
        if np.issubdtype(dtype, np.floating):
            values = values.astype(dtype)
    return values


# ======================================================================================
# Probes
# ======================================================================================


def probe_dataset(
    ds: Dataset, points: npt.NDArray[np.float64], zones: Any, strand_id: int | None
) -> Dataset:
    """Return a dataset of the values at *points*, one I-ordered zone per time.

    Each point takes the values of the first zone holding it, in zone order, the
    transient zones of a time before the static ones. A point in no zone has NaN.

    Raises:
        ValueError: If the grid is not set, or no zone has cells of its dimension.
    """
    import warnings

    from ._probe import Locator
    from ._zone import Zone

    grid = tuple(ds.grid)
    if not grid:
        raise ValueError("Set the grid first, ds.set_grid(...).")
    if zones is None:
        picked = [n for n, z in enumerate(ds.zones) if _cell_dimension(z) == len(grid)]
    else:
        picked = ds._zone_indices(zones)
        flat = [
            ds.zones[n].title
            for n in picked
            if _cell_dimension(ds.zones[n]) != len(grid)
        ]
        if flat:
            raise ValueError(
                f"Zones {flat} have cells of another dimension than the grid, "
                f"{len(grid)}, so they hold no point."
            )
    if not picked:
        raise ValueError(
            f"No zone has cells of the grid's dimension, {len(grid)}, to hold a point. "
            "Probe surfaces with a 2-D grid, set_grid(x=..., y=...)."
        )
    groups = _by_time(ds, picked)
    locators: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    names = list(ds.variable_names)
    out = ds.select(zones=[])
    count = len(points)
    memo: dict[tuple[Any, ...], npt.NDArray[Any]] = {}
    disagree = False
    for time, members in groups:
        located = []
        for index in members:
            zone = ds.zones[index]
            key = _grid_key(zone, grid)
            if key not in locators:
                locators[key] = Locator(_cut.source_of(zone, grid)).locate(points)
            found, weights, cells = locators[key]
            located.append((zone, found, weights, cells))
        data: dict[str, Any] = {}
        locations: dict[str, str] = {}
        for k, name in enumerate(grid):
            data[name] = points[:, k].copy()
            locations[name] = "nodal"
        for position, name in enumerate(names):
            if name in grid:
                continue
            values = np.full(count, np.nan)
            taken = np.zeros(count, dtype=bool)
            any_data = False
            for zone, found, weights, cells in located:
                var = zone._vars[position]
                if var._values is None:
                    continue
                any_data = True
                key = (id(weights), id(var._values))
                here = memo.get(key)
                if here is None:
                    flat = np.ravel(var._values, order="F").astype(np.float64)
                    if var._location is ValueLocation.NODAL:
                        here = weights @ flat
                    else:
                        here = np.where(found, flat[np.maximum(cells, 0)], np.nan)
                    memo[key] = here
                again = found & taken
                if again.any() and not np.allclose(
                    values[again], here[again], rtol=1e-6, atol=0.0, equal_nan=True
                ):
                    disagree = True
                fresh = found & ~taken
                values[fresh] = here[fresh]
                taken |= found
            if any_data:
                data[name] = values
                locations[name] = "nodal"
        static_group = time is None
        zone = Zone(
            "Probe",
            ZoneType.ORDERED,
            data,
            locations=locations,
            dimensions=(count,),
            solution_time=0.0 if static_group else time,
            strand_id=0 if static_group else (strand_id or 1),
        )
        # The values keep the nondimensional state of the arrays they come from,
        # the points that of the grid they are given in
        for var in zone._vars:
            if var._values is not None:
                position = names.index(var._name)
                state = _state_of(var._name, [z._vars[position] for z, *_ in located])
                set_state(var._values, state)
        out.add_zone(zone)
    if disagree:
        warnings.warn(
            "Some points lie in more than one zone with other values there, the "
            "first zone's values are kept.",
            stacklevel=3,
        )
    return out
